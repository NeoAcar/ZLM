"""Prepare ablation token shards, run isolated/combined Stage 7 ablations, and select winners."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

if __package__:
    from .model_v2 import ModelV2Config, ZLMv2, build_optimizers_v2
    from .stage0_io import download_repo_files_resilient
    from .training_data import EpochShuffle, TokenBlocks
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model_v2 import ModelV2Config, ZLMv2, build_optimizers_v2
    from stage0_io import download_repo_files_resilient
    from training_data import EpochShuffle, TokenBlocks

DEFAULT_TOKENS_REPO = "137N/zlm-tokens-v2"
A100_BF16_PEAK_FLOPS = 312e12

ABLATION_OVERRIDES: dict[str, dict[str, Any]] = {
    "baseline": {},
    "gated_attn": {"gated_attention": True},
    "value_residual": {"value_residual": True},
    "mtp_k1": {"mtp_k": 1},
    "vr_mtp": {"value_residual": True, "mtp_k": 1},
    "gated_vr_mtp": {"gated_attention": True, "value_residual": True, "mtp_k": 1},
    "gated_vr_mtp_nope": {
        "gated_attention": True,
        "value_residual": True,
        "mtp_k": 1,
        "nope_every_n": 4,
    },
    "gated_vr_mtp_nope_canon": {
        "gated_attention": True,
        "value_residual": True,
        "mtp_k": 1,
        "nope_every_n": 4,
        "canon_layers": True,
        "canon_kernel_size": 4,
    },
    "nope_3to1": {"nope_every_n": 4},
    "partial_rope_50": {"partial_rope_fraction": 0.5},
    "canon_conv4": {"canon_layers": True, "canon_kernel_size": 4},
}
ISOLATED_NAMES: tuple[str, ...] = (
    "gated_attn",
    "value_residual",
    "mtp_k1",
    "nope_3to1",
    "partial_rope_50",
    "canon_conv4",
)
ALL_ABLATION_NAMES: tuple[str, ...] = (
    "baseline",
    *ISOLATED_NAMES,
    "vr_mtp",
    "gated_vr_mtp",
    "gated_vr_mtp_nope",
    "gated_vr_mtp_nope_canon",
    "combined",
)


def resolve_ablation_config(
    base: ModelV2Config,
    name: str,
    winners: Sequence[str] = (),
) -> ModelV2Config:
    """Resolve one isolated or combined ablation ModelV2Config from a base preset."""
    if name in ABLATION_OVERRIDES:
        return base.with_ablation(**ABLATION_OVERRIDES[name])
    if name == "combined":
        cfg = base
        for winner in winners:
            if winner not in ABLATION_OVERRIDES:
                raise ValueError(f"Unknown ablation winner name: {winner}")
            cfg = cfg.with_ablation(**ABLATION_OVERRIDES[winner])
        return cfg
    raise ValueError(f"Unknown ablation name: {name}")


def wsd_lr_scale(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.15,
) -> float:
    """Compute Warmup-Stable-Decay learning-rate multiplier in [0, 1]."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step < decay_start:
        return 1.0
    remaining = max(0, total_steps - step - 1)
    span = max(1, total_steps - decay_start - 1)
    return float(remaining) / float(span)


def prepare_ablation_data(
    *,
    repo_id: str = DEFAULT_TOKENS_REPO,
    revision: str = "main",
    output_dir: Path,
    min_train_tokens: int,
    download_workers: int = 4,
    max_rate_mbps: float = 800.0,
    download_fn: Callable[[Sequence[str], Path, Path], Path] | None = None,
) -> dict[str, Any]:
    """Download val shards plus enough leading train shards for min_train_tokens and build local manifests."""
    dl_fn = download_fn or (
        lambda files, raw_dir, cache_dir: download_repo_files_resilient(
            repo_id,
            files,
            raw_dir,
            cache_dir,
            revision=revision,
            workers=download_workers,
            timeout_s=900,
            max_attempts=5,
            max_rate_mbps=max_rate_mbps,
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_raw = output_dir / "_dl_raw"
    stage_cache = output_dir / "_dl_cache"
    dl_fn(["train/manifest.json", "val/manifest.json"], stage_raw, stage_cache)

    train_manifest = json.loads((stage_raw / "train" / "manifest.json").read_text(encoding="utf-8"))
    val_manifest = json.loads((stage_raw / "val" / "manifest.json").read_text(encoding="utf-8"))

    selected_train_shards: list[dict[str, Any]] = []
    cum_tokens = 0
    for shard in train_manifest["shards"]:
        selected_train_shards.append(dict(shard))
        cum_tokens += int(shard["tokens"])
        if cum_tokens >= min_train_tokens + 4_194_304:
            break
    if cum_tokens < min_train_tokens:
        raise RuntimeError(
            f"Remote train manifest only contains {cum_tokens:,} tokens, below requested {min_train_tokens:,}"
        )

    needed_files = [f"train/{sh['file']}" for sh in selected_train_shards] + [
        f"val/{sh['file']}" for sh in val_manifest["shards"]
    ]
    dl_fn(needed_files, stage_raw, stage_cache)

    for split_name, manifest, kept_shards in (
        ("val", val_manifest, val_manifest["shards"]),
        (
            "train",
            train_manifest,
            selected_train_shards,
        ),
    ):
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for sh in kept_shards:
            src_file = stage_raw / split_name / sh["file"]
            dst_file = split_dir / sh["file"]
            if not dst_file.exists():
                shutil.move(str(src_file), str(dst_file))
        local_manifest = dict(manifest)
        local_manifest["shards"] = kept_shards
        local_manifest["tokens"] = sum(int(s["tokens"]) for s in kept_shards)
        local_manifest["bytes"] = sum(int(s["bytes"]) for s in kept_shards)
        (split_dir / "manifest.json").write_text(
            json.dumps(local_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    shutil.rmtree(stage_raw, ignore_errors=True)
    shutil.rmtree(stage_cache, ignore_errors=True)
    return {
        "train_tokens": sum(int(s["tokens"]) for s in selected_train_shards),
        "train_shards": len(selected_train_shards),
        "val_tokens": int(val_manifest["tokens"]),
        "val_shards": len(val_manifest["shards"]),
    }


def _fetch_batch_tensors(
    blocks: TokenBlocks,
    indices: Sequence[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for idx in indices:
        x_np, y_np = blocks[int(idx)]
        xs.append(x_np)
        ys.append(y_np)
    x_cpu = torch.from_numpy(np.stack(xs))
    y_cpu = torch.from_numpy(np.stack(ys))
    if device.type == "cuda":
        x = x_cpu.pin_memory().to(device=device, dtype=torch.long, non_blocking=True)
        y = y_cpu.pin_memory().to(device=device, dtype=torch.long, non_blocking=True)
        return x, y
    return x_cpu.to(device=device, dtype=torch.long), y_cpu.to(device=device, dtype=torch.long)


@torch.no_grad()
def evaluate_main_loss(
    model: ZLMv2,
    val_blocks: TokenBlocks,
    *,
    max_blocks: int,
    micro_batch_blocks: int,
    chunk_tokens: int,
    device: torch.device,
    use_autocast: bool,
    rank: int,
    world_size: int,
) -> float:
    """Evaluate average main-head cross-entropy over up to max_blocks validation sequences."""
    was_training = model.training
    if was_training:
        model.eval()

    limit = min(len(val_blocks), max_blocks)
    if limit <= 0:
        raise ValueError("Validation dataset has zero sequence blocks.")
    local_indices = list(range(rank, limit, world_size))

    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    block_count = torch.zeros((), device=device, dtype=torch.float64)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    for pos in range(0, len(local_indices), micro_batch_blocks):
        batch_ids = local_indices[pos : pos + micro_batch_blocks]
        x, y = _fetch_batch_tensors(val_blocks, batch_ids, device)
        with amp_ctx:
            main_loss, _ = model.compute_loss(x, y, include_mtp=False, chunk_tokens=chunk_tokens)
        loss_sum += main_loss.detach().to(torch.float64) * len(batch_ids)
        block_count += len(batch_ids)

    if world_size > 1:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(block_count, op=dist.ReduceOp.SUM)

    if was_training:
        model.train()
    return float((loss_sum / block_count.clamp(min=1.0)).item())


def run_single_ablation(
    *,
    name: str,
    data_dir: Path,
    output_dir: Path,
    total_tokens: int,
    global_batch_tokens: int = 262_144,
    micro_batch_blocks: int = 8,
    seq_len: int = 4096,
    muon_lr: float = 0.002,
    adamw_lr: float = 0.001,
    max_grad_norm: float = 1.0,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.15,
    eval_every: int = 500,
    eval_blocks: int = 128,
    final_eval_blocks: int = 512,
    log_every: int = 100,
    compile_model: bool = False,
    chunk_tokens: int = 8192,
    winners: Sequence[str] = (),
    base_config: ModelV2Config | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run one deterministic iso-FLOP ablation and save its result JSON."""
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    env_local = int(os.environ.get("LOCAL_RANK", "0"))

    initialized_pg = False
    if env_world > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        initialized_pg = True

    rank = dist.get_rank() if dist.is_initialized() else env_rank
    world_size = dist.get_world_size() if dist.is_initialized() else env_world

    if device_override is not None:
        device = torch.device(device_override)
    elif torch.cuda.is_available():
        torch.cuda.set_device(env_local)
        device = torch.device("cuda", env_local)
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if global_batch_tokens % seq_len != 0:
        raise ValueError("global_batch_tokens must be a multiple of seq_len")
    blocks_per_step = global_batch_tokens // seq_len
    if blocks_per_step % world_size != 0:
        raise ValueError("blocks_per_step must divide evenly across DDP world_size")
    local_blocks_per_step = blocks_per_step // world_size
    if local_blocks_per_step % micro_batch_blocks != 0:
        raise ValueError("local_blocks_per_step must be divisible by micro_batch_blocks")
    grad_accum = local_blocks_per_step // micro_batch_blocks

    total_steps = total_tokens // global_batch_tokens
    if total_steps <= 0:
        raise ValueError(f"total_tokens={total_tokens} smaller than global_batch_tokens={global_batch_tokens}")

    preset = base_config or ModelV2Config.preset_135m(context_length=seq_len)
    config = resolve_ablation_config(preset, name, winners=winners)

    train_blocks = TokenBlocks(data_dir / "train", sequence_length=seq_len)
    val_blocks = TokenBlocks(data_dir / "val", sequence_length=seq_len)
    needed_blocks = total_steps * blocks_per_step
    if len(train_blocks) < needed_blocks:
        raise ValueError(f"Train blocks ({len(train_blocks)}) < needed ({needed_blocks})")

    perm = np.asarray(list(EpochShuffle(len(train_blocks))), dtype=np.int64)

    torch.manual_seed(config.seed)
    model = ZLMv2(config, device=device)
    model.train()
    param_counts = model.param_counts()
    raw_model = model
    if compile_model:
        raw_model.compile_blocks()
    train_module: torch.nn.Module = DDP(model, device_ids=[device.index]) if world_size > 1 else model

    muon, adamw = build_optimizers_v2(raw_model, muon_lr=muon_lr, adamw_lr=adamw_lr)
    use_autocast = device.type == "cuda"
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    eval_history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    final_train_main = 0.0

    for step in range(total_steps):
        lr_scale = wsd_lr_scale(step, total_steps, warmup_frac=warmup_frac, decay_frac=decay_frac)
        for group in muon.param_groups:
            group["lr"] = muon_lr * lr_scale
        for group in adamw.param_groups:
            group["lr"] = adamw_lr * lr_scale

        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)

        step_base = step * blocks_per_step + rank * local_blocks_per_step
        accum_main = 0.0
        for micro_idx in range(grad_accum):
            b_start = step_base + micro_idx * micro_batch_blocks
            batch_indices = perm[b_start : b_start + micro_batch_blocks]
            x, y = _fetch_batch_tensors(train_blocks, batch_indices, device)
            sync_ctx = (
                train_module.no_sync()
                if world_size > 1 and micro_idx + 1 < grad_accum
                else nullcontext()
            )
            with sync_ctx:
                with amp_ctx:
                    loss, stats = train_module(x, y, include_mtp=(config.mtp_k == 1), chunk_tokens=chunk_tokens)
                (loss / float(grad_accum)).backward()
                accum_main += float(stats["main_loss"].item()) / float(grad_accum)

        final_train_main = accum_main
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_grad_norm)
        muon.step()
        adamw.step()

        if log_every > 0 and rank == 0 and ((step + 1) % log_every == 0 or step == 0 or step + 1 == total_steps):
            elapsed = time.perf_counter() - t_start
            seen_toks = (step + 1) * global_batch_tokens
            tok_s = seen_toks / max(elapsed, 1e-6)
            print(
                f"[ablation:{name}] step={step + 1}/{total_steps} tokens={seen_toks:,} "
                f"train_main={accum_main:.4f} tok_s={tok_s:,.0f} lr_scale={lr_scale:.3f}",
                flush=True,
            )

        if eval_every > 0 and (step + 1) % eval_every == 0 and (step + 1) < total_steps:
            val_loss = evaluate_main_loss(
                raw_model,
                val_blocks,
                max_blocks=eval_blocks,
                micro_batch_blocks=micro_batch_blocks,
                chunk_tokens=chunk_tokens,
                device=device,
                use_autocast=use_autocast,
                rank=rank,
                world_size=world_size,
            )
            if rank == 0:
                eval_history.append({"step": step + 1, "val_loss": val_loss, "val_ppl": math.exp(min(val_loss, 20.0))})
                print(f"[ablation:{name}] step={step + 1} val_loss={val_loss:.5f}", flush=True)

    final_val_loss = evaluate_main_loss(
        raw_model,
        val_blocks,
        max_blocks=final_eval_blocks,
        micro_batch_blocks=micro_batch_blocks,
        chunk_tokens=chunk_tokens,
        device=device,
        use_autocast=use_autocast,
        rank=rank,
        world_size=world_size,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    else:
        peak_vram_gib = 0.0

    elapsed_s = time.perf_counter() - t_start
    seen_total_tokens = total_steps * global_batch_tokens
    tok_per_s = seen_total_tokens / max(elapsed_s, 1e-6)
    flops_per_token = 6.0 * float(param_counts["non_embed"])
    mfu_pct = 100.0 * (flops_per_token * tok_per_s) / (world_size * A100_BF16_PEAK_FLOPS)

    result = {
        "name": name,
        "winners_applied": list(winners) if name == "combined" else [],
        "total_tokens": seen_total_tokens,
        "total_steps": total_steps,
        "global_batch_tokens": global_batch_tokens,
        "world_size": world_size,
        "muon_lr": muon_lr,
        "adamw_lr": adamw_lr,
        "params": param_counts,
        "config": asdict(config),
        "final_train_main_loss": final_train_main,
        "val_loss": final_val_loss,
        "val_ppl": math.exp(min(final_val_loss, 20.0)),
        "eval_history": eval_history,
        "elapsed_seconds": elapsed_s,
        "tok_per_s": tok_per_s,
        "mfu_pct": mfu_pct,
        "peak_vram_gib": peak_vram_gib,
    }

    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{name}.json"
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"[ablation:{name}] DONE val_loss={final_val_loss:.5f} val_ppl={result['val_ppl']:.3f} "
            f"tok_s={tok_per_s:,.0f} mfu={mfu_pct:.2f}% vram={peak_vram_gib:.2f}GiB",
            flush=True,
        )

    if initialized_pg:
        dist.destroy_process_group()
    return result


def select_ablation_winners(
    results_dir: Path,
    *,
    min_gain: float = 0.0,
) -> dict[str, Any]:
    """Compare isolated ablations against baseline and select strictly winning features."""
    baseline_path = results_dir / "baseline.json"
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Missing baseline result: {baseline_path}")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_val = float(baseline["val_loss"])

    rows: list[dict[str, Any]] = []
    raw_winners: list[str] = []
    for name in ISOLATED_NAMES:
        p = results_dir / f"{name}.json"
        if not p.is_file():
            continue
        res = json.loads(p.read_text(encoding="utf-8"))
        val = float(res["val_loss"])
        delta = val - base_val
        won = delta < -min_gain
        if won:
            raw_winners.append(name)
        rows.append(
            {
                "name": name,
                "val_loss": val,
                "delta_val_loss": delta,
                "val_ppl": float(res["val_ppl"]),
                "tok_per_s": float(res["tok_per_s"]),
                "peak_vram_gib": float(res.get("peak_vram_gib", 0.0)),
                "status": "KEEP" if won else "DROP",
            }
        )

    selected = list(raw_winners)
    rope_note = ""
    if "nope_3to1" in selected and "partial_rope_50" in selected:
        by_name = {r["name"]: r for r in rows}
        loser = "partial_rope_50" if by_name["nope_3to1"]["val_loss"] <= by_name["partial_rope_50"]["val_loss"] else "nope_3to1"
        selected.remove(loser)
        rope_note = f"Resolved RoPE competition in favor of lower val_loss variant (dropped `{loser}`)."

    summary = {
        "baseline_val_loss": base_val,
        "min_gain": min_gain,
        "winners": selected,
        "rope_note": rope_note,
        "comparisons": rows,
    }
    (results_dir / "winners.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Stage 7 Isolated Ablation Summary",
        "",
        f"- Baseline `val_loss`: `{base_val:.5f}` (`val_ppl={float(baseline['val_ppl']):.3f}`, `tok/s={float(baseline['tok_per_s']):,.0f}`)",
        f"- Selected winners: `{selected}`",
        "",
        "| Variant | `val_loss` | `Δval_loss` | `val_ppl` | `tok/s` | Peak VRAM (GiB) | Decision |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['name']}` | {row['val_loss']:.5f} | {row['delta_val_loss']:+.5f} | "
            f"{row['val_ppl']:.3f} | {row['tok_per_s']:,.0f} | {row['peak_vram_gib']:.2f} | **{row['status']}** |"
        )
    if rope_note:
        lines.extend(["", f"Note: {rope_note}"])
    lines.append("")
    (results_dir / "ablation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-data")
    p_prep.add_argument("--repo-id", type=str, default=DEFAULT_TOKENS_REPO)
    p_prep.add_argument("--revision", type=str, default="main")
    p_prep.add_argument("--output-dir", type=Path, required=True)
    p_prep.add_argument("--min-train-tokens", type=int, required=True)
    p_prep.add_argument("--download-workers", type=int, default=4)
    p_prep.add_argument("--max-rate-mbps", type=float, default=800.0)

    p_run = sub.add_parser("run-one")
    p_run.add_argument("--name", type=str, required=True, choices=ALL_ABLATION_NAMES)
    p_run.add_argument("--data-dir", type=Path, required=True)
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--total-tokens", type=int, required=True)
    p_run.add_argument("--global-batch-tokens", type=int, default=262_144)
    p_run.add_argument("--micro-batch-blocks", type=int, default=8)
    p_run.add_argument("--seq-len", type=int, default=4096)
    p_run.add_argument("--muon-lr", type=float, default=0.002)
    p_run.add_argument("--adamw-lr", type=float, default=0.001)
    p_run.add_argument("--max-grad-norm", type=float, default=1.0)
    p_run.add_argument("--eval-every", type=int, default=500)
    p_run.add_argument("--eval-blocks", type=int, default=128)
    p_run.add_argument("--final-eval-blocks", type=int, default=512)
    p_run.add_argument("--log-every", type=int, default=100)
    p_run.add_argument("--compile", action="store_true")
    p_run.add_argument("--chunk-tokens", type=int, default=8192)
    p_run.add_argument("--winners-json", type=Path, default=None)

    p_sel = sub.add_parser("select-winners")
    p_sel.add_argument("--results-dir", type=Path, required=True)
    p_sel.add_argument("--min-gain", type=float, default=0.0)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare-data":
        rep = prepare_ablation_data(
            repo_id=args.repo_id,
            revision=args.revision,
            output_dir=args.output_dir,
            min_train_tokens=args.min_train_tokens,
            download_workers=args.download_workers,
            max_rate_mbps=args.max_rate_mbps,
        )
        print(f"PREPARED_ABLATION_DATA {json.dumps(rep)}", flush=True)
    elif args.command == "run-one":
        winners: list[str] = []
        if args.winners_json is not None:
            winners = list(json.loads(args.winners_json.read_text(encoding="utf-8"))["winners"])
        run_single_ablation(
            name=args.name,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            total_tokens=args.total_tokens,
            global_batch_tokens=args.global_batch_tokens,
            micro_batch_blocks=args.micro_batch_blocks,
            seq_len=args.seq_len,
            muon_lr=args.muon_lr,
            adamw_lr=args.adamw_lr,
            max_grad_norm=args.max_grad_norm,
            eval_every=args.eval_every,
            eval_blocks=args.eval_blocks,
            final_eval_blocks=args.final_eval_blocks,
            log_every=args.log_every,
            compile_model=args.compile,
            chunk_tokens=args.chunk_tokens,
            winners=winners,
        )
    else:
        summary = select_ablation_winners(args.results_dir, min_gain=args.min_gain)
        print(f"SELECTED_WINNERS {json.dumps(summary['winners'])}", flush=True)


if __name__ == "__main__":
    main()
