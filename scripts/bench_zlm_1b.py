"""Parity check and throughput benchmark harness for the locked 1.19B ZLM architecture."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from types import ModuleType
from typing import Any

import torch
from torch.nn import functional as F

A100_BF16_PEAK_FLOPS = 312e12


def _load_module_from_path(module_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _locked_config(
    mod: ModuleType,
    *,
    tiny: bool = False,
    seq_len: int = 4096,
    seed: int = 137,
) -> Any:
    if tiny:
        return mod.ModelV2Config(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=512,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            context_length=seq_len,
            extended_context_length=max(seq_len * 4, 256),
            rope_theta=10_000.0,
            seed=seed,
        ).with_ablation(
            gated_attention=True,
            value_residual=True,
            mtp_k=1,
            nope_every_n=4,
            canon_layers=True,
            canon_kernel_size=4,
        )
    return mod.ModelV2Config.preset_1b(
        context_length=4096,
        extended_context_length=16_384,
        rope_theta=10_000.0,
        seed=seed,
    ).with_ablation(
        gated_attention=True,
        value_residual=True,
        mtp_k=1,
        nope_every_n=4,
        canon_layers=True,
        canon_kernel_size=4,
    )


def _make_packed_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    *,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic multi-document packed (x, y) tensors with realistic doc lengths."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    stream_len = batch_size * (seq_len + 1)
    tokens = torch.randint(64, vocab_size, (stream_len,), generator=gen, dtype=torch.long)

    # Insert realistic variable-length document boundaries [EOS=1, BOS=0]
    pos = 0
    tokens[0] = 0
    min_doc = max(12, min(128, seq_len // 4))
    max_doc = max(min_doc + 4, min(1400, seq_len - 2))
    while pos < stream_len - 2:
        step = int(torch.randint(min_doc, max_doc + 1, (1,), generator=gen).item())
        eos_pos = pos + step
        if eos_pos + 1 < stream_len:
            tokens[eos_pos] = 1
            tokens[eos_pos + 1] = 0
            pos = eos_pos + 1
        else:
            break

    blocks = tokens.view(batch_size, seq_len + 1)
    x = blocks[:, :-1].contiguous()
    y = blocks[:, 1:].contiguous()
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def _strip_orig_mod(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        clean = k.replace("._orig_mod.", ".")
        if clean.startswith("_orig_mod."):
            clean = clean[len("_orig_mod.") :]
        out[clean] = v
    return out


def _named_params_clean(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    out: dict[str, torch.nn.Parameter] = {}
    for k, p in model.named_parameters():
        clean = k.replace("._orig_mod.", ".")
        if clean.startswith("_orig_mod."):
            clean = clean[len("_orig_mod.") :]
        out[clean] = p
    return out


def run_parity_check(
    ref_mod: ModuleType,
    cand_mod: ModuleType,
    *,
    device: torch.device,
    compile_candidate: bool = False,
    loss_tol: float = 0.05,
    grad_cos_min: float = 0.995,
) -> dict[str, Any]:
    """Compare candidate forward loss, backward gradients, and 1 optimizer step against frozen ref."""
    seq_len = 256 if device.type == "cuda" else 64
    batch_size = 2
    chunk_tokens = 128 if device.type == "cuda" else 32
    use_autocast = device.type == "cuda"
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    ref_cfg = _locked_config(ref_mod, tiny=True, seq_len=seq_len, seed=137)
    cand_cfg = _locked_config(cand_mod, tiny=True, seq_len=seq_len, seed=137)

    torch.manual_seed(137)
    ref_model = ref_mod.ZLMv2(ref_cfg, device=device)
    cand_model = cand_mod.ZLMv2(cand_cfg, device=device)
    ref_state = _strip_orig_mod(ref_model.state_dict())
    cand_model.load_state_dict(ref_state, strict=True)

    # Give zero-initialized residual parameters non-zero values so Canon & ValRes paths are exercised
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(777)
        for name, p_ref in _named_params_clean(ref_model).items():
            if "canon" in name or "value_res_logit" in name:
                vals = torch.randn(p_ref.shape, generator=gen, dtype=p_ref.dtype) * 0.1
                p_ref.copy_(vals.to(device))
        cand_model.load_state_dict(_strip_orig_mod(ref_model.state_dict()), strict=True)

    ref_model.train()
    cand_model.train()
    if compile_candidate:
        cand_model.compile_blocks()

    ref_muon, ref_adamw = ref_mod.build_optimizers_v2(ref_model, muon_lr=0.002, adamw_lr=0.001)
    cand_muon, cand_adamw = cand_mod.build_optimizers_v2(cand_model, muon_lr=0.002, adamw_lr=0.001)

    x, y = _make_packed_batch(batch_size, seq_len, ref_cfg.vocab_size, seed=2026, device=device)

    ref_muon.zero_grad(set_to_none=True)
    ref_adamw.zero_grad(set_to_none=True)
    with amp_ctx:
        ref_loss, ref_stats = ref_model(x, y, include_mtp=True, chunk_tokens=chunk_tokens)
    ref_loss.backward()

    cand_muon.zero_grad(set_to_none=True)
    cand_adamw.zero_grad(set_to_none=True)
    with amp_ctx:
        cand_loss, cand_stats = cand_model(x, y, include_mtp=True, chunk_tokens=chunk_tokens)
    cand_loss.backward()

    ref_main = float(ref_stats["main_loss"].item())
    cand_main = float(cand_stats["main_loss"].item())
    ref_mtp = float(ref_stats["mtp_loss"].item())
    cand_mtp = float(cand_stats["mtp_loss"].item())
    main_diff = abs(ref_main - cand_main)
    mtp_diff = abs(ref_mtp - cand_mtp)

    ref_params = _named_params_clean(ref_model)
    cand_params = _named_params_clean(cand_model)
    if set(ref_params.keys()) != set(cand_params.keys()):
        return {
            "ok": False,
            "reason": "Parameter key mismatch between reference and candidate model.",
        }

    grad_max_abs = 0.0
    grad_min_cos = 1.0
    worst_grad_param = ""
    all_finite = math.isfinite(cand_main) and math.isfinite(cand_mtp)
    for name, p_ref in ref_params.items():
        p_cand = cand_params[name]
        if p_ref.grad is None or p_cand.grad is None:
            return {"ok": False, "reason": f"Missing gradient on parameter {name}"}
        g_ref = p_ref.grad.detach().float()
        g_cand = p_cand.grad.detach().float()
        if not bool(torch.isfinite(g_cand).all().item()):
            all_finite = False
        diff = float((g_ref - g_cand).abs().max().item())
        if diff > grad_max_abs:
            grad_max_abs = diff
        norm_ref = float(g_ref.norm().item())
        norm_cand = float(g_cand.norm().item())
        if norm_ref > 1e-6 and norm_cand > 1e-6:
            cos = float(F.cosine_similarity(g_ref.reshape(1, -1), g_cand.reshape(1, -1)).item())
            if cos < grad_min_cos:
                grad_min_cos = cos
                worst_grad_param = name

    torch.nn.utils.clip_grad_norm_(ref_model.parameters(), 1.0)
    torch.nn.utils.clip_grad_norm_(cand_model.parameters(), 1.0)
    ref_muon.step()
    ref_adamw.step()
    cand_muon.step()
    cand_adamw.step()

    step_max_abs = 0.0
    for name, p_ref in ref_params.items():
        p_cand = cand_params[name]
        if not bool(torch.isfinite(p_cand).all().item()):
            all_finite = False
        d = float((p_ref.detach().float() - p_cand.detach().float()).abs().max().item())
        if d > step_max_abs:
            step_max_abs = d

    ok = (
        all_finite
        and main_diff <= loss_tol
        and mtp_diff <= loss_tol
        and grad_min_cos >= grad_cos_min
    )
    return {
        "ok": ok,
        "all_finite": all_finite,
        "ref_main_loss": ref_main,
        "cand_main_loss": cand_main,
        "main_loss_diff": main_diff,
        "ref_mtp_loss": ref_mtp,
        "cand_mtp_loss": cand_mtp,
        "mtp_loss_diff": mtp_diff,
        "grad_max_abs": grad_max_abs,
        "grad_min_cos": grad_min_cos,
        "worst_grad_param": worst_grad_param,
        "step_param_max_abs": step_max_abs,
        "tolerances": {"loss_tol": loss_tol, "grad_cos_min": grad_cos_min},
    }


def run_throughput_bench(
    cand_mod: ModuleType,
    *,
    device: torch.device,
    tiny: bool = False,
    seq_len: int = 4096,
    blocks_per_step: int = 64,
    micro_batch_blocks: int = 4,
    chunk_tokens: int = 8192,
    compile_model: bool = True,
    activation_checkpointing: bool = False,
    warmup_steps: int = 2,
    bench_steps: int = 3,
    profile_top_ops: int = 0,
) -> dict[str, Any]:
    """Measure real forward+backward+optimizer throughput and peak VRAM for the locked 1.19B model."""
    if blocks_per_step % micro_batch_blocks != 0:
        raise ValueError(
            f"blocks_per_step ({blocks_per_step}) must be divisible by micro_batch_blocks ({micro_batch_blocks})"
        )
    grad_accum = blocks_per_step // micro_batch_blocks
    tokens_per_step = blocks_per_step * seq_len

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    cfg = _locked_config(cand_mod, tiny=tiny, seq_len=seq_len, seed=137)
    torch.manual_seed(cfg.seed)
    model = cand_mod.ZLMv2(cfg, device=device)
    model.rope.set_phase(seq_len > cfg.context_length, context_length=seq_len)
    model.activation_checkpointing = activation_checkpointing
    model.train()
    param_counts = model.param_counts()

    if compile_model:
        model.compile_blocks()

    muon, adamw = cand_mod.build_optimizers_v2(
        model,
        muon_lr=0.002,
        adamw_lr=0.001,
        muon_weight_decay=0.1,
        adamw_weight_decay=0.0,
    )

    # Pre-build a small pool of distinct packed micro-batches so doc counts vary across micro-steps
    pool_size = max(4, min(grad_accum, 8))
    batch_pool = [
        _make_packed_batch(micro_batch_blocks, seq_len, cfg.vocab_size, seed=100 + i, device=device)
        for i in range(pool_size)
    ]

    use_autocast = device.type == "cuda"
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    def _run_one_step(step_idx: int) -> tuple[float, float, float, float, float]:
        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        last_main = 0.0
        for micro_idx in range(grad_accum):
            x, y = batch_pool[(step_idx * grad_accum + micro_idx) % pool_size]
            with amp_ctx:
                loss, stats = model(x, y, include_mtp=(cfg.mtp_k == 1), chunk_tokens=chunk_tokens)
            (loss / float(grad_accum)).backward()
            last_main = float(stats["main_loss"].item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()

        muon.step()
        adamw.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t3 = time.perf_counter()

        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0, (t3 - t0) * 1000.0, last_main

    for w in range(warmup_steps):
        _run_one_step(w)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    fwd_bwd_list: list[float] = []
    clip_list: list[float] = []
    opt_list: list[float] = []
    step_list: list[float] = []
    last_main_loss = 0.0
    for s in range(bench_steps):
        fb_ms, cl_ms, op_ms, st_ms, last_main_loss = _run_one_step(warmup_steps + s)
        fwd_bwd_list.append(fb_ms)
        clip_list.append(cl_ms)
        opt_list.append(op_ms)
        step_list.append(st_ms)

    profile_table = ""
    if profile_top_ops > 0 and device.type == "cuda":
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
            _run_one_step(warmup_steps + bench_steps)
        profile_table = prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=profile_top_ops,
        )

    peak_vram_gib = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )
    avg_fb_ms = sum(fwd_bwd_list) / len(fwd_bwd_list)
    avg_clip_ms = sum(clip_list) / len(clip_list)
    avg_opt_ms = sum(opt_list) / len(opt_list)
    avg_step_ms = sum(step_list) / len(step_list)
    tok_per_s = float(tokens_per_step) / (avg_step_ms / 1000.0)
    fwd_bwd_tok_per_s = float(tokens_per_step) / (avg_fb_ms / 1000.0)
    flops_per_token = 6.0 * float(param_counts["non_embed"])
    mfu_pct = 100.0 * (flops_per_token * tok_per_s) / A100_BF16_PEAK_FLOPS

    result: dict[str, Any] = {
        "params": param_counts,
        "seq_len": seq_len,
        "blocks_per_step": blocks_per_step,
        "micro_batch_blocks": micro_batch_blocks,
        "grad_accum": grad_accum,
        "tokens_per_step": tokens_per_step,
        "chunk_tokens": chunk_tokens,
        "compile_model": compile_model,
        "activation_checkpointing": activation_checkpointing,
        "warmup_steps": warmup_steps,
        "bench_steps": bench_steps,
        "fwd_bwd_ms": avg_fb_ms,
        "clip_ms": avg_clip_ms,
        "opt_ms": avg_opt_ms,
        "step_ms": avg_step_ms,
        "fwd_bwd_tok_per_s": fwd_bwd_tok_per_s,
        "tok_per_s": tok_per_s,
        "mfu_pct": mfu_pct,
        "peak_vram_gib": peak_vram_gib,
        "last_main_loss": last_main_loss,
    }
    if profile_table:
        result["profile_table"] = profile_table
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True, help="Directory containing scripts/model_v2.py")
    parser.add_argument("--ref-model", type=Path, default=None, help="Frozen reference model_v2.py for parity check")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tiny", action="store_true", help="Use tiny 4-layer config (CPU smoke tests)")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--blocks-per-step", type=int, default=64)
    parser.add_argument("--micro-batch-blocks", type=int, default=4)
    parser.add_argument("--chunk-tokens", type=int, default=8192)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--bench-steps", type=int, default=2)
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--loss-tol", type=float, default=0.05)
    parser.add_argument("--grad-cos-min", type=float, default=0.995)
    parser.add_argument("--profile-top-ops", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cand_dir = args.candidate_dir.resolve()
    if str(cand_dir) not in sys.path:
        sys.path.insert(0, str(cand_dir))
    scripts_dir = cand_dir / "scripts"
    if scripts_dir.is_dir() and str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    cand_file = cand_dir / "scripts" / "model_v2.py"
    if not cand_file.is_file():
        raise FileNotFoundError(f"Missing candidate model file: {cand_file}")

    device = torch.device(args.device)
    cand_mod = _load_module_from_path("zlm_candidate_model_v2", cand_file)

    output: dict[str, Any] = {
        "status": "PASS",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
    }

    if not args.skip_parity:
        ref_file = args.ref_model.resolve() if args.ref_model is not None else cand_file
        ref_mod = _load_module_from_path("zlm_ref_model_v2", ref_file)
        parity = run_parity_check(
            ref_mod,
            cand_mod,
            device=device,
            compile_candidate=False,
            loss_tol=args.loss_tol,
            grad_cos_min=args.grad_cos_min,
        )
        output["parity"] = parity
        if not parity.get("ok", False):
            output["status"] = "PARITY_FAIL"
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
            print(f"BENCH_RESULT {json.dumps(output)}", flush=True)
            return

    if not args.skip_bench:
        perf = run_throughput_bench(
            cand_mod,
            device=device,
            tiny=args.tiny,
            seq_len=args.seq_len,
            blocks_per_step=args.blocks_per_step,
            micro_batch_blocks=args.micro_batch_blocks,
            chunk_tokens=args.chunk_tokens,
            compile_model=args.compile,
            activation_checkpointing=args.activation_checkpointing,
            warmup_steps=args.warmup_steps,
            bench_steps=args.bench_steps,
            profile_top_ops=args.profile_top_ops,
        )
        output["perf"] = perf

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        f"BENCH_DONE status={output['status']} "
        f"tok_s={output.get('perf', {}).get('tok_per_s', 0.0):,.0f} "
        f"mfu={output.get('perf', {}).get('mfu_pct', 0.0):.2f}% "
        f"vram={output.get('perf', {}).get('peak_vram_gib', 0.0):.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
