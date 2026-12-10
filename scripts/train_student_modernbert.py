"""Distill elephant-1 soft labels into 4-head ReLU^2 modernbert-tr-base with LP-FT, LLRD, and L-BFGS calibration."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import save_file
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel

if __package__:
    from .label_common import (
        GENRE_LABELS,
        HeadCalibration,
        MultiHeadModernBert,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        build_head_param_groups,
        build_llrd_param_groups,
        encode_modernbert_excerpts_batch,
        evaluate_predictions,
        fit_calibration,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label_common import (
        GENRE_LABELS,
        HeadCalibration,
        MultiHeadModernBert,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        build_head_param_groups,
        build_llrd_param_groups,
        encode_modernbert_excerpts_batch,
        evaluate_predictions,
        fit_calibration,
    )

_WORKER_TOKENIZER: Any = None
_WORKER_MAX_TOKENS: int = 512


def _init_tok_worker(tokenizer_dir: str, max_tokens: int) -> None:
    global _WORKER_TOKENIZER, _WORKER_MAX_TOKENS
    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    _WORKER_MAX_TOKENS = max_tokens


def _tok_worker_batch(texts: list[str]) -> list[list[int]]:
    return encode_modernbert_excerpts_batch(texts, _WORKER_TOKENIZER, _WORKER_MAX_TOKENS)


class PackedTokenStore:
    """Memory-mapped flat int32 token array + int64 offsets shared read-only across DDP ranks."""

    def __init__(self, flat: np.ndarray, offsets: np.ndarray) -> None:
        self.flat = flat
        self.offsets = offsets
        self._lengths = np.diff(offsets).astype(np.int64, copy=False)

    def __len__(self) -> int:
        return int(len(self._lengths))

    def __getitem__(self, idx: int) -> np.ndarray:
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        return self.flat[start:end]

    def lengths(self) -> list[int]:
        return self._lengths.tolist()

    @classmethod
    def save(cls, cache_dir: Path, prefix: str, token_lists: Sequence[Sequence[int]]) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        offsets = np.empty(len(token_lists) + 1, dtype=np.int64)
        offsets[0] = 0
        pos = 0
        for i, seq in enumerate(token_lists):
            pos += len(seq)
            offsets[i + 1] = pos
        flat = np.empty(pos, dtype=np.int32)
        for i, seq in enumerate(token_lists):
            s = int(offsets[i])
            e = int(offsets[i + 1])
            if e > s:
                flat[s:e] = seq
        np.save(cache_dir / f"{prefix}_tokens.npy", flat)
        np.save(cache_dir / f"{prefix}_offsets.npy", offsets)

    @classmethod
    def load_mmap(cls, cache_dir: Path, prefix: str) -> PackedTokenStore:
        flat = np.load(cache_dir / f"{prefix}_tokens.npy", mmap_mode="r")
        offsets = np.load(cache_dir / f"{prefix}_offsets.npy", mmap_mode="r")
        return cls(flat=flat, offsets=offsets)


def tokenize_corpus(
    texts: list[str],
    tokenizer: Any,
    tokenizer_dir: str | None,
    max_tokens: int,
    workers: int,
) -> list[list[int]]:
    """Tokenize documents into 512-token ModernBERT excerpts with optional process pool."""
    if workers > 1 and tokenizer_dir is not None and len(texts) >= 2000:
        chunk_size = max(500, (len(texts) + workers * 4 - 1) // (workers * 4))
        chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
        out: list[list[int]] = []
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_tok_worker,
            initargs=(tokenizer_dir, max_tokens),
        ) as pool:
            for res in pool.map(_tok_worker_batch, chunks):
                out.extend(res)
        return out
    return encode_modernbert_excerpts_batch(texts, tokenizer, max_tokens)


def load_paired_split(
    sample_dir: Path,
    labels_dir: Path,
    split: str,
    max_docs: int = 0,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load texts from teacher_sample/<split> paired 1-to-1 by doc_id with teacher_labels/<split>."""
    label_map: dict[int, tuple[list[float], float, list[float], list[float]]] = {}
    label_files = sorted((labels_dir / split).glob("*.parquet"))
    if not label_files:
        raise FileNotFoundError(f"No label Parquet files found under {labels_dir / split}")
    for path in label_files:
        tbl = pq.read_table(
            path,
            columns=["doc_id", "quality_probs", "nsfw_prob", "genre_probs", "topic_probs"],
        )
        for doc_id, qp, np_val, gp, tp in zip(
            tbl["doc_id"].to_pylist(),
            tbl["quality_probs"].to_pylist(),
            tbl["nsfw_prob"].to_pylist(),
            tbl["genre_probs"].to_pylist(),
            tbl["topic_probs"].to_pylist(),
        ):
            label_map[int(doc_id)] = (qp, float(np_val), gp, tp)

    sample_files = sorted((sample_dir / split).glob("*.parquet"))
    if not sample_files:
        raise FileNotFoundError(f"No sample Parquet files found under {sample_dir / split}")

    texts: list[str] = []
    q_list: list[list[float]] = []
    n_list: list[float] = []
    g_list: list[list[float]] = []
    t_list: list[list[float]] = []
    for path in sample_files:
        tbl = pq.read_table(path, columns=["doc_id", "text"])
        for doc_id, text in zip(tbl["doc_id"].to_pylist(), tbl["text"].to_pylist()):
            key = int(doc_id)
            if key not in label_map:
                raise KeyError(f"Missing teacher label for split={split} doc_id={key}")
            qp, np_val, gp, tp = label_map[key]
            texts.append(text)
            q_list.append(qp)
            n_list.append(np_val)
            g_list.append(gp)
            t_list.append(tp)
            if max_docs > 0 and len(texts) >= max_docs:
                break
        if max_docs > 0 and len(texts) >= max_docs:
            break

    return texts, {
        "quality": np.asarray(q_list, dtype=np.float32),
        "nsfw": np.asarray(n_list, dtype=np.float32),
        "genre": np.asarray(g_list, dtype=np.float32),
        "topic": np.asarray(t_list, dtype=np.float32),
    }


def _make_length_batches(
    lengths: list[int],
    batch_size: int,
    shuffle: bool,
    seed: int,
    epoch: int,
) -> list[list[int]]:
    n = len(lengths)
    if not shuffle:
        order = sorted(range(n), key=lengths.__getitem__)
        return [order[i : i + batch_size] for i in range(0, n, batch_size)]

    rng = random.Random(seed + epoch)
    noise = [lengths[i] + rng.uniform(-16.0, 16.0) for i in range(n)]
    order = sorted(range(n), key=noise.__getitem__)
    batches = [order[i : i + batch_size] for i in range(0, n, batch_size)]
    rng.shuffle(batches)
    return batches


def _collate_batch(
    indices: list[int],
    token_ids: Sequence[Sequence[int]] | PackedTokenStore,
    targets: dict[str, np.ndarray] | None,
    pad_id: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
    max_len = max(len(token_ids[i]) for i in indices)
    padded_len = min(max_tokens, ((max_len + 7) // 8) * 8)
    bsz = len(indices)
    ids = torch.full((bsz, padded_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, padded_len), dtype=torch.long)
    for row, idx in enumerate(indices):
        seq = token_ids[idx]
        seq_len = len(seq)
        ids[row, :seq_len] = torch.as_tensor(np.asarray(seq, dtype=np.int64), dtype=torch.long)
        mask[row, :seq_len] = 1
    if targets is None:
        return ids, mask, None
    idx_arr = np.asarray(indices, dtype=np.int64)
    tgt = {
        "quality": torch.from_numpy(targets["quality"][idx_arr].copy()),
        "nsfw": torch.from_numpy(targets["nsfw"][idx_arr].copy()),
        "genre": torch.from_numpy(targets["genre"][idx_arr].copy()),
        "topic": torch.from_numpy(targets["topic"][idx_arr].copy()),
    }
    return ids, mask, tgt


def _compute_loss(
    logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    targets: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    q_logits, n_logits, g_logits, t_logits = logits
    loss_q = F.kl_div(F.log_softmax(q_logits.float(), dim=-1), targets["quality"], reduction="batchmean")
    loss_n = F.binary_cross_entropy_with_logits(n_logits.squeeze(-1).float(), targets["nsfw"])
    loss_g = F.kl_div(F.log_softmax(g_logits.float(), dim=-1), targets["genre"], reduction="batchmean")
    loss_t = F.kl_div(F.log_softmax(t_logits.float(), dim=-1), targets["topic"], reduction="batchmean")
    total = loss_q + loss_n + loss_g + loss_t
    parts = {
        "total": total.detach(),
        "quality": loss_q.detach(),
        "nsfw": loss_n.detach(),
        "genre": loss_g.detach(),
        "topic": loss_t.detach(),
    }
    return total, parts


def _collect_logits(
    model: MultiHeadModernBert,
    token_ids: Sequence[Sequence[int]] | PackedTokenStore,
    pad_id: int,
    max_tokens: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    lengths = token_ids.lengths() if hasattr(token_ids, "lengths") else [len(s) for s in token_ids]
    batches = _make_length_batches(lengths, batch_size, shuffle=False, seed=0, epoch=0)
    n = len(token_ids)
    q_out = np.zeros((n, len(QUALITY_LEVELS)), dtype=np.float32)
    n_out = np.zeros((n,), dtype=np.float32)
    g_out = np.zeros((n, len(GENRE_LABELS)), dtype=np.float32)
    t_out = np.zeros((n, len(TOPIC_LABELS)), dtype=np.float32)
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for indices in batches:
            ids, mask, _ = _collate_batch(indices, token_ids, None, pad_id, max_tokens)
            ids = ids.to(device, non_blocking=use_amp)
            mask = mask.to(device, non_blocking=use_amp)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                ql, nl, gl, tl = model(ids, mask)
            idx_arr = np.asarray(indices, dtype=np.int64)
            q_out[idx_arr] = ql.float().cpu().numpy()
            n_out[idx_arr] = nl.squeeze(-1).float().cpu().numpy()
            g_out[idx_arr] = gl.float().cpu().numpy()
            t_out[idx_arr] = tl.float().cpu().numpy()

    return {"quality": q_out, "nsfw": n_out, "genre": g_out, "topic": t_out}


def _step_phase(
    train_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    token_ids: Sequence[Sequence[int]] | PackedTokenStore,
    targets: dict[str, np.ndarray],
    pad_id: int,
    max_tokens: int,
    batch_size: int,
    grad_accum: int,
    epochs: float,
    seed: int,
    epoch_offset: int,
    device: torch.device,
    rank: int,
    world_size: int,
    grad_clip: float,
    phase_name: str,
    wandb_run: Any,
    log_every: int = 10,
) -> list[dict[str, float]]:
    lengths = token_ids.lengths() if hasattr(token_ids, "lengths") else [len(s) for s in token_ids]
    total_epochs_ceil = math.ceil(epochs)
    all_batches_ep0 = _make_length_batches(lengths, batch_size, shuffle=True, seed=seed, epoch=epoch_offset)
    usable_ep0 = (len(all_batches_ep0) // (world_size * grad_accum)) * (world_size * grad_accum)
    if usable_ep0 == 0:
        usable_ep0 = len(all_batches_ep0)

    train_model.train()
    use_amp = device.type == "cuda"
    history: list[dict[str, float]] = []
    global_micro = 0
    opt_step = 0
    optimizer.zero_grad(set_to_none=True)

    for ep_idx in range(total_epochs_ceil):
        frac = min(1.0, epochs - ep_idx)
        ep_batches = _make_length_batches(
            lengths,
            batch_size,
            shuffle=True,
            seed=seed,
            epoch=epoch_offset + ep_idx,
        )
        take = max(world_size * grad_accum, int(round(len(ep_batches) * frac)))
        take = min(len(ep_batches), take)
        aligned = (take // (world_size * grad_accum)) * (world_size * grad_accum)
        if aligned > 0:
            rank_batches = ep_batches[:aligned][rank::world_size]
        else:
            rank_batches = [ep_batches[i % len(ep_batches)] for i in range(rank, world_size, world_size)]

        for local_idx, indices in enumerate(rank_batches):
            is_sync_step = (local_idx + 1) % grad_accum == 0 or (local_idx + 1) == len(rank_batches)
            ids, mask, tgt = _collate_batch(indices, token_ids, targets, pad_id, max_tokens)
            ids = ids.to(device, non_blocking=use_amp)
            mask = mask.to(device, non_blocking=use_amp)
            tgt_dev = {k: v.to(device, non_blocking=use_amp) for k, v in tgt.items()}

            ctx = train_model.no_sync() if (isinstance(train_model, DDP) and not is_sync_step) else torch.enable_grad()
            with ctx:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = train_model(ids, mask)
                    loss, parts = _compute_loss(logits, tgt_dev)
                    scaled = loss / grad_accum
                scaled.backward()

            global_micro += 1
            if is_sync_step:
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                is_last_epoch_batch = (local_idx + 1) == len(rank_batches)
                if rank == 0 and (opt_step % log_every == 0 or is_last_epoch_batch):
                    log_parts = {k: float(v.item()) for k, v in parts.items()}
                    history.append(log_parts)
                    print(
                        f"[{phase_name}] step={opt_step} total={log_parts['total']:.4f} "
                        f"q={log_parts['quality']:.4f} n={log_parts['nsfw']:.4f} "
                        f"g={log_parts['genre']:.4f} t={log_parts['topic']:.4f}",
                        flush=True,
                    )
                    if wandb_run is not None:
                        wandb_run.log({f"{phase_name}/{k}": v for k, v in log_parts.items()})

    return history


def _cosine_with_warmup(total_steps: int, warmup_ratio: float):
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_lambda


def _estimate_opt_steps(num_docs: int, batch_size: int, grad_accum: int, world_size: int, epochs: float) -> int:
    num_batches = (num_docs + batch_size - 1) // batch_size
    total_epochs_ceil = math.ceil(epochs)
    total_opt_steps = 0
    for ep_idx in range(total_epochs_ceil):
        frac = min(1.0, epochs - ep_idx)
        take = max(world_size * grad_accum, int(round(num_batches * frac)))
        take = min(num_batches, take)
        aligned = (take // (world_size * grad_accum)) * (world_size * grad_accum)
        per_rank = (aligned // world_size) if aligned > 0 else 1
        total_opt_steps += max(1, (per_rank + grad_accum - 1) // grad_accum)
    return max(1, total_opt_steps)


def _format_eval_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ModernBERT-TR 4-Head Student Evaluation (20K Held-Out Test)",
        "",
        f"- Train docs: {report['counts']['train']}",
        f"- Calibration docs: {report['counts']['cal']}",
        f"- Test docs: {report['counts']['test']}",
        f"- Calibration params: `{json.dumps(report['calibration'])}`",
        "",
        "## Before vs After L-BFGS Calibration",
        "",
        "| Head | Metric | Uncalibrated | Calibrated |",
        "|---|---|---:|---:|",
    ]
    before = report["test_uncalibrated"]
    after = report["test_calibrated"]
    for head in ("quality", "nsfw", "genre", "topic"):
        for metric, val_after in after[head].items():
            val_before = before[head][metric]
            lines.append(f"| `{head}` | `{metric}` | {val_before:.5f} | {val_after:.5f} |")
    lines.append("")
    return "\n".join(lines)


def train_and_calibrate(
    backbone: ModernBertModel,
    tokenizer: Any,
    train_tokens: Sequence[Sequence[int]] | PackedTokenStore,
    train_targets: dict[str, np.ndarray],
    cal_tokens: Sequence[Sequence[int]] | PackedTokenStore,
    cal_targets: dict[str, np.ndarray],
    test_tokens: Sequence[Sequence[int]] | PackedTokenStore,
    test_targets: dict[str, np.ndarray],
    output_dir: Path,
    device: torch.device,
    *,
    head_hidden_dim: int = 512,
    dropout: float = 0.1,
    max_tokens: int = 512,
    per_device_batch: int = 128,
    global_batch: int = 512,
    head_warmup_epochs: float = 0.15,
    head_warmup_lr: float = 5e-4,
    epochs: float = 3.0,
    top_lr: float = 3e-5,
    head_lr: float = 1.5e-4,
    llrd: float = 0.95,
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    seed: int = 137,
    rank: int = 0,
    world_size: int = 1,
    local_rank: int = 0,
    wandb_run: Any = None,
) -> dict[str, Any]:
    """Run 2-phase LP-FT + LLRD DDP training, L-BFGS calibration, and checkpoint export."""
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)

    hidden_size = int(backbone.config.hidden_size)
    raw_model = MultiHeadModernBert(
        backbone=backbone,
        hidden_size=hidden_size,
        head_hidden_dim=head_hidden_dim,
        dropout=dropout,
    ).to(device)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    grad_accum = max(1, global_batch // (world_size * per_device_batch))

    for p in raw_model.backbone.parameters():
        p.requires_grad = False
    train_model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False)
        if world_size > 1
        else raw_model
    )
    phase1_steps = _estimate_opt_steps(len(train_tokens), per_device_batch, grad_accum, world_size, head_warmup_epochs)
    opt_p1 = torch.optim.AdamW(build_head_param_groups(train_model, head_lr=head_warmup_lr, weight_decay=weight_decay))
    sched_p1 = torch.optim.lr_scheduler.LambdaLR(opt_p1, _cosine_with_warmup(phase1_steps, warmup_ratio=1.0))

    _step_phase(
        train_model=train_model,
        optimizer=opt_p1,
        scheduler=sched_p1,
        token_ids=train_tokens,
        targets=train_targets,
        pad_id=pad_id,
        max_tokens=max_tokens,
        batch_size=per_device_batch,
        grad_accum=grad_accum,
        epochs=head_warmup_epochs,
        seed=seed,
        epoch_offset=0,
        device=device,
        rank=rank,
        world_size=world_size,
        grad_clip=grad_clip,
        phase_name="phase1_head_warmup",
        wandb_run=wandb_run,
    )

    del train_model, opt_p1, sched_p1
    gc.collect()

    for p in raw_model.backbone.parameters():
        p.requires_grad = True
    train_model_p2: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False)
        if world_size > 1
        else raw_model
    )
    phase2_steps = _estimate_opt_steps(len(train_tokens), per_device_batch, grad_accum, world_size, epochs)
    opt_p2 = torch.optim.AdamW(
        build_llrd_param_groups(
            train_model_p2,
            top_lr=top_lr,
            head_lr=head_lr,
            llrd=llrd,
            weight_decay=weight_decay,
        )
    )
    sched_p2 = torch.optim.lr_scheduler.LambdaLR(opt_p2, _cosine_with_warmup(phase2_steps, warmup_ratio=warmup_ratio))

    history = _step_phase(
        train_model=train_model_p2,
        optimizer=opt_p2,
        scheduler=sched_p2,
        token_ids=train_tokens,
        targets=train_targets,
        pad_id=pad_id,
        max_tokens=max_tokens,
        batch_size=per_device_batch,
        grad_accum=grad_accum,
        epochs=epochs,
        seed=seed,
        epoch_offset=100,
        device=device,
        rank=rank,
        world_size=world_size,
        grad_clip=grad_clip,
        phase_name="phase2_full_llrd",
        wandb_run=wandb_run,
    )

    if world_size > 1:
        dist.barrier()

    report: dict[str, Any] = {}
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        cal_logits = _collect_logits(raw_model, cal_tokens, pad_id, max_tokens, per_device_batch, device)
        test_logits = _collect_logits(raw_model, test_tokens, pad_id, max_tokens, per_device_batch, device)

        calibration = fit_calibration(cal_logits, cal_targets)
        identity_cal = HeadCalibration()
        uncal_metrics = evaluate_predictions(identity_cal.apply_numpy(test_logits), test_targets)
        cal_metrics = evaluate_predictions(calibration.apply_numpy(test_logits), test_targets)

        report = {
            "counts": {"train": len(train_tokens), "cal": len(cal_tokens), "test": len(test_tokens)},
            "calibration": calibration.to_dict(),
            "test_uncalibrated": uncal_metrics,
            "test_calibrated": cal_metrics,
            "final_train_loss": history[-1] if history else {},
        }
        save_file(raw_model.state_dict(), str(output_dir / "student_weights.safetensors"))
        calibration.save(output_dir / "calibration.json")
        student_config = {
            "backbone_config": raw_model.backbone.config.to_dict(),
            "head_hidden_dim": head_hidden_dim,
            "dropout": dropout,
            "max_tokens": max_tokens,
            "quality_levels": list(QUALITY_LEVELS),
            "genre_labels": list(GENRE_LABELS),
            "topic_labels": list(TOPIC_LABELS),
        }
        (output_dir / "student_config.json").write_text(
            json.dumps(student_config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tokenizer.save_pretrained(str(output_dir))
        (output_dir / "eval_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (output_dir / "eval_report.md").write_text(_format_eval_markdown(report), encoding="utf-8")

    if world_size > 1:
        dist.barrier()
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="ytu-ce-cosmos/modernbert-tr-base")
    parser.add_argument("--attn-impl", choices=["auto", "flash_attention_2", "sdpa", "eager"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--head-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--per-device-batch", type=int, default=128)
    parser.add_argument("--global-batch", type=int, default=512)
    parser.add_argument("--head-warmup-epochs", type=float, default=0.15)
    parser.add_argument("--head-warmup-lr", type=float, default=5e-4)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--top-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=1.5e-4)
    parser.add_argument("--llrd", type=float, default=0.95)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--tok-workers", type=int, default=8)
    parser.add_argument("--max-train-docs", type=int, default=0)
    parser.add_argument("--max-eval-docs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--wandb-project", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    tok_cache_dir = str(args.output_dir / "_tok_cache")
    cache_path = Path(tok_cache_dir)

    cal_tokens: list[list[int]] = []
    cal_targets: dict[str, np.ndarray] = {}
    test_tokens: list[list[int]] = []
    test_targets: dict[str, np.ndarray] = {}
    if rank == 0:
        cache_path.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(tok_cache_dir)
        train_texts, raw_train_targets = load_paired_split(
            args.sample_dir, args.labels_dir, "train", max_docs=args.max_train_docs
        )
        raw_train_tokens = tokenize_corpus(train_texts, tokenizer, tok_cache_dir, args.max_tokens, args.tok_workers)
        PackedTokenStore.save(cache_path, "train", raw_train_tokens)
        np.savez(cache_path / "train_targets.npz", **raw_train_targets)
        del train_texts, raw_train_tokens, raw_train_targets
        gc.collect()

        cal_texts, cal_targets = load_paired_split(
            args.sample_dir, args.labels_dir, "cal", max_docs=args.max_eval_docs
        )
        cal_tokens = tokenize_corpus(cal_texts, tokenizer, tok_cache_dir, args.max_tokens, args.tok_workers)
        del cal_texts
        test_texts, test_targets = load_paired_split(
            args.sample_dir, args.labels_dir, "test", max_docs=args.max_eval_docs
        )
        test_tokens = tokenize_corpus(test_texts, tokenizer, tok_cache_dir, args.max_tokens, args.tok_workers)
        del test_texts

    if world_size > 1:
        dist.barrier()

    train_tokens = PackedTokenStore.load_mmap(cache_path, "train")
    with np.load(cache_path / "train_targets.npz") as npz:
        train_targets = {k: npz[k] for k in ("quality", "nsfw", "genre", "topic")}

    attn_impl = args.attn_impl
    if attn_impl == "auto":
        attn_impl = "flash_attention_2" if device.type == "cuda" else "sdpa"
    backbone = ModernBertModel.from_pretrained(args.base_model, attn_implementation=attn_impl, use_kernels=False)
    if hasattr(backbone, "set_use_kernels"):
        backbone.set_use_kernels(False)

    wandb_run = None
    if rank == 0 and args.wandb_project:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, config=vars(args))

    report = train_and_calibrate(
        backbone=backbone,
        tokenizer=tokenizer,
        train_tokens=train_tokens,
        train_targets=train_targets,
        cal_tokens=cal_tokens,
        cal_targets=cal_targets,
        test_tokens=test_tokens,
        test_targets=test_targets,
        output_dir=args.output_dir,
        device=device,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
        max_tokens=args.max_tokens,
        per_device_batch=args.per_device_batch,
        global_batch=args.global_batch,
        head_warmup_epochs=args.head_warmup_epochs,
        head_warmup_lr=args.head_warmup_lr,
        epochs=args.epochs,
        top_lr=args.top_lr,
        head_lr=args.head_lr,
        llrd=args.llrd,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        wandb_run=wandb_run,
    )

    if rank == 0:
        if wandb_run is not None:
            wandb_run.finish()
        print(f"STUDENT_TRAIN_DONE elapsed_s={time.perf_counter() - t0:.1f} cal={report['calibration']}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
