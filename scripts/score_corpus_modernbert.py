"""Score the deduplicated corpus with calibrated 4-head ModernBERT into Option 3A sidecars."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel

if __package__:
    from .label_common import (
        GENRE_LABELS,
        HeadCalibration,
        MultiHeadModernBert,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        encode_modernbert_excerpts_batch,
    )
    from .stage0_io import (
        download_repo_files_resilient,
        list_repo_prefix_files,
        plan_stream_batches,
        upload_directory_resumable,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label_common import (
        GENRE_LABELS,
        HeadCalibration,
        MultiHeadModernBert,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        encode_modernbert_excerpts_batch,
    )
    from stage0_io import (
        download_repo_files_resilient,
        list_repo_prefix_files,
        plan_stream_batches,
        upload_directory_resumable,
    )

SCORE_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.uint64(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("word_len", pa.uint32(), nullable=False),
        pa.field("quality_score", pa.float32(), nullable=False),
        pa.field("quality_probs", pa.list_(pa.float16(), len(QUALITY_LEVELS)), nullable=False),
        pa.field("nsfw_prob", pa.float32(), nullable=False),
        pa.field("genre_id", pa.uint8(), nullable=False),
        pa.field("genre_prob", pa.float32(), nullable=False),
        pa.field("genre_probs", pa.list_(pa.float16(), len(GENRE_LABELS)), nullable=False),
        pa.field("topic_id", pa.uint8(), nullable=False),
        pa.field("topic_prob", pa.float32(), nullable=False),
        pa.field("topic_probs", pa.list_(pa.float16(), len(TOPIC_LABELS)), nullable=False),
    ]
)

_SCORE_TOKENIZER: Any = None
_SCORE_MAX_TOKENS: int = 512


def _init_worker(model_dir: str, max_tokens: int) -> None:
    global _SCORE_TOKENIZER, _SCORE_MAX_TOKENS
    _SCORE_TOKENIZER = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    _SCORE_MAX_TOKENS = max_tokens


def _tokenize_chunk(texts: list[str]) -> list[list[int]]:
    return encode_modernbert_excerpts_batch(texts, _SCORE_TOKENIZER, _SCORE_MAX_TOKENS)


def build_token_budget_batches(
    lengths: list[int],
    token_budget: int,
    max_batch_docs: int = 1024,
) -> list[list[int]]:
    """Pack length-sorted indices into 64-aligned padded batches bounded by token_budget."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for idx in order:
        seq_len = ((lengths[idx] + 63) // 64) * 64
        next_max = max(cur_max, seq_len)
        next_cost = next_max * (len(cur) + 1)
        if cur and (next_cost > token_budget or len(cur) >= max_batch_docs):
            batches.append(cur)
            cur = [idx]
            cur_max = seq_len
        else:
            cur.append(idx)
            cur_max = next_max
    if cur:
        batches.append(cur)
    return batches


def _prepare_shard(
    shard_path: Path,
    tokenizer: Any,
    model_dir: Path,
    max_tokens: int,
    tok_workers: int,
    pool: ProcessPoolExecutor | None,
) -> tuple[list[int], list[str], list[int], list[list[int]]]:
    tbl = pq.read_table(shard_path, columns=["doc_id", "source", "word_len", "text"])
    doc_ids = [int(x) for x in tbl["doc_id"].to_pylist()]
    sources = tbl["source"].to_pylist()
    word_lens = [int(x) for x in tbl["word_len"].to_pylist()]
    texts = tbl["text"].to_pylist()

    if pool is not None and len(texts) >= 2000:
        chunk_size = max(500, (len(texts) + tok_workers * 2 - 1) // (tok_workers * 2))
        chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
        token_ids: list[list[int]] = []
        for res in pool.map(_tokenize_chunk, chunks):
            token_ids.extend(res)
    else:
        token_ids = encode_modernbert_excerpts_batch(texts, tokenizer, max_tokens)
    return doc_ids, sources, word_lens, token_ids


def _collate_inference(
    indices: list[int],
    token_ids: list[list[int]],
    pad_id: int,
    max_tokens: int,
    pin: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(token_ids[i]) for i in indices)
    padded_len = min(max_tokens, ((max_len + 63) // 64) * 64)
    bsz = len(indices)
    ids = torch.full((bsz, padded_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, padded_len), dtype=torch.long)
    for row, idx in enumerate(indices):
        seq = token_ids[idx]
        seq_len = len(seq)
        ids[row, :seq_len] = torch.as_tensor(seq, dtype=torch.long)
        mask[row, :seq_len] = 1
    if pin:
        ids = ids.pin_memory()
        mask = mask.pin_memory()
    return ids, mask


def build_packed_token_batches(
    lengths: Sequence[int],
    token_budget: int,
    max_batch_docs: int = 2048,
) -> list[list[int]]:
    """Pack length-sorted indices into zero-padding batches bounded by token_budget."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_tokens = 0
    for idx in order:
        seq_len = int(lengths[idx])
        if cur and (cur_tokens + seq_len > token_budget or len(cur) >= max_batch_docs):
            batches.append(cur)
            cur = [idx]
            cur_tokens = seq_len
        else:
            cur.append(idx)
            cur_tokens += seq_len
    if cur:
        batches.append(cur)
    return batches


def _collate_packed(
    indices: list[int],
    token_ids: Sequence[Sequence[int]],
    pin: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
    bsz = len(indices)
    lens = np.array([len(token_ids[i]) for i in indices], dtype=np.int32)
    cu = np.empty(bsz + 1, dtype=np.int32)
    cu[0] = 0
    np.cumsum(lens, out=cu[1:])
    total_tokens = int(cu[-1])
    max_seqlen = int(lens.max()) if bsz > 0 else 0

    ids_np = np.empty(total_tokens, dtype=np.int64)
    for row, idx in enumerate(indices):
        ids_np[cu[row] : cu[row + 1]] = token_ids[idx]

    pos_np = np.arange(total_tokens, dtype=np.int64) - np.repeat(cu[:-1].astype(np.int64), lens)
    seq_idx_np = np.repeat(np.arange(bsz, dtype=np.int64), lens)

    input_ids = torch.from_numpy(ids_np)
    position_ids = torch.from_numpy(pos_np)
    cu_seqlens = torch.from_numpy(cu)
    seq_idx = torch.from_numpy(seq_idx_np)
    seq_lens_f = torch.from_numpy(lens.astype(np.float32))
    batch_indices_t = torch.tensor(indices, dtype=torch.long)

    if pin:
        input_ids = input_ids.pin_memory()
        position_ids = position_ids.pin_memory()
        cu_seqlens = cu_seqlens.pin_memory()
        seq_idx = seq_idx.pin_memory()
        seq_lens_f = seq_lens_f.pin_memory()
        batch_indices_t = batch_indices_t.pin_memory()
    return input_ids, position_ids, cu_seqlens, seq_idx, seq_lens_f, max_seqlen, batch_indices_t


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_packed_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    qf = q.float()
    kf = k.float()
    q_out = (qf * cos) + (_rotate_half(qf) * sin)
    k_out = (kf * cos) + (_rotate_half(kf) * sin)
    return q_out.to(dtype), k_out.to(dtype)


class PackedMultiHeadModernBert(nn.Module):
    """Zero-padding packed inference wrapper over MultiHeadModernBert using flash_attn_varlen_func."""

    def __init__(
        self,
        model: MultiHeadModernBert,
        max_tokens: int,
        use_flash_varlen: bool,
        compile_subops: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.backbone = model.backbone
        cfg = self.backbone.config
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.softmax_scale = float(self.head_dim**-0.5)
        self.sliding_window_half = int(getattr(cfg, "sliding_window", 64))
        self.use_flash_varlen = use_flash_varlen
        self._flash_varlen_fn = (
            importlib.import_module("flash_attn").flash_attn_varlen_func if use_flash_varlen else None
        )

        first_param = next(self.backbone.parameters())
        dev = first_param.device
        pos = torch.arange(max_tokens, device=dev, dtype=torch.long).unsqueeze(0)
        dummy = torch.empty((1, max_tokens, self.hidden_size), device=dev, dtype=torch.float32)
        self._cos_tables: dict[str, torch.Tensor] = {}
        self._sin_tables: dict[str, torch.Tensor] = {}
        for lt in sorted(set(cfg.layer_types)):
            cos, sin = self.backbone.rotary_emb(dummy, pos, lt)
            self._cos_tables[lt] = cos.squeeze(0).unsqueeze(1).contiguous()
            self._sin_tables[lt] = sin.squeeze(0).unsqueeze(1).contiguous()

        self._layer_window_sizes = [
            (self.sliding_window_half, self.sliding_window_half)
            if layer.attention_type == "sliding_attention"
            else (-1, -1)
            for layer in self.backbone.layers
        ]

        self._rope_fn = _apply_packed_rope
        self._mlps = [layer.mlp for layer in self.backbone.layers]
        if compile_subops and dev.type == "cuda":
            self._rope_fn = torch.compile(_apply_packed_rope, dynamic=True)
            self._mlps = [torch.compile(layer.mlp, dynamic=True) for layer in self.backbone.layers]

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_idx: torch.Tensor,
        seq_lens_f: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.backbone.embeddings(input_ids=input_ids)
        total_tokens = int(input_ids.shape[0])
        batch_size = int(seq_lens_f.shape[0])

        cos_by_type = {
            lt: tbl.index_select(0, position_ids) for lt, tbl in self._cos_tables.items()
        }
        sin_by_type = {
            lt: tbl.index_select(0, position_ids) for lt, tbl in self._sin_tables.items()
        }
        cu_list = None if self.use_flash_varlen else cu_seqlens.tolist()

        for layer, mlp_fn, win in zip(self.backbone.layers, self._mlps, self._layer_window_sizes):
            normed = layer.attn_norm(hidden)
            qkv = layer.attn.Wqkv(normed).view(total_tokens, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=1)
            lt = layer.attention_type
            q, k = self._rope_fn(q, k, cos_by_type[lt], sin_by_type[lt])

            if self.use_flash_varlen:
                attn_out = self._flash_varlen_fn(
                    q,
                    k,
                    v,
                    cu_seqlens,
                    cu_seqlens,
                    max_seqlen,
                    max_seqlen,
                    dropout_p=0.0,
                    softmax_scale=self.softmax_scale,
                    causal=False,
                    window_size=win,
                )
            else:
                parts: list[torch.Tensor] = []
                half_win = win[0]
                for b_idx in range(batch_size):
                    s, e = cu_list[b_idx], cu_list[b_idx + 1]
                    seg_len = e - s
                    qs = q[s:e].transpose(0, 1).unsqueeze(0)
                    ks = k[s:e].transpose(0, 1).unsqueeze(0)
                    vs = v[s:e].transpose(0, 1).unsqueeze(0)
                    attn_mask = None
                    if half_win >= 0:
                        idx = torch.arange(seg_len, device=q.device)
                        attn_mask = (idx[:, None] - idx[None, :]).abs() <= half_win
                    seg_out = F.scaled_dot_product_attention(
                        qs,
                        ks,
                        vs,
                        attn_mask=attn_mask,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=self.softmax_scale,
                    )
                    parts.append(seg_out.squeeze(0).transpose(0, 1))
                attn_out = torch.cat(parts, dim=0)

            hidden = hidden + layer.attn.Wo(attn_out.reshape(total_tokens, self.hidden_size))
            hidden = hidden + mlp_fn(layer.mlp_norm(hidden))

        hidden = self.backbone.final_norm(hidden)
        pooled = torch.zeros((batch_size, self.hidden_size), dtype=torch.float32, device=hidden.device)
        pooled.index_add_(0, seq_idx, hidden.float())
        pooled = pooled / seq_lens_f.unsqueeze(-1).clamp(min=1.0)
        pooled = pooled.to(self.model.quality_head.norm.weight.dtype)
        return (
            self.model.quality_head(pooled),
            self.model.nsfw_head(pooled),
            self.model.genre_head(pooled),
            self.model.topic_head(pooled),
        )


def verify_packed_parity(
    raw_model: MultiHeadModernBert,
    packed_model: PackedMultiHeadModernBert,
    calibration: HeadCalibration,
    token_ids: Sequence[Sequence[int]],
    pad_id: int,
    max_tokens: int,
    device: torch.device,
    tol: float = 0.015,
) -> float:
    """Compare padded raw_model against zero-padding packed_model on calibrated probabilities."""
    sample = list(token_ids[: min(16, len(token_ids))])
    if not sample:
        return 0.0
    indices = list(range(len(sample)))
    pad_ids, pad_mask = _collate_inference(indices, sample, pad_id=pad_id, max_tokens=max_tokens, pin=False)
    inp, pos, cu, seq_idx, seq_lens_f, max_seqlen, _ = _collate_packed(indices, sample, pin=False)

    with torch.inference_mode():
        ql_r, nl_r, gl_r, tl_r = raw_model(pad_ids.to(device), pad_mask.to(device))
        qp_r, np_r, gp_r, tp_r = calibration.apply_torch(ql_r, nl_r, gl_r, tl_r)

        ql_p, nl_p, gl_p, tl_p = packed_model(
            inp.to(device),
            pos.to(device),
            cu.to(device),
            seq_idx.to(device),
            seq_lens_f.to(device),
            max_seqlen,
        )
        qp_p, np_p, gp_p, tp_p = calibration.apply_torch(ql_p, nl_p, gl_p, tl_p)

    max_diff = max(
        float(torch.max(torch.abs(qp_r - qp_p)).item()),
        float(torch.max(torch.abs(np_r - np_p)).item()),
        float(torch.max(torch.abs(gp_r - gp_p)).item()),
        float(torch.max(torch.abs(tp_r - tp_p)).item()),
    )
    if max_diff > tol:
        raise RuntimeError(f"Packed ModernBERT parity check failed: max |delta_p|={max_diff:.5f} > tol={tol:.5f}")
    return max_diff


def _write_score_shard(
    out_path: Path,
    doc_ids: list[int],
    sources: list[str],
    word_lens: list[int],
    q_probs: np.ndarray,
    n_probs: np.ndarray,
    g_probs: np.ndarray,
    t_probs: np.ndarray,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    score_weights = np.arange(len(QUALITY_LEVELS), dtype=np.float32)
    q_score = (q_probs.astype(np.float32) @ score_weights).astype(np.float32)
    g_id = np.argmax(g_probs, axis=-1).astype(np.uint8)
    g_prob = np.max(g_probs, axis=-1).astype(np.float32)
    t_id = np.argmax(t_probs, axis=-1).astype(np.uint8)
    t_prob = np.max(t_probs, axis=-1).astype(np.float32)

    q_f16 = pa.FixedSizeListArray.from_arrays(
        pa.array(q_probs.astype(np.float16).reshape(-1), type=pa.float16()),
        len(QUALITY_LEVELS),
    )
    g_f16 = pa.FixedSizeListArray.from_arrays(
        pa.array(g_probs.astype(np.float16).reshape(-1), type=pa.float16()),
        len(GENRE_LABELS),
    )
    t_f16 = pa.FixedSizeListArray.from_arrays(
        pa.array(t_probs.astype(np.float16).reshape(-1), type=pa.float16()),
        len(TOPIC_LABELS),
    )

    table = pa.Table.from_arrays(
        [
            pa.array(doc_ids, type=pa.uint64()),
            pa.array(sources, type=pa.string()),
            pa.array(word_lens, type=pa.uint32()),
            pa.array(q_score, type=pa.float32()),
            q_f16,
            pa.array(n_probs.astype(np.float32), type=pa.float32()),
            pa.array(g_id, type=pa.uint8()),
            pa.array(g_prob, type=pa.float32()),
            g_f16,
            pa.array(t_id, type=pa.uint8()),
            pa.array(t_prob, type=pa.float32()),
            t_f16,
        ],
        schema=SCORE_SCHEMA,
    )
    tmp_path = out_path.with_suffix(".parquet.partial")
    pq.write_table(table, tmp_path, compression="zstd", compression_level=3)
    tmp_path.replace(out_path)


def load_student_model(
    model_dir: Path,
    device: torch.device,
    attn_impl: str = "auto",
) -> tuple[MultiHeadModernBert, HeadCalibration, Any, int]:
    """Load MultiHeadModernBert weights, calibration, and tokenizer strictly from model_dir."""
    cfg_data = json.loads((model_dir / "student_config.json").read_text(encoding="utf-8"))
    resolved_attn = attn_impl
    if resolved_attn == "auto":
        resolved_attn = "flash_attention_2" if device.type == "cuda" else "sdpa"
    backbone_cfg = ModernBertConfig.from_dict(cfg_data["backbone_config"])
    backbone_cfg._attn_implementation = resolved_attn
    backbone = ModernBertModel(backbone_cfg)
    if hasattr(backbone, "set_use_kernels"):
        backbone.set_use_kernels(False)

    model = MultiHeadModernBert(
        backbone=backbone,
        hidden_size=int(backbone_cfg.hidden_size),
        head_hidden_dim=int(cfg_data["head_hidden_dim"]),
        dropout=float(cfg_data["dropout"]),
    )
    state = load_file(str(model_dir / "student_weights.safetensors"))
    model.load_state_dict(state, strict=True)
    target_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=target_dtype)
    model.eval()

    calibration = HeadCalibration.load(model_dir / "calibration.json")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    max_tokens = int(cfg_data.get("max_tokens", 512))
    return model, calibration, tokenizer, max_tokens


def _score_shards_with_loaded_model(
    shards: Sequence[Path],
    output_dir: Path,
    model_dir: Path,
    raw_model: MultiHeadModernBert,
    packed_model: PackedMultiHeadModernBert,
    calibration: HeadCalibration,
    tokenizer: Any,
    max_tokens: int,
    pad_id: int,
    device: torch.device,
    *,
    rank: int,
    token_budget: int,
    max_batch_docs: int,
    tok_workers: int,
    pool: ProcessPoolExecutor | None,
    parity_verified: list[bool] | None = None,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not shards:
        return 0

    use_cuda = device.type == "cuda"
    total_docs = 0
    with ThreadPoolExecutor(max_workers=1) as prefetch_exec, ThreadPoolExecutor(max_workers=1) as collate_exec:
        future = prefetch_exec.submit(_prepare_shard, shards[0], tokenizer, model_dir, max_tokens, tok_workers, pool)
        for idx, shard_path in enumerate(shards):
            t0 = time.perf_counter()
            doc_ids, sources, word_lens, token_ids = future.result()
            if idx + 1 < len(shards):
                future = prefetch_exec.submit(
                    _prepare_shard,
                    shards[idx + 1],
                    tokenizer,
                    model_dir,
                    max_tokens,
                    tok_workers,
                    pool,
                )

            if rank == 0 and parity_verified is not None and not parity_verified[0]:
                max_diff = verify_packed_parity(
                    raw_model,
                    packed_model,
                    calibration,
                    token_ids,
                    pad_id,
                    max_tokens,
                    device,
                )
                parity_verified[0] = True
                print(
                    f"[rank 0] packed flash_attn_varlen parity passed: max |delta_p|={max_diff:.5f}",
                    flush=True,
                )

            n = len(doc_ids)
            lengths = [len(s) for s in token_ids]
            batches = build_packed_token_batches(lengths, token_budget=token_budget, max_batch_docs=max_batch_docs)

            q_out = torch.empty((n, len(QUALITY_LEVELS)), dtype=torch.float32, device=device)
            n_out = torch.empty((n,), dtype=torch.float32, device=device)
            g_out = torch.empty((n, len(GENRE_LABELS)), dtype=torch.float32, device=device)
            t_out = torch.empty((n, len(TOPIC_LABELS)), dtype=torch.float32, device=device)

            with torch.inference_mode():
                col_future = collate_exec.submit(_collate_packed, batches[0], token_ids, use_cuda)
                for b_idx in range(len(batches)):
                    inp, pos, cu, seq_idx, seq_lens_f, max_seqlen, b_idx_t = col_future.result()
                    if b_idx + 1 < len(batches):
                        col_future = collate_exec.submit(_collate_packed, batches[b_idx + 1], token_ids, use_cuda)

                    ql, nl, gl, tl = packed_model(
                        inp.to(device, non_blocking=use_cuda),
                        pos.to(device, non_blocking=use_cuda),
                        cu.to(device, non_blocking=use_cuda),
                        seq_idx.to(device, non_blocking=use_cuda),
                        seq_lens_f.to(device, non_blocking=use_cuda),
                        max_seqlen,
                    )
                    qp, np_val, gp, tp = calibration.apply_torch(ql, nl, gl, tl)
                    row_idx = b_idx_t.to(device, non_blocking=use_cuda)
                    q_out.index_copy_(0, row_idx, qp)
                    n_out.index_copy_(0, row_idx, np_val)
                    g_out.index_copy_(0, row_idx, gp)
                    t_out.index_copy_(0, row_idx, tp)

            q_np = q_out.cpu().numpy()
            n_np = n_out.cpu().numpy()
            g_np = g_out.cpu().numpy()
            t_np = t_out.cpu().numpy()

            _write_score_shard(
                output_dir / shard_path.name,
                doc_ids,
                sources,
                word_lens,
                q_np,
                n_np,
                g_np,
                t_np,
            )
            total_docs += n
            elapsed = time.perf_counter() - t0
            rate = n / elapsed if elapsed > 0 else 0.0
            print(
                f"[rank {rank}] scored={shard_path.name} docs={n} elapsed_s={elapsed:.1f} docs_per_s={rate:.1f}",
                flush=True,
            )
    return total_docs


def score_corpus_directory(
    input_dir: Path,
    output_dir: Path,
    model_dir: Path,
    device: torch.device,
    *,
    rank: int = 0,
    world_size: int = 1,
    token_budget: int = 65_536,
    max_batch_docs: int = 1024,
    tok_workers: int = 4,
    attn_impl: str = "auto",
    compile_model: bool = False,
) -> dict[str, Any]:
    """Score assigned Parquet shards under input_dir into Option 3A sidecars under output_dir."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    all_shards = sorted(input_dir.glob("*.parquet"))
    if not all_shards:
        raise FileNotFoundError(f"No .parquet shards found in {input_dir}")

    assigned = [p for idx, p in enumerate(all_shards) if idx % world_size == rank]
    pending = [p for p in assigned if not (output_dir / p.name).exists()]
    output_dir.mkdir(parents=True, exist_ok=True)
    if not pending:
        return {"rank": rank, "shards_scored": 0, "docs_scored": 0}

    model, calibration, tokenizer, max_tokens = load_student_model(model_dir, device, attn_impl=attn_impl)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    use_flash_varlen = (
        device.type == "cuda"
        and model.backbone.config._attn_implementation == "flash_attention_2"
    )
    packed_model = PackedMultiHeadModernBert(
        model,
        max_tokens=max_tokens,
        use_flash_varlen=use_flash_varlen,
        compile_subops=compile_model,
    )
    parity_verified = [False]

    pool = (
        ProcessPoolExecutor(
            max_workers=tok_workers,
            initializer=_init_worker,
            initargs=(str(model_dir), max_tokens),
        )
        if tok_workers > 1
        else None
    )

    t_start = time.perf_counter()
    try:
        total_docs = _score_shards_with_loaded_model(
            pending,
            output_dir,
            model_dir,
            model,
            packed_model,
            calibration,
            tokenizer,
            max_tokens,
            pad_id,
            device,
            rank=rank,
            token_budget=token_budget,
            max_batch_docs=max_batch_docs,
            tok_workers=tok_workers,
            pool=pool,
            parity_verified=parity_verified,
        )
    finally:
        if pool is not None:
            pool.shutdown()

    summary = {
        "rank": rank,
        "world_size": world_size,
        "shards_scored": len(pending),
        "docs_scored": total_docs,
        "elapsed_seconds": time.perf_counter() - t_start,
    }
    (output_dir / f"score_rank_{rank}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def serve_chunk_dirs(
    chunks_dir: Path,
    scores_root: Path,
    model_dir: Path,
    device: torch.device,
    *,
    rank: int = 0,
    world_size: int = 1,
    token_budget: int = 65_536,
    max_batch_docs: int = 1024,
    tok_workers: int = 4,
    attn_impl: str = "auto",
    compile_model: bool = False,
) -> dict[str, Any]:
    """Keep student model loaded/compiled and score chunk_XXXXX directories as they become ready."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    chunks_dir.mkdir(parents=True, exist_ok=True)
    scores_root.mkdir(parents=True, exist_ok=True)

    model, calibration, tokenizer, max_tokens = load_student_model(model_dir, device, attn_impl=attn_impl)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    use_flash_varlen = (
        device.type == "cuda"
        and model.backbone.config._attn_implementation == "flash_attention_2"
    )
    packed_model = PackedMultiHeadModernBert(
        model,
        max_tokens=max_tokens,
        use_flash_varlen=use_flash_varlen,
        compile_subops=compile_model,
    )
    parity_verified = [False]

    pool = (
        ProcessPoolExecutor(
            max_workers=tok_workers,
            initializer=_init_worker,
            initargs=(str(model_dir), max_tokens),
        )
        if tok_workers > 1
        else None
    )

    total_docs = 0
    chunks_done = 0
    chunk_idx = 0
    t_start = time.perf_counter()
    try:
        while True:
            if (chunks_dir / "ABORT").exists():
                break
            chunk_dir = chunks_dir / f"chunk_{chunk_idx:05d}"
            ready_flag = chunk_dir / "READY"
            if not ready_flag.exists():
                if (chunks_dir / "STOP").exists():
                    break
                time.sleep(0.2)
                continue

            raw_dir = chunk_dir / "raw"
            chunk_shards = sorted(raw_dir.rglob("*.parquet"))
            out_dir = scores_root / f"chunk_{chunk_idx:05d}"
            assigned = [p for idx, p in enumerate(chunk_shards) if idx % world_size == rank]
            pending = [p for p in assigned if not (out_dir / p.name).exists()]

            docs = _score_shards_with_loaded_model(
                pending,
                out_dir,
                model_dir,
                model,
                packed_model,
                calibration,
                tokenizer,
                max_tokens,
                pad_id,
                device,
                rank=rank,
                token_budget=token_budget,
                max_batch_docs=max_batch_docs,
                tok_workers=tok_workers,
                pool=pool,
                parity_verified=parity_verified,
            )
            done_tmp = chunk_dir / f".DONE_rank_{rank}.tmp"
            done_tmp.write_text(f"{docs}\n", encoding="utf-8")
            os.replace(done_tmp, chunk_dir / f"DONE_rank_{rank}")
            total_docs += docs
            chunks_done += 1
            chunk_idx += 1
    finally:
        if pool is not None:
            pool.shutdown()

    return {
        "rank": rank,
        "world_size": world_size,
        "chunks_served": chunks_done,
        "docs_scored": total_docs,
        "elapsed_seconds": time.perf_counter() - t_start,
    }


def build_corpus_analytics_report(scores_dir: Path, report_dir: Path) -> dict[str, Any]:
    """Stream all scored sidecars and write corpus-wide quality/NSFW/genre/topic analytics."""
    shards = sorted(scores_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No score .parquet files found under {scores_dir}")

    report_dir.mkdir(parents=True, exist_ok=True)
    total_docs = 0
    total_words = 0
    quality_hist = [0] * len(QUALITY_LEVELS)
    quality_words = [0] * len(QUALITY_LEVELS)
    quality_sum = 0.0
    nsfw_thresholds = (0.1, 0.3, 0.5, 0.8)
    nsfw_counts = {str(th): 0 for th in nsfw_thresholds}
    genre_docs = [0] * len(GENRE_LABELS)
    genre_words = [0] * len(GENRE_LABELS)
    topic_docs = [0] * len(TOPIC_LABELS)
    topic_words = [0] * len(TOPIC_LABELS)
    source_stats: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"docs": 0, "words": 0, "quality_sum": 0.0, "nsfw_ge_0_5": 0}
    )

    for shard in shards:
        pf = pq.ParquetFile(shard)
        cols = ["source", "word_len", "quality_score", "nsfw_prob", "genre_id", "topic_id"]
        for batch in pf.iter_batches(columns=cols, batch_size=65_536):
            sources = batch.column(0).to_pylist()
            w_arr = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64)
            q_arr = batch.column(2).to_numpy(zero_copy_only=False).astype(np.float64)
            n_arr = batch.column(3).to_numpy(zero_copy_only=False).astype(np.float64)
            g_arr = batch.column(4).to_numpy(zero_copy_only=False).astype(np.int64)
            t_arr = batch.column(5).to_numpy(zero_copy_only=False).astype(np.int64)

            total_docs += len(w_arr)
            total_words += int(np.sum(w_arr))
            quality_sum += float(np.sum(q_arr))

            q_bins = np.clip(np.rint(q_arr).astype(np.int64), 0, len(QUALITY_LEVELS) - 1)
            for b in range(len(QUALITY_LEVELS)):
                mask = q_bins == b
                quality_hist[b] += int(np.sum(mask))
                quality_words[b] += int(np.sum(w_arr[mask]))

            for th in nsfw_thresholds:
                nsfw_counts[str(th)] += int(np.sum(n_arr >= th))

            for gid in range(len(GENRE_LABELS)):
                mask = g_arr == gid
                genre_docs[gid] += int(np.sum(mask))
                genre_words[gid] += int(np.sum(w_arr[mask]))

            for tid in range(len(TOPIC_LABELS)):
                mask = t_arr == tid
                topic_docs[tid] += int(np.sum(mask))
                topic_words[tid] += int(np.sum(w_arr[mask]))

            for src, wlen, qs, np_val in zip(sources, w_arr.tolist(), q_arr.tolist(), n_arr.tolist()):
                st = source_stats[src]
                st["docs"] += 1
                st["words"] += wlen
                st["quality_sum"] += qs
                if np_val >= 0.5:
                    st["nsfw_ge_0_5"] += 1

    by_source = {
        src: {
            "docs": int(st["docs"]),
            "words": int(st["words"]),
            "mean_quality": float(st["quality_sum"]) / max(1, int(st["docs"])),
            "nsfw_ge_0_5_share": float(st["nsfw_ge_0_5"]) / max(1, int(st["docs"])),
        }
        for src, st in sorted(source_stats.items())
    }
    report = {
        "shards": len(shards),
        "total_docs": total_docs,
        "total_words": total_words,
        "mean_quality_score": quality_sum / max(1, total_docs),
        "quality_buckets": {
            str(b): {
                "docs": quality_hist[b],
                "doc_share": quality_hist[b] / max(1, total_docs),
                "words": quality_words[b],
                "word_share": quality_words[b] / max(1, total_words),
            }
            for b in range(len(QUALITY_LEVELS))
        },
        "nsfw_above_threshold": {
            th: {"docs": cnt, "doc_share": cnt / max(1, total_docs)}
            for th, cnt in nsfw_counts.items()
        },
        "genre_distribution": {
            name: {
                "docs": genre_docs[i],
                "doc_share": genre_docs[i] / max(1, total_docs),
                "words": genre_words[i],
                "word_share": genre_words[i] / max(1, total_words),
            }
            for i, name in enumerate(GENRE_LABELS)
        },
        "topic_distribution": {
            name: {
                "docs": topic_docs[i],
                "doc_share": topic_docs[i] / max(1, total_docs),
                "words": topic_words[i],
                "word_share": topic_words[i] / max(1, total_words),
            }
            for i, name in enumerate(TOPIC_LABELS)
        },
        "by_source": by_source,
    }
    (report_dir / "corpus_scores_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md = [
        "# ZLM Corpus Scores Report",
        "",
        f"- Shards: {len(shards)}",
        f"- Total docs: {total_docs:,}",
        f"- Total words: {total_words:,}",
        f"- Mean quality score (0-5): {report['mean_quality_score']:.4f}",
        "",
        "## Quality Distribution (rounded score bucket)",
        "",
        "| Bucket | Docs | Doc Share | Word Share |",
        "|---|---:|---:|---:|",
    ]
    for b in range(len(QUALITY_LEVELS)):
        qb = report["quality_buckets"][str(b)]
        md.append(f"| {b} | {qb['docs']:,} | {qb['doc_share']:.2%} | {qb['word_share']:.2%} |")

    md.extend(
        [
            "",
            "## NSFW Threshold Rates",
            "",
            "| Threshold | Docs | Doc Share |",
            "|---|---:|---:|",
        ]
    )
    for th, item in report["nsfw_above_threshold"].items():
        md.append(f"| >= {th} | {item['docs']:,} | {item['doc_share']:.3%} |")

    md.extend(["", "## Genre Distribution", "", "| Genre | Docs | Doc Share | Word Share |", "|---|---:|---:|---:|"])
    for name in GENRE_LABELS:
        g = report["genre_distribution"][name]
        md.append(f"| `{name}` | {g['docs']:,} | {g['doc_share']:.2%} | {g['word_share']:.2%} |")

    md.extend(["", "## Topic Distribution", "", "| Topic | Docs | Doc Share | Word Share |", "|---|---:|---:|---:|"])
    for name in TOPIC_LABELS:
        t = report["topic_distribution"][name]
        md.append(f"| `{name}` | {t['docs']:,} | {t['doc_share']:.2%} | {t['word_share']:.2%} |")

    md.append("")
    (report_dir / "corpus_scores_report.md").write_text("\n".join(md), encoding="utf-8")
    return report


def run_streaming_corpus_score(
    repo_id: str,
    work_dir: Path,
    model_dir: Path,
    *,
    revision: str = "main",
    clean_prefix: str = "clean",
    scores_prefix: str = "scores",
    report_prefix: str = "reports/corpus_scores",
    chunk_files: int = 50,
    prefetch_depth: int = 2,
    world_size: int = 4,
    token_budget: int = 65_536,
    max_batch_docs: int = 1024,
    tok_workers: int = 4,
    attn_impl: str = "auto",
    compile_model: bool = True,
    download_workers: int = 4,
    batch_timeout: int = 900,
    download_retries: int = 5,
    max_rate_mbps: float = 800.0,
    upload_batch_size: int = 50,
    upload_workers: int = 4,
    public: bool = True,
    list_files_fn: Callable[[str, str], list[str]] | None = None,
    download_fn: Callable[[Sequence[str], Path, Path], Path] | None = None,
    score_chunk_fn: Callable[[int, Path, Path], None] | None = None,
    upload_fn: Callable[[Path, str], None] | None = None,
) -> dict[str, Any]:
    """Run 3-lane streaming corpus scoring (HF bounded download -> compiled GPUs -> async upload)."""
    if chunk_files < 1:
        raise ValueError(f"chunk_files must be >= 1, got {chunk_files}")
    if prefetch_depth < 1:
        raise ValueError(f"prefetch_depth must be >= 1, got {prefetch_depth}")
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    list_fn = list_files_fn or (lambda r_id, pfx: list_repo_prefix_files(r_id, pfx, revision=revision, suffix=".parquet"))
    dl_fn = download_fn or (
        lambda files, raw_dir, cache_dir: download_repo_files_resilient(
            repo_id,
            files,
            raw_dir,
            cache_dir,
            revision=revision,
            workers=download_workers,
            timeout_s=batch_timeout,
            max_attempts=download_retries,
            max_rate_mbps=max_rate_mbps,
        )
    )
    ul_fn = upload_fn or (
        lambda local_dir, path_in_repo: upload_directory_resumable(
            local_dir=local_dir,
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            batch_size=upload_batch_size,
            workers=upload_workers,
            private=not public,
        )
    )

    clean_files = list_fn(repo_id, clean_prefix)
    if not clean_files:
        raise FileNotFoundError(f"No .parquet shards found in {repo_id}/{clean_prefix}")
    existing_scores = list_fn(repo_id, scores_prefix)
    done_names = {Path(p).name for p in existing_scores}
    pending_clean = [p for p in clean_files if Path(p).name not in done_names]
    chunks = plan_stream_batches(pending_clean, chunk_files) if pending_clean else []

    chunks_dir = work_dir / "chunks"
    chunk_scores_root = work_dir / "chunk_scores"
    all_scores_dir = work_dir / "all_scores"
    report_dir = work_dir / "report"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_scores_root.mkdir(parents=True, exist_ok=True)
    all_scores_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    def promote_chunk_scores(c_scores_dir: Path) -> None:
        for pq_path in sorted(c_scores_dir.glob("*.parquet")):
            os.replace(pq_path, all_scores_dir / pq_path.name)
        shutil.rmtree(c_scores_dir, ignore_errors=True)

    print(
        f"[stream-score] repo={repo_id} clean_shards={len(clean_files)} "
        f"already_scored={len(clean_files) - len(pending_clean)} pending_chunks={len(chunks)} "
        f"chunk_files={chunk_files} prefetch_depth={prefetch_depth} rate_mbps={max_rate_mbps:.0f}",
        flush=True,
    )

    t_start = time.perf_counter()
    if chunks:
        procs: list[subprocess.Popen[str]] = []
        if score_chunk_fn is None:
            gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            script_path = str(Path(__file__).resolve())
            for r in range(world_size):
                env = os.environ.copy()
                dev_arg = "cpu"
                if gpu_count > 0:
                    env["CUDA_VISIBLE_DEVICES"] = str(r % gpu_count)
                    dev_arg = "cuda:0"
                cmd = [
                    sys.executable,
                    script_path,
                    "score",
                    "--serve-chunks",
                    "--chunks-dir",
                    str(chunks_dir),
                    "--scores-dir",
                    str(chunk_scores_root),
                    "--model-dir",
                    str(model_dir),
                    "--device",
                    dev_arg,
                    "--rank",
                    str(r),
                    "--world-size",
                    str(world_size),
                    "--token-budget",
                    str(token_budget),
                    "--max-batch-docs",
                    str(max_batch_docs),
                    "--tok-workers",
                    str(tok_workers),
                    "--attn-impl",
                    attn_impl,
                ]
                if compile_model:
                    cmd.append("--compile")
                procs.append(subprocess.Popen(cmd, env=env, text=True))

        def fetch_chunk(c_idx: int, files_batch: Sequence[str]) -> tuple[int, Path, Path, Path]:
            c_dir = chunks_dir / f"chunk_{c_idx:05d}"
            raw_dir = c_dir / "raw"
            cache_dir = c_dir / "cache"
            dl_fn(files_batch, raw_dir, cache_dir)
            (c_dir / "READY").write_text("1\n", encoding="utf-8")
            return c_idx, c_dir, raw_dir, cache_dir

        chunk_iter = iter(enumerate(chunks))
        pending_dl: deque[Future[tuple[int, Path, Path, Path]]] = deque()
        upload_future: Future[None] | None = None
        prev_scores_dir: Path | None = None

        try:
            with ThreadPoolExecutor(max_workers=1) as dl_exec, ThreadPoolExecutor(max_workers=1) as ul_exec:
                while len(pending_dl) < prefetch_depth:
                    nxt = next(chunk_iter, None)
                    if nxt is None:
                        break
                    pending_dl.append(dl_exec.submit(fetch_chunk, nxt[0], nxt[1]))

                while pending_dl:
                    c_idx, c_dir, raw_dir, cache_dir = pending_dl.popleft().result()
                    while len(pending_dl) < prefetch_depth:
                        nxt = next(chunk_iter, None)
                        if nxt is None:
                            break
                        pending_dl.append(dl_exec.submit(fetch_chunk, nxt[0], nxt[1]))

                    c_scores_dir = chunk_scores_root / f"chunk_{c_idx:05d}"
                    c_scores_dir.mkdir(parents=True, exist_ok=True)
                    t_chunk = time.perf_counter()
                    if score_chunk_fn is not None:
                        score_chunk_fn(c_idx, raw_dir, c_scores_dir)
                    else:
                        while True:
                            for r, proc in enumerate(procs):
                                rc = proc.poll()
                                if rc is not None and rc != 0:
                                    (chunks_dir / "ABORT").write_text("1\n", encoding="utf-8")
                                    raise RuntimeError(f"Scoring worker rank={r} exited with code {rc}")
                            if all((c_dir / f"DONE_rank_{r}").exists() for r in range(world_size)):
                                break
                            time.sleep(0.2)

                    shutil.rmtree(raw_dir, ignore_errors=True)
                    shutil.rmtree(cache_dir, ignore_errors=True)

                    if upload_future is not None:
                        upload_future.result()
                        if prev_scores_dir is not None:
                            promote_chunk_scores(prev_scores_dir)

                    prev_scores_dir = c_scores_dir
                    upload_future = ul_exec.submit(ul_fn, c_scores_dir, scores_prefix)
                    print(
                        f"[stream-score] chunk={c_idx + 1}/{len(chunks)} scored_and_queued_upload "
                        f"elapsed_s={time.perf_counter() - t_chunk:.1f}",
                        flush=True,
                    )

            if procs:
                (chunks_dir / "STOP").write_text("1\n", encoding="utf-8")
                for r, proc in enumerate(procs):
                    rc = proc.wait()
                    if rc != 0:
                        raise RuntimeError(f"Scoring worker rank={r} exited with code {rc}")

            if upload_future is not None:
                upload_future.result()
                if prev_scores_dir is not None:
                    promote_chunk_scores(prev_scores_dir)
        finally:
            if procs:
                for proc in procs:
                    if proc.poll() is None:
                        proc.terminate()
                for proc in procs:
                    if proc.poll() is None:
                        proc.wait(timeout=10)

    clean_basenames = {Path(p).name for p in clean_files}
    local_basenames = {p.name for p in all_scores_dir.glob("*.parquet")}
    existing_by_name = {Path(p).name: p for p in existing_scores}
    missing_for_report = [
        existing_by_name[name]
        for name in sorted(clean_basenames - local_basenames)
        if name in existing_by_name
    ]
    if missing_for_report:
        resumed_raw = work_dir / "resumed_scores_dl"
        resumed_cache = work_dir / "resumed_scores_cache"
        dl_fn(missing_for_report, resumed_raw, resumed_cache)
        for pq_path in sorted(resumed_raw.rglob("*.parquet")):
            os.replace(pq_path, all_scores_dir / pq_path.name)
        shutil.rmtree(resumed_raw, ignore_errors=True)
        shutil.rmtree(resumed_cache, ignore_errors=True)

    report = build_corpus_analytics_report(all_scores_dir, report_dir)
    ul_fn(report_dir, report_prefix)

    summary = {
        "repo_id": repo_id,
        "total_clean_shards": len(clean_files),
        "pending_chunks_scored": len(chunks),
        "elapsed_seconds": time.perf_counter() - t_start,
        "report": report,
    }
    (work_dir / "streaming_score_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sc = sub.add_parser("score", help="Score clean Parquet shards into scores/ sidecars")
    sc.add_argument("--input-dir", type=Path, default=None)
    sc.add_argument("--output-dir", type=Path, default=None)
    sc.add_argument("--serve-chunks", action="store_true")
    sc.add_argument("--chunks-dir", type=Path, default=None)
    sc.add_argument("--scores-dir", type=Path, default=None)
    sc.add_argument("--model-dir", type=Path, required=True)
    sc.add_argument("--device", type=str, default="cuda:0")
    sc.add_argument("--rank", type=int, default=0)
    sc.add_argument("--world-size", type=int, default=1)
    sc.add_argument("--token-budget", type=int, default=65_536)
    sc.add_argument("--max-batch-docs", type=int, default=1024)
    sc.add_argument("--tok-workers", type=int, default=4)
    sc.add_argument("--attn-impl", choices=["auto", "flash_attention_2", "sdpa", "eager"], default="auto")
    sc.add_argument("--compile", action="store_true")

    ss = sub.add_parser("stream-score", help="Run 3-lane streaming corpus scoring against HF Hub")
    ss.add_argument("--repo-id", type=str, required=True)
    ss.add_argument("--revision", type=str, default="main")
    ss.add_argument("--clean-prefix", type=str, default="clean")
    ss.add_argument("--scores-prefix", type=str, default="scores")
    ss.add_argument("--report-prefix", type=str, default="reports/corpus_scores")
    ss.add_argument("--work-dir", type=Path, required=True)
    ss.add_argument("--model-dir", type=Path, required=True)
    ss.add_argument("--chunk-files", type=int, default=50)
    ss.add_argument("--prefetch-depth", type=int, default=2)
    ss.add_argument("--world-size", type=int, default=4)
    ss.add_argument("--token-budget", type=int, default=65_536)
    ss.add_argument("--max-batch-docs", type=int, default=1024)
    ss.add_argument("--tok-workers", type=int, default=4)
    ss.add_argument("--attn-impl", choices=["auto", "flash_attention_2", "sdpa", "eager"], default="auto")
    ss.add_argument("--compile", action="store_true")
    ss.add_argument("--download-workers", type=int, default=4)
    ss.add_argument("--batch-timeout", type=int, default=900)
    ss.add_argument("--download-retries", type=int, default=5)
    ss.add_argument("--max-rate-mbps", type=float, default=800.0)
    ss.add_argument("--upload-batch-size", type=int, default=50)
    ss.add_argument("--upload-workers", type=int, default=4)
    ss.add_argument("--public", action="store_true")

    rp = sub.add_parser("report", help="Aggregate scores/ sidecars into corpus analytics report")
    rp.add_argument("--scores-dir", type=Path, required=True)
    rp.add_argument("--report-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "score":
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        if args.serve_chunks:
            if args.chunks_dir is None or args.scores_dir is None:
                raise ValueError("--chunks-dir and --scores-dir are required with --serve-chunks")
            summary = serve_chunk_dirs(
                chunks_dir=args.chunks_dir,
                scores_root=args.scores_dir,
                model_dir=args.model_dir,
                device=dev,
                rank=args.rank,
                world_size=args.world_size,
                token_budget=args.token_budget,
                max_batch_docs=args.max_batch_docs,
                tok_workers=args.tok_workers,
                attn_impl=args.attn_impl,
                compile_model=args.compile,
            )
            print(
                f"SCORE_SERVER_DONE rank={summary['rank']} chunks={summary['chunks_served']} "
                f"docs={summary['docs_scored']}",
                flush=True,
            )
        else:
            if args.input_dir is None or args.output_dir is None:
                raise ValueError("--input-dir and --output-dir are required for directory score mode")
            summary = score_corpus_directory(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                model_dir=args.model_dir,
                device=dev,
                rank=args.rank,
                world_size=args.world_size,
                token_budget=args.token_budget,
                max_batch_docs=args.max_batch_docs,
                tok_workers=args.tok_workers,
                attn_impl=args.attn_impl,
                compile_model=args.compile,
            )
            print(f"SCORE_WORKER_DONE rank={summary['rank']} docs={summary['docs_scored']}", flush=True)
    elif args.command == "stream-score":
        summary = run_streaming_corpus_score(
            repo_id=args.repo_id,
            work_dir=args.work_dir,
            model_dir=args.model_dir,
            revision=args.revision,
            clean_prefix=args.clean_prefix,
            scores_prefix=args.scores_prefix,
            report_prefix=args.report_prefix,
            chunk_files=args.chunk_files,
            prefetch_depth=args.prefetch_depth,
            world_size=args.world_size,
            token_budget=args.token_budget,
            max_batch_docs=args.max_batch_docs,
            tok_workers=args.tok_workers,
            attn_impl=args.attn_impl,
            compile_model=args.compile,
            download_workers=args.download_workers,
            batch_timeout=args.batch_timeout,
            download_retries=args.download_retries,
            max_rate_mbps=args.max_rate_mbps,
            upload_batch_size=args.upload_batch_size,
            upload_workers=args.upload_workers,
            public=args.public,
        )
        rep = summary["report"]
        print(f"STREAM_SCORE_DONE docs={rep['total_docs']} words={rep['total_words']}", flush=True)
    elif args.command == "report":
        rep = build_corpus_analytics_report(args.scores_dir, args.report_dir)
        print(f"CORPUS_SCORES_REPORT_READY docs={rep['total_docs']} words={rep['total_words']}", flush=True)


if __name__ == "__main__":
    main()
