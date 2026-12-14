"""Baseline PyTorch pretraining and YaRN cooldown trainer for the locked 1.19B ZLM decoder."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from safetensors.torch import save_file as save_safetensors
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

if __package__:
    from .model_v2 import ModelV2Config, ZLMv2, build_optimizers_v2, flash_attn_varlen_func, loss_token_counts
    from .training_data import TokenBlocks
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model_v2 import ModelV2Config, ZLMv2, build_optimizers_v2, flash_attn_varlen_func, loss_token_counts
    from training_data import TokenBlocks

A100_BF16_PEAK_FLOPS = 312e12


def build_zlm_1b_config(
    *,
    context_length: int = 4096,
    extended_context_length: int = 16_384,
    seed: int = 137,
) -> ModelV2Config:
    """Return the locked 5-feature 1.19B ZLM architecture configuration."""
    return ModelV2Config.preset_1b(
        context_length=context_length,
        extended_context_length=extended_context_length,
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


def wsd_schedule_scale(
    step: int,
    total_steps: int,
    *,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
    decay_shape: str = "1-sqrt",
) -> float:
    """Compute Warmup-Stable-Decay LR multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if warmup_steps < 0 or decay_steps < 0:
        raise ValueError(f"warmup_steps ({warmup_steps}) and decay_steps ({decay_steps}) must be >= 0")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    if decay_shape not in ("1-sqrt", "linear"):
        raise ValueError(f"decay_shape must be '1-sqrt' or 'linear', got {decay_shape!r}")
    if warmup_steps + decay_steps > total_steps:
        raise ValueError(
            f"warmup_steps ({warmup_steps}) + decay_steps ({decay_steps}) exceeds total_steps ({total_steps})"
        )

    clamped = max(0, min(step, total_steps - 1))
    if warmup_steps > 0 and clamped < warmup_steps:
        return float(clamped + 1) / float(warmup_steps)

    decay_start = total_steps - decay_steps
    if decay_steps == 0 or clamped < decay_start:
        return 1.0

    if decay_steps == 1:
        progress = 1.0
    else:
        progress = float(clamped - decay_start) / float(decay_steps - 1)
    factor = (1.0 - math.sqrt(progress)) if decay_shape == "1-sqrt" else (1.0 - progress)
    return min_lr_ratio + (1.0 - min_lr_ratio) * max(0.0, factor)


class StreamBlockCursor:
    """Deterministic multi-epoch block sampler over TokenBlocks with exact resume state."""

    def __init__(self, num_blocks: int, *, seed: int = 137, epoch: int = 0, offset: int = 0) -> None:
        if num_blocks <= 0:
            raise ValueError("TokenBlocks split must contain at least one full sequence block.")
        if epoch < 0 or not 0 <= offset < num_blocks:
            raise ValueError(f"Invalid resume state: epoch={epoch}, offset={offset}, num_blocks={num_blocks}")
        self.num_blocks = num_blocks
        self.seed = seed
        self.epoch = epoch
        self.offset = offset
        self._perm = self._build_perm(epoch)

    def _build_perm(self, epoch: int) -> np.ndarray:
        rng = np.random.Generator(np.random.PCG64(self.seed + epoch))
        return rng.permutation(self.num_blocks).astype(np.int64, copy=False)

    def take(self, count: int) -> np.ndarray:
        """Consume and return the next `count` block indices, rolling epochs deterministically."""
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        chunks: list[np.ndarray] = []
        remaining = count
        while remaining > 0:
            avail = self.num_blocks - self.offset
            take_now = min(avail, remaining)
            chunks.append(self._perm[self.offset : self.offset + take_now])
            self.offset += take_now
            remaining -= take_now
            if self.offset >= self.num_blocks:
                self.epoch += 1
                self.offset = 0
                self._perm = self._build_perm(self.epoch)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "offset": self.offset, "seed": self.seed}


def _load_cpu_batch(blocks: TokenBlocks, indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for idx in indices:
        x_np, y_np = blocks[int(idx)]
        xs.append(x_np)
        ys.append(y_np)
    x_cpu = torch.from_numpy(np.stack(xs))
    y_cpu = torch.from_numpy(np.stack(ys))
    return x_cpu, y_cpu


def _move_batch_to_device(
    x_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if device.type == "cuda":
        x_src = x_cpu if x_cpu.is_pinned() else x_cpu.pin_memory()
        y_src = y_cpu if y_cpu.is_pinned() else y_cpu.pin_memory()
        x = x_src.to(device=device, dtype=torch.long, non_blocking=True)
        y = y_src.to(device=device, dtype=torch.long, non_blocking=True)
        return x, y
    return x_cpu.to(device=device, dtype=torch.long), y_cpu.to(device=device, dtype=torch.long)


class _AsyncBatchPrefetcher:
    """Double-buffered single-thread prefetcher with reusable pinned host buffers."""

    def __init__(
        self,
        blocks: TokenBlocks,
        *,
        local_blocks_per_step: int,
        micro_batch_blocks: int,
        seq_len: int,
        bos_token_id: int,
        pin_memory: bool,
    ) -> None:
        self._blocks = blocks
        self._micro_batch_blocks = micro_batch_blocks
        self._bos_token_id = bos_token_id
        self._dtype = torch.int32 if pin_memory else torch.int64
        self._slots = [
            (
                torch.empty((local_blocks_per_step, seq_len), dtype=self._dtype, pin_memory=pin_memory),
                torch.empty((local_blocks_per_step, seq_len), dtype=self._dtype, pin_memory=pin_memory),
            )
            for _ in range(2)
        ]
        self._next_slot = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zlm-prefetch")

    def _fill_slot(self, slot: int, indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_buf, y_buf = self._slots[slot]
        x_np_buf = x_buf.numpy()
        y_np_buf = y_buf.numpy()
        for row, idx in enumerate(indices):
            x_row, y_row = self._blocks[int(idx)]
            x_np_buf[row] = x_row
            y_np_buf[row] = y_row
        counts = torch.stack(
            [loss_token_counts(y_micro, self._bos_token_id) for y_micro in y_buf.split(self._micro_batch_blocks)]
        )
        return x_buf, y_buf, counts

    def submit(self, indices: np.ndarray) -> Future[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        slot = self._next_slot
        self._next_slot = 1 - slot
        return self._executor.submit(self._fill_slot, slot, indices)

    def close(self) -> None:
        self._executor.shutdown(wait=True)


def _assign_balanced_owners(params: Sequence[torch.nn.Parameter], world_size: int) -> list[int]:
    """Deterministically shard 2D Muon parameters across ranks by greedy largest-first element count."""
    loads = [0] * world_size
    owners = [0] * len(params)
    order = sorted(range(len(params)), key=lambda i: (-params[i].numel(), i))
    for idx in order:
        owner = min(range(world_size), key=lambda r: (loads[r], r))
        owners[idx] = owner
        loads[owner] += params[idx].numel()
    return owners


class ShardedMuonOptimizer:
    """ZeRO-1 parameter-sharded wrapper over MuonOptimizer with canonical cross-world-size state."""

    def __init__(self, muon: torch.optim.Optimizer, *, rank: int, world_size: int) -> None:
        if len(muon.param_groups) != 1:
            raise ValueError(f"Expected 1 Muon param group, got {len(muon.param_groups)}")
        self.optimizer = muon
        self.rank = rank
        self.world_size = world_size
        self.all_params: list[torch.nn.Parameter] = list(muon.param_groups[0]["params"])
        self.owners = _assign_balanced_owners(self.all_params, world_size) if world_size > 1 else [0] * len(self.all_params)
        self.local_indices = [idx for idx, owner in enumerate(self.owners) if owner == rank]
        if world_size > 1:
            muon.param_groups[0]["params"] = [self.all_params[idx] for idx in self.local_indices]

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.world_size == 1:
            self.optimizer.zero_grad(set_to_none=set_to_none)
            return
        for param in self.all_params:
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        if self.local_indices:
            self.optimizer.step()
        if self.world_size == 1:
            return
        works = []
        for param, owner in zip(self.all_params, self.owners):
            works.append((param, owner, dist.broadcast(param.data, src=owner, async_op=True)))
        for param, owner, work in works:
            work.wait()
            if owner != self.rank:
                # Refresh any version-keyed BF16 cast caches (e.g. model_v2._CachedCast).
                torch.autograd.graph.increment_version(param)

    def canonical_state_dict(self) -> dict[str, Any] | None:
        """Collect a standard Optimizer.state_dict() over all Muon parameters on rank 0."""
        if self.world_size == 1:
            return _cpu_state_dict(self.optimizer.state_dict())

        local_has_state = 1 if len(self.optimizer.state) > 0 else 0
        has_state_flag = torch.tensor([local_has_state], dtype=torch.int64, device=self.all_params[0].device)
        dist.all_reduce(has_state_flag, op=dist.ReduceOp.MAX)
        any_state = bool(has_state_flag.item())

        full_state: dict[int, dict[str, Any]] = {}
        if any_state:
            for global_idx, (param, owner) in enumerate(zip(self.all_params, self.owners)):
                if owner == 0:
                    if self.rank == 0 and param in self.optimizer.state:
                        full_state[global_idx] = {
                            k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                            for k, v in self.optimizer.state[param].items()
                        }
                elif self.rank == owner:
                    buf = self.optimizer.state[param]["momentum_buffer"].detach().contiguous()
                    dist.send(buf, dst=0)
                elif self.rank == 0:
                    recv = torch.empty_like(param, memory_format=torch.contiguous_format)
                    dist.recv(recv, src=owner)
                    full_state[global_idx] = {"momentum_buffer": recv.cpu()}

        if self.rank != 0:
            return None
        group_copy = {k: v for k, v in self.optimizer.param_groups[0].items() if k != "params"}
        group_copy["params"] = list(range(len(self.all_params)))
        return {"state": full_state, "param_groups": [group_copy]}

    def load_canonical_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a canonical full-parameter Muon state_dict into this rank's shard."""
        if self.world_size == 1:
            self.optimizer.load_state_dict(state_dict)
            return
        full_state = state_dict.get("state", {})
        local_state = {
            local_pos: full_state[global_idx]
            for local_pos, global_idx in enumerate(self.local_indices)
            if global_idx in full_state
        }
        src_group = state_dict["param_groups"][0]
        local_group = {k: v for k, v in src_group.items() if k != "params"}
        local_group["params"] = list(range(len(self.local_indices)))
        self.optimizer.load_state_dict({"state": local_state, "param_groups": [local_group]})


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
    """Evaluate average main-head cross-entropy over up to max_blocks validation blocks."""
    was_training = model.training
    if was_training:
        model.eval()

    limit = min(len(val_blocks), max_blocks)
    if limit <= 0:
        raise ValueError("Validation dataset has zero sequence blocks.")
    local_indices = list(range(rank, limit, world_size))

    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    token_count = torch.zeros((), device=device, dtype=torch.float64)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    for pos in range(0, len(local_indices), micro_batch_blocks):
        batch_ids = local_indices[pos : pos + micro_batch_blocks]
        x_cpu, y_cpu = _load_cpu_batch(val_blocks, batch_ids)
        x, y = _move_batch_to_device(x_cpu, y_cpu, device)
        with amp_ctx:
            main_loss, _ = model.compute_loss(x, y, include_mtp=False, chunk_tokens=chunk_tokens)
        count = loss_token_counts(y_cpu, model.config.bos_token_id)[0].to(device)
        loss_sum += main_loss.detach().to(torch.float64) * count
        token_count += count

    if world_size > 1:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(token_count, op=dist.ReduceOp.SUM)

    if was_training:
        model.train()
    if token_count.item() == 0:
        raise ValueError("Validation dataset has no unmasked targets in the selected blocks.")
    return float((loss_sum / token_count).item())


def _canonical_state_dict(model: ZLMv2) -> dict[str, torch.Tensor]:
    """Return a clean CPU state_dict with any torch.compile `_orig_mod.` prefixes stripped."""
    cleaned: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        clean_key = key.replace("._orig_mod.", ".")
        if clean_key.startswith("_orig_mod."):
            clean_key = clean_key[len("_orig_mod.") :]
        cleaned[clean_key] = tensor.detach().cpu()
    return cleaned


def _load_canonical_state_dict(model: ZLMv2, state: dict[str, torch.Tensor]) -> None:
    """Load canonical checkpoint weights cleanly into eager or block-compiled ZLMv2."""
    current_keys = list(model.state_dict().keys())
    mapped: dict[str, torch.Tensor] = {}
    for cur_key in current_keys:
        clean_key = cur_key.replace("._orig_mod.", ".")
        if clean_key.startswith("_orig_mod."):
            clean_key = clean_key[len("_orig_mod.") :]
        if clean_key not in state:
            raise KeyError(f"Missing checkpoint parameter key: {clean_key}")
        mapped[cur_key] = state[clean_key]
    model.load_state_dict(mapped, strict=True)


def _cpu_state_dict(obj: Any) -> Any:
    """Recursively detach and clone tensors onto CPU for safe asynchronous serialization."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu_state_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_state_dict(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_state_dict(v) for v in obj)
    return obj


def _write_checkpoint_payload(
    checkpoint_dir: Path,
    payload: dict[str, Any],
    *,
    step: int,
    tokens_seen: int,
    phase: str,
    keep_last: int,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / f"step_{step:07d}.pt"
    tmp_path = checkpoint_dir / f".step_{step:07d}.pt.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)

    latest_tmp = checkpoint_dir / ".latest.json.tmp"
    latest_tmp.write_text(
        json.dumps({"checkpoint": target.name, "step": step, "tokens_seen": tokens_seen, "phase": phase}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    os.replace(latest_tmp, checkpoint_dir / "latest.json")

    if keep_last > 0:
        existing = sorted(checkpoint_dir.glob("step_*.pt"))
        for old in existing[:-keep_last]:
            old.unlink()
    return target


class _AsyncCheckpointWriter:
    """Background single-thread atomic checkpoint writer."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zlm-ckpt")
        self._pending: Future[Path] | None = None

    def wait(self) -> Path | None:
        if self._pending is None:
            return None
        fut = self._pending
        self._pending = None
        return fut.result()

    def submit(
        self,
        checkpoint_dir: Path,
        payload: dict[str, Any],
        *,
        step: int,
        tokens_seen: int,
        phase: str,
        keep_last: int,
    ) -> None:
        self.wait()
        self._pending = self._executor.submit(
            _write_checkpoint_payload,
            checkpoint_dir,
            payload,
            step=step,
            tokens_seen=tokens_seen,
            phase=phase,
            keep_last=keep_last,
        )

    def close(self) -> Path | None:
        last = self.wait()
        self._executor.shutdown(wait=True)
        return last


def _build_checkpoint_payload(
    *,
    raw_model: ZLMv2,
    muon_state: dict[str, Any],
    adamw: torch.optim.Optimizer,
    cursor_state: dict[str, int],
    step: int,
    tokens_seen: int,
    phase: str,
    best_val_loss: float | None,
    run_settings: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "phase": phase,
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "config": asdict(raw_model.config),
        "run_settings": run_settings,
        "cursor": dict(cursor_state),
        "model": {k: v.clone() for k, v in _canonical_state_dict(raw_model).items()},
        "muon": muon_state,
        "adamw": _cpu_state_dict(adamw.state_dict()),
        "torch_rng_state": torch.get_rng_state().clone(),
        "cuda_rng_state": torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None,
    }


def save_checkpoint(
    checkpoint_dir: Path,
    *,
    raw_model: ZLMv2,
    muon: torch.optim.Optimizer | ShardedMuonOptimizer,
    adamw: torch.optim.Optimizer,
    cursor: StreamBlockCursor,
    step: int,
    tokens_seen: int,
    phase: str,
    best_val_loss: float | None,
    keep_last: int,
    run_settings: dict[str, Any],
) -> Path:
    """Atomically save a full training checkpoint and prune older checkpoints beyond keep_last."""
    muon_state = (
        muon.canonical_state_dict()
        if isinstance(muon, ShardedMuonOptimizer)
        else _cpu_state_dict(muon.state_dict())
    )
    if muon_state is None:
        raise RuntimeError("save_checkpoint must be called with full Muon state on rank 0.")
    payload = _build_checkpoint_payload(
        raw_model=raw_model,
        muon_state=muon_state,
        adamw=adamw,
        cursor_state=cursor.state_dict(),
        step=step,
        tokens_seen=tokens_seen,
        phase=phase,
        best_val_loss=best_val_loss,
        run_settings=run_settings,
    )
    return _write_checkpoint_payload(
        checkpoint_dir,
        payload,
        step=step,
        tokens_seen=tokens_seen,
        phase=phase,
        keep_last=keep_last,
    )


def resolve_checkpoint_path(path_or_dir: Path) -> Path:
    """Resolve either an explicit checkpoint .pt file or a checkpoint directory with latest.json."""
    if path_or_dir.is_file():
        return path_or_dir
    latest_file = path_or_dir / "latest.json"
    if latest_file.is_file():
        meta = json.loads(latest_file.read_text(encoding="utf-8"))
        return path_or_dir / str(meta["checkpoint"])
    candidates = sorted(path_or_dir.glob("step_*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found at {path_or_dir}")
    return candidates[-1]


def export_inference_weights(
    raw_model: ZLMv2,
    export_dir: Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Export backbone weights to BF16 safetensors, stripping training-only MTP parameters."""
    export_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        key: tensor.to(dtype=dtype).contiguous()
        for key, tensor in _canonical_state_dict(raw_model).items()
        if not key.startswith("mtp_")
    }
    weights_path = export_dir / "model.safetensors"
    save_safetensors(tensors, str(weights_path))
    cfg = asdict(raw_model.config)
    cfg["mtp_k"] = 0
    (export_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return weights_path


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def train_zlm_1b(
    *,
    train_dir: Path,
    val_dir: Path | None,
    output_dir: Path,
    total_tokens: int,
    phase: str = "base",
    seq_len: int | None = None,
    global_batch_tokens: int = 1_048_576,
    micro_batch_blocks: int | None = None,
    chunk_tokens: int = 8192,
    muon_lr: float = 0.002,
    adamw_lr: float = 0.001,
    muon_weight_decay: float = 0.1,
    adamw_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    muon_adjust_lr_fn: str = "match_rms_adamw",
    adamw_betas: tuple[float, float] = (0.9, 0.95),
    adamw_eps: float = 1e-8,
    max_grad_norm: float = 1.0,
    warmup_steps: int = 500,
    decay_steps: int = 0,
    min_lr_ratio: float = 0.0,
    decay_shape: str = "1-sqrt",
    compile_model: bool = True,
    activation_checkpointing: bool = False,
    log_every: int = 10,
    eval_every: int = 500,
    eval_blocks: int = 128,
    final_eval_blocks: int = 512,
    save_every: int = 1000,
    keep_last_checkpoints: int = 2,
    resume_from: Path | None = None,
    init_from: Path | None = None,
    load_optimizer_on_init: bool = False,
    export_inference_dir: Path | None = None,
    base_config: ModelV2Config | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run DDP BF16 baseline pretraining or 16K YaRN cooldown for the locked 1.19B ZLM model."""
    if phase not in ("base", "cooldown"):
        raise ValueError(f"phase must be 'base' or 'cooldown', got {phase!r}")
    if resume_from is not None and init_from is not None:
        raise ValueError("Pass at most one of resume_from or init_from.")
    if phase == "cooldown" and resume_from is None and init_from is None:
        raise ValueError("Cooldown requires --init-from or --resume-from.")
    if load_optimizer_on_init and init_from is None:
        raise ValueError("--load-optimizer-on-init requires --init-from.")

    config = base_config or build_zlm_1b_config()
    phase_context = config.extended_context_length if phase == "cooldown" else config.context_length
    seq_len = phase_context if seq_len is None else seq_len
    micro_batch_blocks = (1 if phase == "cooldown" else 4) if micro_batch_blocks is None else micro_batch_blocks
    if not phase_context <= seq_len <= config.extended_context_length:
        raise ValueError("Sequence length must be between the phase context and the extended context.")
    if config.mtp_k == 1 and seq_len < 2:
        raise ValueError("MTP requires at least two tokens per block.")
    if min(global_batch_tokens, micro_batch_blocks, chunk_tokens) <= 0:
        raise ValueError("Global batch size, microbatch size, and loss chunk size must be positive.")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("Maximum gradient norm must be finite and positive.")
    if min(log_every, eval_every, save_every, keep_last_checkpoints) < 0 or min(eval_blocks, final_eval_blocks) <= 0:
        raise ValueError("Invalid logging, validation, or checkpoint settings.")
    if resume_from is None and ((output_dir / "checkpoints").exists() or (output_dir / "metrics.jsonl").exists()):
        raise FileExistsError("Use a new output directory or resume the existing run.")

    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    env_local = int(os.environ.get("LOCAL_RANK", "0"))

    device = torch.device(device_override or (f"cuda:{env_local}" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        device = torch.device("cuda", env_local if device.index is None else device.index)
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported() or flash_attn_varlen_func is None:
            raise RuntimeError("CUDA training requires BF16 support and the FlashAttention varlen kernel.")

    initialized_pg = False
    if env_world > 1 and not dist.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend)
        initialized_pg = True

    rank = dist.get_rank() if dist.is_initialized() else env_rank
    world_size = dist.get_world_size() if dist.is_initialized() else env_world

    prefetcher: _AsyncBatchPrefetcher | None = None
    ckpt_writer: _AsyncCheckpointWriter | None = None
    try:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        if global_batch_tokens % seq_len != 0:
            raise ValueError(f"global_batch_tokens ({global_batch_tokens}) must divide evenly by seq_len ({seq_len})")
        blocks_per_step = global_batch_tokens // seq_len
        if blocks_per_step % world_size != 0:
            raise ValueError(f"blocks_per_step ({blocks_per_step}) must divide evenly across world_size ({world_size})")
        local_blocks_per_step = blocks_per_step // world_size
        if local_blocks_per_step % micro_batch_blocks != 0:
            raise ValueError(
                f"local_blocks_per_step ({local_blocks_per_step}) must be divisible by "
                f"micro_batch_blocks ({micro_batch_blocks})"
            )
        grad_accum = local_blocks_per_step // micro_batch_blocks

        total_steps = total_tokens // global_batch_tokens
        if total_steps <= 0:
            raise ValueError(f"total_tokens ({total_tokens}) must be >= global_batch_tokens ({global_batch_tokens})")

        effective_warmup = 0 if phase == "cooldown" else warmup_steps
        effective_decay = total_steps if phase == "cooldown" else decay_steps
        wsd_schedule_scale(
            0, total_steps, warmup_steps=effective_warmup, decay_steps=effective_decay,
            min_lr_ratio=min_lr_ratio, decay_shape=decay_shape,
        )
        run_settings = {
            "seq_len": seq_len,
            "global_batch_tokens": global_batch_tokens,
            "total_steps": total_steps,
            "warmup_steps": effective_warmup,
            "decay_steps": effective_decay,
            "decay_shape": decay_shape,
            "min_lr_ratio": min_lr_ratio,
            "muon_lr": muon_lr,
            "adamw_lr": adamw_lr,
            "muon_weight_decay": muon_weight_decay,
            "muon_momentum": muon_momentum,
            "muon_ns_steps": muon_ns_steps,
            "muon_adjust_lr_fn": muon_adjust_lr_fn,
            "adamw_weight_decay": adamw_weight_decay,
            "adamw_betas": adamw_betas,
            "adamw_eps": adamw_eps,
            "max_grad_norm": max_grad_norm,
            "train_manifest_sha256": hashlib.sha256((train_dir / "manifest.json").read_bytes()).hexdigest(),
        }

        train_blocks = TokenBlocks(train_dir, sequence_length=seq_len)
        val_blocks = TokenBlocks(val_dir, sequence_length=seq_len) if val_dir is not None else None

        torch.manual_seed(config.seed)
        model = ZLMv2(config, device=device)
        model.rope.set_phase(phase == "cooldown", context_length=seq_len)
        model.activation_checkpointing = activation_checkpointing
        model.train()

        param_counts = model.param_counts()
        raw_model = model
        base_muon, adamw = build_optimizers_v2(
            raw_model,
            muon_lr=muon_lr,
            adamw_lr=adamw_lr,
            muon_weight_decay=muon_weight_decay,
            adamw_weight_decay=adamw_weight_decay,
            muon_momentum=muon_momentum,
            muon_ns_steps=muon_ns_steps,
            muon_adjust_lr_fn=muon_adjust_lr_fn,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        muon = ShardedMuonOptimizer(base_muon, rank=rank, world_size=world_size)

        start_step = 0
        tokens_seen = 0
        best_val_loss: float | None = None
        cursor = StreamBlockCursor(len(train_blocks), seed=config.seed)

        if resume_from is not None:
            ckpt_path = resolve_checkpoint_path(resume_from)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if ckpt["phase"] != phase or ckpt["config"] != asdict(config) or ckpt.get("run_settings") != run_settings:
                raise ValueError("Checkpoint phase, model configuration, or training plan differs from this run.")
            start_step = int(ckpt["step"])
            tokens_seen = int(ckpt["tokens_seen"])
            if not 0 <= start_step <= total_steps or tokens_seen != start_step * global_batch_tokens:
                raise ValueError("Checkpoint step and token counters are inconsistent with the training plan.")
            if start_step == total_steps:
                raise ValueError("The requested training plan has already finished.")
            _load_canonical_state_dict(raw_model, ckpt["model"])
            muon.load_canonical_state_dict(ckpt["muon"])
            adamw.load_state_dict(ckpt["adamw"])
            best_val_loss = ckpt.get("best_val_loss")
            cur_state = ckpt["cursor"]
            cursor = StreamBlockCursor(
                len(train_blocks),
                seed=int(cur_state["seed"]),
                epoch=int(cur_state["epoch"]),
                offset=int(cur_state["offset"]),
            )
            if ckpt.get("torch_rng_state") is not None:
                torch.set_rng_state(ckpt["torch_rng_state"])
            if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state(ckpt["cuda_rng_state"], device=device)
            del ckpt
        elif init_from is not None:
            ckpt_path = resolve_checkpoint_path(init_from)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            _load_canonical_state_dict(raw_model, ckpt["model"])
            if load_optimizer_on_init:
                muon.load_canonical_state_dict(ckpt["muon"])
                adamw.load_state_dict(ckpt["adamw"])
            raw_model.rope.set_phase(phase == "cooldown", context_length=seq_len)
            del ckpt

        if compile_model:
            raw_model.compile_blocks()

        if world_size > 1:
            ddp_kwargs: dict[str, Any] = {
                "gradient_as_bucket_view": True,
                "bucket_cap_mb": 64,
            }
            if device.type == "cuda":
                ddp_kwargs["device_ids"] = [device.index]
            train_module: torch.nn.Module = DDP(model, **ddp_kwargs)
        else:
            train_module = model

        use_autocast = device.type == "cuda"
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_autocast
            else nullcontext()
        )

        checkpoint_dir = output_dir / "checkpoints"
        metrics_path = output_dir / "metrics.jsonl"
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[zlm-1b] phase={phase} seq_len={seq_len} yarn={raw_model.rope.yarn} "
                f"params_total={param_counts['total']:,} non_embed={param_counts['non_embed']:,} "
                f"mtp={param_counts['mtp']:,} global_batch={global_batch_tokens:,} "
                f"mb={micro_batch_blocks} ga={grad_accum} world={world_size} "
                f"steps={start_step}..{total_steps} compile={compile_model} ckpt={activation_checkpointing}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        last_main_loss = 0.0
        last_mtp_loss = 0.0
        last_grad_norm = 0.0
        eval_history: list[dict[str, Any]] = []
        t_run_start = time.perf_counter()
        t_log_start = t_run_start
        steps_since_log = 0
        tokens_this_run = 0

        prefetcher = _AsyncBatchPrefetcher(
            train_blocks,
            local_blocks_per_step=local_blocks_per_step,
            micro_batch_blocks=micro_batch_blocks,
            seq_len=seq_len,
            bos_token_id=config.bos_token_id,
            pin_memory=(device.type == "cuda"),
        )
        ckpt_writer = _AsyncCheckpointWriter() if rank == 0 else None

        local_start = rank * local_blocks_per_step
        cur_step_indices = cursor.take(blocks_per_step)
        cur_cursor_state = cursor.state_dict()
        pending_batch = prefetcher.submit(cur_step_indices[local_start : local_start + local_blocks_per_step])
        final_cursor_state = cur_cursor_state

        for step in range(start_step, total_steps):
            lr_scale = wsd_schedule_scale(
                step,
                total_steps,
                warmup_steps=effective_warmup,
                decay_steps=effective_decay,
                min_lr_ratio=min_lr_ratio,
                decay_shape=decay_shape,
            )
            cur_muon_lr = muon_lr * lr_scale
            cur_adamw_lr = adamw_lr * lr_scale
            for group in muon.param_groups:
                group["lr"] = cur_muon_lr
            for group in adamw.param_groups:
                group["lr"] = cur_adamw_lr

            x_local, y_local, counts_cpu = pending_batch.result()
            step_cursor_state = cur_cursor_state
            final_cursor_state = step_cursor_state
            if step + 1 < total_steps:
                next_step_indices = cursor.take(blocks_per_step)
                cur_cursor_state = cursor.state_dict()
                pending_batch = prefetcher.submit(
                    next_step_indices[local_start : local_start + local_blocks_per_step]
                )

            muon.zero_grad(set_to_none=True)
            adamw.zero_grad(set_to_none=True)

            target_batches = y_local.split(micro_batch_blocks)
            counts = counts_cpu.to(device=device, non_blocking=(device.type == "cuda"))
            global_counts = counts.sum(dim=0)
            if world_size > 1:
                dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
            # DDP averages gradients across ranks. Undo that factor before the global token mean.
            weights = counts * world_size / global_counts.clamp(min=1)
            local_loss = torch.zeros(2, device=device)
            for micro_idx, (x_cpu, y_cpu) in enumerate(zip(x_local.split(micro_batch_blocks), target_batches)):
                x, y = _move_batch_to_device(x_cpu, y_cpu, device)
                sync_ctx = (
                    train_module.no_sync()
                    if world_size > 1 and micro_idx + 1 < grad_accum
                    else nullcontext()
                )
                with sync_ctx:
                    with amp_ctx:
                        loss, stats = train_module(
                            x,
                            y,
                            include_mtp=(config.mtp_k == 1),
                            chunk_tokens=chunk_tokens,
                            loss_weights=weights[micro_idx],
                        )
                    loss.backward()
                local_loss += torch.stack((stats["main_loss"], stats["mtp_loss"])) * counts[micro_idx]

            grad_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), max_grad_norm, error_if_nonfinite=True,
            )
            muon.step()
            adamw.step()

            tokens_seen += global_batch_tokens
            tokens_this_run += global_batch_tokens
            steps_since_log += 1
            step_num = step + 1
            should_log = log_every > 0 and (
                step_num % log_every == 0 or step == start_step or step_num == total_steps
            )
            if should_log or step_num == total_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if world_size > 1:
                    dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
                last_main_loss, last_mtp_loss = (local_loss / global_counts.clamp(min=1)).tolist()
                last_grad_norm = grad_norm.item()

            if should_log:
                now = time.perf_counter()
                step_s = max((now - t_log_start) / max(steps_since_log, 1), 1e-6)
                t_log_start = now
                steps_since_log = 0
                if rank == 0:
                    step_tok_s = float(global_batch_tokens) / step_s
                    flops_per_token = 6.0 * float(param_counts["non_embed"])
                    mfu_pct = 100.0 * (flops_per_token * step_tok_s) / (world_size * A100_BF16_PEAK_FLOPS)
                    vram_gib = (
                        torch.cuda.max_memory_allocated(device) / (1024**3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    rec = {
                        "type": "train",
                        "phase": phase,
                        "step": step_num,
                        "total_steps": total_steps,
                        "tokens_seen": tokens_seen,
                        "epoch": step_cursor_state["epoch"],
                        "main_loss": last_main_loss,
                        "mtp_loss": last_mtp_loss,
                        "grad_norm": last_grad_norm,
                        "lr_scale": lr_scale,
                        "muon_lr": cur_muon_lr,
                        "adamw_lr": cur_adamw_lr,
                        "step_ms": step_s * 1000.0,
                        "tok_per_s": step_tok_s,
                        "mfu_pct": mfu_pct,
                        "peak_vram_gib": vram_gib,
                    }
                    _append_jsonl(metrics_path, rec)
                    print(
                        f"[zlm-1b:{phase}] step={step_num}/{total_steps} tokens={tokens_seen:,} "
                        f"main={last_main_loss:.4f} mtp={last_mtp_loss:.4f} gnorm={last_grad_norm:.3f} "
                        f"lr_s={lr_scale:.4f} tok_s={step_tok_s:,.0f} mfu={mfu_pct:.2f}% vram={vram_gib:.2f}GiB",
                        flush=True,
                    )

            if val_blocks is not None and eval_every > 0 and step_num % eval_every == 0 and step_num < total_steps:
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
                val_ppl = math.exp(min(val_loss, 20.0))
                if best_val_loss is None or val_loss < best_val_loss:
                    best_val_loss = val_loss
                if rank == 0:
                    eval_rec = {
                        "type": "val",
                        "phase": phase,
                        "step": step_num,
                        "tokens_seen": tokens_seen,
                        "val_loss": val_loss,
                        "val_ppl": val_ppl,
                    }
                    eval_history.append(eval_rec)
                    _append_jsonl(metrics_path, eval_rec)
                    print(
                        f"[zlm-1b:{phase}] step={step_num} val_loss={val_loss:.5f} val_ppl={val_ppl:.3f}",
                        flush=True,
                    )
                t_log_start = time.perf_counter()

            if save_every > 0 and step_num % save_every == 0 and step_num < total_steps:
                muon_state = muon.canonical_state_dict()
                if rank == 0:
                    if muon_state is None or ckpt_writer is None:
                        raise RuntimeError("Missing rank-0 checkpoint writer or Muon state.")
                    payload = _build_checkpoint_payload(
                        raw_model=raw_model,
                        muon_state=muon_state,
                        adamw=adamw,
                        cursor_state=step_cursor_state,
                        step=step_num,
                        tokens_seen=tokens_seen,
                        phase=phase,
                        best_val_loss=best_val_loss,
                        run_settings=run_settings,
                    )
                    ckpt_writer.submit(
                        checkpoint_dir,
                        payload,
                        step=step_num,
                        tokens_seen=tokens_seen,
                        phase=phase,
                        keep_last=keep_last_checkpoints,
                    )
                    print(f"[zlm-1b:{phase}] queued checkpoint step_{step_num:07d}.pt", flush=True)

        final_val_loss: float | None = None
        final_val_ppl: float | None = None
        if val_blocks is not None:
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
            final_val_ppl = math.exp(min(final_val_loss, 20.0))
            if best_val_loss is None or final_val_loss < best_val_loss:
                best_val_loss = final_val_loss

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        else:
            peak_vram_gib = 0.0

        elapsed_s = max(time.perf_counter() - t_run_start, 1e-6)
        avg_tok_per_s = float(tokens_this_run) / elapsed_s
        flops_per_token = 6.0 * float(param_counts["non_embed"])
        avg_mfu_pct = 100.0 * (flops_per_token * avg_tok_per_s) / (world_size * A100_BF16_PEAK_FLOPS)

        final_ckpt_name: str | None = None
        final_muon_state = muon.canonical_state_dict()
        if rank == 0:
            if final_muon_state is None or ckpt_writer is None:
                raise RuntimeError("Missing rank-0 checkpoint writer or final Muon state.")
            final_payload = _build_checkpoint_payload(
                raw_model=raw_model,
                muon_state=final_muon_state,
                adamw=adamw,
                cursor_state=final_cursor_state,
                step=total_steps,
                tokens_seen=tokens_seen,
                phase=phase,
                best_val_loss=best_val_loss,
                run_settings=run_settings,
            )
            ckpt_writer.submit(
                checkpoint_dir,
                final_payload,
                step=total_steps,
                tokens_seen=tokens_seen,
                phase=phase,
                keep_last=keep_last_checkpoints,
            )
            saved = ckpt_writer.wait()
            if saved is None:
                raise RuntimeError("Final asynchronous checkpoint did not produce a file.")
            final_ckpt_name = saved.name
            if export_inference_dir is not None:
                export_inference_weights(raw_model, export_inference_dir)
        if world_size > 1:
            dist.barrier()

        summary: dict[str, Any] = {
            "phase": phase,
            "seq_len": seq_len,
            "yarn": raw_model.rope.yarn,
            "active_context": raw_model.rope.active_context,
            "total_steps": total_steps,
            "tokens_seen": tokens_seen,
            "global_batch_tokens": global_batch_tokens,
            "micro_batch_blocks": micro_batch_blocks,
            "grad_accum": grad_accum,
            "world_size": world_size,
            "compile_model": compile_model,
            "activation_checkpointing": activation_checkpointing,
            "params": param_counts,
            "config": asdict(config),
            "final_main_loss": last_main_loss,
            "final_mtp_loss": last_mtp_loss,
            "final_grad_norm": last_grad_norm,
            "val_loss": final_val_loss,
            "val_ppl": final_val_ppl,
            "best_val_loss": best_val_loss,
            "eval_history": eval_history,
            "elapsed_seconds": elapsed_s,
            "tok_per_s": avg_tok_per_s,
            "mfu_pct": avg_mfu_pct,
            "peak_vram_gib": peak_vram_gib,
            "final_checkpoint": final_ckpt_name,
        }
        if rank == 0:
            (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(
                f"[zlm-1b:{phase}] DONE tokens={tokens_seen:,} val_loss={final_val_loss} "
                f"tok_s={avg_tok_per_s:,.0f} mfu={avg_mfu_pct:.2f}% vram={peak_vram_gib:.2f}GiB",
                flush=True,
            )
        return summary
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if ckpt_writer is not None:
            ckpt_writer.close()
        if initialized_pg:
            dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-tokens", type=int, required=True)
    parser.add_argument("--phase", type=str, choices=("base", "cooldown"), default="base")
    parser.add_argument("--seq-len", type=int, help="Defaults to the active phase's context length.")
    parser.add_argument("--global-batch-tokens", type=int, default=1_048_576)
    parser.add_argument("--micro-batch-blocks", type=int, help="Defaults to 4 for base and 1 for cooldown.")
    parser.add_argument("--chunk-tokens", type=int, default=8192)
    parser.add_argument("--muon-lr", type=float, default=0.002)
    parser.add_argument("--adamw-lr", type=float, default=0.001)
    parser.add_argument("--muon-weight-decay", type=float, default=0.1)
    parser.add_argument("--adamw-weight-decay", type=float, default=0.0)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument(
        "--muon-adjust-lr-fn",
        type=str,
        choices=("match_rms_adamw", "original", "spectral_unclamped"),
        default="match_rms_adamw",
    )
    parser.add_argument("--adamw-beta1", type=float, default=0.9)
    parser.add_argument("--adamw-beta2", type=float, default=0.95)
    parser.add_argument("--adamw-eps", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--decay-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument("--decay-shape", type=str, choices=("1-sqrt", "linear"), default="1-sqrt")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-blocks", type=int, default=128)
    parser.add_argument("--final-eval-blocks", type=int, default=512)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-last-checkpoints", type=int, default=2)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--load-optimizer-on-init", action="store_true")
    parser.add_argument("--export-inference-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("ZLM 1B training requires CUDA.")
    train_zlm_1b(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_dir=args.output_dir,
        total_tokens=args.total_tokens,
        phase=args.phase,
        seq_len=args.seq_len,
        global_batch_tokens=args.global_batch_tokens,
        micro_batch_blocks=args.micro_batch_blocks,
        chunk_tokens=args.chunk_tokens,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        muon_weight_decay=args.muon_weight_decay,
        adamw_weight_decay=args.adamw_weight_decay,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        muon_adjust_lr_fn=args.muon_adjust_lr_fn,
        adamw_betas=(args.adamw_beta1, args.adamw_beta2),
        adamw_eps=args.adamw_eps,
        max_grad_norm=args.max_grad_norm,
        warmup_steps=args.warmup_steps,
        decay_steps=args.decay_steps,
        min_lr_ratio=args.min_lr_ratio,
        decay_shape=args.decay_shape,
        compile_model=args.compile,
        activation_checkpointing=args.activation_checkpointing,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_blocks=args.eval_blocks,
        final_eval_blocks=args.final_eval_blocks,
        save_every=args.save_every,
        keep_last_checkpoints=args.keep_last_checkpoints,
        resume_from=args.resume_from,
        init_from=args.init_from,
        load_optimizer_on_init=args.load_optimizer_on_init,
        export_inference_dir=args.export_inference_dir,
    )


if __name__ == "__main__":
    main()
