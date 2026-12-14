"""CUDA training kernels for ZLM v2."""

import ctypes
import ctypes.util
from pathlib import Path

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

_CUBLAS_WGRAD = None
_CUBLAS_CHECKED = False


def _find_nvidia_library(prefix: str) -> str | None:
    site_root = Path(torch.__file__).resolve().parents[1]
    nvidia_dir = site_root / "nvidia"
    if nvidia_dir.is_dir():
        for cand in sorted(nvidia_dir.glob(f"*/lib/{prefix}.*")):
            if cand.is_file():
                return str(cand)
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.is_dir():
        for cand in sorted(torch_lib.glob(f"{prefix}*")):
            if cand.is_file():
                return str(cand)
    return ctypes.util.find_library(prefix.removeprefix("lib").removesuffix(".so"))


class _CuBlasWgrad:
    """Direct ctypes binding to cublasGemmEx for BF16xBF16 -> FP32 gradient accumulation."""

    def __init__(self, lib_path: str) -> None:
        lib = ctypes.CDLL(lib_path)
        self._create = lib.cublasCreate_v2
        self._create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._create.restype = ctypes.c_int

        self._set_stream = lib.cublasSetStream_v2
        self._set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._set_stream.restype = ctypes.c_int

        self._set_workspace = lib.cublasSetWorkspace_v2
        self._set_workspace.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self._set_workspace.restype = ctypes.c_int

        self._gemm_ex = lib.cublasGemmEx
        self._gemm_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        self._gemm_ex.restype = ctypes.c_int

        self._alpha = ctypes.c_float(1.0)
        self._beta0 = ctypes.c_float(0.0)
        self._beta1 = ctypes.c_float(1.0)
        self._alpha_ptr = ctypes.byref(self._alpha)
        self._beta0_ptr = ctypes.byref(self._beta0)
        self._beta1_ptr = ctypes.byref(self._beta1)
        self._handles: dict[int, tuple[ctypes.c_void_p, torch.Tensor, int]] = {}

    def _get_handle(self, device: torch.device) -> ctypes.c_void_p:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        stream = int(torch.cuda.current_stream(device).cuda_stream)
        entry = self._handles.get(dev_idx)
        if entry is None:
            handle = ctypes.c_void_p()
            if self._create(ctypes.byref(handle)) != 0:
                raise RuntimeError("cublasCreate_v2 failed")
            ws = torch.empty(32 * 1024 * 1024, device=device, dtype=torch.uint8)
            if self._set_workspace(handle, ws.data_ptr(), ws.numel()) != 0:
                raise RuntimeError("cublasSetWorkspace_v2 failed")
            if self._set_stream(handle, stream) != 0:
                raise RuntimeError("cublasSetStream_v2 failed")
            self._handles[dev_idx] = (handle, ws, stream)
            return handle
        handle, ws, prev_stream = entry
        if stream != prev_stream:
            if self._set_stream(handle, stream) != 0:
                raise RuntimeError("cublasSetStream_v2 failed")
            self._handles[dev_idx] = (handle, ws, stream)
        return handle

    def wgrad_accum_fp32(self, x: torch.Tensor, dy: torch.Tensor, dw: torch.Tensor, beta_val: float) -> None:
        m, k = x.shape
        n = dy.shape[1]
        handle = self._get_handle(x.device)
        beta_ptr = self._beta0_ptr if beta_val == 0.0 else self._beta1_ptr
        st = self._gemm_ex(
            handle, 0, 1, k, n, m,
            self._alpha_ptr,
            x.data_ptr(), 14, x.stride(0),
            dy.data_ptr(), 14, dy.stride(0),
            beta_ptr,
            dw.data_ptr(), 0, dw.stride(0),
            68, 99,
        )
        if st != 0:
            raise RuntimeError(f"cublasGemmEx failed with status {st}")


def get_cublas_ext():
    """Lazily initialize the direct ctypes cuBLAS wrapper when CUDA + libcublas exist."""
    global _CUBLAS_WGRAD, _CUBLAS_CHECKED
    if _CUBLAS_CHECKED:
        return _CUBLAS_WGRAD
    _CUBLAS_CHECKED = True
    if not torch.cuda.is_available():
        return None
    lib_path = _find_nvidia_library("libcublas.so")
    if not lib_path:
        return None
    _CUBLAS_WGRAD = _CuBlasWgrad(lib_path)
    return _CUBLAS_WGRAD


def can_direct_accum_grad() -> bool:
    """Direct param.grad accumulation is safe on single-GPU runs (DDP requires AccumulateGrad hooks)."""
    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        return False
    return get_cublas_ext() is not None


def get_cached_bf16(*weights):
    """Return a detached BF16 weight matrix cached per step by tensor version."""
    first = weights[0]
    if torch.is_inference_mode_enabled():
        return torch.cat([w.bfloat16() for w in weights]) if len(weights) > 1 else first.bfloat16()
    key = tuple((w._version, w.data_ptr(), w.device) for w in weights)
    cached = getattr(first, "_zlm_cast", None)
    if cached is None or cached[0] != key:
        matrix = torch.cat([w.bfloat16() for w in weights]) if len(weights) > 1 else first.bfloat16()
        cached = (key, matrix)
        first._zlm_cast = cached
    return cached[1].detach()


def get_cached_bf16_t(weight):
    """Return a detached contiguous transposed BF16 matrix [K, N] cached per step by version."""
    if torch.is_inference_mode_enabled():
        return weight.bfloat16().T.contiguous()
    key = (weight._version, weight.data_ptr(), weight.device)
    cached = getattr(weight, "_zlm_cast_t", None)
    if cached is None or cached[0] != key:
        matrix = weight.bfloat16().T.contiguous()
        cached = (key, matrix)
        weight._zlm_cast_t = cached
    return cached[1].detach()


def _as_2d_row_major(t: torch.Tensor) -> torch.Tensor:
    t2d = t.reshape(-1, t.shape[-1])
    if t2d.stride(1) != 1:
        t2d = t2d.contiguous()
    return t2d


def _accum_params_wgrad(ext, x2d: torch.Tensor, dy2d: torch.Tensor, params: tuple[torch.Tensor, ...]) -> None:
    if len(params) == 1:
        p = params[0]
        if not p.requires_grad:
            return
        if p.grad is None:
            p.grad = torch.empty_like(p)
            beta = 0.0
        else:
            beta = 1.0
        ext.wgrad_accum_fp32(x2d, dy2d, p.grad, beta)
        return

    first = params[0]
    sizes = tuple(p.shape[0] for p in params)
    total_rows = sum(sizes)
    k_dim = first.shape[1]
    pg = getattr(first, "_zlm_pgrad", None)
    if all(p.grad is None for p in params):
        pg = torch.empty((total_rows, k_dim), device=first.device, dtype=torch.float32)
        offset = 0
        for p, s in zip(params, sizes):
            p.grad = pg[offset : offset + s]
            offset += s
        first._zlm_pgrad = pg
        ext.wgrad_accum_fp32(x2d, dy2d, pg, 0.0)
        return

    if pg is not None and pg.shape == (total_rows, k_dim):
        elem_size = pg.element_size()
        base_ptr = pg.data_ptr()
        offset = 0
        matched = True
        for p, s in zip(params, sizes):
            if p.grad is None or p.grad.data_ptr() != base_ptr + offset * k_dim * elem_size:
                matched = False
                break
            offset += s
        if matched:
            ext.wgrad_accum_fp32(x2d, dy2d, pg, 1.0)
            return

    tmp = torch.empty((total_rows, k_dim), device=first.device, dtype=torch.float32)
    ext.wgrad_accum_fp32(x2d, dy2d, tmp, 0.0)
    offset = 0
    for p, s in zip(params, sizes):
        if p.requires_grad:
            sl = tmp[offset : offset + s]
            if p.grad is None:
                p.grad = sl.clone()
            else:
                p.grad.add_(sl)
        offset += s


class AccumLinear(torch.autograd.Function):
    """BF16 linear forward using cached weights and direct FP32 cublasGemmEx wgrad accumulation."""

    @staticmethod
    def forward(ctx, x, *params):
        w_bf16 = get_cached_bf16(*params)
        out = F.linear(x, w_bf16)
        ctx.save_for_backward(x, w_bf16)
        ctx.params = params
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w_bf16 = ctx.saved_tensors
        dy2d = _as_2d_row_major(grad_out)
        x2d = _as_2d_row_major(x)
        dx = torch.mm(dy2d, w_bf16).view_as(x)
        if any(p.requires_grad for p in ctx.params):
            _accum_params_wgrad(get_cublas_ext(), x2d, dy2d, ctx.params)
        return (dx, *(None for _ in ctx.params))


@triton.jit
def _logsumexp_tiles(X, Partial, BLOCK: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    logits = tl.load(X + tile * BLOCK + cols).to(tl.float32)
    m = tl.max(logits, 0)
    tl.store(Partial + tile, m + tl.log(tl.sum(tl.exp(logits - m), 0)))


@triton.jit
def _lse_finalize(Logits, Partial, Targets, LSE, LossPartial, N,
                  V: tl.constexpr, TILES: tl.constexpr, IGNORE: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    valid = rows < N
    if TILES == 1:
        lse = tl.load(Partial + rows, valid, 0.0)
    else:
        t_idx = tl.arange(0, TILES)
        p = tl.load(Partial + rows[:, None] * TILES + t_idx[None, :], valid[:, None], -float("inf"))
        m = tl.max(p, 1)
        lse = m + tl.log(tl.sum(tl.exp(p - m[:, None]), 1))
    tl.store(LSE + rows, lse, valid)
    tgt = tl.load(Targets + rows, valid, IGNORE)
    keep = valid & (tgt != IGNORE)
    safe_tgt = tl.where(keep, tgt, 0).to(tl.int64)
    sel = tl.load(Logits + rows.to(tl.int64) * V + safe_tgt, keep, 0.0).to(tl.float32)
    tl.store(LossPartial + tl.program_id(0), tl.sum(tl.where(keep, lse - sel, 0.0), 0))


@triton.jit
def _ce_backward(X, Targets, LSE, Grad, DX, V: tl.constexpr, IGNORE: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    tiles_per_row = V // BLOCK
    row = (tile // tiles_per_row).to(tl.int32)
    cols = (tile % tiles_per_row).to(tl.int32) * BLOCK + tl.arange(0, BLOCK)
    target = tl.load(Targets + row)
    scale = tl.where(target == IGNORE, 0.0, tl.load(Grad))
    lse = tl.load(LSE + row)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    logits = tl.load(X + offsets).to(tl.float32)
    dx = (tl.exp(logits - lse) - (cols == target).to(tl.float32)) * scale
    tl.store(DX + offsets, dx)


def _ce_forward_chunks(hidden, weight, targets, ignore_index, chunk_tokens, *, pad_align=16):
    vocab = weight.shape[0]
    block = min(4096, vocab)
    tiles = vocab // block
    loss_parts = []
    saved = []
    meta = []
    n_total = hidden.shape[0]
    for start in range(0, n_total, chunk_tokens):
        end = min(start + chunk_tokens, n_total)
        h = hidden[start:end]
        t = targets[start:end]
        orig_rows = end - start
        pad = (pad_align - (orig_rows % pad_align)) % pad_align if orig_rows >= pad_align else 0
        if pad > 0:
            h_in = torch.nn.functional.pad(h, (0, 0, 0, pad))
            t_in = torch.nn.functional.pad(t, (0, pad), value=ignore_index)
        else:
            h_in = h
            t_in = t
        rows = h_in.shape[0]
        logits = h_in @ weight.T
        partial = logits.new_empty((rows, tiles), dtype=torch.float32)
        _logsumexp_tiles[(rows * tiles,)](logits, partial, block)
        lse = logits.new_empty((rows,), dtype=torch.float32)
        fin_blocks = triton.cdiv(rows, 128)
        loss_p = logits.new_empty((fin_blocks,), dtype=torch.float32)
        _lse_finalize[(fin_blocks,)](logits, partial, t_in, lse, loss_p, rows, vocab, tiles, ignore_index, 128)
        loss_parts.append(loss_p)
        saved.extend((logits, lse, t_in))
        meta.append((start, end, orig_rows, pad))
    loss = torch.cat(loss_parts).sum() if len(loss_parts) > 1 else loss_parts[0].sum()
    return loss, saved, meta


class ProjectedLoss(torch.autograd.Function):
    """Accumulate each vocabulary gradient directly in the output of the preceding GEMM."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, ignore_index, chunk_tokens):
        loss, saved, meta = _ce_forward_chunks(hidden, weight, targets, ignore_index, chunk_tokens)
        ctx.save_for_backward(hidden, weight, *saved)
        ctx.ignore_index = ignore_index
        ctx.meta = meta
        return loss

    @staticmethod
    def backward(ctx, grad):
        hidden, weight, *saved = ctx.saved_tensors
        dh = torch.empty_like(hidden)
        dw = torch.empty_like(weight)
        vocab = weight.shape[0]
        block = min(4096, vocab)
        first = True
        for chunk_idx in range(len(ctx.meta) - 1, -1, -1):
            start, end, orig_rows, pad = ctx.meta[chunk_idx]
            logits, lse, t_in = saved[chunk_idx * 3 : chunk_idx * 3 + 3]
            _ce_backward[(logits.numel() // block,)](
                logits, t_in, lse, grad, logits, vocab, ctx.ignore_index, block,
                num_warps=8 if block >= 4096 else 4,
            )
            if pad > 0:
                dh[start:end].copy_(torch.mm(logits, weight)[:orig_rows])
                h_in = torch.nn.functional.pad(hidden[start:end], (0, 0, 0, pad))
            else:
                torch.mm(logits, weight, out=dh[start:end])
                h_in = hidden[start:end]
            dw.addmm_(logits.T, h_in, beta=0 if first else 1)
            first = False
        return dh, dw, None, None, None


class ProjectedLossPair(torch.autograd.Function):
    """Compute main and MTP cross-entropy in one pass sharing the cached BF16 embedding weight."""

    @staticmethod
    def forward(ctx, h_main, h_mtp, weight, t_main, t_mtp, ignore_index, chunk_tokens, direct_param=None):
        main_loss, saved_m, meta_m = _ce_forward_chunks(h_main, weight, t_main, ignore_index, chunk_tokens)
        mtp_loss, saved_p, meta_p = _ce_forward_chunks(h_mtp, weight, t_mtp, ignore_index, chunk_tokens)
        ctx.save_for_backward(h_main, h_mtp, weight, *saved_m, *saved_p)
        ctx.ignore_index = ignore_index
        ctx.meta_m = meta_m
        ctx.meta_p = meta_p
        ctx.n_saved_m = len(saved_m)
        ctx.direct_param = direct_param
        return main_loss, mtp_loss

    @staticmethod
    def backward(ctx, grad_main, grad_mtp):
        h_main, h_mtp, weight, *saved = ctx.saved_tensors
        saved_m = saved[: ctx.n_saved_m]
        saved_p = saved[ctx.n_saved_m :]
        dh_main = torch.empty_like(h_main)
        dh_mtp = torch.empty_like(h_mtp)
        vocab = weight.shape[0]
        block = min(4096, vocab)
        warps = 8 if block >= 4096 else 4
        direct_param = ctx.direct_param
        ext = get_cublas_ext() if direct_param is not None else None
        if ext is not None and direct_param.requires_grad:
            if direct_param.grad is None:
                direct_param.grad = torch.empty_like(direct_param)
                first = True
            else:
                first = False
            dw = None
        else:
            dw = torch.empty_like(weight)
            first = True
        for h_src, dh_dst, grad_s, meta, s_list in (
            (h_mtp, dh_mtp, grad_mtp, ctx.meta_p, saved_p),
            (h_main, dh_main, grad_main, ctx.meta_m, saved_m),
        ):
            for chunk_idx in range(len(meta) - 1, -1, -1):
                start, end, orig_rows, pad = meta[chunk_idx]
                logits, lse, t_in = s_list[chunk_idx * 3 : chunk_idx * 3 + 3]
                _ce_backward[(logits.numel() // block,)](
                    logits, t_in, lse, grad_s, logits, vocab, ctx.ignore_index, block,
                    num_warps=warps,
                )
                if pad > 0:
                    dh_dst[start:end].copy_(torch.mm(logits, weight)[:orig_rows])
                    h_in = torch.nn.functional.pad(h_src[start:end], (0, 0, 0, pad))
                else:
                    torch.mm(logits, weight, out=dh_dst[start:end])
                    h_in = h_src[start:end]
                if dw is None:
                    ext.wgrad_accum_fp32(_as_2d_row_major(h_in), _as_2d_row_major(logits), direct_param.grad, 0.0 if first else 1.0)
                else:
                    dw.addmm_(logits.T, h_in, beta=0 if first else 1)
                first = False
        return dh_main, dh_mtp, dw, None, None, None, None, None


@triton.jit
def _canon_forward(X, Add, Residual, Inv, Scale, W, Pos, Out, eps, N, D: tl.constexpr, R: tl.constexpr):
    # Each tile reads its three predecessors, then streams normalized rows through the taps.
    start = tl.program_id(0) * R
    cols = tl.arange(0, D)
    scale = tl.load(Scale + cols)
    w0 = tl.load(W + cols * 4)
    w1 = tl.load(W + cols * 4 + 1)
    w2 = tl.load(W + cols * 4 + 2)
    w3 = tl.load(W + cols * 4 + 3)
    h1 = tl.full((D,), 0., tl.float32)
    h2 = tl.full((D,), 0., tl.float32)
    h3 = tl.full((D,), 0., tl.float32)
    for row in range(tl.maximum(start - 3, 0), tl.minimum(start + R, N)):
        x = tl.load(X + row * D + cols, eviction_policy="evict_first").to(tl.float32)
        if Add is not None:
            x += tl.load(Add + row * D + cols, eviction_policy="evict_first").to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        h = (x * inv) * scale
        if row >= start:
            if Add is not None:
                tl.store(Residual + row * D + cols, x, eviction_policy="evict_first")
            pos = tl.load(Pos + row)
            acc = h * w0 + tl.where(pos >= 1, h1 * w1, 0.)
            acc += tl.where(pos >= 2, h2 * w2, 0.)
            acc += tl.where(pos >= 3, h3 * w3, 0.)
            tl.store(Inv + row, inv)
            tl.store(Out + row * D + cols, h + acc, eviction_policy="evict_first")
        h1, h2, h3 = h, h1, h2


@triton.jit
def _canon_backward(X, Inv, Scale, W, Pos, DY, Skip, DX, DAdd, Partials, N, D: tl.constexpr, R: tl.constexpr):
    # Keep 3-row DY window in BF16, factor scale out of dw accumulators, and hoist Skip load before reduction.
    start = tl.program_id(0) * R
    cols = tl.arange(0, D)
    scale = tl.load(Scale + cols)
    w0 = tl.load(W + cols * 4)
    w1 = tl.load(W + cols * 4 + 1)
    w2 = tl.load(W + cols * 4 + 2)
    w3 = tl.load(W + cols * 4 + 3)
    dw0 = tl.full((D,), 0., tl.float32)
    dw1 = tl.full((D,), 0., tl.float32)
    dw2 = tl.full((D,), 0., tl.float32)
    dw3 = tl.full((D,), 0., tl.float32)
    ds = tl.full((D,), 0., tl.float32)
    g0_b = tl.load(DY + start * D + cols, eviction_policy="evict_first")
    g1_b = tl.load(DY + (start + 1) * D + cols, start + 1 < N, 0., eviction_policy="evict_first")
    g2_b = tl.load(DY + (start + 2) * D + cols, start + 2 < N, 0., eviction_policy="evict_first")
    pos1 = tl.load(Pos + start + 1, start + 1 < N, 0)
    pos2 = tl.load(Pos + start + 2, start + 2 < N, 0)
    for row in range(start, tl.minimum(start + R, N)):
        pos3 = tl.load(Pos + row + 3, row + 3 < N, 0)
        g3_b = tl.load(DY + (row + 3) * D + cols, row + 3 < N, 0., eviction_policy="evict_first")
        inv = tl.load(Inv + row)
        x = tl.load(X + row * D + cols, eviction_policy="evict_first").to(tl.float32) * inv
        skip = tl.load(Skip + row * D + cols, eviction_policy="evict_first").to(tl.float32)
        g0 = g0_b.to(tl.float32)
        d1 = tl.where(pos1 >= 1, g1_b.to(tl.float32), 0.)
        d2 = tl.where(pos2 >= 2, g2_b.to(tl.float32), 0.)
        d3 = tl.where(pos3 >= 3, g3_b.to(tl.float32), 0.)
        dw0 += g0 * x
        dw1 += d1 * x
        dw2 += d2 * x
        dw3 += d3 * x
        dh = g0 + w0 * g0 + w1 * d1 + w2 * d2 + w3 * d3
        ds += dh * x
        dy = dh * scale
        dx = (dy - x * (tl.sum(x * dy, 0) / D)) * inv
        res_g = dx + skip
        tl.store(DX + row * D + cols, res_g, eviction_policy="evict_first")
        if DAdd is not None:
            tl.store(DAdd + row * D + cols, res_g, eviction_policy="evict_first")
        g0_b, g1_b, g2_b = g1_b, g2_b, g3_b
        pos1, pos2 = pos2, pos3
    base = Partials + tl.program_id(0) * 5 * D + cols
    tl.store(base, ds)
    tl.store(base + D, dw0 * scale)
    tl.store(base + 2 * D, dw1 * scale)
    tl.store(base + 3 * D, dw2 * scale)
    tl.store(base + 4 * D, dw3 * scale)


class NormCanon(torch.autograd.Function):
    """RMSNorm and four-tap residual Canon, followed by BF16 projection input."""

    @staticmethod
    def forward(ctx, x, scale, weight, positions, eps, add, inplace_skip=False):
        ctx.has_add = add is not None
        ctx.inplace_skip = inplace_skip
        residual = torch.empty_like(x) if ctx.has_add else x
        d = x.shape[-1]
        n = x.numel() // d
        inv = x.new_empty(n, dtype=torch.float32)
        out = torch.empty_like(x, dtype=torch.bfloat16)
        _canon_forward[(triton.cdiv(n, 32),)](
            x, add, residual, inv, scale, weight, positions, out, eps, n, d, 32,
            num_warps=8 if d >= 1024 else 2, num_stages=2 if d >= 1024 else 1
        )
        ctx.save_for_backward(residual, inv, scale, weight, positions)
        # Carry the skip connection through this node to add both gradients in one store.
        return out, residual

    @staticmethod
    def backward(ctx, grad, skip):
        x, inv, scale, weight, positions = ctx.saved_tensors
        d, n = x.shape[-1], inv.numel()
        skip_c = skip.contiguous()
        dx = skip_c if (ctx.inplace_skip and skip_c.dtype == x.dtype) else torch.empty_like(x)
        dadd = torch.empty_like(grad) if ctx.has_add else None
        r = triton.cdiv(n, 216) if (d >= 2048 and n >= 16384) else 32
        partials = weight.new_empty((triton.cdiv(n, r), 5, d))
        _canon_backward[(partials.shape[0],)](
            x, inv, scale, weight, positions, grad.contiguous(), skip_c, dx, dadd, partials, n, d, r,
            num_warps=16 if d >= 2048 else (8 if d >= 1024 else 2), num_stages=1
        )
        reduced = partials.sum(0)
        return dx, reduced[0], reduced[1:].T, None, None, dadd, None


@triton.jit
def _rms_rope(X, Scale, Cos, Sin, Pos, DY, Out, DS, eps, N,
                 STRIDE: tl.constexpr, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
                 ROTATE: tl.constexpr, BACKWARD: tl.constexpr, STRIDED_OUT: tl.constexpr,
                 Extra=None, Dest=None):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, D)
    offsets = rows[:, None] * D + cols[None, :]
    valid = rows < N
    base = rows // H * STRIDE + rows % H * D
    x = tl.load(X + base[:, None] + cols[None, :], valid[:, None], 0.).to(tl.float32)
    scale = tl.load(Scale + cols)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    h = x * inv[:, None]
    if BACKWARD:
        v = tl.load(DY + offsets, valid[:, None], 0.)
    else:
        v = (h * scale[None, :]).to(tl.bfloat16)
    if ROTATE:
        pos = tl.load(Pos + rows // H, valid, 0)
        idx = pos[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :]
        c = tl.load(Cos + idx)
        s = tl.load(Sin + idx)
        if BACKWARD:
            s = -s
        a, b = tl.split(tl.reshape(v.to(tl.float32), (R, D // 2, 2)))
        v = tl.reshape(tl.join(a * c - b * s, a * s + b * c), (R, D)).to(tl.bfloat16)
    if BACKWARD:
        dy = v.to(tl.float32)
        tl.store(DS + tl.program_id(0) * D + cols, tl.sum(h * dy, 0))
        dh = dy * scale[None, :]
        dx = (dh - h * (tl.sum(h * dh, 1) / D)[:, None]) * inv[:, None]
        if STRIDED_OUT:
            dst = base[:, None] + cols[None, :]
            tl.store(Out + dst, dx, valid[:, None])
            if Extra is not None:
                # Pair Q with gate and K with V when not already written directly.
                other = tl.load(Extra + offsets, valid[:, None], 0.)
                tl.store(Dest + dst, other, valid[:, None])
        else:
            tl.store(Out + offsets, dx, valid[:, None])
    else:
        tl.store(Out + offsets, v, valid[:, None])


class PackedHeads(torch.autograd.Function):
    """Write Q and K gradients straight into the packed projection's input to the backward GEMM."""

    @staticmethod
    def forward(ctx, packed, q_scale, k_scale, cos, sin, pos, eps, rotate, heads, kv_heads, grad_slot=None):
        if grad_slot is not None:
            ctx.set_materialize_grads(False)
        ctx.sizes = (heads, kv_heads, kv_heads, heads)
        ctx.save_for_backward(packed, q_scale, k_scale, cos, sin, pos)
        ctx.eps = eps
        ctx.rotate = rotate
        ctx.grad_slot = grad_slot
        q, k, v, gate = packed.split(ctx.sizes, dim=2)
        outputs = []
        for x, scale in ((q, q_scale), (k, k_scale)):
            h, d = x.shape[-2:]
            n = x.numel() // d
            out = torch.empty_like(x, memory_format=torch.contiguous_format)
            _rms_rope[(triton.cdiv(n, 16),)](
                x, scale, cos, sin, pos, None, out, None, eps, n, x.stride(1), h, d, 16, rotate, False, False
            )
            outputs.append(out)
        return *outputs, v, gate

    @staticmethod
    def backward(ctx, dq, dk, dv, dg):
        packed, q_scale, k_scale, cos, sin, pos = ctx.saved_tensors
        grad_slot = ctx.grad_slot
        if grad_slot is not None and grad_slot[0] is not None:
            grad = grad_slot[0]
            grad_slot[0] = None
        else:
            grad = torch.empty_like(packed)
        q, k, _, _ = packed.split(ctx.sizes, dim=2)
        d_q, d_k, d_v, d_g = grad.split(ctx.sizes, dim=2)
        scales = []
        for x, dy, dx, scale, extra, dest in ((q, dq, d_q, q_scale, dg, d_g), (k, dk, d_k, k_scale, dv, d_v)):
            h, d = x.shape[-2:]
            n = x.numel() // d
            ds = scale.new_empty((triton.cdiv(n, 32), d))
            extra_arg = extra.contiguous() if extra is not None else None
            dest_arg = dest if extra is not None else None
            _rms_rope[(ds.shape[0],)](
                x, scale, cos, sin, pos, dy.contiguous(), dx, ds, ctx.eps, n,
                x.stride(1), h, d, 32, ctx.rotate, True, True, extra_arg, dest_arg
            )
            scales.append(ds.sum(0))
        return grad, *scales, None, None, None, None, None, None, None, None


@triton.jit
def _rms_strided_fwd(X, Scale, Out, Inv, eps, T, SB: tl.constexpr, ST: tl.constexpr, D: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, D)
    b = rows // T
    t = rows % T
    base = b.to(tl.int64) * SB + t.to(tl.int64) * ST
    x = tl.load(X + base[:, None] + cols[None, :]).to(tl.float32)
    scale = tl.load(Scale + cols)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    tl.store(Inv + rows, inv)
    tl.store(Out + rows.to(tl.int64)[:, None] * D + cols[None, :], (x * inv[:, None]) * scale[None, :])


@triton.jit
def _rms_strided_bwd(X, Inv, Scale, DY, DX, DS, T, SB: tl.constexpr, ST: tl.constexpr, D: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, D)
    b = rows // T
    t = rows % T
    base = b.to(tl.int64) * SB + t.to(tl.int64) * ST
    inv = tl.load(Inv + rows)
    x = tl.load(X + base[:, None] + cols[None, :]).to(tl.float32) * inv[:, None]
    dy = tl.load(DY + rows.to(tl.int64)[:, None] * D + cols[None, :]).to(tl.float32)
    scale = tl.load(Scale + cols)
    tl.store(DS + tl.program_id(0) * D + cols, tl.sum(x * dy, 0))
    dh = dy * scale[None, :]
    dx = (dh - x * (tl.sum(x * dh, 1) / D)[:, None]) * inv[:, None]
    tl.store(DX + rows.to(tl.int64)[:, None] * D + cols[None, :], dx)


class StridedRMSNorm(torch.autograd.Function):
    """RMSNorm directly on strided [B, T, D] slices without a contiguous copy."""

    @staticmethod
    def forward(ctx, x, scale, eps):
        b, t, d = x.shape
        n = b * t
        rows = min(16, 4096 // d)
        while n % rows != 0:
            rows //= 2
        out = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16)
        inv = x.new_empty((n,), dtype=torch.float32)
        _rms_strided_fwd[(n // rows,)](x, scale, out, inv, eps, t, x.stride(0), x.stride(1), d, rows)
        ctx.save_for_backward(x, inv, scale)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, inv, scale = ctx.saved_tensors
        b, t, d = x.shape
        n = b * t
        rows = min(32, 4096 // d)
        while n % rows != 0:
            rows //= 2
        dx = torch.empty((b, t, d), device=x.device, dtype=x.dtype)
        ds = scale.new_empty((n // rows, d))
        _rms_strided_bwd[(n // rows,)](
            x, inv, scale, grad.contiguous(), dx, ds, t, x.stride(0), x.stride(1), d, rows
        )
        return dx, ds.sum(0), None


class RotaryNorm(torch.autograd.Function):
    """Normalize each head and optionally rotate adjacent pairs at document-local positions."""

    @staticmethod
    def forward(ctx, x, scale, cos, sin, pos, eps, rotate):
        h, d = x.shape[-2:]
        n = x.numel() // d
        out = torch.empty_like(x, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
        rows = min(16, 4096 // d)
        _rms_rope[(triton.cdiv(n, rows),)](
            x, scale, cos, sin, pos, None, out, None, eps, n, x.stride(1), h, d, rows, rotate, False, False
        )
        ctx.save_for_backward(x, scale, cos, sin, pos)
        ctx.eps = eps
        ctx.rotate = rotate
        return out

    @staticmethod
    def backward(ctx, grad):
        x, scale, cos, sin, pos = ctx.saved_tensors
        h, d = x.shape[-2:]
        n = x.numel() // d
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        rows = min(32, 4096 // d)
        ds = scale.new_empty((triton.cdiv(n, rows), d))
        _rms_rope[(ds.shape[0],)](
            x, scale, cos, sin, pos, grad.contiguous(), dx, ds, ctx.eps, n, x.stride(1), h, d, rows, ctx.rotate, True, False
        )
        return dx, ds.sum(0), None, None, None, None, None


@triton.jit
def _gated_attention(X, Gate, DY, Out, DG, N, WIDTH: tl.constexpr, STRIDE: tl.constexpr,
                     BLOCK: tl.constexpr, BACKWARD: tl.constexpr, STRIDED_DG: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx, idx < N, 0.).to(tl.float32)
    gate_idx = idx // WIDTH * STRIDE + idx % WIDTH
    logits = tl.load(Gate + gate_idx, idx < N, 0.).to(tl.float32)
    gate = tl.sigmoid(logits).to(tl.bfloat16).to(tl.float32)
    if BACKWARD:
        dy = tl.load(DY + idx, idx < N, 0.).to(tl.float32)
        dg = (dy * x).to(tl.bfloat16).to(tl.float32)
        tl.store(Out + idx, dy * gate, idx < N)
        dg_val = dg * gate * (1. - gate)
        if STRIDED_DG:
            tl.store(DG + gate_idx, dg_val, idx < N)
        else:
            tl.store(DG + idx, dg_val, idx < N)
    else:
        tl.store(Out + idx, x * gate, idx < N)


class AttentionGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, logits, grad_slot=None, packed_shape=None, gate_head_offset=0):
        n = x.numel()
        out = torch.empty_like(x)
        _gated_attention[(triton.cdiv(n, 2048),)](
            x, logits, None, out, None, n, x.stride(1), logits.stride(1), 2048, False, False
        )
        ctx.save_for_backward(x, logits)
        ctx.grad_slot = grad_slot
        ctx.packed_shape = packed_shape
        ctx.gate_head_offset = gate_head_offset
        return out

    @staticmethod
    def backward(ctx, grad):
        x, gate = ctx.saved_tensors
        n = x.numel()
        grad_c = grad.contiguous()
        grad_slot = ctx.grad_slot
        if grad_slot is not None:
            packed_grad = grad_slot[0]
            if packed_grad is None:
                packed_grad = torch.empty(ctx.packed_shape, device=x.device, dtype=x.dtype)
                grad_slot[0] = packed_grad
            off = ctx.gate_head_offset
            dg_view = packed_grad[:, :, off : off + x.shape[2], :]
            dx = grad_c
            _gated_attention[(triton.cdiv(n, 2048),)](
                x, gate, grad_c, dx, dg_view, n, x.stride(1), gate.stride(1), 2048, True, True
            )
            return dx, None, None, None, None
        dx, dg = torch.empty_like(x), torch.empty_like(x)
        _gated_attention[(triton.cdiv(n, 2048),)](
            x, gate, grad_c, dx, dg, n, x.stride(1), gate.stride(1), 2048, True, False
        )
        return dx, dg, None, None, None


@triton.jit
def _relu2(X, DY, Out, N, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx, idx < N, 0.).to(tl.float32)
    if BACKWARD:
        dy = tl.load(DY + idx, idx < N, 0.).to(tl.float32)
        # For normal BF16 squares the BF16 square root recovers the positive input.
        r = tl.sqrt(x).to(tl.bfloat16).to(tl.float32)
        tl.store(Out + idx, dy * (2. * r), idx < N)
    else:
        r = tl.maximum(x, 0.)
        tl.store(Out + idx, r * r, idx < N)


class ReluSquared(torch.autograd.Function):
    """Share the output saved for the down projection with the activation backward."""

    @staticmethod
    def forward(ctx, x):
        y = torch.empty_like(x)
        n = x.numel()
        _relu2[(triton.cdiv(n, 2048),)](x, None, y, n, 2048, False)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        dx = torch.empty_like(y)
        n = y.numel()
        _relu2[(triton.cdiv(n, 2048),)](y, grad.contiguous(), dx, n, 2048, True)
        return dx


@triton.autotune(
    configs=[
        triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BN": 128, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 256, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 256, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _fused_up_relu2_kernel(
    X, WT, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    x_ptrs = X + offs_m.to(tl.int64)[:, None] * K + offs_k[None, :]
    w_ptrs = WT + offs_k.to(tl.int64)[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        if EVEN_M:
            x = tl.load(x_ptrs)
        else:
            x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        if EVEN_N:
            w = tl.load(w_ptrs)
        else:
            w = tl.load(w_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK * N

    r = tl.maximum(acc, 0.0)
    out = (r * r).to(tl.bfloat16)
    y_ptrs = Y + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(y_ptrs, out, eviction_policy="evict_first")
    else:
        tl.store(y_ptrs, out, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), eviction_policy="evict_first")


@triton.autotune(
    configs=[
        triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BN": 128, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 256, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 256, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _fused_down_drelu2_kernel(
    DY, W, Y, DH,
    M, N: tl.constexpr, K: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    dy_ptrs = DY + offs_m.to(tl.int64)[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_k.to(tl.int64)[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        if EVEN_M:
            dy = tl.load(dy_ptrs)
        else:
            dy = tl.load(dy_ptrs, mask=offs_m[:, None] < M, other=0.0)
        if EVEN_N:
            w = tl.load(w_ptrs)
        else:
            w = tl.load(w_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc = tl.dot(dy, w, acc)
        dy_ptrs += BK
        w_ptrs += BK * N

    y_ptrs = Y + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
    dh_ptrs = DH + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
    if EVEN_M and EVEN_N:
        y_val = tl.load(y_ptrs, eviction_policy="evict_first").to(tl.float32)
        r = tl.sqrt(y_val).to(tl.bfloat16).to(tl.float32)
        dh = (acc * (2.0 * r)).to(tl.bfloat16)
        tl.store(dh_ptrs, dh, eviction_policy="evict_first")
    else:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        y_val = tl.load(y_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.sqrt(y_val).to(tl.bfloat16).to(tl.float32)
        dh = (acc * (2.0 * r)).to(tl.bfloat16)
        tl.store(dh_ptrs, dh, mask=mask, eviction_policy="evict_first")


class FusedReLUSquaredMLP(torch.autograd.Function):
    """Fused up_proj+ReLU^2 forward and down_proj_dx+dReLU^2 backward with direct FP32 wgrad."""

    @staticmethod
    def forward(ctx, x, up_weight, down_weight):
        w_up_t = get_cached_bf16_t(up_weight)
        w_down = get_cached_bf16(down_weight)
        x2d = _as_2d_row_major(x)
        m, k = x2d.shape
        n = w_up_t.shape[1]
        y2d = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        grid = lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),)
        _fused_up_relu2_kernel[grid](
            x2d, w_up_t, y2d, m, n, k, (m % 256 == 0), (n % 256 == 0)
        )
        out = F.linear(y2d, w_down).view(*x.shape[:-1], k)
        ctx.save_for_backward(x, y2d, w_up_t, w_down)
        ctx.params = (up_weight, down_weight)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, y2d, w_up_t, w_down = ctx.saved_tensors
        up_weight, down_weight = ctx.params
        ext = get_cublas_ext()
        dy2d = _as_2d_row_major(grad_out)
        x2d = _as_2d_row_major(x)
        m, k = x2d.shape
        n = y2d.shape[1]
        dh2d = torch.empty_like(y2d)
        grid = lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),)
        _fused_down_drelu2_kernel[grid](
            dy2d, w_down, y2d, dh2d, m, n, k, (m % 256 == 0), (n % 256 == 0)
        )
        if down_weight.requires_grad:
            _accum_params_wgrad(ext, y2d, dy2d, (down_weight,))
        dx = torch.mm(dh2d, w_up_t.T).view_as(x)
        if up_weight.requires_grad:
            _accum_params_wgrad(ext, x2d, dh2d, (up_weight,))
        return dx, None, None


class ReluSquaredInplace(torch.autograd.Function):
    """In-place ReLU^2 overwriting the fresh up_proj output and down_proj dx buffers."""

    @staticmethod
    def forward(ctx, x):
        n = x.numel()
        _relu2[(triton.cdiv(n, 2048),)](x, None, x, n, 2048, False)
        ctx.mark_dirty(x)
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        dy = grad.contiguous()
        n = y.numel()
        _relu2[(triton.cdiv(n, 2048),)](y, dy, dy, n, 2048, True)
        return dy


@triton.jit
def _mix_values(V, First, Lam, DY, Out, DF, Partial, N,
                WIDTH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr,
                BACKWARD: tl.constexpr, STRIDED_OUT: tl.constexpr, ACCUM_DF: tl.constexpr):
    tile = tl.program_id(0)
    idx = tile * BLOCK + tl.arange(0, BLOCK)
    addr = idx // WIDTH * STRIDE + idx % WIDTH
    lam = tl.load(Lam).to(tl.float32)
    other = (1.0 - lam).to(tl.bfloat16).to(tl.float32)
    v = tl.load(V + addr, idx < N, 0.).to(tl.float32)
    first = tl.load(First + addr, idx < N, 0.).to(tl.float32)
    if BACKWARD:
        dy = tl.load(DY + idx, idx < N, 0.).to(tl.float32)
        if STRIDED_OUT:
            tl.store(Out + addr, other * dy, idx < N)
        else:
            tl.store(Out + idx, other * dy, idx < N)
        if ACCUM_DF:
            prev = tl.load(DF + idx, idx < N, 0.).to(tl.float32)
            cur = (lam * dy).to(tl.bfloat16).to(tl.float32)
            tl.store(DF + idx, prev + cur, idx < N)
        else:
            tl.store(DF + idx, lam * dy, idx < N)
        tl.store(Partial + 2 * tile, tl.sum((dy * v).to(tl.bfloat16).to(tl.float32), 0))
        tl.store(Partial + 2 * tile + 1, tl.sum((dy * first).to(tl.bfloat16).to(tl.float32), 0))
    else:
        a = (other * v).to(tl.bfloat16)
        b = (lam * first).to(tl.bfloat16)
        tl.store(Out + idx, a + b, idx < N)


class MixValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, first, lam, grad_slot=None, packed_shape=None, v_head_offset=0, vf_slot=None, return_vf=True):
        n = v.numel()
        width = v.shape[2] * v.shape[3]
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
        _mix_values[(triton.cdiv(n, 2048),)](
            v, first, lam, None, out, None, None, n, width, v.stride(1), 2048, False, False, False
        )
        ctx.save_for_backward(v, first, lam)
        ctx.grad_slot = grad_slot
        ctx.packed_shape = packed_shape
        ctx.v_head_offset = v_head_offset
        ctx.vf_slot = vf_slot
        ctx.return_vf = return_vf
        return out

    @staticmethod
    def backward(ctx, grad):
        v, first, lam = ctx.saved_tensors
        n = v.numel()
        width = v.shape[2] * v.shape[3]
        grad_slot = ctx.grad_slot
        if grad_slot is not None:
            packed_grad = grad_slot[0]
            if packed_grad is None:
                packed_grad = torch.empty(ctx.packed_shape, device=v.device, dtype=v.dtype)
                grad_slot[0] = packed_grad
            off = ctx.v_head_offset
            dv_target = packed_grad[:, :, off : off + v.shape[2], :]
            strided_out = True
            dv_ret = None
        else:
            dv_target = torch.empty_like(v, memory_format=torch.contiguous_format)
            strided_out = False
            dv_ret = dv_target
        vf_slot = ctx.vf_slot
        if vf_slot is not None:
            if vf_slot[0] is None:
                df_target = torch.empty_like(v, memory_format=torch.contiguous_format)
                vf_slot[0] = df_target
                accum_df = False
            else:
                df_target = vf_slot[0]
                accum_df = True
        else:
            df_target = torch.empty_like(v, memory_format=torch.contiguous_format)
            accum_df = False
        partial = v.new_empty((triton.cdiv(n, 2048), 2), dtype=torch.float32)
        _mix_values[(partial.shape[0],)](
            v, first, lam, grad.contiguous(), dv_target, df_target, partial, n, width, v.stride(1),
            2048, True, strided_out, accum_df
        )
        sums = partial.sum(0).bfloat16()
        if vf_slot is not None:
            if ctx.return_vf:
                df_ret = vf_slot[0]
                vf_slot[0] = None
            else:
                df_ret = None
        else:
            df_ret = df_target
        return dv_ret, df_ret, (sums[1] - sums[0]).view_as(lam), None, None, None, None, None


@triton.jit
def _gram_lower(X, G, alpha, beta, UPDATE: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                SX: tl.constexpr, SK: tl.constexpr, B: tl.constexpr, BK: tl.constexpr):
    # Map the triangular grid to tile pairs. Off-diagonal tiles also fill their transpose.
    pid = tl.program_id(0)
    i = ((tl.sqrt((8 * pid + 1).to(tl.float32)) - 1.) * 0.5).to(tl.int32)
    j = pid - i * (i + 1) // 2
    rows = i * B + tl.arange(0, B)
    cols = j * B + tl.arange(0, B)
    k = tl.arange(0, BK)
    a = X + rows[:, None] * SX + k[None, :] * SK
    b = X + cols[:, None] * SX + k[None, :] * SK
    acc = tl.full((B, B), 0., tl.float32)
    for step in range(K // BK):
        lhs = tl.load(a + step * BK * SK)
        rhs = tl.load(b + step * BK * SK)
        acc = tl.dot(lhs, tl.trans(rhs), acc)
    if UPDATE:
        base = tl.load(X + rows[:, None] * N + cols[None, :]).to(tl.float32)
        acc = alpha * acc + beta * base
    gram = acc.to(tl.bfloat16)
    tl.store(G + rows[:, None] * N + cols[None, :], gram)
    if i != j:
        tl.store(G + cols[:, None] * N + rows[None, :], tl.trans(gram))


@triton.jit
def _gram_lower_batched(X, G, alpha, beta, UPDATE: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                        SB: tl.constexpr, SX: tl.constexpr, SK: tl.constexpr, GB: tl.constexpr,
                        B: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    i = ((tl.sqrt((8 * pid + 1).to(tl.float32)) - 1.) * 0.5).to(tl.int32)
    j = pid - i * (i + 1) // 2
    rows = i * B + tl.arange(0, B)
    cols = j * B + tl.arange(0, B)
    k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    x_base = X + batch * SB
    a = x_base + rows[:, None] * SX + k[None, :] * SK
    b = x_base + cols[:, None] * SX + k[None, :] * SK
    acc = tl.full((B, B), 0., tl.float32)
    for step in range(K // BK):
        lhs = tl.load(a + step * BK * SK)
        rhs = tl.load(b + step * BK * SK)
        acc = tl.dot(lhs, tl.trans(rhs), acc)
    if UPDATE:
        base = tl.load(x_base + rows[:, None] * N + cols[None, :]).to(tl.float32)
        acc = alpha * acc + beta * base
    gram = acc.to(tl.bfloat16)
    g_base = G + batch * GB
    tl.store(g_base + rows[:, None] * N + cols[None, :], gram)
    if i != j:
        tl.store(g_base + cols[:, None] * N + rows[None, :], tl.trans(gram))


def symmetric_gram(x, *, alpha=None, beta=0.0):
    n, k = x.shape
    block = 128 if n % 128 == 0 else 64
    tiles = n // block
    gram = x.new_empty((n, n))
    _gram_lower[(tiles * (tiles + 1) // 2,)](
        x, gram, alpha, beta, alpha is not None, n, k, x.stride(0), x.stride(1), block, 64 if k % 64 == 0 else 32,
        num_warps=4, num_stages=3
    )
    return gram


def batched_symmetric_gram(x, *, out=None, alpha=None, beta=0.0):
    b, n, k = x.shape
    gram = x.new_empty((b, n, n)) if out is None else out
    update = alpha is not None
    alpha_val = float(alpha) if update else 0.0
    block = 128 if (n >= 1024 and n % 128 == 0) else 64
    tiles = n // block
    _gram_lower_batched[(tiles * (tiles + 1) // 2, b)](
        x, gram, alpha_val, float(beta), update, n, k,
        x.stride(0), x.stride(1), x.stride(2), gram.stride(0),
        block, 64 if k % 64 == 0 else 32,
        num_warps=4, num_stages=3
    )
    return gram


@triton.jit
def _muon_prepare(Grad, Buf, Out, momentum, blend, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    grad = tl.load(Grad + offsets)
    buf = tl.load(Buf + offsets)
    # Match the two lerp branches for blend <= 0.5 and momentum >= 0.5.
    buf = tl.fma(grad - buf, blend, buf)
    update = tl.fma(grad - buf, 1.0 - momentum, buf)
    tl.store(Buf + offsets, buf)
    tl.store(Out + offsets, update)


@triton.jit
def _muon_prepare_transpose(Grad, Buf, Out, momentum, blend, M: tl.constexpr, N: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    src = rows[:, None] * N + cols[None, :]
    grad = tl.load(Grad + src)
    buf = tl.load(Buf + src)
    buf = tl.fma(grad - buf, blend, buf)
    update = tl.fma(grad - buf, 1.0 - momentum, buf)
    tl.store(Buf + src, buf)
    tl.store(Out + cols[:, None] * M + rows[None, :], tl.trans(update))


def prepare_muon(grad, buf, momentum, *, out=None, transpose=False):
    if transpose:
        m, n = grad.shape
        dst = torch.empty((n, m), device=grad.device, dtype=torch.bfloat16) if out is None else out
        _muon_prepare_transpose[(m // 32, n // 64)](grad, buf, dst, momentum, 1.0 - momentum, m, n)
        return dst
    dst = torch.empty_like(grad, dtype=torch.bfloat16) if out is None else out
    _muon_prepare[(grad.numel() // 1024,)](grad, buf, dst, momentum, 1.0 - momentum, 1024)
    return dst


@triton.jit
def _decay_add(P, Update, decay, alpha, M: tl.constexpr, N: tl.constexpr, TRANSPOSED: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    dst = P + rows[:, None] * N + cols[None, :]
    if TRANSPOSED:
        delta = tl.trans(tl.load(Update + cols[:, None] * M + rows[None, :]))
    else:
        delta = tl.load(Update + rows[:, None] * N + cols[None, :])
    value = tl.load(dst) * decay
    tl.store(dst, tl.fma(delta.to(tl.float32), alpha, value))


def decay_add_(param, update, decay, alpha):
    m, n = param.shape
    _decay_add[(m // 32, n // 64)](param, update, decay, alpha, m, n, not update.is_contiguous())
