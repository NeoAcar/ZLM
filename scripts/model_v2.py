"""ZLM v2 decoder architecture supporting ablation presets, document packing, and chunked loss."""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib.util
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

zlm_kernels = None
if torch.cuda.is_available() and importlib.util.find_spec("triton") is not None:
    if __package__:
        from . import zlm_kernels
    elif importlib.util.find_spec("zlm_kernels") is not None:
        import zlm_kernels


_FLASH_ATTN_SPEC = importlib.util.find_spec("flash_attn")
if _FLASH_ATTN_SPEC is not None:
    from flash_attn import flash_attn_varlen_func
else:
    flash_attn_varlen_func = None


@dataclass(frozen=True)
class ModelV2Config:
    """Configuration for ZLM v2 decoder models (135M ablation and 1.13B production)."""

    vocab_size: int = 65_536
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_layers: int = 24
    num_heads: int = 16
    num_kv_heads: int = 4
    context_length: int = 4096
    extended_context_length: int = 16_384
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    init_std: float = 0.02
    bos_token_id: int = 0
    eos_token_id: int = 1
    seed: int = 137
    qk_norm: bool = True
    gated_attention: bool = False
    value_residual: bool = False
    mtp_k: int = 0
    mtp_loss_weight: float = 0.3
    nope_every_n: int = 0
    partial_rope_fraction: float = 1.0
    canon_layers: bool = False
    canon_kernel_size: int = 4

    def __post_init__(self) -> None:
        sizes = (
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_layers,
            self.num_heads,
            self.num_kv_heads,
            self.context_length,
            self.extended_context_length,
            self.canon_kernel_size,
        )
        if any(v <= 0 for v in sizes):
            raise ValueError("Model dimensions and kernel sizes must be positive.")
        if self.hidden_size % self.num_heads or self.num_heads % self.num_kv_heads:
            raise ValueError("Hidden and head counts must divide evenly for GQA.")
        head_dim = self.hidden_size // self.num_heads
        if head_dim % 2:
            raise ValueError("Head dimension must be even for RoPE.")
        if self.extended_context_length < self.context_length:
            raise ValueError("Extended context length cannot be shorter than base context.")
        if self.rope_theta <= 1.0 or self.rms_norm_eps <= 0.0 or self.init_std <= 0.0:
            raise ValueError("RoPE base, RMSNorm eps, and init_std must be valid.")
        if not 0.0 < self.partial_rope_fraction <= 1.0:
            raise ValueError(f"partial_rope_fraction must be in (0, 1], got {self.partial_rope_fraction}.")
        rotary_dim = int(round(head_dim * self.partial_rope_fraction))
        if rotary_dim < 2 or rotary_dim % 2 != 0:
            raise ValueError(f"Rotary dimension must be an even integer >= 2, got {rotary_dim}.")
        if self.mtp_k not in (0, 1):
            raise ValueError(f"mtp_k must be 0 or 1, got {self.mtp_k}.")
        if self.nope_every_n < 0:
            raise ValueError(f"nope_every_n must be >= 0, got {self.nope_every_n}.")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rope_fraction))

    @classmethod
    def preset_135m(cls, **overrides: Any) -> "ModelV2Config":
        """Return the ~135M (85M non-embed) iso-FLOP ablation preset."""
        defaults: dict[str, Any] = {
            "vocab_size": 65_536,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_layers": 12,
            "num_heads": 12,
            "num_kv_heads": 4,
            "context_length": 4096,
            "extended_context_length": 16_384,
            "rope_theta": 10_000.0,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def preset_1b(cls, **overrides: Any) -> "ModelV2Config":
        """Return the ~1.13B (999M non-embed, L=24) production ZLM v2 preset."""
        return cls(**overrides)

    def with_ablation(self, **changes: Any) -> "ModelV2Config":
        """Return a copy with ablation flags applied, keeping G1 gated_attention iso-parameter."""
        next_gated = changes.get("gated_attention", self.gated_attention)
        if next_gated and not self.gated_attention and "intermediate_size" not in changes:
            changes = dict(changes)
            changes["intermediate_size"] = self.intermediate_size - (self.hidden_size // 2)
        elif not next_gated and self.gated_attention and "intermediate_size" not in changes:
            changes = dict(changes)
            changes["intermediate_size"] = self.intermediate_size + (self.hidden_size // 2)
        return replace(self, **changes)


@dataclass
class _VarlenContext:
    cu_seqlens: Tensor
    max_seqlen: int


@torch.compiler.disable
def compute_doc_packing(
    input_ids: Tensor,
    bos_token_id: int = 0,
) -> tuple[Tensor, Tensor, _VarlenContext]:
    """Compute per-row doc IDs, per-document position IDs, and opaque varlen context."""
    batch, seqlen = input_ids.shape
    device = input_ids.device
    starts = input_ids == bos_token_id
    starts[:, 0] = True

    doc_ids = torch.cumsum(starts.to(torch.int64), dim=1) - 1
    t_idx = torch.arange(seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(batch, seqlen)
    seg_starts = torch.where(starts, t_idx, -1)
    last_starts, _ = torch.cummax(seg_starts, dim=1)
    position_ids = t_idx - last_starts

    flat_doc_ids = torch.cumsum(starts.reshape(-1).to(torch.int64), dim=0) - 1
    doc_counts = torch.bincount(flat_doc_ids)
    cu_seqlens = F.pad(torch.cumsum(doc_counts, dim=0), (1, 0)).to(torch.int32)
    max_seqlen = int(doc_counts.max().item()) if doc_counts.numel() > 0 else 1
    return doc_ids, position_ids, _VarlenContext(cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)


@torch.compiler.disable
def _compute_doc_packing_pair(
    input_ids: Tensor,
    bos_token_id: int = 0,
) -> tuple[
    tuple[Tensor, Tensor, _VarlenContext],
    tuple[Tensor, Tensor, _VarlenContext],
]:
    """Compute main and MTP (input_ids[:, 1:]) doc packing with a single upfront host sync."""
    batch, seqlen = input_ids.shape
    device = input_ids.device
    bos_mask = input_ids == bos_token_id

    starts_m = bos_mask.clone()
    starts_m[:, 0] = True
    doc_m = torch.cumsum(starts_m.to(torch.int64), dim=1) - 1
    t_idx = torch.arange(seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(batch, seqlen)
    last_m, _ = torch.cummax(torch.where(starts_m, t_idx, -1), dim=1)
    pos_m = t_idx - last_m
    counts_m = torch.bincount(torch.cumsum(starts_m.reshape(-1).to(torch.int64), dim=0) - 1)
    cu_m = F.pad(torch.cumsum(counts_m, dim=0), (1, 0)).to(torch.int32)

    starts_p = bos_mask[:, 1:].clone()
    starts_p[:, 0] = True
    doc_p = torch.cumsum(starts_p.to(torch.int64), dim=1) - 1
    t_idx_p = t_idx[:, :-1]
    last_p, _ = torch.cummax(torch.where(starts_p, t_idx_p, -1), dim=1)
    pos_p = t_idx_p - last_p
    counts_p = torch.bincount(torch.cumsum(starts_p.reshape(-1).to(torch.int64), dim=0) - 1)
    cu_p = F.pad(torch.cumsum(counts_p, dim=0), (1, 0)).to(torch.int32)

    max_m_t = counts_m.max() if counts_m.numel() > 0 else input_ids.new_ones((), dtype=torch.int64)
    max_p_t = counts_p.max() if counts_p.numel() > 0 else input_ids.new_ones((), dtype=torch.int64)
    max_m, max_p = torch.stack((max_m_t, max_p_t)).tolist()
    return (
        (doc_m, pos_m, _VarlenContext(cu_seqlens=cu_m, max_seqlen=int(max_m))),
        (doc_p, pos_p, _VarlenContext(cu_seqlens=cu_p, max_seqlen=int(max_p))),
    )


@torch.compiler.disable
def _flash_varlen_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    varlen_ctx: _VarlenContext,
    scale: float,
) -> Tensor:
    batch, seqlen, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    return flash_attn_varlen_func(
        q.reshape(batch * seqlen, num_heads, head_dim),
        k.reshape(batch * seqlen, num_kv_heads, head_dim),
        v.reshape(batch * seqlen, num_kv_heads, head_dim),
        varlen_ctx.cu_seqlens,
        varlen_ctx.cu_seqlens,
        varlen_ctx.max_seqlen,
        varlen_ctx.max_seqlen,
        causal=True,
        softmax_scale=scale,
    ).view(batch, seqlen, num_heads, head_dim)


def mask_cross_document_targets(
    targets: Tensor,
    bos_token_id: int = 0,
    ignore_index: int = -100,
) -> Tensor:
    """Mask next-token targets equal to BOS so EOS->next BOS transitions carry zero loss."""
    return torch.where(targets == bos_token_id, ignore_index, targets)


def loss_token_counts(targets: Tensor, bos_token_id: int) -> Tensor:
    """Count valid targets for the main and two-token-ahead objectives."""
    valid = (targets != bos_token_id) & (targets != -100)
    return torch.stack((valid.sum(), (valid[..., :-1] & valid[..., 1:]).sum()))


class RMSNorm(nn.Module):
    """Float32 RMS normalization with learnable weight."""

    def __init__(self, dimension: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: Tensor, *, for_projection: bool = False) -> Tensor:
        if (
            for_projection
            and zlm_kernels is not None
            and x.is_cuda
            and x.shape[-1] in (128, 256, 512, 1024, 2048)
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            if x.ndim == 3 and x.stride(-1) == 1 and not x.is_contiguous():
                return zlm_kernels.StridedRMSNorm.apply(x, self.weight, self.eps)
            return zlm_kernels.RotaryNorm.apply(
                x.contiguous().unsqueeze(2), self.weight, None, None, None, self.eps, False
            ).squeeze(2)
        dtype = x.dtype
        values = x.float()
        values = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (values * self.weight.float()).to(dtype)


def apply_rotary_pos(
    x: Tensor,
    cos_table: Tensor,
    sin_table: Tensor,
    position_ids: Tensor,
    rotary_dim: int,
) -> Tensor:
    """Apply RoPE to [B, T, H, D] using precomputed cos/sin tables and position_ids."""
    cos = cos_table[position_ids].unsqueeze(2)
    sin = sin_table[position_ids].unsqueeze(2)
    dtype = x.dtype
    if rotary_dim < x.shape[-1]:
        x_rot, x_nope = x[..., :rotary_dim], x[..., rotary_dim:]
        pairs = x_rot.float().unflatten(-1, (-1, 2))
        first, second = pairs.unbind(-1)
        rotated = torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2).to(dtype)
        return torch.cat((rotated, x_nope), dim=-1)
    pairs = x.float().unflatten(-1, (-1, 2))
    first, second = pairs.unbind(-1)
    return torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2).to(dtype)


class RotaryEmbeddingV2(nn.Module):
    """RoPE table supporting Partial RoPE and YaRN context extension."""

    def __init__(self, config: ModelV2Config) -> None:
        super().__init__()
        self.config = config
        self.rotary_dim = config.rotary_dim
        self.active_context = config.context_length
        self.yarn = False
        self.register_buffer(
            "cos",
            torch.empty(config.context_length, self.rotary_dim // 2, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("sin", torch.empty_like(self.cos), persistent=False)

    @torch.no_grad()
    def set_phase(self, yarn: bool, *, context_length: int | None = None) -> None:
        """Compute RoPE cos/sin tables for base (4K) or YaRN-extended (16K) context."""
        config = self.config
        dimension = self.rotary_dim
        device = self.cos.device
        native_context = config.extended_context_length if yarn else config.context_length
        active_context = native_context if context_length is None else context_length
        if active_context < native_context:
            raise ValueError("Active rotary table cannot be shorter than the target context.")
        self.yarn = yarn
        self.active_context = active_context
        with torch.autocast(device_type=device.type, enabled=False):
            inv_freq = config.rope_theta ** (
                -torch.arange(0, dimension, 2, device=device, dtype=torch.float32) / dimension
            )
            scale = 1.0
            if yarn:
                factor = config.extended_context_length / config.context_length
                low = math.floor(
                    dimension * math.log(config.context_length / (32 * 2 * math.pi)) / (2 * math.log(config.rope_theta))
                )
                high = math.ceil(
                    dimension * math.log(config.context_length / (2 * math.pi)) / (2 * math.log(config.rope_theta))
                )
                low, high = max(low, 0), min(high, dimension // 2 - 1)
                if low == high:
                    raise ValueError("YaRN correction boundaries must be distinct.")
                ramp = (
                    (torch.arange(dimension // 2, device=device, dtype=torch.float32) - low) / (high - low)
                ).clamp(0.0, 1.0)
                inv_freq = inv_freq * (1.0 - ramp) + (inv_freq / factor) * ramp
                scale = 1.0 + 0.1 * math.log(factor)
            angles = torch.outer(torch.arange(self.active_context, device=device, dtype=torch.float32), inv_freq)
            self.cos = angles.cos() * scale
            self.sin = angles.sin() * scale

    def apply(self, x: Tensor, position_ids: Tensor) -> Tensor:
        """Apply RoPE to [B, T, H, D] using per-document position_ids [B, T]."""
        return apply_rotary_pos(x, self.cos, self.sin, position_ids, self.rotary_dim)


class CanonConv1d(nn.Module):
    """Document-isolated causal depthwise 1D residual convolution (Canon layer)."""

    def __init__(self, hidden_size: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, kernel_size, dtype=torch.float32))

    def forward(self, x: Tensor, doc_ids: Tensor) -> Tensor:
        dtype = x.dtype
        batch, seqlen, hidden = x.shape
        acc = x * self.weight[:, 0].to(dtype)
        for lag in range(1, min(self.kernel_size, seqlen)):
            shifted = x[:, :-lag]
            same_doc = (doc_ids[:, lag:] == doc_ids[:, :-lag]).unsqueeze(-1)
            masked_shifted = torch.where(same_doc, shifted, shifted.new_zeros(()))
            padded = torch.cat((x.new_zeros(batch, lag, hidden), masked_shifted), dim=1)
            acc = acc + padded * self.weight[:, lag].to(dtype)
        return acc


class _CachedCast(torch.autograd.Function):
    """Reuse detached BF16 matrices within a step, with new gradient edges for each microbatch."""

    @staticmethod
    def forward(ctx, *weights):
        ctx.sizes = tuple(w.shape[0] for w in weights)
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

    @staticmethod
    def backward(ctx, grad):
        return grad.split(ctx.sizes)


class AttentionV2(nn.Module):
    """GQA attention with QK-Norm, Value Residual, G1 Gate, NoPE/Partial-RoPE, and Flash varlen."""

    def __init__(
        self,
        config: ModelV2Config,
        layer_idx: int,
        *,
        allow_value_residual: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.scale = self.head_dim ** -0.5
        self.use_rope = not (config.nope_every_n > 0 and (layer_idx + 1) % config.nope_every_n == 0)
        self.use_qk_norm = config.qk_norm
        self.use_gated = config.gated_attention
        self.use_value_residual = config.value_residual and allow_value_residual and layer_idx > 0

        kv_size = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False, dtype=torch.float32)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False, dtype=torch.float32)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        if self.use_gated:
            self.gate_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False, dtype=torch.float32)
        if self.use_value_residual:
            self.value_res_logit = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        doc_ids: Tensor,
        position_ids: Tensor,
        varlen_ctx: _VarlenContext,
        v_first: Tensor | None,
        sdpa_mask: Tensor | None,
        vf_slot: list[Tensor | None] | None = None,
    ) -> tuple[Tensor, Tensor]:
        batch, seqlen, _ = x.shape
        packed = zlm_kernels is not None and x.is_cuda and x.dtype == torch.bfloat16 and self.use_gated
        packed = packed and self.use_qk_norm and self.rotary_dim == self.head_dim and self.head_dim in (32, 64, 128)
        grad_slot: list[Tensor | None] | None = None
        packed_shape: tuple[int, ...] | None = None
        if packed:
            # Keep independent parameters and Muon updates, pack only the BF16 GEMM operands.
            projections = (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
            if zlm_kernels.can_direct_accum_grad():
                qkvg = zlm_kernels.AccumLinear.apply(x, *(proj.weight for proj in projections))
            else:
                weight = _CachedCast.apply(*(proj.weight for proj in projections))
                qkvg = F.linear(x, weight)
            qkvg_view = qkvg.view(batch, seqlen, -1, self.head_dim)
            packed_shape = tuple(qkvg_view.shape)
            grad_slot = [None]
            q, k, v, logits = zlm_kernels.PackedHeads.apply(
                qkvg_view,
                self.q_norm.weight, self.k_norm.weight, cos, sin, position_ids, self.q_norm.eps,
                self.use_rope, self.num_heads, self.num_kv_heads, grad_slot
            )
        else:
            q = self.q_proj(x).view(batch, seqlen, self.num_heads, self.head_dim)
            k = self.k_proj(x).view(batch, seqlen, self.num_kv_heads, self.head_dim)
            v = self.v_proj(x).view(batch, seqlen, self.num_kv_heads, self.head_dim)

            if self.use_qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)
            if self.use_rope:
                q = apply_rotary_pos(q, cos, sin, position_ids, self.rotary_dim)
                k = apply_rotary_pos(k, cos, sin, position_ids, self.rotary_dim)

        if self.layer_idx == 0 and v_first is None:
            v_first_out = v
        else:
            v_first_out = v_first if v_first is not None else v

        if self.use_value_residual and v_first is not None:
            lam = torch.sigmoid(self.value_res_logit).to(v.dtype)
            if packed and v.stride() == v_first.stride():
                v = zlm_kernels.MixValues.apply(
                    v,
                    v_first,
                    lam,
                    grad_slot,
                    packed_shape,
                    self.num_heads + self.num_kv_heads,
                    vf_slot,
                    self.layer_idx == 1,
                )
            else:
                v = (1.0 - lam) * v + lam * v_first

        use_flash = (
            flash_attn_varlen_func is not None
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
        )
        if use_flash:
            attended = _flash_varlen_attention(q, k, v, varlen_ctx, self.scale)
        else:
            attended = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=sdpa_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale,
                enable_gqa=True,
            ).transpose(1, 2)

        if self.use_gated:
            if not packed:
                logits = self.gate_proj(x).view(batch, seqlen, self.num_heads, self.head_dim)
            if zlm_kernels is not None and attended.is_cuda and attended.dtype == torch.bfloat16 and attended.is_contiguous():
                attended = zlm_kernels.AttentionGate.apply(
                    attended,
                    logits,
                    grad_slot,
                    packed_shape,
                    self.num_heads + 2 * self.num_kv_heads,
                )
            else:
                attended = attended * torch.sigmoid(logits)

        attended = attended.reshape(batch, seqlen, -1)
        if packed:
            if zlm_kernels.can_direct_accum_grad():
                return zlm_kernels.AccumLinear.apply(attended, self.o_proj.weight), v_first_out
            return F.linear(attended, _CachedCast.apply(self.o_proj.weight)), v_first_out
        return self.o_proj(attended), v_first_out


class ReLUSquaredMLP(nn.Module):
    """Plain ReLU^2 feed-forward network (up -> ReLU^2 -> down, bias=False)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.float32)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.float32)

    def forward(self, x: Tensor) -> Tensor:
        if zlm_kernels is not None and x.is_cuda and x.dtype == torch.bfloat16:
            if zlm_kernels.can_direct_accum_grad():
                if x.shape[-1] % 64 == 0 and self.up_proj.weight.shape[0] % 64 == 0:
                    return zlm_kernels.FusedReLUSquaredMLP.apply(x, self.up_proj.weight, self.down_proj.weight)
                h = zlm_kernels.AccumLinear.apply(x, self.up_proj.weight)
                return zlm_kernels.AccumLinear.apply(zlm_kernels.ReluSquaredInplace.apply(h), self.down_proj.weight)
            h = F.linear(x, _CachedCast.apply(self.up_proj.weight))
            return F.linear(zlm_kernels.ReluSquaredInplace.apply(h), _CachedCast.apply(self.down_proj.weight))
        return self.down_proj(F.relu(self.up_proj(x)).square())


class DecoderBlockV2(nn.Module):
    """Pre-RMSNorm Transformer block with optional Canon residual convolutions."""

    def __init__(
        self,
        config: ModelV2Config,
        layer_idx: int,
        *,
        allow_value_residual: bool = True,
    ) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = AttentionV2(config, layer_idx, allow_value_residual=allow_value_residual)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = ReLUSquaredMLP(config.hidden_size, config.intermediate_size)
        self.use_canon = config.canon_layers
        if self.use_canon:
            self.attn_canon = CanonConv1d(config.hidden_size, config.canon_kernel_size)
            self.mlp_canon = CanonConv1d(config.hidden_size, config.canon_kernel_size)

    def forward(
        self,
        x: Tensor | tuple[Tensor, Tensor],
        cos: Tensor,
        sin: Tensor,
        doc_ids: Tensor,
        position_ids: Tensor,
        varlen_ctx: _VarlenContext,
        v_first: Tensor | None,
        sdpa_mask: Tensor | None,
        defer_mlp_add: bool = False,
        vf_slot: list[Tensor | None] | None = None,
    ) -> tuple[Tensor | tuple[Tensor, Tensor], Tensor]:
        x, delta = x if isinstance(x, tuple) else (x, None)
        fused = (
            zlm_kernels is not None
            and x.is_cuda
            and self.use_canon
            and self.attn_canon.kernel_size == 4
            and x.is_contiguous()
            and x.shape[-1] in (128, 256, 512, 1024, 2048)
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        if fused:
            h, x = zlm_kernels.NormCanon.apply(
                x, self.attention_norm.weight, self.attn_canon.weight, position_ids, self.attention_norm.eps, delta, True
            )
        else:
            if delta is not None:
                x = x + delta
            h = self.attention_norm(x)
            if self.use_canon:
                h = h + self.attn_canon(h, doc_ids)
        attn_out, v_first_out = self.attention(
            h,
            cos,
            sin,
            doc_ids,
            position_ids,
            varlen_ctx,
            v_first,
            sdpa_mask,
            vf_slot=vf_slot,
        )
        add = attn_out if fused and x.dtype == torch.float32 else None
        if add is None:
            x = x + attn_out

        if fused:
            m, x = zlm_kernels.NormCanon.apply(
                x, self.mlp_norm.weight, self.mlp_canon.weight, position_ids, self.mlp_norm.eps, add, True
            )
        else:
            m = self.mlp_norm(x)
            if self.use_canon:
                m = m + self.mlp_canon(m, doc_ids)
        # The next block can add the MLP output while reading the residual for RMSNorm.
        if defer_mlp_add and fused and x.dtype == torch.float32:
            return (x, self.mlp(m)), v_first_out
        return x + self.mlp(m), v_first_out


def _ce_loss_sum_chunk(h_chunk: Tensor, weight: Tensor, t_chunk: Tensor, ignore_index: int) -> Tensor:
    logits = F.linear(h_chunk, weight.to(h_chunk.dtype))
    return F.cross_entropy(logits.float(), t_chunk, ignore_index=ignore_index, reduction="sum")


def chunked_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    chunk_tokens: int = 4096,
    ignore_index: int = -100,
) -> Tensor:
    """Compute exact cross-entropy over chunked tokens without materializing full [B*T, V] logits."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    total_tokens = h_flat.shape[0]
    valid_count = (t_flat != ignore_index).sum().clamp(min=1).to(torch.float32)

    vocab = weight.shape[0]
    if (
        zlm_kernels is not None
        and h_flat.is_cuda
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and vocab > 0 and (vocab & (vocab - 1)) == 0
        and 0 < chunk_tokens < 2**31 // vocab
        # Keep at most 4 GiB of saved BF16 logits per loss, otherwise use the checkpoint path.
        and total_tokens * vocab <= 2**31
    ):
        eff_chunk = min(max(chunk_tokens, 16384), 2**30 // vocab) if total_tokens >= 16384 else chunk_tokens
        w_bf16 = _CachedCast.apply(weight) if weight.dtype == torch.float32 else weight.bfloat16()
        return zlm_kernels.ProjectedLoss.apply(
            h_flat.bfloat16(), w_bf16, t_flat.contiguous(), ignore_index, eff_chunk
        ) / valid_count

    if total_tokens <= chunk_tokens:
        return _ce_loss_sum_chunk(h_flat, weight, t_flat, ignore_index) / valid_count

    total_loss = h_flat.new_zeros((), dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and (h_flat.requires_grad or weight.requires_grad)
    for start in range(0, total_tokens, chunk_tokens):
        end = min(start + chunk_tokens, total_tokens)
        h_slice = h_flat[start:end]
        t_slice = t_flat[start:end]
        if use_ckpt:
            chunk_sum = checkpoint(
                _ce_loss_sum_chunk,
                h_slice,
                weight,
                t_slice,
                ignore_index,
                use_reentrant=False,
            )
        else:
            chunk_sum = _ce_loss_sum_chunk(h_slice, weight, t_slice, ignore_index)
        total_loss = total_loss + chunk_sum
    return total_loss / valid_count


def _should_use_flash_varlen(tensor: Tensor, *, need_sdpa_mask: bool = False) -> bool:
    """Return True when flash_attn_varlen_func will handle attention without a materialized mask."""
    if need_sdpa_mask or flash_attn_varlen_func is None or not tensor.is_cuda:
        return False
    if tensor.dtype in (torch.bfloat16, torch.float16):
        return True
    return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") in (
        torch.bfloat16,
        torch.float16,
    )


def _build_sdpa_doc_causal_mask(doc_ids: Tensor) -> Tensor:
    seqlen = doc_ids.shape[1]
    causal = torch.tril(torch.ones(seqlen, seqlen, device=doc_ids.device, dtype=torch.bool))
    same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
    return (same_doc & causal.unsqueeze(0)).unsqueeze(1)


class ZLMv2(nn.Module):
    """ZLM v2 decoder with tied embeddings, document packing, and optional MTP head."""

    def __init__(self, config: ModelV2Config = ModelV2Config(), *, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.config = config
        self.activation_checkpointing = False
        with torch.device("meta"):
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=torch.float32)
            self.layers = nn.ModuleList(DecoderBlockV2(config, idx) for idx in range(config.num_layers))
            self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.rope = RotaryEmbeddingV2(config)
            if config.mtp_k == 1:
                self.mtp_hidden_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
                self.mtp_embed_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
                self.mtp_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False, dtype=torch.float32)
                self.mtp_block = DecoderBlockV2(config, 0, allow_value_residual=False)
                self.mtp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        if torch.device(device).type != "meta":
            self.to_empty(device=device)
            self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        generator = torch.Generator(device=self.embed_tokens.weight.device).manual_seed(self.config.seed)
        residual_std = self.config.init_std / math.sqrt(2 * self.config.num_layers)
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                std = residual_std if name.endswith(("o_proj", "down_proj")) else self.config.init_std
                nn.init.normal_(module.weight, mean=0.0, std=std, generator=generator)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
            elif isinstance(module, CanonConv1d):
                nn.init.zeros_(module.weight)
        for param_name, param in self.named_parameters():
            if param_name.endswith("value_res_logit"):
                nn.init.zeros_(param)
        self.rope.set_phase(False)

    def compile_blocks(self) -> None:
        """Use JIT Triton kernels for the CUDA Canon path and Inductor for other blocks."""
        if self.embed_tokens.weight.is_cuda and zlm_kernels is not None and self.config.canon_layers:
            return
        for layer in self.layers:
            layer.compile(dynamic=False)
        self.norm.compile(dynamic=False)
        if self.config.mtp_k == 1:
            self.mtp_hidden_norm.compile(dynamic=False)
            self.mtp_embed_norm.compile(dynamic=False)
            self.mtp_proj.compile(dynamic=False)
            self.mtp_block.compile(dynamic=False)
            self.mtp_norm.compile(dynamic=False)

    def _run_backbone(
        self,
        input_ids: Tensor,
        *,
        need_sdpa_mask: bool = False,
        packing: tuple[Tensor, Tensor, _VarlenContext] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, _VarlenContext, Tensor]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Input IDs must have nonempty [batch, sequence] shape.")
        if input_ids.shape[1] > self.rope.active_context:
            raise ValueError("Sequence length exceeds active RoPE context.")

        if packing is None:
            doc_ids, position_ids, varlen_ctx = compute_doc_packing(input_ids, self.config.bos_token_id)
        else:
            doc_ids, position_ids, varlen_ctx = packing
        embeddings = self.embed_tokens(input_ids)
        hidden = embeddings
        use_flash = _should_use_flash_varlen(hidden, need_sdpa_mask=need_sdpa_mask)
        sdpa_mask = None if use_flash else _build_sdpa_doc_causal_mask(doc_ids)

        v_first: Tensor | None = None
        vf_slot: list[Tensor | None] | None = (
            [None]
            if (self.config.value_residual and not (self.activation_checkpointing and self.training) and self.config.num_layers > 1)
            else None
        )
        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                hidden, v_first = checkpoint(
                    layer,
                    hidden,
                    self.rope.cos,
                    self.rope.sin,
                    doc_ids,
                    position_ids,
                    varlen_ctx,
                    v_first,
                    sdpa_mask,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                hidden, v_first = layer(
                    hidden,
                    self.rope.cos,
                    self.rope.sin,
                    doc_ids,
                    position_ids,
                    varlen_ctx,
                    v_first,
                    sdpa_mask,
                    defer_mlp_add=layer is not self.layers[-1],
                    vf_slot=vf_slot,
                )
        return hidden, doc_ids, position_ids, varlen_ctx, embeddings

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        pre_norm, _, _, _, _ = self._run_backbone(input_ids)
        return self.norm(pre_norm)

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
        *,
        include_mtp: bool = True,
        chunk_tokens: int = 4096,
        loss_weights: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        if targets is not None:
            return self.compute_loss(
                input_ids,
                targets,
                include_mtp=include_mtp,
                chunk_tokens=chunk_tokens,
                loss_weights=loss_weights,
            )
        return F.linear(self.hidden_states(input_ids), self.embed_tokens.weight)

    def compute_loss(
        self,
        input_ids: Tensor,
        targets: Tensor,
        *,
        include_mtp: bool = True,
        chunk_tokens: int = 4096,
        loss_weights: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute document-masked main loss plus optional MTP k=1 auxiliary loss."""
        masked_targets = mask_cross_document_targets(targets, bos_token_id=self.config.bos_token_id)
        run_mtp = include_mtp and self.config.mtp_k == 1 and input_ids.shape[1] > 1
        if run_mtp:
            main_packing, mtp_packing = _compute_doc_packing_pair(input_ids, self.config.bos_token_id)
        else:
            main_packing, mtp_packing = None, None
        pre_norm, _, _, _, embeddings = self._run_backbone(input_ids, packing=main_packing)
        main_hidden = self.norm(pre_norm, for_projection=True)

        if run_mtp:
            mtp_targets = torch.where(
                masked_targets[:, :-1] == -100,
                -100,
                masked_targets[:, 1:],
            )
            h_prev = self.mtp_hidden_norm(pre_norm[:, :-1], for_projection=True)
            emb_next = self.mtp_embed_norm(embeddings[:, 1:], for_projection=True)
            if (
                zlm_kernels is not None
                and h_prev.is_cuda
                and h_prev.dtype == torch.bfloat16
                and emb_next.dtype == torch.bfloat16
            ):
                d_model = h_prev.shape[-1]
                w_mtp = _CachedCast.apply(self.mtp_proj.weight)
                mtp_in = torch.addmm(
                    F.linear(h_prev.reshape(-1, d_model), w_mtp[:, :d_model]),
                    emb_next.reshape(-1, d_model),
                    w_mtp[:, d_model:].T,
                ).view_as(h_prev)
            else:
                mtp_in = self.mtp_proj(torch.cat((h_prev, emb_next), dim=-1))

            mtp_doc_ids, mtp_pos_ids, mtp_varlen = mtp_packing
            use_flash = _should_use_flash_varlen(mtp_in)
            mtp_mask = None if use_flash else _build_sdpa_doc_causal_mask(mtp_doc_ids)
            mtp_out, _ = self.mtp_block(
                mtp_in,
                self.rope.cos,
                self.rope.sin,
                mtp_doc_ids,
                mtp_pos_ids,
                mtp_varlen,
                None,
                mtp_mask,
            )
            mtp_out = self.mtp_norm(mtp_out, for_projection=True)

            weight = self.embed_tokens.weight
            vocab = weight.shape[0]
            h_main_flat = main_hidden.reshape(-1, main_hidden.shape[-1])
            h_mtp_flat = mtp_out.reshape(-1, mtp_out.shape[-1])
            if (
                zlm_kernels is not None
                and h_main_flat.is_cuda
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and vocab > 0 and (vocab & (vocab - 1)) == 0
                and 0 < chunk_tokens < 2**31 // vocab
                and h_main_flat.shape[0] * vocab <= 2**31
            ):
                eff_chunk = min(max(chunk_tokens, 16384), 2**30 // vocab) if h_main_flat.shape[0] >= 16384 else chunk_tokens
                t_main_flat = masked_targets.reshape(-1).contiguous()
                t_mtp_flat = mtp_targets.reshape(-1).contiguous()
                valid_main = (t_main_flat != -100).sum().clamp(min=1).to(torch.float32)
                valid_mtp = (t_mtp_flat != -100).sum().clamp(min=1).to(torch.float32)
                direct_embed = weight if (weight.dtype == torch.float32 and zlm_kernels.can_direct_accum_grad()) else None
                if direct_embed is not None:
                    w_bf16 = zlm_kernels.get_cached_bf16(weight)
                else:
                    w_bf16 = _CachedCast.apply(weight) if weight.dtype == torch.float32 else weight.bfloat16()
                main_sum, mtp_sum = zlm_kernels.ProjectedLossPair.apply(
                    h_main_flat.bfloat16(),
                    h_mtp_flat.bfloat16(),
                    w_bf16,
                    t_main_flat,
                    t_mtp_flat,
                    -100,
                    eff_chunk,
                    direct_embed,
                )
                main_loss = main_sum / valid_main
                mtp_loss = mtp_sum / valid_mtp
            else:
                main_loss = chunked_cross_entropy(
                    main_hidden,
                    weight,
                    masked_targets,
                    chunk_tokens=chunk_tokens,
                )
                mtp_loss = chunked_cross_entropy(
                    mtp_out,
                    weight,
                    mtp_targets,
                    chunk_tokens=chunk_tokens,
                )
            total_loss = main_loss + self.config.mtp_loss_weight * mtp_loss
        else:
            main_loss = chunked_cross_entropy(
                main_hidden,
                self.embed_tokens.weight,
                masked_targets,
                chunk_tokens=chunk_tokens,
            )
            total_loss = main_loss
            mtp_loss = main_loss.new_zeros(())

        if loss_weights is not None:
            total_loss = main_loss * loss_weights[0] + self.config.mtp_loss_weight * mtp_loss * loss_weights[1]
        return total_loss, {"main_loss": main_loss.detach(), "mtp_loss": mtp_loss.detach()}

    def param_counts(self) -> dict[str, int]:
        """Return parameter counts broken down into total, embed, non_embed, and mtp."""
        total = sum(p.numel() for p in self.parameters())
        embed = self.embed_tokens.weight.numel()
        mtp = 0
        if self.config.mtp_k == 1:
            mtp = sum(
                p.numel()
                for name, p in self.named_parameters()
                if name.startswith("mtp_")
            )
        return {
            "total": total,
            "embed": embed,
            "non_embed": total - embed,
            "mtp": mtp,
        }


def _zeropower_via_newtonschulz(
    grad: Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> Tensor:
    if ns_steps >= 100:
        raise ValueError("ns_steps must be < 100 for computational efficiency")
    if grad.ndim != 2:
        raise ValueError("Input tensor gradient must be a 2D matrix")
    if len(ns_coefficients) != 3:
        raise ValueError("ns_coefficients must have exactly 3 values")
    a, b, c = ns_coefficients
    ortho_grad = grad.bfloat16()
    transposed = grad.size(0) > grad.size(1)
    if transposed:
        ortho_grad = ortho_grad.T
    ortho_grad = ortho_grad / ortho_grad.norm().clamp(min=eps)
    use_symmetry = (
        zlm_kernels is not None and grad.is_cuda
        and ortho_grad.size(0) % 64 == 0 and ortho_grad.size(1) % 32 == 0
    )
    for _ in range(ns_steps):
        if use_symmetry:
            gram = zlm_kernels.symmetric_gram(ortho_grad)
            # G is symmetric, so G @ G.T gives the same polynomial as G @ G.
            gram_update = zlm_kernels.symmetric_gram(gram, alpha=c, beta=b)
        else:
            gram = ortho_grad @ ortho_grad.T
            gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)
    return ortho_grad.T if transposed else ortho_grad


def _muon_adjust_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    a, b = param_shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1.0, a / b))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(a, b))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(a / b)
    else:
        ratio = 1.0
    return lr * ratio


class MuonOptimizer(torch.optim.Optimizer):
    """Exact pure-PyTorch Muon optimizer matching torch.optim.Muon for PyTorch < 2.9."""

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Learning rate must be >= 0, got {lr}")
        if momentum < 0.0:
            raise ValueError(f"Momentum must be >= 0, got {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Weight decay must be >= 0, got {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in ("original", "match_rms_adamw", "spectral_unclamped"):
            raise ValueError(f"Unsupported adjust_lr_fn: {adjust_lr_fn}")

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"Muon only supports 2D parameters, got shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure: Any = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coefficients = tuple(group["ns_coefficients"])
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            adjust_lr_fn = group["adjust_lr_fn"]

            batched: dict[tuple[int, int, torch.device], list[tuple[Tensor, Tensor, Tensor, bool, float]]] = {}
            decay = 1.0 - lr * weight_decay
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.ndim != 2:
                    raise ValueError("Param gradient must be a 2D matrix")
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                buf = state["momentum_buffer"]
                m, n = param.shape
                r, c = (n, m) if m > n else (m, n)
                adjusted_lr = _muon_adjust_lr(lr, adjust_lr_fn, param.shape)
                if (
                    zlm_kernels is not None and grad.is_cuda and param.is_cuda
                    and grad.dtype == torch.float32 and param.dtype == torch.float32
                    and grad.is_contiguous() and buf.is_contiguous() and param.is_contiguous()
                    and nesterov and 0.5 <= momentum <= 1.0
                    and r % 64 == 0 and c % 64 == 0
                ):
                    batched.setdefault((r, c, param.device), []).append((param, grad, buf, m > n, adjusted_lr))
                    continue

                if (
                    zlm_kernels is not None and grad.is_cuda and grad.dtype == torch.float32
                    and grad.is_contiguous() and buf.is_contiguous() and grad.numel() % 1024 == 0
                    and nesterov and 0.5 <= momentum <= 1.0
                ):
                    update = zlm_kernels.prepare_muon(grad, buf, momentum)
                else:
                    buf.lerp_(grad, 1.0 - momentum)
                    update = grad.lerp(buf, momentum) if nesterov else buf
                ortho = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)
                if (
                    zlm_kernels is not None and param.is_cuda and param.dtype == torch.float32
                    and param.is_contiguous() and (ortho.is_contiguous() or ortho.T.is_contiguous())
                    and m % 32 == 0 and n % 64 == 0
                ):
                    zlm_kernels.decay_add_(param, ortho, decay, -adjusted_lr)
                    torch.autograd.graph.increment_version(param)
                else:
                    param.mul_(decay)
                    param.add_(ortho.to(param.dtype), alpha=-adjusted_lr)

            if batched:
                a_coef, b_coef, c_coef = ns_coefficients
                for (r, c, device), items in batched.items():
                    max_chunk = max(1, 400_000_000 // (r * c))
                    for start in range(0, len(items), max_chunk):
                        chunk = items[start : start + max_chunk]
                        bsz = len(chunk)
                        x = torch.empty((bsz, r, c), device=device, dtype=torch.bfloat16)
                        for idx, (_, grad, buf, transposed, _) in enumerate(chunk):
                            zlm_kernels.prepare_muon(grad, buf, momentum, out=x[idx], transpose=transposed)
                        norms = torch.linalg.vector_norm(x.flatten(1), dim=1, dtype=torch.float32).clamp_(min=eps)
                        x.div_(norms.to(torch.bfloat16)[:, None, None])
                        gram = torch.empty((bsz, r, r), device=device, dtype=torch.bfloat16)
                        gram_update = torch.empty((bsz, r, r), device=device, dtype=torch.bfloat16)
                        x_next = torch.empty_like(x)
                        for _ in range(ns_steps):
                            zlm_kernels.batched_symmetric_gram(x, out=gram)
                            zlm_kernels.batched_symmetric_gram(gram, out=gram_update, alpha=c_coef, beta=b_coef)
                            torch.baddbmm(x, gram_update, x, beta=a_coef, out=x_next)
                            x, x_next = x_next, x
                        for idx, (param, _, _, transposed, adjusted_lr) in enumerate(chunk):
                            ortho = x[idx].T if transposed else x[idx]
                            zlm_kernels.decay_add_(param, ortho, decay, -adjusted_lr)
                            torch.autograd.graph.increment_version(param)
        return loss


def build_optimizers_v2(
    model: nn.Module,
    *,
    muon_lr: float,
    adamw_lr: float,
    muon_weight_decay: float = 0.1,
    adamw_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
    muon_eps: float = 1e-7,
    muon_adjust_lr_fn: str = "match_rms_adamw",
    adamw_betas: tuple[float, float] = (0.9, 0.95),
    adamw_eps: float = 1e-8,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Partition parameters cleanly into Muon (2D Linear weights) and AdamW (embeddings, norms, scalars, Canon)."""
    raw = model.module if hasattr(model, "module") else model
    matrices = [module.weight for module in raw.modules() if isinstance(module, nn.Linear)]
    matrix_ids = {id(param) for param in matrices}
    other = [param for param in raw.parameters() if id(param) not in matrix_ids]

    muon_cls = getattr(torch.optim, "Muon", MuonOptimizer)
    muon = muon_cls(
        matrices,
        lr=muon_lr,
        weight_decay=muon_weight_decay,
        momentum=muon_momentum,
        nesterov=muon_nesterov,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        eps=muon_eps,
        ns_steps=muon_ns_steps,
        adjust_lr_fn=muon_adjust_lr_fn,
    )
    adamw = torch.optim.AdamW(
        other,
        lr=adamw_lr,
        betas=adamw_betas,
        eps=adamw_eps,
        weight_decay=adamw_weight_decay,
        fused=raw.embed_tokens.weight.is_cuda,
    )

    # Fused CUDA optimizers (e.g. AdamW(fused=True)) do not bump param._version,
    # which would freeze version-keyed BF16 cast caches (_CachedCast / get_cached_bf16).
    def _bump_param_versions(optimizer: torch.optim.Optimizer, *_args: Any, **_kwargs: Any) -> None:
        for group in optimizer.param_groups:
            for param in group["params"]:
                torch.autograd.graph.increment_version(param)

    adamw.register_step_post_hook(_bump_param_versions)
    muon.register_step_post_hook(_bump_param_versions)
    return muon, adamw
