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


class RMSNorm(nn.Module):
    """Float32 RMS normalization with learnable weight."""

    def __init__(self, dimension: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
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
    ) -> tuple[Tensor, Tensor]:
        batch, seqlen, _ = x.shape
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
            gate = torch.sigmoid(self.gate_proj(x).view(batch, seqlen, self.num_heads, self.head_dim))
            attended = attended * gate

        return self.o_proj(attended.reshape(batch, seqlen, -1)), v_first_out


class ReLUSquaredMLP(nn.Module):
    """Plain ReLU^2 feed-forward network (up -> ReLU^2 -> down, bias=False)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.float32)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.float32)

    def forward(self, x: Tensor) -> Tensor:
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
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        doc_ids: Tensor,
        position_ids: Tensor,
        varlen_ctx: _VarlenContext,
        v_first: Tensor | None,
        sdpa_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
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
        )
        x = x + attn_out

        m = self.mlp_norm(x)
        if self.use_canon:
            m = m + self.mlp_canon(m, doc_ids)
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
        """Compile transformer blocks, norms, and optional MTP projections with static tensor shapes."""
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
    ) -> tuple[Tensor, Tensor, Tensor, _VarlenContext]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Input IDs must have nonempty [batch, sequence] shape.")
        if input_ids.shape[1] > self.rope.active_context:
            raise ValueError("Sequence length exceeds active RoPE context.")

        doc_ids, position_ids, varlen_ctx = compute_doc_packing(input_ids, self.config.bos_token_id)
        hidden = self.embed_tokens(input_ids)
        use_flash = (
            not need_sdpa_mask
            and flash_attn_varlen_func is not None
            and hidden.is_cuda
            and hidden.dtype in (torch.bfloat16, torch.float16)
        )
        sdpa_mask = None if use_flash else _build_sdpa_doc_causal_mask(doc_ids)

        v_first: Tensor | None = None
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
                )
        return hidden, doc_ids, position_ids, varlen_ctx

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        pre_norm, _, _, _ = self._run_backbone(input_ids)
        return self.norm(pre_norm)

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
        *,
        include_mtp: bool = True,
        chunk_tokens: int = 4096,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        if targets is not None:
            return self.compute_loss(
                input_ids,
                targets,
                include_mtp=include_mtp,
                chunk_tokens=chunk_tokens,
            )
        return F.linear(self.hidden_states(input_ids), self.embed_tokens.weight)

    def compute_loss(
        self,
        input_ids: Tensor,
        targets: Tensor,
        *,
        include_mtp: bool = True,
        chunk_tokens: int = 4096,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute document-masked main loss plus optional MTP k=1 auxiliary loss."""
        masked_targets = mask_cross_document_targets(targets, bos_token_id=self.config.bos_token_id)
        pre_norm, _, _, _ = self._run_backbone(input_ids)
        main_hidden = self.norm(pre_norm)
        main_loss = chunked_cross_entropy(
            main_hidden,
            self.embed_tokens.weight,
            masked_targets,
            chunk_tokens=chunk_tokens,
        )

        total_loss = main_loss
        mtp_loss = main_loss.new_zeros(())
        if include_mtp and self.config.mtp_k == 1 and input_ids.shape[1] > 1:
            mtp_targets = torch.where(
                masked_targets[:, :-1] == -100,
                -100,
                masked_targets[:, 1:],
            )
            h_prev = self.mtp_hidden_norm(pre_norm[:, :-1])
            emb_next = self.mtp_embed_norm(self.embed_tokens(input_ids[:, 1:]))
            mtp_in = self.mtp_proj(torch.cat((h_prev, emb_next), dim=-1))

            mtp_doc_ids, mtp_pos_ids, mtp_varlen = compute_doc_packing(
                input_ids[:, 1:],
                self.config.bos_token_id,
            )
            use_flash = (
                flash_attn_varlen_func is not None
                and mtp_in.is_cuda
                and mtp_in.dtype in (torch.bfloat16, torch.float16)
            )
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
            mtp_out = self.mtp_norm(mtp_out)
            mtp_loss = chunked_cross_entropy(
                mtp_out,
                self.embed_tokens.weight,
                mtp_targets,
                chunk_tokens=chunk_tokens,
            )
            total_loss = main_loss + self.config.mtp_loss_weight * mtp_loss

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
    for _ in range(ns_steps):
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
                buf.lerp_(grad, 1.0 - momentum)
                update = grad.lerp(buf, momentum) if nesterov else buf
                ortho = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)
                adjusted_lr = _muon_adjust_lr(lr, adjust_lr_fn, param.shape)
                param.mul_(1.0 - lr * weight_decay)
                param.add_(ortho.to(param.dtype), alpha=-adjusted_lr)
        return loss


def build_optimizers_v2(
    model: nn.Module,
    *,
    muon_lr: float,
    adamw_lr: float,
    muon_weight_decay: float = 0.1,
    adamw_weight_decay: float = 0.0,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Partition parameters cleanly into Muon (2D Linear weights) and AdamW (embeddings, norms, scalars)."""
    raw = model.module if hasattr(model, "module") else model
    matrices = [module.weight for module in raw.modules() if isinstance(module, nn.Linear)]
    matrix_ids = {id(param) for param in matrices}
    other = [param for param in raw.parameters() if id(param) not in matrix_ids]

    muon_cls = getattr(torch.optim, "Muon", MuonOptimizer)
    muon = muon_cls(
        matrices,
        lr=muon_lr,
        weight_decay=muon_weight_decay,
        momentum=0.95,
        nesterov=True,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        eps=1e-7,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )
    adamw = torch.optim.AdamW(
        other,
        lr=adamw_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=adamw_weight_decay,
        fused=raw.embed_tokens.weight.is_cuda,
    )
    return muon, adamw
