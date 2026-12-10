"""Shared label taxonomy, 512-token excerpting, 4-head ReLU^2 student, and L-BFGS calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from scipy.stats import spearmanr
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

QUALITY_LEVELS: tuple[str, ...] = (
    "Unusable, garbled, spam, or incoherent text",
    "Very low quality, repetitive, clickbait, or fragmented web filler",
    "Basic, shallow, or loosely structured everyday, news, or listing text",
    "Clear, well-written, coherent Turkish text with moderate informational value",
    "High-quality, informative, well-structured educational, technical, analytical, or literary prose",
    "Exceptional, authoritative, deeply reasoned academic, reference, textbook, or expert writing",
)

NSFW_INSTRUCTIONS = "Explicit adult/escort, illegal gambling/betting, or adult spam?"
NSFW_CRITERIA: dict[str, str] = {"true": "yes", "false": "no"}

GENRE_CRITERIA: dict[str, str] = {
    "news": "journalistic report",
    "academic": "research paper",
    "reference": "encyclopedic facts",
    "how_to": "tutorial, recipe, guide",
    "dialogue": "forum, chat, interview",
    "literary": "fiction, poetry, drama",
    "opinion": "essay, editorial, review",
    "commercial": "ad or product listing",
    "official_legal": "law, gazette, ruling",
    "other_unclear": "other or unclear",
}
GENRE_LABELS: tuple[str, ...] = tuple(GENRE_CRITERIA.keys())

TOPIC_CRITERIA: dict[str, str] = {
    "science": "natural sciences",
    "mathematics": "proofs, calculations, stats",
    "technology": "hardware, engineering, digital",
    "programming": "software, code, algorithms",
    "health": "medicine, nutrition, wellness",
    "economy_business": "finance, markets, companies",
    "law": "statutes, courts, legal",
    "politics_society": "government, elections, society",
    "history_geography": "historical events, places",
    "culture_arts": "art, literature, music, cinema",
    "sports": "athletics, competitions",
    "religion_philosophy": "theology, beliefs, ethics",
    "daily_life": "everyday, home, lifestyle",
    "education": "schooling, exams, study",
    "other_unclear": "other or unclear",
}
TOPIC_LABELS: tuple[str, ...] = tuple(TOPIC_CRITERIA.keys())

HEAD_NAMES: tuple[str, ...] = ("quality", "nsfw", "genre", "topic")
LAYER_INDEX_RE = re.compile(r"\blayers\.(\d+)\.")


def build_elephant_questions() -> dict[str, dict[str, Any]]:
    """Return the 4 System One questions asked for every teacher-sampled document."""
    return {
        "quality": {
            "type": "score",
            "instructions": (
                "Rate the pretraining quality, coherence, and informational depth "
                "of this Turkish document excerpt."
            ),
            "criteria": list(QUALITY_LEVELS),
        },
        "nsfw": {
            "type": "noul",
            "instructions": NSFW_INSTRUCTIONS,
            "criteria": dict(NSFW_CRITERIA),
        },
        "genre": {
            "type": "choice",
            "instructions": "Dominant text genre:",
            "criteria": dict(GENRE_CRITERIA),
        },
        "topic": {
            "type": "choice",
            "instructions": "Dominant subject:",
            "criteria": dict(TOPIC_CRITERIA),
        },
    }


def _head_mid_tail_spans(total_len: int, max_tokens: int) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    head_len = max_tokens // 3
    mid_len = max_tokens // 3
    tail_len = max_tokens - head_len - mid_len
    mid_start = (total_len - mid_len) // 2
    return (
        (0, head_len),
        (mid_start, mid_start + mid_len),
        (total_len - tail_len, total_len),
    )


def slice_head_mid_tail(token_ids: Sequence[int], max_tokens: int) -> list[int]:
    """Keep token_ids intact up to max_tokens, otherwise concatenate head/middle/tail thirds."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    n = len(token_ids)
    if n <= max_tokens:
        return list(token_ids)
    (h0, h1), (m0, m1), (t0, t1) = _head_mid_tail_spans(n, max_tokens)
    return list(token_ids[h0:h1]) + list(token_ids[m0:m1]) + list(token_ids[t0:t1])


def extract_excerpt_text(text: str, tokenizer: Any, max_tokens: int = 512) -> str:
    """Slice long documents into a head+middle+tail text excerpt capped at max_tokens."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    (h0, h1), (m0, m1), (t0, t1) = _head_mid_tail_spans(len(ids), max_tokens)
    segments = (
        tokenizer.decode(ids[h0:h1], skip_special_tokens=True),
        tokenizer.decode(ids[m0:m1], skip_special_tokens=True),
        tokenizer.decode(ids[t0:t1], skip_special_tokens=True),
    )
    return " ... ".join(seg.strip() for seg in segments if seg.strip())


def encode_modernbert_excerpt(text: str, tokenizer: Any, max_tokens: int = 512) -> list[int]:
    """Encode text into ModernBERT [CLS] + head/middle/tail + [SEP] token ids <= max_tokens."""
    if max_tokens < 3:
        raise ValueError(f"max_tokens must be >= 3 for [CLS]/[SEP], got {max_tokens}")
    ids = tokenizer.encode(text, add_special_tokens=False)
    body = slice_head_mid_tail(ids, max_tokens - 2)
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("ModernBERT tokenizer must define CLS/BOS and SEP/EOS token ids")
    return [int(cls_id)] + [int(tok) for tok in body] + [int(sep_id)]


def extract_excerpt_texts_with_lengths(
    texts: Sequence[str],
    tokenizer: Any,
    max_tokens: int = 512,
) -> tuple[list[str], list[int]]:
    """Batch-slice long documents into <=max_tokens excerpts and return sort lengths."""
    if not texts:
        return [], []
    encoded = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    excerpts = list(texts)
    lengths = [len(ids) for ids in encoded]
    long_indices: list[int] = []
    slice_ids: list[list[int]] = []
    for idx, ids in enumerate(encoded):
        if len(ids) > max_tokens:
            (h0, h1), (m0, m1), (t0, t1) = _head_mid_tail_spans(len(ids), max_tokens)
            long_indices.append(idx)
            slice_ids.extend((ids[h0:h1], ids[m0:m1], ids[t0:t1]))
    if slice_ids:
        decoded = (
            tokenizer.batch_decode(slice_ids, skip_special_tokens=True)
            if hasattr(tokenizer, "batch_decode")
            else [tokenizer.decode(seg, skip_special_tokens=True) for seg in slice_ids]
        )
        for pos, idx in enumerate(long_indices):
            segments = decoded[pos * 3 : pos * 3 + 3]
            excerpts[idx] = " ... ".join(seg.strip() for seg in segments if seg.strip())
            lengths[idx] = max_tokens
    return excerpts, lengths


def extract_excerpt_texts_batch(texts: Sequence[str], tokenizer: Any, max_tokens: int = 512) -> list[str]:
    """Batch-slice long documents into head+middle+tail text excerpts capped at max_tokens."""
    excerpts, _ = extract_excerpt_texts_with_lengths(texts, tokenizer, max_tokens=max_tokens)
    return excerpts


def encode_modernbert_excerpts_batch(texts: Sequence[str], tokenizer: Any, max_tokens: int = 512) -> list[list[int]]:
    """Batch-encode texts into ModernBERT [CLS] + head/middle/tail + [SEP] token ids <= max_tokens."""
    if max_tokens < 3:
        raise ValueError(f"max_tokens must be >= 3 for [CLS]/[SEP], got {max_tokens}")
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("ModernBERT tokenizer must define CLS/BOS and SEP/EOS token ids")
    if not texts:
        return []
    encoded = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    cls_tok = int(cls_id)
    sep_tok = int(sep_id)
    body_budget = max_tokens - 2
    return [[cls_tok, *slice_head_mid_tail(ids, body_budget), sep_tok] for ids in encoded]


class ReLUSquaredHead(nn.Module):
    """LayerNorm -> Linear -> ReLU^2 -> Dropout -> Linear classification head."""

    def __init__(
        self,
        hidden_size: int,
        mlp_dim: int = 512,
        num_outputs: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc_in = nn.Linear(hidden_size, mlp_dim)
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(mlp_dim, num_outputs)

    def forward(self, pooled: Tensor) -> Tensor:
        x = self.norm(pooled)
        x = F.relu(self.fc_in(x)).square()
        return self.fc_out(self.drop(x))


class MultiHeadModernBert(nn.Module):
    """Shared ModernBERT encoder with masked mean pooling and 4 ReLU^2 heads."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        head_hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.head_hidden_dim = head_hidden_dim
        self.dropout = dropout
        self.quality_head = ReLUSquaredHead(hidden_size, head_hidden_dim, len(QUALITY_LEVELS), dropout)
        self.nsfw_head = ReLUSquaredHead(hidden_size, head_hidden_dim, 1, dropout)
        self.genre_head = ReLUSquaredHead(hidden_size, head_hidden_dim, len(GENRE_LABELS), dropout)
        self.topic_head = ReLUSquaredHead(hidden_size, head_hidden_dim, len(TOPIC_LABELS), dropout)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        last_hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(torch.float32)
        pooled = (last_hidden.to(torch.float32) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = pooled.to(self.quality_head.norm.weight.dtype)
        return (
            self.quality_head(pooled),
            self.nsfw_head(pooled),
            self.genre_head(pooled),
            self.topic_head(pooled),
        )


def _strip_ddp_prefix(name: str) -> str:
    return name[7:] if name.startswith("module.") else name


def _backbone_lr_scale(clean_name: str, num_layers: int, llrd: float) -> float:
    match = LAYER_INDEX_RE.search(clean_name)
    if match is not None:
        layer_idx = int(match.group(1))
        exponent = max(0, num_layers - 1 - layer_idx)
        return llrd ** exponent
    if "final_norm" in clean_name:
        return 1.0
    return llrd ** num_layers


def build_head_param_groups(
    model: nn.Module,
    head_lr: float,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build optimizer parameter groups for the 4 trainable heads only."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        clean = _strip_ddp_prefix(name)
        if clean.startswith("backbone."):
            continue
        if param.ndim < 2 or clean.endswith(".bias") or "norm" in clean:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "lr": head_lr, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": head_lr, "weight_decay": 0.0})
    return groups


def build_llrd_param_groups(
    model: nn.Module,
    top_lr: float,
    head_lr: float,
    llrd: float = 0.95,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build layer-wise LR decay parameter groups across backbone layers and 4 heads."""
    raw_model = model.module if hasattr(model, "module") else model
    num_layers = int(raw_model.backbone.config.num_hidden_layers)
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        clean = _strip_ddp_prefix(name)
        is_no_decay = param.ndim < 2 or clean.endswith(".bias") or "norm" in clean
        wd = 0.0 if is_no_decay else weight_decay
        if clean.startswith("backbone."):
            lr = top_lr * _backbone_lr_scale(clean, num_layers, llrd)
        else:
            lr = head_lr
        buckets.setdefault((lr, wd), []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(buckets.items(), key=lambda item: (item[0][0], item[0][1]))
    ]


@dataclass(frozen=True)
class HeadCalibration:
    quality_temp: float = 1.0
    nsfw_scale: float = 1.0
    nsfw_bias: float = 0.0
    genre_temp: float = 1.0
    topic_temp: float = 1.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HeadCalibration":
        return cls(
            quality_temp=float(payload["quality_temp"]),
            nsfw_scale=float(payload["nsfw_scale"]),
            nsfw_bias=float(payload["nsfw_bias"]),
            genre_temp=float(payload["genre_temp"]),
            topic_temp=float(payload["topic_temp"]),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HeadCalibration":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def apply_numpy(self, logits_by_head: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Convert raw float logits into calibrated probabilities in numpy."""
        nsfw_raw = np.asarray(logits_by_head["nsfw"], dtype=np.float64).reshape(-1)
        return {
            "quality": softmax(logits_by_head["quality"].astype(np.float64) / self.quality_temp, axis=-1),
            "nsfw": expit(self.nsfw_scale * nsfw_raw + self.nsfw_bias),
            "genre": softmax(logits_by_head["genre"].astype(np.float64) / self.genre_temp, axis=-1),
            "topic": softmax(logits_by_head["topic"].astype(np.float64) / self.topic_temp, axis=-1),
        }

    def apply_torch(
        self,
        quality_logits: Tensor,
        nsfw_logits: Tensor,
        genre_logits: Tensor,
        topic_logits: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Convert raw model logits into calibrated probabilities on device."""
        return (
            torch.softmax(quality_logits.float() / self.quality_temp, dim=-1),
            torch.sigmoid(nsfw_logits.squeeze(-1).float() * self.nsfw_scale + self.nsfw_bias),
            torch.softmax(genre_logits.float() / self.genre_temp, dim=-1),
            torch.softmax(topic_logits.float() / self.topic_temp, dim=-1),
        )


def _fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    logits_f64 = np.asarray(logits, dtype=np.float64)
    targets_f64 = np.asarray(targets, dtype=np.float64)

    def objective(params: np.ndarray) -> float:
        temp = float(params[0])
        lsm = log_softmax(logits_f64 / temp, axis=-1)
        return float(-np.mean(np.sum(targets_f64 * lsm, axis=-1)))

    res = minimize(objective, x0=np.array([1.0]), method="L-BFGS-B", bounds=[(0.1, 10.0)])
    return float(res.x[0])


def _fit_platt_binary(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    logits_f64 = np.asarray(logits, dtype=np.float64).reshape(-1)
    targets_f64 = np.asarray(targets, dtype=np.float64).reshape(-1)

    def objective(params: np.ndarray) -> float:
        scale, bias = float(params[0]), float(params[1])
        z = scale * logits_f64 + bias
        bce = np.maximum(z, 0.0) - z * targets_f64 + np.log1p(np.exp(-np.abs(z)))
        return float(np.mean(bce))

    res = minimize(
        objective,
        x0=np.array([1.0, 0.0]),
        method="L-BFGS-B",
        bounds=[(0.1, 10.0), (-5.0, 5.0)],
    )
    return float(res.x[0]), float(res.x[1])


def fit_calibration(
    logits_by_head: dict[str, np.ndarray],
    targets_by_head: dict[str, np.ndarray],
) -> HeadCalibration:
    """Fit post-hoc temperature scaling (multiclass) and Platt scaling (binary) via L-BFGS-B."""
    nsfw_scale, nsfw_bias = _fit_platt_binary(logits_by_head["nsfw"], targets_by_head["nsfw"])
    return HeadCalibration(
        quality_temp=_fit_temperature(logits_by_head["quality"], targets_by_head["quality"]),
        nsfw_scale=nsfw_scale,
        nsfw_bias=nsfw_bias,
        genre_temp=_fit_temperature(logits_by_head["genre"], targets_by_head["genre"]),
        topic_temp=_fit_temperature(logits_by_head["topic"], targets_by_head["topic"]),
    )


def _multiclass_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    acc = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(conf)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        in_bin = (conf >= lo) & (conf <= hi) if idx == 0 else (conf > lo) & (conf <= hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / total) * abs(float(np.mean(acc[in_bin])) - float(np.mean(conf[in_bin])))
    return float(ece)


def _binary_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(probs)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        in_bin = (probs >= lo) & (probs <= hi) if idx == 0 else (probs > lo) & (probs <= hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / total) * abs(float(np.mean(labels[in_bin])) - float(np.mean(probs[in_bin])))
    return float(ece)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        if np.any(y_true == c) or np.any(y_pred == c):
            f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def evaluate_predictions(
    probs_by_head: dict[str, np.ndarray],
    targets_by_head: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute calibration (ECE, Brier, soft KL) and task metrics for all 4 heads."""
    eps = 1e-7
    metrics: dict[str, dict[str, float]] = {}

    for head in ("quality", "genre", "topic"):
        p = np.clip(np.asarray(probs_by_head[head], dtype=np.float64), eps, 1.0)
        p = p / np.sum(p, axis=-1, keepdims=True)
        t = np.asarray(targets_by_head[head], dtype=np.float64)
        t_clip = np.clip(t, eps, 1.0)
        t_clip = t_clip / np.sum(t_clip, axis=-1, keepdims=True)
        kl = float(np.mean(np.sum(t_clip * (np.log(t_clip) - np.log(p)), axis=-1)))
        brier = float(np.mean(np.sum((p - t) ** 2, axis=-1)))
        y_true = np.argmax(t, axis=-1)
        y_pred = np.argmax(p, axis=-1)
        acc = float(np.mean(y_true == y_pred))
        head_metrics: dict[str, float] = {
            "kl": kl,
            "brier": brier,
            "ece": _multiclass_ece(p, y_true),
            "top1_acc": acc,
            "macro_f1": _macro_f1(y_true, y_pred, p.shape[1]),
        }
        if head == "quality":
            scores = np.arange(len(QUALITY_LEVELS), dtype=np.float64)
            pred_score = p @ scores
            true_score = t @ scores
            rho = spearmanr(true_score, pred_score).statistic
            head_metrics["mae"] = float(np.mean(np.abs(pred_score - true_score)))
            head_metrics["spearman"] = 0.0 if np.isnan(rho) else float(rho)
        metrics[head] = head_metrics

    np_prob = np.clip(np.asarray(probs_by_head["nsfw"], dtype=np.float64).reshape(-1), eps, 1.0 - eps)
    nt_raw = np.asarray(targets_by_head["nsfw"], dtype=np.float64).reshape(-1)
    nt_clip = np.clip(nt_raw, eps, 1.0 - eps)
    nsfw_kl = float(
        np.mean(
            nt_clip * (np.log(nt_clip) - np.log(np_prob))
            + (1.0 - nt_clip) * (np.log(1.0 - nt_clip) - np.log(1.0 - np_prob))
        )
    )
    y_true_bin = (nt_raw >= 0.5).astype(np.int64)
    y_pred_bin = (np_prob >= 0.5).astype(np.int64)
    tp = float(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    fp = float(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = float(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    f1_pos = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0.0 else 0.0
    metrics["nsfw"] = {
        "kl": nsfw_kl,
        "brier": float(np.mean((np_prob - nt_raw) ** 2)),
        "ece": _binary_ece(np_prob, y_true_bin.astype(np.float64)),
        "acc": float(np.mean(y_true_bin == y_pred_bin)),
        "positive_f1": float(f1_pos),
    }
    return metrics
