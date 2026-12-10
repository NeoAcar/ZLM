"""Export and publish the calibrated 4-head ModernBERT-TR student as an AutoModel HF repo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any, Sequence

from huggingface_hub import HfApi, snapshot_download
import torch
from transformers import AutoModel, AutoTokenizer, ModernBertConfig, ModernBertModel

if __package__:
    from .label_common import (
        GENRE_LABELS,
        HeadCalibration,
        MultiHeadModernBert,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        encode_modernbert_excerpts_batch,
    )
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label_common import (
        GENRE_LABELS,
        HeadCalibration,
        MultiHeadModernBert,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        encode_modernbert_excerpts_batch,
    )

DEFAULT_DATASET_REPO = "137N/zlm-corpus"
DEFAULT_SOURCE_PREFIX = "student_model"
DEFAULT_MODEL_REPO = "137N/modernbert-tr-corpus-scorer"
CONFIG_MODULE_NAME = "configuration_modernbert_tr_corpus_scorer.py"
MODELING_MODULE_NAME = "modeling_modernbert_tr_corpus_scorer.py"

CONFIG_MODULE_SOURCE = '''"""Configuration class for ModernBertCorpusScorer."""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig


DEFAULT_QUALITY_LEVELS: list[str] = [
    "Unusable, garbled, spam, or incoherent text",
    "Very low quality, repetitive, clickbait, or fragmented web filler",
    "Basic, shallow, or loosely structured everyday, news, or listing text",
    "Clear, well-written, coherent Turkish text with moderate informational value",
    "High-quality, informative, well-structured educational, technical, analytical, or literary prose",
    "Exceptional, authoritative, deeply reasoned academic, reference, textbook, or expert writing",
]

DEFAULT_GENRE_LABELS: list[str] = [
    "news",
    "academic",
    "reference",
    "how_to",
    "dialogue",
    "literary",
    "opinion",
    "commercial",
    "official_legal",
    "other_unclear",
]

DEFAULT_TOPIC_LABELS: list[str] = [
    "science",
    "mathematics",
    "technology",
    "programming",
    "health",
    "economy_business",
    "law",
    "politics_society",
    "history_geography",
    "culture_arts",
    "sports",
    "religion_philosophy",
    "daily_life",
    "education",
    "other_unclear",
]


class ModernBertCorpusScorerConfig(PretrainedConfig):
    """Configuration for the calibrated 4-head ModernBERT-TR pretraining corpus scorer."""

    model_type = "modernbert_tr_corpus_scorer"

    def __init__(
        self,
        backbone_config: dict[str, Any] | None = None,
        head_hidden_dim: int = 512,
        dropout: float = 0.1,
        max_tokens: int = 512,
        quality_levels: list[str] | None = None,
        genre_labels: list[str] | None = None,
        topic_labels: list[str] | None = None,
        calibration: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.backbone_config = dict(backbone_config or {})
        self.head_hidden_dim = int(head_hidden_dim)
        self.dropout = float(dropout)
        self.max_tokens = int(max_tokens)
        self.quality_levels = list(quality_levels or DEFAULT_QUALITY_LEVELS)
        self.genre_labels = list(genre_labels or DEFAULT_GENRE_LABELS)
        self.topic_labels = list(topic_labels or DEFAULT_TOPIC_LABELS)
        self.calibration = dict(
            calibration
            or {
                "quality_temp": 1.0,
                "nsfw_scale": 1.0,
                "nsfw_bias": 0.0,
                "genre_temp": 1.0,
                "topic_temp": 1.0,
            }
        )
'''

MODELING_MODULE_SOURCE = '''"""PyTorch AutoModel implementation for ModernBertCorpusScorer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from transformers import ModernBertConfig, ModernBertModel, PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_modernbert_tr_corpus_scorer import ModernBertCorpusScorerConfig


def _slice_head_mid_tail(token_ids: Sequence[int], max_tokens: int) -> list[int]:
    n = len(token_ids)
    if n <= max_tokens:
        return list(token_ids)
    head_len = max_tokens // 3
    mid_len = max_tokens // 3
    tail_len = max_tokens - head_len - mid_len
    mid_start = (n - mid_len) // 2
    return (
        list(token_ids[:head_len])
        + list(token_ids[mid_start : mid_start + mid_len])
        + list(token_ids[n - tail_len :])
    )


@dataclass
class CorpusScorerOutput(ModelOutput):
    """Structured logits and calibrated probabilities across all 4 corpus scoring heads."""

    quality_logits: Tensor | None = None
    nsfw_logits: Tensor | None = None
    genre_logits: Tensor | None = None
    topic_logits: Tensor | None = None
    quality_probs: Tensor | None = None
    quality_score: Tensor | None = None
    nsfw_prob: Tensor | None = None
    genre_probs: Tensor | None = None
    topic_probs: Tensor | None = None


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


class ModernBertCorpusScorer(PreTrainedModel):
    """Calibrated 4-head Turkish ModernBERT scorer for quality, NSFW, genre, and topic."""

    config_class = ModernBertCorpusScorerConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = False

    def __init__(self, config: ModernBertCorpusScorerConfig) -> None:
        super().__init__(config)
        backbone_cfg = ModernBertConfig(**dict(config.backbone_config))
        hidden_size = int(backbone_cfg.hidden_size)
        self.backbone = ModernBertModel(backbone_cfg)
        self.quality_head = ReLUSquaredHead(
            hidden_size,
            config.head_hidden_dim,
            len(config.quality_levels),
            config.dropout,
        )
        self.nsfw_head = ReLUSquaredHead(hidden_size, config.head_hidden_dim, 1, config.dropout)
        self.genre_head = ReLUSquaredHead(
            hidden_size,
            config.head_hidden_dim,
            len(config.genre_labels),
            config.dropout,
        )
        self.topic_head = ReLUSquaredHead(
            hidden_size,
            config.head_hidden_dim,
            len(config.topic_labels),
            config.dropout,
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        return_dict: bool | None = True,
    ) -> CorpusScorerOutput | tuple[Tensor, ...]:
        if attention_mask is None:
            pad_id = self.config.backbone_config.get("pad_token_id", 0)
            attention_mask = (input_ids != int(pad_id)).long()

        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        last_hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(torch.float32)
        pooled = (last_hidden.to(torch.float32) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = pooled.to(self.quality_head.norm.weight.dtype)

        quality_logits = self.quality_head(pooled)
        nsfw_logits = self.nsfw_head(pooled)
        genre_logits = self.genre_head(pooled)
        topic_logits = self.topic_head(pooled)

        cal = self.config.calibration
        quality_probs = torch.softmax(quality_logits.float() / float(cal["quality_temp"]), dim=-1)
        nsfw_prob = torch.sigmoid(
            nsfw_logits.squeeze(-1).float() * float(cal["nsfw_scale"]) + float(cal["nsfw_bias"])
        )
        genre_probs = torch.softmax(genre_logits.float() / float(cal["genre_temp"]), dim=-1)
        topic_probs = torch.softmax(topic_logits.float() / float(cal["topic_temp"]), dim=-1)

        levels = torch.arange(quality_probs.shape[-1], device=quality_probs.device, dtype=torch.float32)
        quality_score = (quality_probs * levels).sum(dim=-1)

        if return_dict is False:
            return (
                quality_logits,
                nsfw_logits,
                genre_logits,
                topic_logits,
                quality_probs,
                quality_score,
                nsfw_prob,
                genre_probs,
                topic_probs,
            )

        return CorpusScorerOutput(
            quality_logits=quality_logits,
            nsfw_logits=nsfw_logits,
            genre_logits=genre_logits,
            topic_logits=topic_logits,
            quality_probs=quality_probs,
            quality_score=quality_score,
            nsfw_prob=nsfw_prob,
            genre_probs=genre_probs,
            topic_probs=topic_probs,
        )

    @torch.no_grad()
    def score_texts(
        self,
        texts: Sequence[str],
        tokenizer: Any,
        *,
        max_tokens: int | None = None,
        batch_size: int = 64,
    ) -> list[dict[str, Any]]:
        """Score Turkish texts using [CLS] + head/mid/tail + [SEP] truncation up to max_tokens."""
        if not texts:
            return []
        limit = int(self.config.max_tokens if max_tokens is None else max_tokens)
        if limit < 3:
            raise ValueError(f"max_tokens must be >= 3, got {limit}")
        cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
        if cls_id is None or sep_id is None:
            raise ValueError("Tokenizer must define CLS/BOS and SEP/EOS token ids")
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

        encoded = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        body_budget = limit - 2
        cls_tok = int(cls_id)
        sep_tok = int(sep_id)
        sequences = [[cls_tok, *_slice_head_mid_tail(ids, body_budget), sep_tok] for ids in encoded]

        was_training = self.training
        if was_training:
            self.eval()
        device = next(self.parameters()).device
        results: list[dict[str, Any]] = []

        for start in range(0, len(sequences), batch_size):
            batch_seqs = sequences[start : start + batch_size]
            width = max(len(seq) for seq in batch_seqs)
            input_ids = torch.full((len(batch_seqs), width), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((len(batch_seqs), width), dtype=torch.long, device=device)
            for row_idx, seq in enumerate(batch_seqs):
                seq_len = len(seq)
                input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
                attention_mask[row_idx, :seq_len] = 1

            out = self.forward(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            q_scores = out.quality_score.cpu().tolist()
            n_probs = out.nsfw_prob.cpu().tolist()
            q_probs = out.quality_probs.cpu().tolist()
            g_probs = out.genre_probs.cpu().tolist()
            t_probs = out.topic_probs.cpu().tolist()
            g_ids = torch.argmax(out.genre_probs, dim=-1).cpu().tolist()
            t_ids = torch.argmax(out.topic_probs, dim=-1).cpu().tolist()

            for i in range(len(batch_seqs)):
                g_idx = int(g_ids[i])
                t_idx = int(t_ids[i])
                results.append(
                    {
                        "quality_score": float(q_scores[i]),
                        "nsfw_prob": float(n_probs[i]),
                        "genre": self.config.genre_labels[g_idx],
                        "genre_prob": float(g_probs[i][g_idx]),
                        "topic": self.config.topic_labels[t_idx],
                        "topic_prob": float(t_probs[i][t_idx]),
                        "quality_probs": [float(v) for v in q_probs[i]],
                        "genre_probs": [float(v) for v in g_probs[i]],
                        "topic_probs": [float(v) for v in t_probs[i]],
                    }
                )

        if was_training:
            self.train()
        return results
'''


def _build_model_card(
    repo_id: str,
    dataset_repo_id: str,
    eval_report: dict[str, Any],
    student_config: dict[str, Any],
) -> str:
    counts = eval_report.get("counts", {})
    cal = eval_report.get("test_calibrated", {})
    q = cal.get("quality", {})
    n = cal.get("nsfw", {})
    g = cal.get("genre", {})
    t = cal.get("topic", {})
    cal_params = eval_report.get("calibration", {})
    genre_list = ", ".join(f"`{lbl}`" for lbl in student_config.get("genre_labels", GENRE_LABELS))
    topic_list = ", ".join(f"`{lbl}`" for lbl in student_config.get("topic_labels", TOPIC_LABELS))

    lines = [
        "---",
        "language:",
        "- tr",
        "library_name: transformers",
        "pipeline_tag: text-classification",
        "base_model:",
        "- ytu-ce-cosmos/modernbert-tr-base",
        "datasets:",
        f"- {dataset_repo_id}",
        "tags:",
        "- turkish",
        "- modernbert",
        "- text-classification",
        "- quality-classifier",
        "- data-curation",
        "- nsfw",
        "---",
        "",
        f"# {repo_id}",
        "",
        "Calibrated 4-head `ModernBERT-TR` classifier trained for pretraining corpus curation across the 110.3M-document Turkish corpus "
        f"[`{dataset_repo_id}`](https://huggingface.co/datasets/{dataset_repo_id}).",
        "",
        '<p align="center">',
        '  <img src="assets/scorer-architecture.svg" alt="ModernBERT-TR scorer architecture with four calibrated heads" width="100%" />',
        "</p>",
        "",
        "## Overview",
        "",
        '<p align="center">',
        '  <img src="assets/scorer-distillation.svg" alt="Scorer distillation from a Qwen3.5-9B teacher" width="100%" />',
        "</p>",
        "",
        "- **Backbone:** [`ytu-ce-cosmos/modernbert-tr-base`](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-base) (22 layers, hidden size 768, full fine-tune with LP-FT + layer-wise LR decay).",
        "- **Distillation Teacher:** 600,000 Turkish documents labeled with `baselabs/elephant-1` (`Qwen3.5-9B`) soft label distributions.",
        f"- **Data Splits:** {int(counts.get('train', 560000)):,} train / {int(counts.get('cal', 20000)):,} calibration / {int(counts.get('test', 20000)):,} held-out test documents.",
        "- **Architecture:** Masked mean pooling followed by 4 parallel `LayerNorm -> Linear -> ReLU^2 -> Dropout -> Linear` heads (`mlp_dim=512`).",
        "- **Excerpting:** Documents longer than 512 tokens use `[CLS] + head(1/3) + middle(1/3) + tail(1/3) + [SEP]` slicing (`max_tokens=512`).",
        "- **Calibration:** Post-hoc `L-BFGS-B` temperature scaling (`quality`, `genre`, `topic`) and Platt scaling (`nsfw`) stored in `config.json` and `calibration.json`.",
        "",
        "## Label Schema",
        "",
        "- **`quality` (6-level expected score `0.0–5.0`):** `sum(i * quality_probs[i])` from `0` (unusable/spam) to `5` (exceptional academic/reference writing).",
        "- **`nsfw` (binary probability `0.0–1.0`):** Explicit adult/escort, illegal betting/gambling, or adult spam.",
        f"- **`genre` (10 classes):** {genre_list}.",
        f"- **`topic` (15 classes):** {topic_list}.",
        "",
        "## Quickstart (`transformers`)",
        "",
        "```python",
        "import torch",
        "from transformers import AutoModel, AutoTokenizer",
        "",
        f'repo_id = "{repo_id}"',
        "tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)",
        "model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)",
        'device = "cuda" if torch.cuda.is_available() else "cpu"',
        "model = model.to(device).eval()",
        "",
        "texts = [",
        '    "Yapay sinir ağlarında gradyan inişi, kayıp fonksiyonunu adım adım minimize eden temel optimizasyon yöntemidir.",',
        '    "HEMEN TIKLA DEV KAMPANYA %90 İNDİRİM FIRSATINI KAÇIRMA!!!",',
        "]",
        "scores = model.score_texts(texts, tokenizer, batch_size=32)",
        "for text, res in zip(texts, scores):",
        '    print(f"q={res[\'quality_score\']:.2f} nsfw={res[\'nsfw_prob\']:.3f} genre={res[\'genre\']} topic={res[\'topic\']} | {text[:60]}")',
        "```",
        "",
        "## Held-Out Test Evaluation (20,000 Documents, Calibrated)",
        "",
        '<p align="center">',
        '  <img src="assets/scorer-eval.svg" alt="Held-out evaluation on 20,000 documents" width="100%" />',
        "</p>",
        "",
        "| Head | Metric | Calibrated Value |",
        "|---|---|---:|",
        f"| `quality` | Expected score MAE (`0–5`) | {float(q.get('mae', 0.0)):.5f} |",
        f"| `quality` | Spearman correlation | {float(q.get('spearman', 0.0)):.5f} |",
        f"| `quality` | Top-1 accuracy | {float(q.get('top1_acc', 0.0)):.5f} |",
        f"| `quality` | Soft KL divergence | {float(q.get('kl', 0.0)):.5f} |",
        f"| `nsfw` | Accuracy | {float(n.get('acc', 0.0)):.5f} |",
        f"| `nsfw` | Positive F1 | {float(n.get('positive_f1', 0.0)):.5f} |",
        f"| `nsfw` | ECE | {float(n.get('ece', 0.0)):.5f} |",
        f"| `genre` | Top-1 accuracy / Macro F1 | {float(g.get('top1_acc', 0.0)):.5f} / {float(g.get('macro_f1', 0.0)):.5f} |",
        f"| `topic` | Top-1 accuracy / Macro F1 | {float(t.get('top1_acc', 0.0)):.5f} / {float(t.get('macro_f1', 0.0)):.5f} |",
        "",
        "## Calibration Parameters",
        "",
        "```json",
        json.dumps(cal_params, indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def export_student_model_dir(
    source_dir: Path,
    export_dir: Path,
    *,
    repo_id: str = DEFAULT_MODEL_REPO,
    dataset_repo_id: str = DEFAULT_DATASET_REPO,
) -> Path:
    """Convert raw Stage 4B student artifacts into a self-contained Hugging Face AutoModel directory."""
    student_config = json.loads((source_dir / "student_config.json").read_text(encoding="utf-8"))
    calibration = json.loads((source_dir / "calibration.json").read_text(encoding="utf-8"))
    eval_report = json.loads((source_dir / "eval_report.json").read_text(encoding="utf-8"))
    tok_config = json.loads((source_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

    backbone_cfg = dict(student_config["backbone_config"])
    backbone_cfg.pop("_name_or_path", None)

    export_dir.mkdir(parents=True, exist_ok=True)
    config_payload: dict[str, Any] = {
        "architectures": ["ModernBertCorpusScorer"],
        "auto_map": {
            "AutoConfig": "configuration_modernbert_tr_corpus_scorer.ModernBertCorpusScorerConfig",
            "AutoModel": "modeling_modernbert_tr_corpus_scorer.ModernBertCorpusScorer",
        },
        "model_type": "modernbert_tr_corpus_scorer",
        "backbone_config": backbone_cfg,
        "head_hidden_dim": int(student_config.get("head_hidden_dim", 512)),
        "dropout": float(student_config.get("dropout", 0.1)),
        "max_tokens": int(student_config.get("max_tokens", 512)),
        "quality_levels": list(student_config.get("quality_levels", QUALITY_LEVELS)),
        "genre_labels": list(student_config.get("genre_labels", GENRE_LABELS)),
        "topic_labels": list(student_config.get("topic_labels", TOPIC_LABELS)),
        "calibration": calibration,
    }
    (export_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (export_dir / CONFIG_MODULE_NAME).write_text(CONFIG_MODULE_SOURCE, encoding="utf-8")
    (export_dir / MODELING_MODULE_NAME).write_text(MODELING_MODULE_SOURCE, encoding="utf-8")

    shutil.copy2(source_dir / "student_weights.safetensors", export_dir / "model.safetensors")
    shutil.copy2(source_dir / "tokenizer.json", export_dir / "tokenizer.json")
    shutil.copy2(source_dir / "calibration.json", export_dir / "calibration.json")
    shutil.copy2(source_dir / "eval_report.json", export_dir / "eval_report.json")
    eval_md_path = source_dir / "eval_report.md"
    if eval_md_path.is_file():
        shutil.copy2(eval_md_path, export_dir / "eval_report.md")

    tok_config.pop("is_local", None)
    tok_config.pop("local_files_only", None)
    (export_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (export_dir / "README.md").write_text(
        _build_model_card(repo_id, dataset_repo_id, eval_report, student_config),
        encoding="utf-8",
    )
    return export_dir


@torch.no_grad()
def verify_exported_model_parity(
    source_dir: Path,
    export_dir: Path,
    sample_texts: Sequence[str],
    *,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify AutoModel.from_pretrained matches MultiHeadModernBert + HeadCalibration exactly."""
    from safetensors.torch import load_file

    student_cfg = json.loads((source_dir / "student_config.json").read_text(encoding="utf-8"))
    calibration = HeadCalibration.load(source_dir / "calibration.json")
    backbone_cfg = ModernBertConfig(**dict(student_cfg["backbone_config"]))
    backbone = ModernBertModel(backbone_cfg)
    ref_model = MultiHeadModernBert(
        backbone=backbone,
        hidden_size=int(backbone_cfg.hidden_size),
        head_hidden_dim=int(student_cfg.get("head_hidden_dim", 512)),
        dropout=float(student_cfg.get("dropout", 0.1)),
    )
    ref_state = load_file(str(source_dir / "student_weights.safetensors"))
    missing, unexpected = ref_model.load_state_dict(ref_state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Reference state_dict mismatch: missing={missing}, unexpected={unexpected}")
    ref_model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(export_dir), trust_remote_code=True)
    hf_model = AutoModel.from_pretrained(str(export_dir), trust_remote_code=True)
    hf_model.eval()

    max_tokens = int(student_cfg.get("max_tokens", 512))
    seqs = encode_modernbert_excerpts_batch(sample_texts, tokenizer, max_tokens=max_tokens)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    width = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row_idx, seq in enumerate(seqs):
        input_ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row_idx, : len(seq)] = 1

    rq, rn, rg, rt = ref_model(input_ids=input_ids, attention_mask=attention_mask)
    rqp, rnp, rgp, rtp = calibration.apply_torch(rq, rn, rg, rt)
    r_score = (rqp * torch.arange(rqp.shape[-1], dtype=torch.float32)).sum(dim=-1)

    out = hf_model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    deltas = {
        "quality_logits": float((out.quality_logits.float() - rq.float()).abs().max().item()),
        "nsfw_logits": float((out.nsfw_logits.float() - rn.float()).abs().max().item()),
        "genre_logits": float((out.genre_logits.float() - rg.float()).abs().max().item()),
        "topic_logits": float((out.topic_logits.float() - rt.float()).abs().max().item()),
        "quality_probs": float((out.quality_probs - rqp).abs().max().item()),
        "quality_score": float((out.quality_score - r_score).abs().max().item()),
        "nsfw_prob": float((out.nsfw_prob - rnp).abs().max().item()),
        "genre_probs": float((out.genre_probs - rgp).abs().max().item()),
        "topic_probs": float((out.topic_probs - rtp).abs().max().item()),
    }
    max_delta = max(deltas.values())
    if max_delta > atol:
        raise RuntimeError(f"Exported AutoModel parity check failed: max_delta={max_delta:.3e} > atol={atol:.3e}")

    scored = hf_model.score_texts(sample_texts, tokenizer, max_tokens=max_tokens)
    return {
        "max_delta": max_delta,
        "deltas": deltas,
        "sample_scores": scored,
    }


def publish_student_model_to_hf(
    *,
    dataset_repo_id: str = DEFAULT_DATASET_REPO,
    source_prefix: str = DEFAULT_SOURCE_PREFIX,
    model_repo_id: str = DEFAULT_MODEL_REPO,
    work_dir: Path,
    public: bool = True,
) -> dict[str, Any]:
    """Download student_model/ from dataset repo, export AutoModel package, verify parity, and upload."""
    source_download_root = work_dir / "source_download"
    source_download_root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=dataset_repo_id,
        repo_type="dataset",
        allow_patterns=[f"{source_prefix}/*"],
        local_dir=str(source_download_root),
    )
    source_dir = source_download_root / source_prefix
    export_dir = work_dir / "export"
    export_student_model_dir(
        source_dir,
        export_dir,
        repo_id=model_repo_id,
        dataset_repo_id=dataset_repo_id,
    )

    samples = [
        "Türkiye Bilimler Akademisi araştırmacıları tarafından yayımlanan makalede derin öğrenme optimizasyonları incelenmektedir.",
        "Hemen ücretsiz üye ol ve deneme bonusu kazan, canlı bahis fırsatlarını kaçırma!",
        ("İstanbul Üniversitesi tarih bölümü ders notları ve kaynakça özeti. " * 140).strip(),
    ]
    parity = verify_exported_model_parity(source_dir, export_dir, samples)

    api = HfApi()
    api.create_repo(repo_id=model_repo_id, repo_type="model", private=not public, exist_ok=True)
    api.upload_folder(
        repo_id=model_repo_id,
        repo_type="model",
        folder_path=str(export_dir),
        commit_message="Publish ModernBERT-TR 4-head calibrated corpus scorer AutoModel package",
    )
    return {
        "model_repo_id": model_repo_id,
        "export_dir": str(export_dir),
        "parity": parity,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_local = sub.add_parser("export-local")
    p_local.add_argument("--source-dir", type=Path, required=True)
    p_local.add_argument("--export-dir", type=Path, required=True)
    p_local.add_argument("--repo-id", type=str, default=DEFAULT_MODEL_REPO)
    p_local.add_argument("--dataset-repo-id", type=str, default=DEFAULT_DATASET_REPO)

    p_pub = sub.add_parser("publish-hf")
    p_pub.add_argument("--dataset-repo-id", type=str, default=DEFAULT_DATASET_REPO)
    p_pub.add_argument("--source-prefix", type=str, default=DEFAULT_SOURCE_PREFIX)
    p_pub.add_argument("--model-repo-id", type=str, default=DEFAULT_MODEL_REPO)
    p_pub.add_argument("--work-dir", type=Path, required=True)
    p_pub.add_argument("--public", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "export-local":
        out = export_student_model_dir(
            args.source_dir,
            args.export_dir,
            repo_id=args.repo_id,
            dataset_repo_id=args.dataset_repo_id,
        )
        print(f"EXPORTED_STUDENT_MODEL dir={out}", flush=True)
    else:
        res = publish_student_model_to_hf(
            dataset_repo_id=args.dataset_repo_id,
            source_prefix=args.source_prefix,
            model_repo_id=args.model_repo_id,
            work_dir=args.work_dir,
            public=args.public,
        )
        print(
            f"PUBLISHED_STUDENT_MODEL repo={res['model_repo_id']} max_delta={res['parity']['max_delta']:.3e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
