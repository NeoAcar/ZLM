"""Unit tests for exporting and loading the calibrated ModernBERT-TR corpus scorer."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import AutoModel, AutoTokenizer, ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from scripts import export_student_hf_model as exp
from scripts.label_common import GENRE_LABELS, HeadCalibration, MultiHeadModernBert, QUALITY_LEVELS, TOPIC_LABELS


def _build_tiny_student_artifacts(source_dir: Path) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4,
        "türkiye": 5,
        "akademik": 6,
        "araştırma": 7,
        "yapay": 8,
        "zeka": 9,
        "veri": 10,
        "seti": 11,
        "model": 12,
        "eğitim": 13,
        "istanbul": 14,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    fast_tok.save_pretrained(str(source_dir))
    # Simulate training-time local flags that must be stripped on export
    tok_cfg = json.loads((source_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok_cfg["is_local"] = True
    tok_cfg["local_files_only"] = True
    (source_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

    torch.manual_seed(137)
    backbone_cfg = ModernBertConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        global_attn_every_n_layers=1,
        local_attention=32,
    )
    backbone = ModernBertModel(backbone_cfg)
    student = MultiHeadModernBert(backbone=backbone, hidden_size=32, head_hidden_dim=16, dropout=0.1)
    student.eval()
    save_file(student.state_dict(), str(source_dir / "student_weights.safetensors"))

    backbone_dict = backbone_cfg.to_dict()
    backbone_dict["_name_or_path"] = "/scratch/local/modernbert-tr-base"
    student_config = {
        "backbone_config": backbone_dict,
        "head_hidden_dim": 16,
        "dropout": 0.1,
        "max_tokens": 24,
        "quality_levels": list(QUALITY_LEVELS),
        "genre_labels": list(GENRE_LABELS),
        "topic_labels": list(TOPIC_LABELS),
    }
    (source_dir / "student_config.json").write_text(json.dumps(student_config, indent=2) + "\n", encoding="utf-8")

    cal = HeadCalibration(
        quality_temp=1.08,
        nsfw_scale=0.94,
        nsfw_bias=-0.12,
        genre_temp=1.03,
        topic_temp=0.97,
    )
    cal.save(source_dir / "calibration.json")

    eval_report = {
        "counts": {"train": 100, "cal": 20, "test": 20},
        "calibration": cal.to_dict(),
        "test_calibrated": {
            "quality": {"mae": 0.125, "spearman": 0.937, "top1_acc": 0.886, "kl": 0.026},
            "nsfw": {"acc": 0.997, "positive_f1": 0.958, "ece": 0.011},
            "genre": {"top1_acc": 0.931, "macro_f1": 0.873},
            "topic": {"top1_acc": 0.916, "macro_f1": 0.895},
        },
    }
    (source_dir / "eval_report.json").write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
    (source_dir / "eval_report.md").write_text("# Eval\n", encoding="utf-8")


class ExportStudentHFModelTest(unittest.TestCase):
    def test_export_automodel_parity_and_score_texts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "student_model"
            export_dir = root / "hf_export"
            _build_tiny_student_artifacts(source_dir)

            exp.export_student_model_dir(
                source_dir,
                export_dir,
                repo_id="137N/modernbert-tr-corpus-scorer",
                dataset_repo_id="137N/zlm-corpus",
            )

            # Verify generated remote-code files satisfy AGENTS.md exception policy
            for py_path in (
                export_dir / exp.CONFIG_MODULE_NAME,
                export_dir / exp.MODELING_MODULE_NAME,
            ):
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
                for node in ast.walk(tree):
                    self.assertNotIsInstance(node, ast.ExceptHandler)

            tok_cfg = json.loads((export_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
            self.assertNotIn("local_files_only", tok_cfg)
            self.assertNotIn("is_local", tok_cfg)

            readme = (export_dir / "README.md").read_text(encoding="utf-8")
            self.assertTrue(readme.startswith("---\n"))
            self.assertIn("AutoModel.from_pretrained", readme)

            long_text = " ".join(["türkiye akademik araştırma yapay zeka veri seti model eğitim"] * 12)
            samples = [
                "türkiye akademik araştırma yapay zeka",
                long_text,
            ]
            parity = exp.verify_exported_model_parity(source_dir, export_dir, samples, atol=1e-6)
            self.assertLess(parity["max_delta"], 1e-6)

            tokenizer = AutoTokenizer.from_pretrained(str(export_dir), trust_remote_code=True)
            model = AutoModel.from_pretrained(str(export_dir), trust_remote_code=True)
            scored = model.score_texts(samples, tokenizer, batch_size=1)
            self.assertEqual(len(scored), 2)
            for item in scored:
                self.assertGreaterEqual(item["quality_score"], 0.0)
                self.assertLessEqual(item["quality_score"], 5.0)
                self.assertGreaterEqual(item["nsfw_prob"], 0.0)
                self.assertLessEqual(item["nsfw_prob"], 1.0)
                self.assertIn(item["genre"], GENRE_LABELS)
                self.assertIn(item["topic"], TOPIC_LABELS)
                self.assertEqual(len(item["quality_probs"]), len(QUALITY_LEVELS))
                self.assertEqual(len(item["genre_probs"]), len(GENRE_LABELS))
                self.assertEqual(len(item["topic_probs"]), len(TOPIC_LABELS))


if __name__ == "__main__":
    unittest.main()
