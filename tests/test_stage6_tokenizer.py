"""Unit and end-to-end tests for Stage 6 v2 65K BPE tokenizer sampling and training."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from scripts import train_tokenizer_v2 as tv2


def _turkish_paragraph(doc_idx: int, tag: str) -> str:
    rng = random.Random(doc_idx)
    roots = [
        "Türkiye",
        "İstanbul",
        "Ankara",
        "Üniversitesi",
        "araştırma",
        "geliştirme",
        "mühendislik",
        "eğitim",
        "teknoloji",
        "öğrencileri",
        "bilgisayar",
        "yönetmeliği",
        "çalışmaları",
        "şirketleri",
        "verimlilik",
        "doğrulama",
        "kaynakları",
        "aşamaları",
        "çözümleme",
        "bağlamında",
    ]
    suffixes = ["", "nda", "nde", "lar", "ler", "ların", "lerin", "daki", "deki", "yle", "sı", "si"]
    tokens = [f"{tag}{doc_idx % 17}", "2026'da"]
    for step in range(45):
        if step % 11 == 5:
            tokens.append(str(1000 + ((doc_idx + step) % 8999)))
        else:
            root = rng.choice(roots)
            suf = rng.choice(suffixes) if root.islower() else ""
            tokens.append(f"{root}{suf}")
    return " ".join(tokens) + ". " + "Tu\u0308rkiye o\u0308g\u0306renci c\u0327alıs\u0327ması!"


class Stage6TokenizerV2Test(unittest.TestCase):
    def test_special_tokens_block_and_digit_pretokenization(self) -> None:
        self.assertEqual(len(tv2.SPECIAL_TOKENS), 64)
        self.assertEqual(tv2.SPECIAL_TOKENS[:12], (
            "<|bos|>",
            "<|eos|>",
            "<|pad|>",
            "<|unk|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|think|>",
            "<|/think|>",
            "<|tool_call|>",
            "<|/tool_call|>",
            "<|tool_response|>",
            "<|/tool_response|>",
        ))
        self.assertEqual(tv2.SPECIAL_TOKENS[12], "<|reserved_0|>")
        self.assertEqual(tv2.SPECIAL_TOKENS[-1], "<|reserved_51|>")

        tok = tv2.make_tokenizer()
        pieces = [piece for piece, _ in tok.pre_tokenizer.pre_tokenize_str("2026 yılı")]
        self.assertEqual(pieces[:4], ["2", "0", "2", "6"])

    def test_scan_select_and_sample_leak_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_dir = root / "clean"
            scores_dir = root / "scores"
            sample_dir = root / "sample"
            clean_dir.mkdir()
            scores_dir.mkdir()

            dup_text = "Tekrarlanan ortak belge metni " + ("kalite " * 30)
            specs = [
                ("part-000000.parquet", "tascib", 100, True),
                ("part-000001.parquet", "finepdfs", 200, False),
                ("part-000002.parquet", "academic-theses", 300, False),
                ("part-000003.parquet", "finewiki", 400, False),
            ]
            for shard_name, src, base_id, add_bad_and_dup in specs:
                rows_clean = []
                rows_score = []
                n_rows = 4 if src == "finewiki" else 24
                for i in range(n_rows):
                    did = base_id + i
                    txt = dup_text if (add_bad_and_dup and i in (0, 1)) else _turkish_paragraph(did, src)
                    q_score = 1.2 if (add_bad_and_dup and i == 2) else 3.8
                    nsfw = 0.85 if (add_bad_and_dup and i == 3) else 0.01
                    words = len(txt.split())
                    rows_clean.append(
                        {
                            "doc_id": did,
                            "source": src,
                            "source_doc_id": f"{src}-{did}",
                            "text": txt,
                            "char_len": len(txt),
                            "word_len": words,
                            "text_hash": did * 17,
                        }
                    )
                    rows_score.append(
                        {
                            "doc_id": did,
                            "source": src,
                            "word_len": words,
                            "quality_score": q_score,
                            "nsfw_prob": nsfw,
                        }
                    )
                pq.write_table(
                    pa.Table.from_pylist(
                        rows_clean,
                        schema=pa.schema(
                            [
                                ("doc_id", pa.uint64()),
                                ("source", pa.string()),
                                ("source_doc_id", pa.string()),
                                ("text", pa.string()),
                                ("char_len", pa.uint32()),
                                ("word_len", pa.uint32()),
                                ("text_hash", pa.uint64()),
                            ]
                        ),
                    ),
                    clean_dir / shard_name,
                    compression="zstd",
                )
                pq.write_table(
                    pa.Table.from_pylist(
                        rows_score,
                        schema=pa.schema(
                            [
                                ("doc_id", pa.uint64()),
                                ("source", pa.string()),
                                ("word_len", pa.uint32()),
                                ("quality_score", pa.float32()),
                                ("nsfw_prob", pa.float32()),
                            ]
                        ),
                    ),
                    scores_dir / shard_name,
                    compression="zstd",
                )

            stats = tv2.scan_scores_by_shard(scores_dir, min_quality=2.0, max_nsfw_prob=0.3)
            self.assertEqual(stats["part-000000.parquet"]["tascib"]["docs"], 22)
            selected, budgets = tv2.select_shards_for_budget(
                stats, total_target_bytes=20_000, source_weights=tv2.DEFAULT_SOURCE_WEIGHTS
            )
            self.assertEqual(sum(budgets.values()), 20_000)
            self.assertIn("part-000003.parquet", selected)

            rep = tv2.sample_scored_corpus(
                clean_dir,
                scores_dir,
                sample_dir,
                train_bytes=12_000,
                val_bytes=3_000,
                min_quality=2.0,
                max_nsfw_prob=0.3,
                seed=137,
                max_shard_bytes=5_000,
            )
            self.assertEqual(rep["status"], "complete")
            self.assertTrue((sample_dir / "sample_report.json").is_file())

            val_ids = set()
            val_texts = set()
            for p in sorted((sample_dir / "validation").glob("*.parquet")):
                t = pq.read_table(p)
                val_ids.update(t["doc_id"].to_pylist())
                val_texts.update(t["text"].to_pylist())

            train_ids = set()
            train_texts = set()
            for p in sorted((sample_dir / "train").glob("*.parquet")):
                t = pq.read_table(p)
                train_ids.update(t["doc_id"].to_pylist())
                train_texts.update(t["text"].to_pylist())

            self.assertTrue(val_ids.isdisjoint(train_ids))
            self.assertTrue(val_texts.isdisjoint(train_texts))
            self.assertNotIn(102, val_ids | train_ids)
            self.assertNotIn(103, val_ids | train_ids)

    def test_exclude_genres_filter(self) -> None:
        from scripts.label_common import GENRE_LABELS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_dir = root / "clean"
            scores_dir = root / "scores"
            sample_dir = root / "sample"
            clean_dir.mkdir()
            scores_dir.mkdir()

            comm_id = GENRE_LABELS.index("commercial")
            news_id = GENRE_LABELS.index("news")
            rows_clean = []
            rows_score = []
            for i in range(20):
                txt = _turkish_paragraph(500 + i, "gen")
                words = len(txt.split())
                rows_clean.append(
                    {
                        "doc_id": 500 + i,
                        "source": "tascib",
                        "source_doc_id": f"g-{i}",
                        "text": txt,
                        "char_len": len(txt),
                        "word_len": words,
                        "text_hash": 5000 + i,
                    }
                )
                rows_score.append(
                    {
                        "doc_id": 500 + i,
                        "source": "tascib",
                        "word_len": words,
                        "quality_score": 3.5,
                        "nsfw_prob": 0.01,
                        "genre_id": comm_id if i < 10 else news_id,
                    }
                )

            pq.write_table(
                pa.Table.from_pylist(
                    rows_clean,
                    schema=pa.schema(
                        [
                            ("doc_id", pa.uint64()),
                            ("source", pa.string()),
                            ("source_doc_id", pa.string()),
                            ("text", pa.string()),
                            ("char_len", pa.uint32()),
                            ("word_len", pa.uint32()),
                            ("text_hash", pa.uint64()),
                        ]
                    ),
                ),
                clean_dir / "part-000000.parquet",
            )
            pq.write_table(
                pa.Table.from_pylist(
                    rows_score,
                    schema=pa.schema(
                        [
                            ("doc_id", pa.uint64()),
                            ("source", pa.string()),
                            ("word_len", pa.uint32()),
                            ("quality_score", pa.float32()),
                            ("nsfw_prob", pa.float32()),
                            ("genre_id", pa.uint8()),
                        ]
                    ),
                ),
                scores_dir / "part-000000.parquet",
            )

            stats = tv2.scan_scores_by_shard(
                scores_dir,
                min_quality=2.5,
                max_nsfw_prob=0.20,
                exclude_genres=("commercial", "other_unclear"),
            )
            self.assertEqual(stats["part-000000.parquet"]["tascib"]["docs"], 10)

            rep = tv2.sample_scored_corpus(
                clean_dir,
                scores_dir,
                sample_dir,
                train_bytes=2_000,
                val_bytes=500,
                min_quality=2.5,
                max_nsfw_prob=0.20,
                exclude_genres=("commercial", "other_unclear"),
                seed=137,
            )
            self.assertEqual(rep["exclude_genres"], ["commercial", "other_unclear"])
            kept_ids = set()
            for p in list((sample_dir / "train").glob("*.parquet")) + list((sample_dir / "validation").glob("*.parquet")):
                kept_ids.update(pq.read_table(p)["doc_id"].to_pylist())
            self.assertTrue(all(did >= 510 for did in kept_ids))

    def test_train_bpe_v2_end_to_end_and_hf_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_dir = root / "sample"
            out_dir = root / "tokenizer"
            (sample_dir / "train").mkdir(parents=True)
            (sample_dir / "validation").mkdir(parents=True)

            train_rows = [
                {
                    "doc_id": i,
                    "source": "tascib",
                    "text": _turkish_paragraph(i, "tr"),
                    "utf8_bytes": len(_turkish_paragraph(i, "tr").encode("utf-8")),
                }
                for i in range(180)
            ]
            val_rows = [
                {
                    "doc_id": 1000 + i,
                    "source": "finewiki",
                    "text": _turkish_paragraph(1000 + i, "val") + (" <|bos|>" if i == 0 else ""),
                    "utf8_bytes": len(_turkish_paragraph(1000 + i, "val").encode("utf-8")),
                }
                for i in range(25)
            ]
            pq.write_table(
                pa.Table.from_pylist(train_rows, schema=tv2.SAMPLE_SCHEMA),
                sample_dir / "train" / "part-000000.parquet",
                compression="zstd",
            )
            pq.write_table(
                pa.Table.from_pylist(val_rows, schema=tv2.SAMPLE_SCHEMA),
                sample_dir / "validation" / "part-000000.parquet",
                compression="zstd",
            )

            rep = tv2.train_bpe_v2(sample_dir, out_dir, vocab_size=512, min_frequency=2)
            self.assertEqual(rep["vocab_size"], 512)
            self.assertTrue((out_dir / "tokenizer.json").is_file())
            self.assertTrue((out_dir / "tokenizer_config.json").is_file())
            self.assertTrue((out_dir / "tokenizer_report.json").is_file())
            self.assertTrue((out_dir / "tokenizer_report.md").is_file())

            raw_tok = tv2.load_tokenizer(out_dir / "tokenizer.json")
            self.assertEqual(raw_tok.get_vocab_size(), 512)
            for idx, sp in enumerate(tv2.SPECIAL_TOKENS):
                self.assertEqual(raw_tok.token_to_id(sp), idx)
            literal_ids = raw_tok.encode("<|bos|>", add_special_tokens=False).ids
            self.assertTrue(all(tid >= 64 for tid in literal_ids))
            self.assertEqual(len(raw_tok.encode("2026", add_special_tokens=False).ids), 4)

            hf_tok = AutoTokenizer.from_pretrained(str(out_dir))
            self.assertEqual(hf_tok.bos_token_id, 0)
            self.assertEqual(hf_tok.eos_token_id, 1)
            self.assertEqual(hf_tok.pad_token_id, 2)
            self.assertEqual(hf_tok.unk_token_id, 3)
            self.assertEqual(hf_tok.encode("<|im_start|><|think|><|tool_call|>", add_special_tokens=False), [4, 6, 8])
            self.assertEqual(len(hf_tok.encode("2026", add_special_tokens=False)), 4)
            saved_rep = json.loads((out_dir / "tokenizer_report.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_rep["special_tokens_count"], 64)


if __name__ == "__main__":
    unittest.main()
