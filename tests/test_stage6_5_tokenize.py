"""Unit and streaming tests for Stage 6.5 uint16 tokenization (1A + 2A + 3A)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts import curate_corpus_hf as cur
from scripts import tokenize_corpus_v2 as tok2
from scripts import train_tokenizer_v2 as tv2
from scripts.label_common import GENRE_LABELS, QUALITY_LEVELS, TOPIC_LABELS
from scripts.score_corpus_modernbert import SCORE_SCHEMA
from scripts.training_data import EpochShuffle, TokenBlocks


def _build_tiny_v2_tokenizer(out_dir: Path) -> Path:
    sample_dir = out_dir / "_sample"
    (sample_dir / "train").mkdir(parents=True)
    (sample_dir / "validation").mkdir(parents=True)
    roots = ["Türkiye", "İstanbul", "Ankara", "araştırma", "geliştirme", "mühendislik", "eğitim", "teknoloji", "bilgisayar", "çalışma", "verimlilik", "ekonomi"]
    sufs = ["", "lar", "ler", "da", "de", "nın", "nin", "sı", "si", "ları", "leri", "daki"]
    train_rows = []
    for i in range(180):
        words = [f"{roots[(i + j) % len(roots)]}{sufs[(i * 3 + j) % len(sufs)]}" for j in range(25)]
        txt = " ".join(words) + f" 2026 yılı belge {i % 37}."
        train_rows.append({"doc_id": i, "source": "tascib", "text": txt, "utf8_bytes": len(txt.encode())})
    val_rows = []
    for i in range(20):
        txt = f"Türkiye tarih bilim doğrulama metni {i} öğrencileri çalışmaları 2026 yılı. " * 4
        val_rows.append({"doc_id": 1000 + i, "source": "finewiki", "text": txt, "utf8_bytes": len(txt.encode())})
    pq.write_table(pa.Table.from_pylist(train_rows, schema=tv2.SAMPLE_SCHEMA), sample_dir / "train" / "part-000000.parquet")
    pq.write_table(pa.Table.from_pylist(val_rows, schema=tv2.SAMPLE_SCHEMA), sample_dir / "validation" / "part-000000.parquet")
    tok_dir = out_dir / "tok"
    tv2.train_bpe_v2(sample_dir, tok_dir, vocab_size=512, min_frequency=2)
    return tok_dir / "tokenizer.json"


def _write_pair(clean_path: Path, score_path: Path, specs: list[tuple[int, str, float, float, str, str]]) -> None:
    clean_rows = []
    score_rows = []
    for doc_id, src, q_score, nsfw, g_name, literal in specs:
        txt = f"Türkiye ekonomi ve teknoloji 2026 yılında {literal} gelişti belge {doc_id}."
        clean_rows.append(
            {
                "doc_id": doc_id,
                "source": src,
                "source_doc_id": f"{src}:{doc_id}",
                "text": txt,
                "char_len": len(txt),
                "word_len": len(txt.split()),
                "text_hash": doc_id * 19,
            }
        )
        score_rows.append(
            {
                "doc_id": doc_id,
                "source": src,
                "word_len": len(txt.split()),
                "quality_score": float(q_score),
                "quality_probs": [np.float16(1.0 / len(QUALITY_LEVELS))] * len(QUALITY_LEVELS),
                "nsfw_prob": float(nsfw),
                "genre_id": GENRE_LABELS.index(g_name),
                "genre_prob": 0.9,
                "genre_probs": [np.float16(1.0 / len(GENRE_LABELS))] * len(GENRE_LABELS),
                "topic_id": TOPIC_LABELS.index("technology"),
                "topic_prob": 0.8,
                "topic_probs": [np.float16(1.0 / len(TOPIC_LABELS))] * len(TOPIC_LABELS),
            }
        )

    clean_schema = pa.schema(
        [
            ("doc_id", pa.uint64()),
            ("source", pa.string()),
            ("source_doc_id", pa.string()),
            ("text", pa.string()),
            ("char_len", pa.uint32()),
            ("word_len", pa.uint32()),
            ("text_hash", pa.uint64()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(clean_rows, schema=clean_schema), clean_path)
    pq.write_table(pa.Table.from_pylist(score_rows, schema=SCORE_SCHEMA), score_path)


class Stage65TokenizeTest(unittest.TestCase):
    def test_local_routing_bos_eos_and_token_blocks_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _build_tiny_v2_tokenizer(root / "prep")
            clean_dir = root / "clean"
            scores_dir = root / "scores"
            out_dir = root / "tokens_v2"
            clean_dir.mkdir()
            scores_dir.mkdir()

            specs0 = [
                (1, "tascib", 2.20, 0.01, "news", "düşük"),          # dropped: q < 2.50
                (2, "tascib", 3.00, 0.30, "news", "nsfw"),           # dropped: nsfw >= 0.25
                (3, "tascib", 2.90, 0.01, "commercial", "reklam"),   # kept (comm >= 2.80)
                (4, "tascib", 2.60, 0.01, "commercial", "fluff"),    # dropped: comm < 2.80
                (5, "tascib", 3.10, 0.01, "other_unclear", "bel"),   # dropped: excluded genre
            ]
            # Add enough normal train docs and cooldown docs to trigger rolling shards at 128 bytes
            for doc_id in range(10, 35):
                specs0.append((doc_id, "tascib", 2.75, 0.01, "news", "<|bos|> normal"))
            specs1 = [
                (doc_id, "academic-theses", 3.55, 0.00, "academic", "tez")
                for doc_id in range(100, 120)
            ]
            _write_pair(clean_dir / "part-000000.parquet", scores_dir / "part-000000.parquet", specs0)
            _write_pair(clean_dir / "part-000001.parquet", scores_dir / "part-000001.parquet", specs1)

            rule = cur.CurationRule(
                min_quality=2.50,
                max_nsfw_prob=0.25,
                commercial_min_quality=2.80,
                exclude_genres=("other_unclear",),
            )
            rep = tok2.tokenize_local_directory(
                clean_dir,
                scores_dir,
                tok_path,
                out_dir,
                rule,
                cooldown_min_quality=3.20,
                val_ratio=0.10,
                shard_bytes=128,
                seed=137,
            )

            # 1 (commercial q=2.90) + 25 (train q=2.75) + 20 (academic q=3.55) = 46 kept out of 50 total
            self.assertEqual(rep["input_docs"], 50)
            self.assertEqual(rep["kept_docs"], 46)
            tot_split_docs = sum(rep["splits"][s]["documents"] for s in ("train", "cooldown", "val"))
            self.assertEqual(tot_split_docs, 46)
            self.assertGreater(rep["splits"]["train"]["documents"], 0)
            self.assertGreater(rep["splits"]["cooldown"]["documents"], 0)
            self.assertGreater(rep["splits"]["val"]["documents"], 0)

            # Verify rolling shards + TokenBlocks cross-file reading + BOS/EOS framing + literal <|bos|>
            train_blocks = TokenBlocks(out_dir / "train", sequence_length=16)
            self.assertGreater(len(rep["splits"]["train"]["shards"]), 1)
            self.assertGreater(len(train_blocks), 2)
            x, y = train_blocks[0]
            self.assertEqual(len(x), 16)
            self.assertEqual(len(y), 16)
            self.assertTrue(np.array_equal(x[1:], y[:-1]))
            self.assertEqual(len(list(EpochShuffle(len(train_blocks)))), len(train_blocks))

            # Every document starts with BOS=0, ends with EOS=1, and inner tokens are >= 64
            raw_train = np.concatenate(
                [
                    np.fromfile(out_dir / "train" / sh["file"], dtype="<u2")
                    for sh in rep["splits"]["train"]["shards"]
                ]
            )
            self.assertEqual(int(raw_train[0]), tok2.BOS_ID)
            self.assertEqual(int(raw_train[-1]), tok2.EOS_ID)
            bos_positions = np.flatnonzero(raw_train == tok2.BOS_ID)
            eos_positions = np.flatnonzero(raw_train == tok2.EOS_ID)
            self.assertEqual(len(bos_positions), rep["splits"]["train"]["documents"])
            self.assertEqual(len(eos_positions), rep["splits"]["train"]["documents"])
            inner = raw_train[(raw_train != tok2.BOS_ID) & (raw_train != tok2.EOS_ID)]
            self.assertTrue(np.all(inner >= tok2.RESERVED_SLOTS))

            # Verify empty text framing [BOS, EOS] and reserved-slot validation
            tokenizer = tok2.load_tokenizer(tok_path)
            arr_empty, lens_empty = tok2._encode_doc_batch(["", "Türkiye"], tokenizer, tok2.RESERVED_SLOTS)
            self.assertEqual(lens_empty[0], 2)
            self.assertEqual(arr_empty[:2].tolist(), [tok2.BOS_ID, tok2.EOS_ID])

            class BadTokenizer:
                encode_special_tokens = True

                def encode_batch_fast(self, texts, add_special_tokens=False):
                    class Enc:
                        ids = [tok2.RESERVED_SLOTS - 1]

                    return [Enc() for _ in texts]

            with self.assertRaises(ValueError):
                tok2._encode_doc_batch(["bad"], BadTokenizer(), tok2.RESERVED_SLOTS)

    def test_streaming_tokenization_incremental_upload_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _build_tiny_v2_tokenizer(root / "prep")
            remote = root / "remote"
            work = root / "work"
            (remote / "clean").mkdir(parents=True)
            (remote / "scores").mkdir(parents=True)
            (remote / "tokenizer").mkdir(parents=True)
            shutil.copy2(tok_path, remote / "tokenizer" / "tokenizer.json")

            specs = [(i, "tascib", 2.8 if i < 20 else 3.4, 0.01, "news", "stream") for i in range(40)]
            _write_pair(remote / "clean" / "part-000000.parquet", remote / "scores" / "part-000000.parquet", specs[:20])
            _write_pair(remote / "clean" / "part-000001.parquet", remote / "scores" / "part-000001.parquet", specs[20:])

            def list_fn(repo_id: str, prefix: str) -> list[str]:
                return [f"{prefix}/{p.name}" for p in sorted((remote / prefix).glob("*.parquet"))]

            def dl_fn(files, raw_dir: Path, cache_dir: Path) -> Path:
                for rel in files:
                    dest = raw_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(remote / rel, dest)
                return raw_dir

            upload_bin_counts: list[int] = []

            def ul_fn(local_dir: Path, path_in_repo: str) -> None:
                dest_dir = remote / path_in_repo
                bin_count = 0
                for f in sorted(local_dir.rglob("*")):
                    if f.is_file():
                        rel = f.relative_to(local_dir)
                        out_path = dest_dir / rel
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, out_path)
                        if f.suffix == ".bin":
                            bin_count += 1
                if bin_count > 0:
                    upload_bin_counts.append(bin_count)

            rep = tok2.run_streaming_tokenization(
                repo_id="mock/zlm",
                work_dir=work,
                rule=cur.CurationRule(),
                cooldown_min_quality=3.20,
                val_ratio=0.10,
                shard_bytes=128,
                chunk_files=1,
                prefetch_depth=1,
                upload_batch_shards=4,
                seed=137,
                list_files_fn=list_fn,
                download_fn=dl_fn,
                upload_fn=ul_fn,
            )

            self.assertEqual(rep["kept_docs"], 40)
            self.assertTrue(any(cnt > 1 for cnt in upload_bin_counts))
            self.assertTrue((remote / "tokens_v2" / "train" / "manifest.json").is_file())
            self.assertTrue((remote / "tokens_v2" / "cooldown" / "manifest.json").is_file())
            self.assertTrue((remote / "tokens_v2" / "val" / "manifest.json").is_file())
            self.assertTrue((remote / "reports" / "tokens_v2" / "tokenization_report.json").is_file())
            # TokenBlocks must load directly from remote/tokens_v2/train
            tb = TokenBlocks(remote / "tokens_v2" / "train", sequence_length=16)
            self.assertGreater(len(tb), 0)
            # Pending upload scratch must be cleaned after upload
            pending_bins = list((work / "pending_upload").rglob("*.bin")) if (work / "pending_upload").exists() else []
            self.assertEqual(pending_bins, [])


if __name__ == "__main__":
    unittest.main()
