"""Unit and streaming tests for Stage 5.5 HF corpus curation (Option B)."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts import curate_corpus_hf as cur
from scripts.label_common import GENRE_LABELS, QUALITY_LEVELS, TOPIC_LABELS
from scripts.score_corpus_modernbert import SCORE_SCHEMA


def _make_clean_and_score_pair(clean_path: Path, score_path: Path, specs: list[tuple[int, str, float, float, str, str]]) -> None:
    clean_rows = []
    score_rows = []
    for doc_id, src, q_score, nsfw, g_name, t_name in specs:
        txt = f"Turkish sample document {doc_id} for {src} genre {g_name} topic {t_name}."
        clean_rows.append(
            {
                "doc_id": doc_id,
                "source": src,
                "source_doc_id": f"{src}:{doc_id}",
                "text": txt,
                "char_len": len(txt),
                "word_len": len(txt.split()),
                "text_hash": doc_id * 31,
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
                "topic_id": TOPIC_LABELS.index(t_name),
                "topic_prob": 0.85,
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
    pq.write_table(pa.Table.from_pylist(clean_rows, schema=clean_schema), clean_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(score_rows, schema=SCORE_SCHEMA), score_path, compression="zstd")


class Stage55CurationTest(unittest.TestCase):
    def test_curation_rule_1a_and_empty_split_schema(self) -> None:
        rule = cur.CurationRule(
            min_quality=2.50,
            max_nsfw_prob=0.25,
            commercial_min_quality=2.80,
            exclude_genres=("other_unclear",),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_dir = root / "clean"
            scores_dir = root / "scores"
            out_dir = root / "out"
            clean_dir.mkdir()
            scores_dir.mkdir()

            _make_clean_and_score_pair(
                clean_dir / "part-000000.parquet",
                scores_dir / "part-000000.parquet",
                [
                    (1, "tascib", 2.49, 0.01, "news", "politics_society"),
                    (2, "tascib", 3.10, 0.25, "news", "politics_society"),
                    (3, "tascib", 2.95, 0.02, "other_unclear", "daily_life"),
                    (4, "tascib", 2.65, 0.01, "commercial", "economy_business"),
                    (5, "tascib", 2.90, 0.01, "commercial", "economy_business"),
                    (6, "finewiki", 2.55, 0.01, "reference", "history_geography"),
                ],
            )
            # Second shard where 100% of rows pass (tests 0-row filtered_out Parquet write)
            _make_clean_and_score_pair(
                clean_dir / "part-000001.parquet",
                scores_dir / "part-000001.parquet",
                [
                    (7, "academic-theses", 3.60, 0.00, "academic", "science"),
                    (8, "finepdfs", 3.20, 0.00, "opinion", "education"),
                ],
            )

            rep = cur.curate_local_directory(clean_dir, scores_dir, out_dir, rule, workers=1, row_group_size=2)
            self.assertEqual(rep["input_docs"], 8)
            self.assertEqual(rep["curated_docs"], 4)
            self.assertEqual(rep["filtered_docs"], 4)

            c0 = pq.read_table(out_dir / "curated" / "part-000000.parquet")
            f0 = pq.read_table(out_dir / "filtered_out" / "part-000000.parquet")
            f1 = pq.read_table(out_dir / "filtered_out" / "part-000001.parquet")

            self.assertEqual(c0.schema, cur.CURATED_SCHEMA)
            self.assertEqual(f1.schema, cur.CURATED_SCHEMA)
            self.assertEqual(f1.num_rows, 0)
            self.assertEqual(c0["doc_id"].to_pylist(), [5, 6])
            self.assertEqual(f0["doc_id"].to_pylist(), [1, 2, 3, 4])
            self.assertEqual(c0["genre_label"].to_pylist(), ["commercial", "reference"])
            self.assertEqual(c0["topic_label"].to_pylist(), ["economy_business", "history_geography"])

            readme = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("config_name: curated", readme)
            self.assertIn("config_name: full", readme)
            self.assertIn("config_name: filtered_out", readme)
            self.assertIn("config_name: clean_unlabeled", readme)

    def test_streaming_curation_resume_and_readme(self) -> None:
        rule = cur.CurationRule()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / "remote"
            work = root / "work"
            (remote / "clean").mkdir(parents=True)
            (remote / "scores").mkdir(parents=True)
            (remote / "curated").mkdir(parents=True)
            (remote / "filtered_out").mkdir(parents=True)

            _make_clean_and_score_pair(
                remote / "clean" / "part-000000.parquet",
                remote / "scores" / "part-000000.parquet",
                [(10, "tascib", 3.1, 0.01, "news", "science")],
            )
            _make_clean_and_score_pair(
                remote / "clean" / "part-000001.parquet",
                remote / "scores" / "part-000001.parquet",
                [(11, "tascib", 1.2, 0.01, "news", "science"), (12, "finepdfs", 3.3, 0.0, "academic", "law")],
            )
            # Simulate part-000000 already curated on HF before resume
            cur.curate_shard_pair(
                remote / "clean" / "part-000000.parquet",
                remote / "scores" / "part-000000.parquet",
                remote / "curated" / "part-000000.parquet",
                remote / "filtered_out" / "part-000000.parquet",
                rule,
            )

            readme_calls: list[str] = []

            def list_fn(repo_id: str, prefix: str) -> list[str]:
                p = remote / prefix
                if not p.is_dir():
                    return []
                return [f"{prefix}/{f.name}" for f in sorted(p.glob("*.parquet"))]

            def dl_fn(files, raw_dir: Path, cache_dir: Path) -> Path:
                for rel in files:
                    dest = raw_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(remote / rel, dest)
                return raw_dir

            def ul_fn(local_dir: Path, path_in_repo: str) -> None:
                dest_dir = remote / path_in_repo
                dest_dir.mkdir(parents=True, exist_ok=True)
                for f in local_dir.glob("*"):
                    if f.is_file():
                        shutil.copy2(f, dest_dir / f.name)

            rep = cur.run_streaming_curation(
                repo_id="mock/zlm",
                work_dir=work,
                rule=rule,
                chunk_files=1,
                prefetch_depth=1,
                workers=1,
                list_files_fn=list_fn,
                download_fn=dl_fn,
                upload_fn=ul_fn,
                update_readme_fn=lambda r, txt: readme_calls.append(txt),
            )
            self.assertEqual(rep["shards"], 2)
            self.assertEqual(rep["input_docs"], 3)
            self.assertEqual(rep["curated_docs"], 2)
            self.assertEqual(rep["filtered_docs"], 1)
            self.assertTrue((remote / "curated" / "part-000001.parquet").is_file())
            self.assertTrue((remote / "filtered_out" / "part-000001.parquet").is_file())
            self.assertTrue((remote / "reports" / "curation" / "curation_report.json").is_file())
            self.assertEqual(len(readme_calls), 1)
            self.assertIn("curated/*.parquet", readme_calls[0])


if __name__ == "__main__":
    unittest.main()
