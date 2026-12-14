"""Unit tests for BILGE curation, analytics aggregation, and tokens README generation."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from scripts.curate_corpus_hf import CURATED_SCHEMA
from scripts.label_common import GENRE_LABELS, QUALITY_LEVELS, TOPIC_LABELS
from scripts.publish_bilge_to_zlm import _render_tokens_readme, curate_bilge_shards


def _write_fake_shard_pair(clean_path: Path, score_path: Path, offset: int) -> None:
    clean_tbl = pa.table(
        {
            "doc_id": pa.array([offset + 1, offset + 2, offset + 3], type=pa.uint64()),
            "source": pa.array(["bilge-math", "bilge-web", "bilge-stories"], type=pa.string()),
            "source_doc_id": pa.array(["m1", "w1", "s1"], type=pa.string()),
            "text": pa.array(["Matematik sorusu.", "Spam içerik.", "Güzel hikaye."], type=pa.string()),
            "char_len": pa.array([17, 12, 13], type=pa.uint32()),
            "word_len": pa.array([20, 10, 30], type=pa.uint32()),
            "text_hash": pa.array([101, 102, 103], type=pa.uint64()),
        }
    )
    pq.write_table(clean_tbl, clean_path)

    q_probs = pa.array(
        [[0.0, 0.0, 0.0, 0.2, 0.8, 0.0], [0.8, 0.2, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
        type=pa.list_(pa.float16(), len(QUALITY_LEVELS)),
    )
    g_probs = pa.array([[1.0 / len(GENRE_LABELS)] * len(GENRE_LABELS)] * 3, type=pa.list_(pa.float16(), len(GENRE_LABELS)))
    t_probs = pa.array([[1.0 / len(TOPIC_LABELS)] * len(TOPIC_LABELS)] * 3, type=pa.list_(pa.float16(), len(TOPIC_LABELS)))
    score_tbl = pa.table(
        {
            "doc_id": pa.array([offset + 1, offset + 2, offset + 3], type=pa.uint64()),
            "quality_score": pa.array([3.8, 1.2, 3.0], type=pa.float32()),
            "quality_probs": q_probs,
            "nsfw_prob": pa.array([0.01, 0.60, 0.02], type=pa.float32()),
            "genre_id": pa.array([GENRE_LABELS.index("academic"), GENRE_LABELS.index("commercial"), GENRE_LABELS.index("literary")], type=pa.int32()),
            "genre_prob": pa.array([0.9, 0.8, 0.85], type=pa.float32()),
            "genre_probs": g_probs,
            "topic_id": pa.array([TOPIC_LABELS.index("mathematics"), TOPIC_LABELS.index("other_unclear"), TOPIC_LABELS.index("culture_arts")], type=pa.int32()),
            "topic_prob": pa.array([0.95, 0.7, 0.8], type=pa.float32()),
            "topic_probs": t_probs,
        }
    )
    pq.write_table(score_tbl, score_path)


class PublishBilgeToZlmTest(unittest.TestCase):
    def test_curate_bilge_shards_schema_numbering_and_analytics(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_dir = root / "clean"
            scores_dir = root / "scores"
            out_dir = root / "parquet"
            rep_dir = root / "reports"
            clean_dir.mkdir()
            scores_dir.mkdir()
            _write_fake_shard_pair(clean_dir / "part-000000.parquet", scores_dir / "part-000000.parquet", 0)
            _write_fake_shard_pair(clean_dir / "part-000001.parquet", scores_dir / "part-000001.parquet", 100)

            rep = curate_bilge_shards(
                clean_dir=clean_dir,
                scores_dir=scores_dir,
                output_dir=out_dir,
                reports_dir=rep_dir,
                start_index=1104,
                workers=1,
            )
            self.assertEqual(rep["start_index"], 1104)
            self.assertEqual(rep["end_index"], 1105)
            self.assertEqual(rep["input_docs"], 6)
            self.assertEqual(rep["curated_docs"], 4)
            self.assertEqual(rep["filtered_docs"], 2)
            self.assertEqual(rep["curated_words"], 100)

            cur0 = pq.read_table(out_dir / "curated" / "part-001104.parquet")
            fil0 = pq.read_table(out_dir / "filtered_out" / "part-001104.parquet")
            self.assertEqual(cur0.schema, CURATED_SCHEMA)
            self.assertEqual(fil0.schema, CURATED_SCHEMA)
            self.assertEqual(cur0.num_rows, 2)
            self.assertEqual(fil0.num_rows, 1)
            self.assertTrue((out_dir / "curated" / "part-001105.parquet").is_file())

            analytics = json.loads((rep_dir / "bilge_analytics.json").read_text(encoding="utf-8"))
            self.assertEqual(analytics["curated"]["docs"], 4)
            self.assertEqual(analytics["curated"]["topic"]["mathematics"]["docs"], 2)
            self.assertEqual(analytics["curated"]["genre"]["literary"]["words"], 60)
            self.assertEqual(analytics["full"]["nsfw_bins"][">=0.50"], 2)

    def test_tokens_readme_renders_valid_yaml_and_totals(self) -> None:
        merged = {
            "train": {"documents": 100, "words": 1000, "tokens": 1500, "bytes": 3000, "shards": [{"file": "a"}] * 3},
            "cooldown": {"documents": 20, "words": 200, "tokens": 300, "bytes": 600, "shards": [{"file": "b"}]},
            "val": {"documents": 5, "words": 50, "tokens": 75, "bytes": 150, "shards": [{"file": "c"}]},
        }
        md = _render_tokens_readme(merged)
        fm = yaml.safe_load(md.split("---", 2)[1])
        self.assertEqual(fm["license"], "cc-by-sa-4.0")
        self.assertIn("1,875", md)
        self.assertIn("github.com/NeoAcar/ZLM", md)
        self.assertIn("BILGE-Synthetic-Math", md)


if __name__ == "__main__":
    unittest.main()
