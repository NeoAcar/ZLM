"""Unit and end-to-end tests for Stage 0-3 benchmark prep, sampling, and HF I/O helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from scripts import prepare_benchmarks as pb
from scripts import sample_teacher_subset as sts
from scripts import stage0_io as s0

MUSL_ZLM_PREP = (
    Path(__file__).resolve().parents[1]
    / "prep"
    / "target"
    / "x86_64-unknown-linux-musl"
    / "release"
    / "zlm-prep"
)


def _turkish_doc(topic: str, word_count: int, seed_idx: int) -> str:
    vocab = [
        "Türkiye", "cumhuriyet", "bilim", "tarih", "coğrafya", "edebiyat",
        "matematik", "fizik", "kimya", "biyoloji", "toplum", "ekonomi",
        "kültür", "eğitim", "üniversite", "araştırma", "gelişme", "sistem",
        "yöntem", "analiz", "kitap", "öğrenci", "şehir", "deniz",
        "dağ", "nehir", "iklim", "tarım", "sanayi", "enerji",
    ]
    prefix = [
        "Bu", "makale", topic, "hakkında", "kapsamlı", "ve", "ayrıntılı",
        "bir", "inceleme", "sunmaktadır", f"kayıt{seed_idx}",
    ]
    words = list(prefix)
    while len(words) < word_count:
        idx = (seed_idx * 7 + len(words) * 13) % len(vocab)
        words.append(f"{vocab[idx]}{(seed_idx + len(words)) % 11}")
    return " ".join(words[:word_count]) + "."


def _write_clean_shard(
    path: Path,
    rows: list[tuple[int, str, str, str, int]],
) -> None:
    schema = pa.schema(
        [
            pa.field("doc_id", pa.uint64(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("source_doc_id", pa.string(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("char_len", pa.uint32(), nullable=False),
            pa.field("word_len", pa.uint32(), nullable=False),
            pa.field("text_hash", pa.uint64(), nullable=False),
        ]
    )
    table = pa.Table.from_arrays(
        [
            pa.array([r[0] for r in rows], type=pa.uint64()),
            pa.array([r[1] for r in rows], type=pa.string()),
            pa.array([r[2] for r in rows], type=pa.string()),
            pa.array([r[3] for r in rows], type=pa.string()),
            pa.array([len(r[3]) for r in rows], type=pa.uint32()),
            pa.array([r[4] for r in rows], type=pa.uint32()),
            pa.array([r[0] + 1000 for r in rows], type=pa.uint64()),
        ],
        schema=schema,
    )
    pq.write_table(table, path, compression="zstd")


class Stage0To3PipelineTest(unittest.TestCase):
    def test_prepare_benchmarks_export_and_static_zlm_prep_decontam(self) -> None:
        self.assertTrue(
            MUSL_ZLM_PREP.is_file(),
            f"Missing static musl binary at {MUSL_ZLM_PREP}",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_bench = root / "raw_bench"
            raw_bench.mkdir()

            with (raw_bench / "olympiad.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["id", "url", "question", "answerKey", "solution"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "id": "q-1",
                        "url": "https://example.org/q1",
                        "question": (
                            "Düzgün bir beşgenin iç açılarının toplamı kaç derecedir ve "
                            "köşegen uzunlukları nasıl hesaplanır"
                        ),
                        "answerKey": "C",
                        "solution": "Beşgenin iç açıları toplamı beş yüz kırk derecedir.",
                    }
                )

            parquet_table = pa.Table.from_pylist(
                [
                    {
                        "id": "arc-9",
                        "subject": "physics",
                        "question": "Güneş sistemindeki en büyük gezegen hangisidir ve özellikleri nelerdir?",
                        "choices": {
                            "label": ["A", "B", "C", "D"],
                            "text": ["Merkür", "Venüs", "Jüpiter gezegeni çok büyüktür", "Mars"],
                        },
                    }
                ]
            )
            pq.write_table(parquet_table, raw_bench / "arc.parquet")
            turblimp_table = pa.Table.from_pylist(
                [
                    {
                        "sentence_good": "Bu diziye bayılıyoruz.",
                        "sentence_bad": "Bu diziyi bayılıyoruz.",
                        "linguistic_phenomenon": "argument_structure_transitive",
                        "good_cue": "diziye",
                        "bad_cue": "diziyi",
                        "critical_region": "bayılıyoruz",
                        "item_id": "10",
                    },
                    {
                        "sentence_good": "Ben bu konuda hiçbir şey bilmiyorum.",
                        "sentence_bad": "Ben bu konuda hiçbir şey bilmiyorsunuz.",
                        "linguistic_phenomenon": "subject_agreement",
                        "good_cue": "bilmiyorum",
                        "bad_cue": "bilmiyorsunuz",
                        "critical_region": "bilmiyorum",
                        "item_id": "11",
                    },
                ]
            )
            pq.write_table(turblimp_table, raw_bench / "turblimp.parquet")
            cache_dir = raw_bench / ".cache" / "huggingface" / "trees"
            cache_dir.mkdir(parents=True)
            (cache_dir / "tree.json").write_text('{"path": "ignored.parquet"}', encoding="utf-8")

            bench_dir = root / "benchmarks"
            out_jsonl = bench_dir / "turkish_eval.jsonl"
            stats = pb.export_benchmark_dir(raw_bench, out_jsonl)
            self.assertEqual(stats["files"], 3)
            self.assertEqual(stats["rows"], 4)

            lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
            joined = " ".join(" ".join(item.get("texts", [])) for item in lines)
            pair_lines = [item["pair"] for item in lines if "pair" in item]
            self.assertEqual(len(pair_lines), 2)
            self.assertIn("Düzgün bir beşgenin iç açılarının toplamı", joined)
            self.assertIn("Jüpiter gezegeni çok büyüktür", joined)
            self.assertNotIn("https://example.org", joined)
            self.assertNotIn("q-1", joined)

            turblimp_texts = pb.extract_row_texts(
                {
                    "sentence_good": "Nobel ödülünü alırken kendimi gerçekten gururlu hissettim.",
                    "sentence_bad": "Nobel ödülünü alırken kendini gerçekten gururlu hissettim.",
                    "linguistic_phenomenon": "anaphor_agreement",
                    "good_cue": "kendimi",
                    "bad_cue": "kendini",
                    "critical_region": "hissettim",
                    "item_id": "2",
                }
            )
            self.assertEqual(
                turblimp_texts,
                [
                    "Nobel ödülünü alırken kendimi gerçekten gururlu hissettim.",
                    "Nobel ödülünü alırken kendini gerçekten gururlu hissettim.",
                ],
            )

            raw_docs = root / "raw_docs"
            raw_docs.mkdir()
            contaminated_doc = (
                "Düzgün bir beşgenin iç açılarının toplamı kaç derecedir ve köşegen "
                "uzunlukları nasıl hesaplanır sorusu dışında uzun bir Türkçe açıklama metni eklenmiştir. "
                + _turkish_doc("geometri", 110, 1)
            )
            clean_pii_doc = (
                "İletişim için ali.kaya@gmail.com veya 0532 456 78 90 numarasına ulaşabilirsiniz. "
                + _turkish_doc("teknoloji", 120, 2)
            )
            turblimp_pair_leak_doc = (
                "Doğru örnek: Bu diziye bayılıyoruz. Bozuk dilbilgisi örneği: Bu diziyi bayılıyoruz. "
                + _turkish_doc("dilbilim", 115, 3)
            )
            turblimp_single_clean_doc = (
                "Akşam arkadaşlarla oturup izledik, bu diziye bayılıyoruz gerçekten. "
                "Ayrıca ben bu konuda hiçbir şey bilmiyorum diyerek güldü. "
                + _turkish_doc("sinema", 125, 4)
            )
            with (raw_docs / "part_0.jsonl").open("w", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": "d1", "text": contaminated_doc}, ensure_ascii=False) + "\n")
                handle.write(json.dumps({"id": "d2", "text": clean_pii_doc}, ensure_ascii=False) + "\n")
                handle.write(json.dumps({"id": "d3", "text": turblimp_pair_leak_doc}, ensure_ascii=False) + "\n")
                handle.write(json.dumps({"id": "d4", "text": turblimp_single_clean_doc}, ensure_ascii=False) + "\n")

            stage1_dir = root / "stage1"
            subprocess.run(
                [
                    str(MUSL_ZLM_PREP),
                    "clean",
                    "--input",
                    str(raw_docs),
                    "--source",
                    "tascib",
                    "--output",
                    str(stage1_dir),
                    "--id-col",
                    "id",
                    "--threads",
                    "2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            clean_dir = root / "clean"
            dedup_work = root / "dedup_work"
            res = subprocess.run(
                [
                    str(MUSL_ZLM_PREP),
                    "dedup",
                    "--input",
                    str(stage1_dir),
                    "--output",
                    str(clean_dir),
                    "--work-dir",
                    str(dedup_work),
                    "--buckets",
                    "8",
                    "--benchmarks",
                    str(bench_dir),
                    "--mask-pii",
                    "--threads",
                    "2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            dedup_report = json.loads(res.stdout.strip())
            self.assertEqual(dedup_report["decontam_dropped"], 2)
            self.assertEqual(dedup_report["kept_rows"], 2)
            self.assertEqual(dedup_report["pii_masked"]["emails"], 1)
            self.assertEqual(dedup_report["pii_masked"]["phones"], 1)

            out_rows = pq.read_table(next(clean_dir.glob("part-*.parquet"))).to_pylist()
            self.assertEqual(len(out_rows), 2)
            joined_out = "\n".join(row["text"] for row in out_rows)
            self.assertNotIn("ali.kaya@gmail.com", joined_out)
            self.assertNotIn("0532 456 78 90", joined_out)
            self.assertIn("bu diziye bayılıyoruz gerçekten", joined_out)
            self.assertNotIn("Bu diziyi bayılıyoruz", joined_out)

    def test_compute_source_targets_and_stratified_sampler(self) -> None:
        avail = {
            "tascib": 500,
            "finepdfs": 100,
            "finewiki": 20,
            "academic-theses": 50,
        }
        requested = {
            "tascib": 140,
            "finepdfs": 30,
            "finewiki": 30,
            "academic-theses": 30,
        }
        resolved = sts.compute_source_targets(avail, requested)
        self.assertEqual(resolved["finewiki"], 20)
        self.assertEqual(resolved["tascib"], 150)
        self.assertEqual(sum(resolved.values()), 230)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "clean_shards"
            in_dir.mkdir()

            rows_shard_0 = []
            rows_shard_1 = []
            doc_id = 1
            lengths = [80, 220, 550, 1150]
            spec = [
                ("tascib", 120),
                ("finepdfs", 40),
                ("finewiki", 20),
                ("academic-theses", 20),
            ]
            for src, count in spec:
                for i in range(count):
                    wlen = lengths[i % len(lengths)]
                    row = (doc_id, src, f"{src}-{i}", _turkish_doc(src, 30, doc_id), wlen)
                    if doc_id % 2 == 0:
                        rows_shard_0.append(row)
                    else:
                        rows_shard_1.append(row)
                    doc_id += 1

            _write_clean_shard(in_dir / "shard_00000.parquet", rows_shard_0)
            _write_clean_shard(in_dir / "shard_00001.parquet", rows_shard_1)

            targets = {"tascib": 60, "finepdfs": 20, "finewiki": 10, "academic-theses": 10}
            out_a = root / "sample_a"
            out_b = root / "sample_b"

            rep_a = sts.sample_teacher_subset(
                input_dir=in_dir,
                output_dir=out_a,
                source_targets=targets,
                split_counts=(80, 10, 10),
                seed=137,
                shard_rows=25,
            )
            rep_b = sts.sample_teacher_subset(
                input_dir=in_dir,
                output_dir=out_b,
                source_targets=targets,
                split_counts=(80, 10, 10),
                seed=137,
                shard_rows=25,
            )

            self.assertEqual(rep_a["selected_rows"], 100)
            self.assertEqual(rep_a["splits"]["train"]["rows"], 80)
            self.assertEqual(rep_a["splits"]["cal"]["rows"], 10)
            self.assertEqual(rep_a["splits"]["test"]["rows"], 10)
            self.assertEqual(rep_a["selected_by_source"], targets)

            for src_bins in rep_a["selected_by_stratum"].values():
                self.assertEqual(set(src_bins.keys()), {"short_lt_150", "medium_150_399", "long_400_999", "xlong_ge_1000"})

            ids_a: dict[str, list[int]] = {}
            ids_b: dict[str, list[int]] = {}
            all_ids: list[int] = []
            for split in ("train", "cal", "test"):
                tbl_a = pq.read_table(out_a / split)
                tbl_b = pq.read_table(out_b / split)
                self.assertEqual(tbl_a.schema, sts.OUTPUT_SCHEMA)
                ids_a[split] = tbl_a["doc_id"].to_pylist()
                ids_b[split] = tbl_b["doc_id"].to_pylist()
                all_ids.extend(ids_a[split])
                self.assertTrue(all(v == split for v in tbl_a["split"].to_pylist()))

            self.assertEqual(ids_a, ids_b)
            self.assertEqual(len(all_ids), 100)
            self.assertEqual(len(set(all_ids)), 100)

    def test_iter_pending_uploads_skips_existing_remote_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train").mkdir()
            (root / "cal").mkdir()
            (root / "train" / "shard_00000.parquet").write_bytes(b"a")
            (root / "train" / "shard_00001.parquet").write_bytes(b"b")
            (root / "cal" / "shard_00000.parquet").write_bytes(b"c")

            existing = {"teacher_sample/train/shard_00000.parquet"}
            pending = s0.iter_pending_uploads(root, "teacher_sample/", existing)
            remote_paths = [remote for _, remote in pending]
            self.assertEqual(
                remote_paths,
                [
                    "teacher_sample/cal/shard_00000.parquet",
                    "teacher_sample/train/shard_00001.parquet",
                ],
            )

    def test_streaming_batch_clean_with_mhb_id_offset_and_dedup(self) -> None:
        self.assertTrue(
            MUSL_ZLM_PREP.is_file(),
            f"Missing static musl binary at {MUSL_ZLM_PREP}",
        )
        batches = s0.plan_stream_batches(["b.jsonl", "a.jsonl", "c.jsonl"], batch_files=2)
        self.assertEqual(batches, [["a.jsonl", "b.jsonl"], ["c.jsonl"]])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_repo = root / "remote_repo"
            src_repo.mkdir()

            def distinct_doc(doc_num: int, tag: str) -> str:
                stop = ["ve", "bir", "bu", "için", "ile", "olan", "gibi", "daha", "çok", "Türkiye"]
                words = [f"{tag}{doc_num}giriş", "hakkında", "kapsamlı", "ve", "ayrıntılı", "bir", "inceleme"]
                while len(words) < 115:
                    j = len(words)
                    words.append(stop[j % len(stop)] if j % 3 == 0 else f"{tag}terim{doc_num}x{j}")
                return " ".join(words) + "."

            dup_text = distinct_doc(99, "fizik")
            for idx, fname in enumerate(["a.jsonl", "b.jsonl", "c.jsonl"]):
                rows = [
                    {"id": f"{fname}-0", "text": distinct_doc(idx * 2 + 1, "kimya")},
                    {"id": f"{fname}-1", "text": dup_text if idx in (0, 2) else distinct_doc(idx * 2 + 2, "biyoloji")},
                ]
                with (src_repo / fname).open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

            def fake_fetch(batch_files: list[str], batch_raw: Path, batch_cache: Path) -> Path:
                batch_raw.mkdir(parents=True, exist_ok=True)
                batch_cache.mkdir(parents=True, exist_ok=True)
                for fname in batch_files:
                    (batch_raw / fname).write_text((src_repo / fname).read_text(encoding="utf-8"), encoding="utf-8")
                return batch_raw

            raw_dir = root / "raw"
            stage1_dir = root / "stage1"
            merged = s0.run_stream_clean_batches(
                source="tascib",
                batches=batches,
                raw_dir=raw_dir,
                output_dir=stage1_dir,
                zlm_prep=MUSL_ZLM_PREP,
                text_col="text",
                min_words=100,
                shard_rows=1000,
                seed=137,
                threads=2,
                download_batch_fn=fake_fetch,
            )
            self.assertEqual(merged["batches"], 2)
            self.assertEqual(merged["input_rows"], 6)
            self.assertEqual(merged["kept_rows"], 6)
            self.assertTrue((stage1_dir / "stage1-report.json").is_file())
            self.assertTrue((stage1_dir / "stage1-report.md").is_file())
            self.assertEqual(list(raw_dir.iterdir()), [])

            mhb_files = sorted(stage1_dir.rglob("*.parquet.mhb"))
            self.assertEqual(len(mhb_files), 2)

            stage1_tables = [pq.read_table(p) for p in sorted(stage1_dir.rglob("part-*.parquet"))]
            all_stage1_ids = [doc_id for tbl in stage1_tables for doc_id in tbl["doc_id"].to_pylist()]
            self.assertEqual(len(all_stage1_ids), 6)
            self.assertEqual(len(set(all_stage1_ids)), 6)

            clean_dir = root / "clean"
            work_dir = root / "work"
            res = subprocess.run(
                [
                    str(MUSL_ZLM_PREP),
                    "dedup",
                    "--input",
                    str(stage1_dir),
                    "--output",
                    str(clean_dir),
                    "--work-dir",
                    str(work_dir),
                    "--buckets",
                    "8",
                    "--seed",
                    "137",
                    "--mask-pii",
                    "--threads",
                    "2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            dedup_report = json.loads(res.stdout.strip())
            self.assertEqual(dedup_report["input_rows"], 6)
            self.assertEqual(dedup_report["exact_dup_dropped"], 1)
            self.assertEqual(dedup_report["kept_rows"], 5)

    def test_download_hf_batch_resilient_recovers_with_https_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw" / "batch_0000"
            cache_dir = root / "raw" / "cache_0000"
            calls: list[dict[str, object]] = []
            sleeps: list[float] = []

            def fake_runner(
                cmd: list[str],
                *,
                env: dict[str, str],
                check: bool,
                capture_output: bool,
                text: bool,
            ) -> subprocess.CompletedProcess[str]:
                self.assertFalse(check)
                self.assertTrue(capture_output)
                self.assertTrue(text)
                calls.append({"cmd": list(cmd), "env": dict(env)})
                attempt = len(calls)

                if attempt == 1:
                    self.assertNotIn("HF_HUB_DISABLE_XET", env)
                    self.assertEqual(env["HF_XET_CACHE"], str(cache_dir / "xet"))
                    (raw_dir / "data").mkdir(parents=True, exist_ok=True)
                    (raw_dir / "data" / "0000.jsonl").write_text("{}\n", encoding="utf-8")
                    dl_cache = raw_dir / ".cache" / "huggingface" / "download"
                    dl_cache.mkdir(parents=True, exist_ok=True)
                    (dl_cache / "0000.metadata").write_text("ok", encoding="utf-8")
                    (dl_cache / "0001.incomplete").write_text("partial", encoding="utf-8")
                    (dl_cache / "0001.lock").write_text("locked", encoding="utf-8")
                    (cache_dir / "xet").mkdir(parents=True, exist_ok=True)
                    (cache_dir / "xet" / "junk").write_text("x", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 124, stdout="", stderr="xet hung")

                if attempt == 2:
                    self.assertFalse(cache_dir.exists())
                    self.assertTrue((raw_dir / "data" / "0000.jsonl").is_file())
                    self.assertTrue((raw_dir / ".cache" / "huggingface" / "download" / "0000.metadata").is_file())
                    self.assertFalse((raw_dir / ".cache" / "huggingface" / "download" / "0001.incomplete").exists())
                    self.assertFalse((raw_dir / ".cache" / "huggingface" / "download" / "0001.lock").exists())
                    return subprocess.CompletedProcess(cmd, 124, stdout="", stderr="xet hung again")

                self.assertEqual(env.get("HF_HUB_DISABLE_XET"), "1")
                (raw_dir / "data" / "0001.jsonl").write_text("{}\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            out = s0.download_hf_batch_resilient(
                "tascib",
                ["data/0000.jsonl", "data/0001.jsonl"],
                raw_dir,
                cache_dir,
                workers=8,
                timeout_s=300,
                max_attempts=5,
                runner=fake_runner,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(out, raw_dir)
            self.assertEqual(len(calls), 3)
            self.assertEqual(sleeps, [5.0, 10.0])

            cmd0 = calls[0]["cmd"]
            cmd1 = calls[1]["cmd"]
            cmd2 = calls[2]["cmd"]
            self.assertEqual(cmd0[:4], ["timeout", "--kill-after=15s", "300s", cmd0[3]])
            self.assertEqual(cmd0[cmd0.index("--workers") + 1], "8")
            self.assertEqual(cmd1[cmd1.index("--workers") + 1], "4")
            self.assertEqual(cmd2[cmd2.index("--workers") + 1], "16")
            self.assertNotIn("HF_HUB_DISABLE_XET", calls[1]["env"])

            manifest = raw_dir.parent / f".{raw_dir.name}_files.json"
            self.assertFalse(manifest.exists())

    def test_download_hf_batch_resilient_raises_after_exhaustion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw" / "batch_0001"
            cache_dir = root / "raw" / "cache_0001"
            sleeps: list[float] = []

            def failing_runner(
                cmd: list[str],
                *,
                env: dict[str, str],
                check: bool,
                capture_output: bool,
                text: bool,
            ) -> subprocess.CompletedProcess[str]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="network error")

            with self.assertRaises(RuntimeError) as ctx:
                s0.download_hf_batch_resilient(
                    "tascib",
                    ["data/0000.jsonl"],
                    raw_dir,
                    cache_dir,
                    workers=8,
                    timeout_s=300,
                    max_attempts=3,
                    runner=failing_runner,
                    sleep_fn=sleeps.append,
                )

            self.assertIn("last_rc=1", str(ctx.exception))
            self.assertIn("network error", str(ctx.exception))
            self.assertEqual(sleeps, [5.0, 10.0])
            self.assertFalse((raw_dir.parent / f".{raw_dir.name}_files.json").exists())

    def test_unified_stream_clean_cross_source_prefetch_and_dedup(self) -> None:
        self.assertTrue(
            MUSL_ZLM_PREP.is_file(),
            f"Missing static musl binary at {MUSL_ZLM_PREP}",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_repo = root / "remote_repo"
            src_repo.mkdir()

            def distinct_doc(doc_num: int, tag: str) -> str:
                stop = ["ve", "bir", "bu", "için", "ile", "olan", "gibi", "daha", "çok", "Türkiye"]
                words = [f"{tag}{doc_num}giriş", "hakkında", "kapsamlı", "ve", "ayrıntılı", "bir", "inceleme"]
                while len(words) < 115:
                    j = len(words)
                    words.append(stop[j % len(stop)] if j % 3 == 0 else f"{tag}terim{doc_num}x{j}")
                return " ".join(words) + "."

            shared_dup = distinct_doc(4, "ortak")
            files_data = {
                "fw_0.jsonl": [
                    {"id": "fw-0", "text": distinct_doc(1, "tarih")},
                    {"id": "fw-1", "text": shared_dup},
                ],
                "ts_0.jsonl": [
                    {"id": "ts-0", "text": distinct_doc(2, "kimya")},
                ],
                "ts_1.jsonl": [
                    {"id": "ts-1", "text": shared_dup},
                    {"id": "ts-2", "text": distinct_doc(3, "fizik")},
                ],
            }
            for fname, rows in files_data.items():
                with (src_repo / fname).open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

            jobs = [
                s0.StreamBatchJob(
                    source="finewiki",
                    batch_idx=0,
                    total_batches=1,
                    files=("fw_0.jsonl",),
                    text_col="text",
                    min_words=50,
                ),
                s0.StreamBatchJob(
                    source="tascib",
                    batch_idx=0,
                    total_batches=2,
                    files=("ts_0.jsonl",),
                    text_col="text",
                    min_words=100,
                ),
                s0.StreamBatchJob(
                    source="tascib",
                    batch_idx=1,
                    total_batches=2,
                    files=("ts_1.jsonl",),
                    text_col="text",
                    min_words=100,
                ),
            ]
            fetched_order: list[tuple[str, int]] = []

            def fake_fetch(job: s0.StreamBatchJob, batch_raw: Path, batch_cache: Path) -> Path:
                batch_raw.mkdir(parents=True, exist_ok=True)
                batch_cache.mkdir(parents=True, exist_ok=True)
                fetched_order.append((job.source, job.batch_idx))
                for fname in job.files:
                    (batch_raw / fname).write_text((src_repo / fname).read_text(encoding="utf-8"), encoding="utf-8")
                return batch_raw

            raw_root = root / "raw"
            stage1_root = root / "stage1"
            merged = s0.run_unified_stream_clean(
                jobs,
                raw_root,
                stage1_root,
                MUSL_ZLM_PREP,
                shard_rows=1000,
                seed=137,
                threads=2,
                prefetch_depth=3,
                download_batch_fn=fake_fetch,
            )

            self.assertEqual(fetched_order, [("finewiki", 0), ("tascib", 0), ("tascib", 1)])
            self.assertEqual(merged["finewiki"]["kept_rows"], 2)
            self.assertEqual(merged["tascib"]["kept_rows"], 3)
            self.assertEqual(list(raw_root.iterdir()), [])

            for source in ("finewiki", "tascib"):
                self.assertTrue((stage1_root / source / "stage1-report.json").is_file())
                self.assertTrue((stage1_root / source / "stage1-report.md").is_file())
                self.assertTrue(list((stage1_root / source).rglob("*.parquet.mhb")))

            clean_dir = root / "clean"
            work_dir = root / "work"
            res = subprocess.run(
                [
                    str(MUSL_ZLM_PREP),
                    "dedup",
                    "--input",
                    str(stage1_root / "finewiki"),
                    str(stage1_root / "tascib"),
                    "--output",
                    str(clean_dir),
                    "--work-dir",
                    str(work_dir),
                    "--buckets",
                    "8",
                    "--seed",
                    "137",
                    "--mask-pii",
                    "--threads",
                    "2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            dedup_report = json.loads(res.stdout.strip())
            self.assertEqual(dedup_report["input_rows"], 5)
            self.assertEqual(dedup_report["exact_dup_dropped"], 1)
            self.assertEqual(dedup_report["kept_rows"], 4)

    def test_token_bucket_throttles_bytes(self) -> None:
        sleeps: list[float] = []
        bucket = s0._TokenBucket(rate_bytes_per_sec=100_000_000.0)
        bucket.consume(500_000, sleep_fn=sleeps.append)
        self.assertEqual(sleeps, [])
        bucket.consume(10_000_000, sleep_fn=sleeps.append)
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 0.04)

    def test_download_hf_batch_resilient_rate_limited_mode_passes_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw" / "batch_0000"
            cache_dir = root / "raw" / "cache_0000"
            calls: list[dict[str, object]] = []

            def ok_runner(
                cmd: list[str],
                *,
                env: dict[str, str],
                check: bool,
                capture_output: bool,
                text: bool,
            ) -> subprocess.CompletedProcess[str]:
                calls.append({"cmd": list(cmd), "env": dict(env)})
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            out = s0.download_hf_batch_resilient(
                "tascib",
                ["data/0000.jsonl"],
                raw_dir,
                cache_dir,
                workers=4,
                timeout_s=900,
                max_attempts=5,
                max_rate_mbps=800.0,
                runner=ok_runner,
            )
            self.assertEqual(out, raw_dir)
            self.assertEqual(len(calls), 1)
            cmd0 = calls[0]["cmd"]
            env0 = calls[0]["env"]
            self.assertEqual(env0.get("HF_HUB_DISABLE_XET"), "1")
            self.assertEqual(cmd0[cmd0.index("--workers") + 1], "4")
            self.assertEqual(cmd0[cmd0.index("--max-rate-mbps") + 1], "800.0")

    def test_download_hf_batch_resilient_fast_fails_on_network_unreachable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw" / "batch_0001"
            cache_dir = root / "raw" / "cache_0001"
            sleeps: list[float] = []
            calls = 0

            def unreachable_runner(
                cmd: list[str],
                *,
                env: dict[str, str],
                check: bool,
                capture_output: bool,
                text: bool,
            ) -> subprocess.CompletedProcess[str]:
                nonlocal calls
                calls += 1
                (raw_dir / "data").mkdir(parents=True, exist_ok=True)
                (raw_dir / "data" / ".0000.jsonl.incomplete").write_text("partial", encoding="utf-8")
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout="",
                    stderr="[Errno 101] Network is unreachable",
                )

            with self.assertRaises(RuntimeError) as ctx:
                s0.download_hf_batch_resilient(
                    "tascib",
                    ["data/0000.jsonl"],
                    raw_dir,
                    cache_dir,
                    workers=4,
                    timeout_s=900,
                    max_attempts=5,
                    max_rate_mbps=800.0,
                    runner=unreachable_runner,
                    sleep_fn=sleeps.append,
                )

            self.assertEqual(calls, 2)
            self.assertEqual(sleeps, [5.0])
            self.assertIn("after 2 attempts", str(ctx.exception))
            self.assertFalse((raw_dir / "data" / ".0000.jsonl.incomplete").exists())

    def test_download_repo_files_resilient_passes_repo_type_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "model"
            cache_dir = root / "cache"
            seen_cmds: list[list[str]] = []

            def ok_runner(
                cmd: list[str],
                *,
                env: dict[str, str],
                check: bool,
                capture_output: bool,
                text: bool,
            ) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            out = s0.download_repo_files_resilient(
                "baselabs/elephant-1",
                ["config.json", "model.safetensors"],
                raw_dir,
                cache_dir,
                revision="main",
                repo_type="model",
                workers=4,
                max_rate_mbps=800.0,
                runner=ok_runner,
            )
            self.assertEqual(out, raw_dir)
            self.assertEqual(len(seen_cmds), 1)
            cmd = seen_cmds[0]
            self.assertEqual(cmd[cmd.index("--repo-id") + 1], "baselabs/elephant-1")
            self.assertEqual(cmd[cmd.index("--revision") + 1], "main")
            self.assertEqual(cmd[cmd.index("--repo-type") + 1], "model")
            self.assertEqual(cmd[cmd.index("--max-rate-mbps") + 1], "800.0")


if __name__ == "__main__":
    unittest.main()
