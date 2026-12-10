"""Unit and end-to-end tests for Stage 4-5 labeling, student training, calibration, and scoring."""

from __future__ import annotations

import ast
import builtins
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from scripts import label_common as lc
from scripts import label_teacher_elephant as lte
from scripts import score_corpus_modernbert as scm
from scripts import train_student_modernbert as tsm


def _build_tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
    }
    words = [f"w{i}" for i in range(252)]
    for i, w in enumerate(words, start=4):
        vocab[w] = i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


def _tiny_backbone() -> ModernBertModel:
    cfg = ModernBertConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        max_position_embeddings=512,
    )
    cfg._attn_implementation = "sdpa"
    return ModernBertModel(cfg)


def _synthetic_text(doc_idx: int, length: int = 24) -> str:
    tokens = [f"w{((doc_idx * 17 + j * 13) % 240) + 4}" for j in range(length)]
    return " ".join(tokens)


def _write_sample_and_label_split(
    sample_dir: Path,
    labels_dir: Path,
    split: str,
    start_id: int,
    count: int,
    rng: np.random.Generator,
) -> None:
    (sample_dir / split).mkdir(parents=True, exist_ok=True)
    doc_ids = list(range(start_id, start_id + count))
    texts = [_synthetic_text(d, 20 + (d % 40)) for d in doc_ids]
    sources = ["tascib" if d % 2 == 0 else "finepdfs" for d in doc_ids]
    word_lens = [len(t.split()) for t in texts]

    sample_tbl = pa.table(
        {
            "doc_id": pa.array(doc_ids, type=pa.uint64()),
            "source": pa.array(sources, type=pa.string()),
            "source_doc_id": pa.array([f"src-{d}" for d in doc_ids], type=pa.string()),
            "text": pa.array(texts, type=pa.string()),
            "char_len": pa.array([len(t) for t in texts], type=pa.uint32()),
            "word_len": pa.array(word_lens, type=pa.uint32()),
            "text_hash": pa.array([d * 101 for d in doc_ids], type=pa.uint64()),
            "split": pa.array([split] * count, type=pa.string()),
        }
    )
    pq.write_table(sample_tbl, sample_dir / split / "shard_00000.parquet", compression="zstd")

    q_probs = rng.dirichlet(np.ones(len(lc.QUALITY_LEVELS)), size=count).astype(np.float32)
    n_probs = rng.uniform(0.02, 0.98, size=count).astype(np.float32)
    g_probs = rng.dirichlet(np.ones(len(lc.GENRE_LABELS)), size=count).astype(np.float32)
    t_probs = rng.dirichlet(np.ones(len(lc.TOPIC_LABELS)), size=count).astype(np.float32)

    lte._write_label_shard(
        labels_dir / split / "shard_00000.parquet",
        {"doc_id": doc_ids, "source": sources, "split": [split] * count, "word_len": word_lens},
        {"quality": q_probs, "nsfw": n_probs, "genre": g_probs, "topic": t_probs},
    )


class Stage4And5PipelineTest(unittest.TestCase):
    def test_taxonomy_and_head_mid_tail_excerpting(self) -> None:
        self.assertEqual(len(lc.QUALITY_LEVELS), 6)
        self.assertEqual(len(lc.GENRE_LABELS), 10)
        self.assertEqual(len(lc.TOPIC_LABELS), 15)
        self.assertIn("official_legal", lc.GENRE_LABELS)
        self.assertIn("education", lc.TOPIC_LABELS)

        qs = lc.build_elephant_questions()
        self.assertEqual(set(qs.keys()), {"quality", "nsfw", "genre", "topic"})
        self.assertEqual(qs["quality"]["type"], "score")
        self.assertEqual(qs["nsfw"]["type"], "noul")

        seq = list(range(100))
        self.assertEqual(lc.slice_head_mid_tail(seq, 120), seq)
        sliced = lc.slice_head_mid_tail(list(range(900)), 512)
        self.assertEqual(len(sliced), 512)
        self.assertEqual(sliced[:170], list(range(170)))
        self.assertEqual(sliced[-172:], list(range(728, 900)))

        tok = _build_tiny_tokenizer()
        long_text = _synthetic_text(1, 700)
        enc = lc.encode_modernbert_excerpt(long_text, tok, max_tokens=512)
        self.assertEqual(len(enc), 512)
        self.assertEqual(enc[0], tok.cls_token_id)
        self.assertEqual(enc[-1], tok.sep_token_id)

    def test_relu_squared_head_masking_and_llrd_groups(self) -> None:
        head = lc.ReLUSquaredHead(hidden_size=4, mlp_dim=4, num_outputs=2, dropout=0.0)
        with torch.no_grad():
            head.norm.weight.fill_(1.0)
            head.norm.bias.zero_()
            head.fc_in.weight.copy_(torch.eye(4))
            head.fc_in.bias.zero_()
            head.fc_out.weight.copy_(torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]]))
            head.fc_out.bias.zero_()
        x = torch.tensor([[3.0, -3.0, 1.0, -1.0]])
        normed = torch.nn.functional.layer_norm(x, (4,))
        expected = torch.relu(normed).square()
        out = head(x)
        torch.testing.assert_close(out[0, 0], expected.sum())
        torch.testing.assert_close(out[0, 1], expected[0, 0])

        model = lc.MultiHeadModernBert(_tiny_backbone(), hidden_size=64, head_hidden_dim=32, dropout=0.0)
        model.eval()
        ids_short = torch.tensor([[2, 10, 11, 12, 3]])
        mask_short = torch.ones_like(ids_short)
        ids_pad = torch.tensor([[2, 10, 11, 12, 3, 0, 0, 0]])
        mask_pad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
        with torch.inference_mode():
            out_short = model(ids_short, mask_short)
            out_pad = model(ids_pad, mask_pad)
        self.assertEqual([tuple(t.shape) for t in out_short], [(1, 6), (1, 1), (1, 10), (1, 15)])
        for a, b in zip(out_short, out_pad):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

        groups = lc.build_llrd_param_groups(model, top_lr=1e-4, head_lr=5e-4, llrd=0.9, weight_decay=0.01)
        lrs_by_param = {
            p: g["lr"]
            for g in groups
            for p in g["params"]
        }
        emb_lr = lrs_by_param[model.backbone.embeddings.tok_embeddings.weight]
        l0_lr = lrs_by_param[model.backbone.layers[0].attn.Wo.weight]
        l1_lr = lrs_by_param[model.backbone.layers[1].attn.Wo.weight]
        head_lr = lrs_by_param[model.quality_head.fc_in.weight]
        self.assertAlmostEqual(head_lr, 5e-4)
        self.assertAlmostEqual(l1_lr, 1e-4)
        self.assertAlmostEqual(l0_lr, 0.9e-4)
        self.assertAlmostEqual(emb_lr, 0.81e-4)
        for g in groups:
            if any(p.ndim < 2 for p in g["params"]):
                self.assertEqual(g["weight_decay"], 0.0)

    def test_left_padded_block_ids_and_lbfgs_calibration(self) -> None:
        blk = lte.build_left_padded_block_ids(
            prefix_lens=[2, 4],
            max_prefix=4,
            suffix_lens=[3, 1],
            max_suffix=3,
            device="cpu",
        )
        expected = torch.tensor(
            [
                [-1, -1, 0, 0, 1, 1, 1],
                [0, 0, 0, 0, 1, -1, -1],
            ],
            dtype=torch.long,
        )
        self.assertTrue(torch.equal(blk, expected))

        rng = np.random.default_rng(137)
        q_logits = rng.normal(0.0, 1.5, size=(300, 6))
        q_exp = np.exp(q_logits - np.max(q_logits, axis=-1, keepdims=True))
        q_targets = q_exp / np.sum(q_exp, axis=-1, keepdims=True)

        g_logits = rng.normal(0.0, 1.5, size=(300, 10))
        g_exp = np.exp(g_logits - np.max(g_logits, axis=-1, keepdims=True))
        g_targets = g_exp / np.sum(g_exp, axis=-1, keepdims=True)

        t_logits = rng.normal(0.0, 1.5, size=(300, 15))
        t_exp = np.exp(t_logits - np.max(t_logits, axis=-1, keepdims=True))
        t_targets = t_exp / np.sum(t_exp, axis=-1, keepdims=True)

        n_logits = rng.normal(-0.5, 1.2, size=(300,))
        n_targets = 1.0 / (1.0 + np.exp(-n_logits))

        logits_dict = {"quality": q_logits * 4.0, "nsfw": n_logits * 2.5 - 0.5, "genre": g_logits * 3.0, "topic": t_logits * 3.0}
        targets_dict = {"quality": q_targets, "nsfw": n_targets, "genre": g_targets, "topic": t_targets}

        cal = lc.fit_calibration(logits_dict, targets_dict)
        self.assertGreater(cal.quality_temp, 2.5)
        self.assertGreater(cal.genre_temp, 2.0)
        self.assertLess(cal.nsfw_scale, 0.7)
        before = lc.evaluate_predictions(lc.HeadCalibration().apply_numpy(logits_dict), targets_dict)
        after = lc.evaluate_predictions(cal.apply_numpy(logits_dict), targets_dict)
        self.assertLess(after["quality"]["kl"], before["quality"]["kl"])
        self.assertLess(after["nsfw"]["kl"], before["nsfw"]["kl"])

    def test_end_to_end_train_calibrate_score_and_report(self) -> None:
        tok = _build_tiny_tokenizer()
        rng = np.random.default_rng(137)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_dir = root / "teacher_sample"
            labels_dir = root / "teacher_labels"
            model_dir = root / "student_model"
            clean_dir = root / "clean"
            scores_dir = root / "scores"
            report_dir = root / "corpus_report"

            _write_sample_and_label_split(sample_dir, labels_dir, "train", 1, 24, rng)
            _write_sample_and_label_split(sample_dir, labels_dir, "cal", 101, 12, rng)
            _write_sample_and_label_split(sample_dir, labels_dir, "test", 201, 12, rng)

            tr_texts, tr_tgts = tsm.load_paired_split(sample_dir, labels_dir, "train")
            cal_texts, cal_tgts = tsm.load_paired_split(sample_dir, labels_dir, "cal")
            te_texts, te_tgts = tsm.load_paired_split(sample_dir, labels_dir, "test")

            tr_ids = [lc.encode_modernbert_excerpt(t, tok, 64) for t in tr_texts]
            cal_ids = [lc.encode_modernbert_excerpt(t, tok, 64) for t in cal_texts]
            te_ids = [lc.encode_modernbert_excerpt(t, tok, 64) for t in te_texts]

            report = tsm.train_and_calibrate(
                backbone=_tiny_backbone(),
                tokenizer=tok,
                train_tokens=tr_ids,
                train_targets=tr_tgts,
                cal_tokens=cal_ids,
                cal_targets=cal_tgts,
                test_tokens=te_ids,
                test_targets=te_tgts,
                output_dir=model_dir,
                device=torch.device("cpu"),
                head_hidden_dim=32,
                max_tokens=64,
                per_device_batch=8,
                global_batch=8,
                head_warmup_epochs=0.5,
                epochs=1.0,
                seed=137,
            )
            self.assertTrue((model_dir / "student_weights.safetensors").is_file())
            self.assertTrue((model_dir / "calibration.json").is_file())
            self.assertTrue((model_dir / "eval_report.json").is_file())
            self.assertEqual(report["counts"], {"train": 24, "cal": 12, "test": 12})

            clean_dir.mkdir()
            for shard_i in range(2):
                base = shard_i * 10
                doc_ids = list(range(1000 + base, 1010 + base))
                texts = [_synthetic_text(d, 15 + (d % 35)) for d in doc_ids]
                tbl = pa.table(
                    {
                        "doc_id": pa.array(doc_ids, type=pa.uint64()),
                        "source": pa.array(["tascib" if d % 2 == 0 else "finewiki" for d in doc_ids], type=pa.string()),
                        "source_doc_id": pa.array([f"c-{d}" for d in doc_ids], type=pa.string()),
                        "text": pa.array(texts, type=pa.string()),
                        "char_len": pa.array([len(t) for t in texts], type=pa.uint32()),
                        "word_len": pa.array([len(t.split()) for t in texts], type=pa.uint32()),
                        "text_hash": pa.array([d * 7 for d in doc_ids], type=pa.uint64()),
                    }
                )
                pq.write_table(tbl, clean_dir / f"part-{shard_i:06d}.parquet", compression="zstd")

            summary = scm.score_corpus_directory(
                input_dir=clean_dir,
                output_dir=scores_dir,
                model_dir=model_dir,
                device=torch.device("cpu"),
                token_budget=256,
                tok_workers=1,
                attn_impl="sdpa",
            )
            self.assertEqual(summary["shards_scored"], 2)
            self.assertEqual(summary["docs_scored"], 20)

            s0 = pq.read_table(scores_dir / "part-000000.parquet")
            self.assertEqual(s0.schema, scm.SCORE_SCHEMA)
            self.assertEqual(s0["doc_id"].to_pylist(), list(range(1000, 1010)))

            analytics = scm.build_corpus_analytics_report(scores_dir, report_dir)
            self.assertEqual(analytics["total_docs"], 20)
            self.assertTrue((report_dir / "corpus_scores_report.json").is_file())
            self.assertTrue((report_dir / "corpus_scores_report.md").is_file())
            saved = json.loads((report_dir / "corpus_scores_report.json").read_text(encoding="utf-8"))
            self.assertEqual(set(saved["genre_distribution"].keys()), set(lc.GENRE_LABELS))
            self.assertEqual(set(saved["topic_distribution"].keys()), set(lc.TOPIC_LABELS))

    def test_batched_encode_and_excerpt_parity(self) -> None:
        tok = _build_tiny_tokenizer()
        texts = [_synthetic_text(i, length) for i, length in enumerate([1, 8, 63, 64, 65, 180, 320])]

        single_ids = [lc.encode_modernbert_excerpt(t, tok, max_tokens=64) for t in texts]
        batch_ids = lc.encode_modernbert_excerpts_batch(texts, tok, max_tokens=64)
        self.assertEqual(batch_ids, single_ids)
        self.assertEqual(lc.encode_modernbert_excerpts_batch([], tok, max_tokens=64), [])

        single_ex = [lc.extract_excerpt_text(t, tok, max_tokens=64) for t in texts]
        batch_ex = lc.extract_excerpt_texts_batch(texts, tok, max_tokens=64)
        ex_with_lens, lens = lc.extract_excerpt_texts_with_lengths(texts, tok, max_tokens=64)
        self.assertEqual(batch_ex, single_ex)
        self.assertEqual(ex_with_lens, single_ex)
        self.assertEqual(lens[0], 1)
        self.assertEqual(lens[2], 63)
        self.assertEqual(lens[3], 64)
        self.assertEqual(lens[4], 64)
        self.assertEqual(lc.extract_excerpt_texts_with_lengths([], tok, max_tokens=64), ([], []))

    def test_collate_inference_64_multiple_bucketing(self) -> None:
        tok_seqs = [[2] + [10] * 13 + [3], [2] + [11] * 93 + [3], [2] + [12] * 509 + [3]]
        ids0, mask0 = scm._collate_inference([0], tok_seqs, pad_id=0, max_tokens=512, pin=False)
        self.assertEqual(tuple(ids0.shape), (1, 64))
        self.assertEqual(int(mask0.sum().item()), 15)

        ids1, mask1 = scm._collate_inference([0, 1], tok_seqs, pad_id=0, max_tokens=512, pin=False)
        self.assertEqual(tuple(ids1.shape), (2, 128))
        self.assertEqual(mask1.sum(dim=1).tolist(), [15, 95])

        ids2, _ = scm._collate_inference([2], tok_seqs, pad_id=0, max_tokens=512, pin=False)
        self.assertEqual(tuple(ids2.shape), (1, 512))

        batches = scm.build_token_budget_batches([len(s) for s in tok_seqs], token_budget=256, max_batch_docs=16)
        self.assertEqual(batches, [[0, 1], [2]])

    def test_streaming_corpus_score_3lane_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote_clean = root / "remote_clean"
            remote_clean.mkdir()
            remote_uploads: dict[str, list[str]] = {"scores": [], "reports/corpus_scores": []}

            clean_repo_files: list[str] = []
            for shard_i in range(5):
                rel = f"clean/part-{shard_i:06d}.parquet"
                clean_repo_files.append(rel)
                doc_ids = list(range(shard_i * 10, shard_i * 10 + 10))
                texts = [_synthetic_text(d, 20) for d in doc_ids]
                tbl = pa.table(
                    {
                        "doc_id": pa.array(doc_ids, type=pa.uint64()),
                        "source": pa.array(["finewiki" if d % 2 == 0 else "tascib" for d in doc_ids], type=pa.string()),
                        "source_doc_id": pa.array([f"d-{d}" for d in doc_ids], type=pa.string()),
                        "text": pa.array(texts, type=pa.string()),
                        "char_len": pa.array([len(t) for t in texts], type=pa.uint32()),
                        "word_len": pa.array([len(t.split()) for t in texts], type=pa.uint32()),
                        "text_hash": pa.array([d * 13 for d in doc_ids], type=pa.uint64()),
                    }
                )
                pq.write_table(tbl, remote_clean / Path(rel).name, compression="zstd")

            def fake_list(repo_id: str, prefix: str) -> list[str]:
                if prefix == "clean":
                    return list(clean_repo_files)
                if prefix == "scores":
                    return ["scores/part-000000.parquet"]
                return []

            def fake_dl(files, raw_dir: Path, cache_dir: Path) -> Path:
                raw_dir.mkdir(parents=True, exist_ok=True)
                for rel in files:
                    name = Path(rel).name
                    dst = raw_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src = (root / "uploaded_scores" / name) if rel.startswith("scores/") else (remote_clean / name)
                    dst.write_bytes(src.read_bytes())
                return raw_dir

            def fake_score(chunk_idx: int, raw_dir: Path, c_scores_dir: Path) -> None:
                for shard in sorted(raw_dir.rglob("*.parquet")):
                    tbl = pq.read_table(shard, columns=["doc_id", "source", "word_len"])
                    n = tbl.num_rows
                    q = np.full((n, len(lc.QUALITY_LEVELS)), 1.0 / len(lc.QUALITY_LEVELS), dtype=np.float32)
                    nsfw = np.zeros((n,), dtype=np.float32)
                    g = np.full((n, len(lc.GENRE_LABELS)), 1.0 / len(lc.GENRE_LABELS), dtype=np.float32)
                    t = np.full((n, len(lc.TOPIC_LABELS)), 1.0 / len(lc.TOPIC_LABELS), dtype=np.float32)
                    scm._write_score_shard(
                        c_scores_dir / shard.name,
                        tbl["doc_id"].to_pylist(),
                        tbl["source"].to_pylist(),
                        tbl["word_len"].to_pylist(),
                        q,
                        nsfw,
                        g,
                        t,
                    )

            # Seed pre-existing uploaded shard 0 for resume testing
            seed_tbl = pq.read_table(remote_clean / "part-000000.parquet", columns=["doc_id", "source", "word_len"])
            n0 = seed_tbl.num_rows
            scm._write_score_shard(
                root / "uploaded_scores" / "part-000000.parquet",
                seed_tbl["doc_id"].to_pylist(),
                seed_tbl["source"].to_pylist(),
                seed_tbl["word_len"].to_pylist(),
                np.full((n0, len(lc.QUALITY_LEVELS)), 1.0 / len(lc.QUALITY_LEVELS), dtype=np.float32),
                np.zeros((n0,), dtype=np.float32),
                np.full((n0, len(lc.GENRE_LABELS)), 1.0 / len(lc.GENRE_LABELS), dtype=np.float32),
                np.full((n0, len(lc.TOPIC_LABELS)), 1.0 / len(lc.TOPIC_LABELS), dtype=np.float32),
            )

            def fake_ul(local_dir: Path, path_in_repo: str) -> None:
                remote_uploads.setdefault(path_in_repo, []).extend(
                    sorted(p.name for p in local_dir.iterdir() if p.is_file())
                )

            work_dir = root / "work"
            summary = scm.run_streaming_corpus_score(
                repo_id="137N/zlm-corpus",
                work_dir=work_dir,
                model_dir=root / "unused_model",
                chunk_files=2,
                prefetch_depth=2,
                world_size=1,
                list_files_fn=fake_list,
                download_fn=fake_dl,
                score_chunk_fn=fake_score,
                upload_fn=fake_ul,
            )

            self.assertEqual(summary["total_clean_shards"], 5)
            self.assertEqual(summary["pending_chunks_scored"], 2)
            self.assertEqual(summary["report"]["total_docs"], 50)
            self.assertEqual(
                sorted(remote_uploads["scores"]),
                ["part-000001.parquet", "part-000002.parquet", "part-000003.parquet", "part-000004.parquet"],
            )
            self.assertIn("corpus_scores_report.json", remote_uploads["reports/corpus_scores"])
            self.assertIn("corpus_scores_report.md", remote_uploads["reports/corpus_scores"])
            self.assertFalse(any((work_dir / "chunks").glob("chunk_*/raw")))

    def test_stage0_6_scripts_have_no_undefined_names(self) -> None:
        root = Path(__file__).resolve().parent.parent
        builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__package__"}
        targets = [
            "scripts/stage0_io.py",
            "scripts/label_common.py",
            "scripts/label_teacher_elephant.py",
            "scripts/train_student_modernbert.py",
            "scripts/score_corpus_modernbert.py",
            "scripts/train_tokenizer_v2.py",
        ]
        for rel in targets:
            tree = ast.parse((root / rel).read_text(encoding="utf-8"), filename=rel)
            defined = set(builtin_names)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defined.add(node.name)
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        defined.add((a.asname or a.name).split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        defined.add(a.asname or a.name)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Param)):
                    defined.add(node.id)
                elif isinstance(node, ast.arg):
                    defined.add(node.arg)
                elif isinstance(node, ast.ExceptHandler) and node.name:
                    defined.add(node.name)
            missing = [
                (node.lineno, node.id)
                for node in ast.walk(tree)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined
            ]
            self.assertEqual(missing, [], f"Undefined names in {rel}: {missing}")

    def test_plan_balanced_chunks_equal_4gpu_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards: list[tuple[str, Path]] = []
            layout = [
                ("train", "shard_00000.parquet", 1000),
                ("train", "shard_00001.parquet", 1000),
                ("train", "shard_00002.parquet", 1000),
                ("train", "shard_00003.parquet", 1000),
                ("train", "shard_00004.parquet", 1000),
                ("train", "shard_00005.parquet", 600),
                ("cal", "shard_00000.parquet", 200),
                ("test", "shard_00000.parquet", 200),
            ]
            for split, fname, rows in layout:
                p = root / split / fname
                p.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.table({"x": pa.array(list(range(rows)), type=pa.int64())}), p)
                shards.append((split, p))

            plan = lte.plan_balanced_chunks(shards, world_size=4, chunk_rows=100)
            self.assertEqual([sum(c[3] - c[2] for c in r) for r in plan], [1500, 1500, 1500, 1500])

            covered: dict[tuple[str, str], list[tuple[int, int]]] = {}
            out_names: set[tuple[str, str]] = set()
            for r_chunks in plan:
                for split, path, start, end, out_name in r_chunks:
                    covered.setdefault((split, path.name), []).append((start, end))
                    self.assertNotIn((split, out_name), out_names)
                    out_names.add((split, out_name))
            for split, fname, rows in layout:
                spans = sorted(covered[(split, fname)])
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], rows)
                for (_, e_prev), (s_next, _) in zip(spans, spans[1:]):
                    self.assertEqual(e_prev, s_next)

    def test_batched_decision_runner_noncausal_fast_path(self) -> None:
        from qev.prompt import DEFAULT_STYLE

        tok = _build_tiny_tokenizer()
        seen_keep: list[Any] = []

        class _FakeModel:
            def __call__(self, **kwargs):
                seen_keep.append(kwargs.get("logits_to_keep"))
                ids = kwargs["input_ids"]
                bsz = ids.shape[0]
                return SimpleNamespace(
                    past_key_values={"k": torch.zeros((bsz, 2))},
                    logits=torch.zeros((bsz, 1, 256), dtype=torch.float32),
                )

        class _FakeCal:
            def temperature(self, kind: str, n_labels: int) -> float:
                return 1.0

        class _FakeEngine:
            device = torch.device("cpu")
            pad_id = 0
            style = DEFAULT_STYLE
            tokenizer = tok
            slot_ids = list(range(4, 40))
            calibration = _FakeCal()
            readout = SimpleNamespace(head=None, config=SimpleNamespace(noncausal=True, needs_layout=True))
            model = _FakeModel()

            def _render_prompt(self, state: str, suffix: str) -> str:
                return f"w0 {state} w1 {suffix}"

            def _split(self, state: str, rendered):
                pref = tok.encode(f"w0 {state} w1 ", add_special_tokens=False)
                sufs = [tok.encode(r.suffix, add_special_tokens=False) or [4] for r in rendered]
                return pref, sufs, [None] * len(rendered)

        runner = lte.BatchedDecisionRunner(_FakeEngine(), lc.build_elephant_questions())
        out = runner.score_batch(["w5 w6 w7", "w8 w9 w10 w11"])
        self.assertEqual(out["quality"].shape, (2, len(lc.QUALITY_LEVELS)))
        self.assertEqual(out["nsfw"].shape, (2,))
        self.assertEqual(out["genre"].shape, (2, len(lc.GENRE_LABELS)))
        self.assertEqual(out["topic"].shape, (2, len(lc.TOPIC_LABELS)))
        self.assertTrue(np.allclose(out["quality"].sum(axis=1), 1.0, atol=1e-5))
        self.assertTrue(np.allclose(out["genre"].sum(axis=1), 1.0, atol=1e-5))
        self.assertTrue(np.allclose(out["topic"].sum(axis=1), 1.0, atol=1e-5))
        self.assertEqual(seen_keep, [1, 1, 1, 1, 1])

    def test_packed_token_store_and_disable_kernels(self) -> None:
        tok = _build_tiny_tokenizer()
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_dir = root / "teacher_sample"
            labels_dir = root / "teacher_labels"
            model_dir = root / "student_model"
            cache_dir = root / "_tok_cache"
            _write_sample_and_label_split(sample_dir, labels_dir, "train", 1, 16, rng)
            _write_sample_and_label_split(sample_dir, labels_dir, "cal", 101, 8, rng)
            _write_sample_and_label_split(sample_dir, labels_dir, "test", 201, 8, rng)

            tr_texts, tr_tgts = tsm.load_paired_split(sample_dir, labels_dir, "train", max_docs=10)
            self.assertEqual(len(tr_texts), 10)
            raw_tokens = tsm.tokenize_corpus(tr_texts, tok, None, 64, workers=1)
            tsm.PackedTokenStore.save(cache_dir, "train", raw_tokens)
            store = tsm.PackedTokenStore.load_mmap(cache_dir, "train")
            self.assertEqual(len(store), 10)
            self.assertEqual(store.lengths(), [len(x) for x in raw_tokens])

            cal_texts, cal_tgts = tsm.load_paired_split(sample_dir, labels_dir, "cal", max_docs=6)
            te_texts, te_tgts = tsm.load_paired_split(sample_dir, labels_dir, "test", max_docs=6)
            cal_ids = tsm.tokenize_corpus(cal_texts, tok, None, 64, workers=1)
            te_ids = tsm.tokenize_corpus(te_texts, tok, None, 64, workers=1)

            backbone = _tiny_backbone()
            if hasattr(backbone, "set_use_kernels"):
                backbone.set_use_kernels(False)
            report = tsm.train_and_calibrate(
                backbone=backbone,
                tokenizer=tok,
                train_tokens=store,
                train_targets=tr_tgts,
                cal_tokens=cal_ids,
                cal_targets=cal_tgts,
                test_tokens=te_ids,
                test_targets=te_tgts,
                output_dir=model_dir,
                device=torch.device("cpu"),
                head_hidden_dim=16,
                max_tokens=64,
                per_device_batch=4,
                global_batch=4,
                head_warmup_epochs=0.5,
                epochs=1.0,
                seed=137,
            )
            self.assertEqual(report["counts"], {"train": 10, "cal": 6, "test": 6})
            loaded_model, _, _, _ = scm.load_student_model(model_dir, torch.device("cpu"), attn_impl="sdpa")
            self.assertFalse(getattr(loaded_model.backbone, "use_kernels", True))

    def test_packed_modernbert_exact_parity_and_scoring(self) -> None:
        torch.manual_seed(137)
        cfg = ModernBertConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            pad_token_id=0,
            cls_token_id=2,
            sep_token_id=3,
            max_position_embeddings=64,
            global_attn_every_n_layers=2,
            local_attention=8,
        )
        cfg._attn_implementation = "sdpa"
        backbone = ModernBertModel(cfg)
        if hasattr(backbone, "set_use_kernels"):
            backbone.set_use_kernels(False)
        raw_model = lc.MultiHeadModernBert(backbone=backbone, hidden_size=32, head_hidden_dim=16, dropout=0.0)
        raw_model.eval()
        cal = lc.HeadCalibration(quality_temp=1.1, nsfw_scale=1.2, nsfw_bias=-0.1, genre_temp=0.9, topic_temp=1.3)
        packed = scm.PackedMultiHeadModernBert(raw_model, max_tokens=64, use_flash_varlen=False, compile_subops=False)

        seqs = [[2] + [((i * 7 + j) % 240) + 4 for j in range(L)] + [3] for i, L in enumerate((3, 12, 27, 46, 7, 19, 35, 1))]
        max_diff = scm.verify_packed_parity(
            raw_model,
            packed,
            cal,
            seqs,
            pad_id=0,
            max_tokens=64,
            device=torch.device("cpu"),
            tol=1e-4,
        )
        self.assertLess(max_diff, 1e-5)

        packed_batches = scm.build_packed_token_batches([len(s) for s in seqs], token_budget=60, max_batch_docs=16)
        flat_indices = sorted(i for b in packed_batches for i in b)
        self.assertEqual(flat_indices, list(range(len(seqs))))


if __name__ == "__main__":
    unittest.main()
