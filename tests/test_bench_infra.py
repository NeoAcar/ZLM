"""Unit tests for the Altay 1.19B benchmark harness, worker crash isolation, and staging tarball."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import unittest

import torch

from scripts import altay_bench_worker as worker
from scripts import bench_altay as client
from scripts import bench_zlm_1b as bench
from scripts import model_v2 as mv2


class BenchInfraTest(unittest.TestCase):
    def test_parity_pass_and_detects_corrupted_candidate(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        model_file = repo_root / "scripts" / "model_v2.py"
        ref_mod = bench._load_module_from_path("test_ref_mv2", model_file)
        cand_ok = bench._load_module_from_path("test_cand_ok_mv2", model_file)

        res_ok = bench.run_parity_check(ref_mod, cand_ok, device=torch.device("cpu"), compile_candidate=False)
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertLess(res_ok["main_loss_diff"], 1e-5)
        self.assertGreater(res_ok["grad_min_cos"], 0.9999)
        self.assertLess(res_ok["step_param_max_abs"], 1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "bad_model_v2.py"
            src = model_file.read_text(encoding="utf-8")
            corrupted = src.replace(
                "return self.down_proj(F.relu(self.up_proj(x)).square())",
                "return self.down_proj(F.relu(self.up_proj(x)).square()) * 2.5",
                1,
            )
            self.assertNotEqual(src, corrupted)
            bad_file.write_text(corrupted, encoding="utf-8")
            cand_bad = bench._load_module_from_path("test_cand_bad_mv2", bad_file)
            res_bad = bench.run_parity_check(ref_mod, cand_bad, device=torch.device("cpu"), compile_candidate=False)
            self.assertFalse(res_bad["ok"], res_bad)

    def test_worker_survives_crashing_trial_and_completes_next_request(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        bench_script = repo_root / "scripts" / "bench_zlm_1b.py"
        ref_model = repo_root / "scripts" / "model_v2.py"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue_dir = root / "queue"
            scratch_root = root / "scratch"
            queue_dir.mkdir()

            # Stage 1: crashing candidate
            bad_stage = root / "stage_bad"
            (bad_stage / "scripts").mkdir(parents=True)
            (bad_stage / "scripts" / "model_v2.py").write_text("raise RuntimeError('simulated kernel crash')\n")
            (queue_dir / "req_001_bad.json").write_text(
                json.dumps(
                    {
                        "run_id": "001_bad",
                        "label": "crash_trial",
                        "stage_dir": str(bad_stage),
                        "tiny": True,
                        "seq_len": 32,
                        "blocks_per_step": 4,
                        "micro_batch_blocks": 2,
                        "chunk_tokens": 32,
                        "compile": False,
                        "warmup_steps": 1,
                        "bench_steps": 1,
                        "timeout_s": 60,
                    }
                ),
                encoding="utf-8",
            )

            # Stage 2: valid candidate
            good_stage = root / "stage_good"
            (good_stage / "scripts").mkdir(parents=True)
            shutil.copy2(ref_model, good_stage / "scripts" / "model_v2.py")
            (queue_dir / "req_002_good.json").write_text(
                json.dumps(
                    {
                        "run_id": "002_good",
                        "label": "valid_trial",
                        "stage_dir": str(good_stage),
                        "tiny": True,
                        "seq_len": 32,
                        "blocks_per_step": 4,
                        "micro_batch_blocks": 2,
                        "chunk_tokens": 32,
                        "compile": False,
                        "warmup_steps": 1,
                        "bench_steps": 1,
                        "timeout_s": 120,
                    }
                ),
                encoding="utf-8",
            )

            completed = worker.serve_queue(
                queue_dir=queue_dir,
                bench_script=bench_script,
                default_ref_model=ref_model,
                scratch_root=scratch_root,
                python_exe=sys.executable,
                device="cpu",
                poll_interval_s=0.05,
                max_runs=2,
            )
            self.assertEqual(completed, 2)

            res_bad = json.loads((queue_dir / "res_001_bad.json").read_text(encoding="utf-8"))
            self.assertEqual(res_bad["status"], "ERROR")
            self.assertIn("simulated kernel crash", res_bad["stderr_tail"])

            res_good = json.loads((queue_dir / "res_002_good.json").read_text(encoding="utf-8"))
            self.assertEqual(res_good["status"], "PASS", res_good)
            self.assertTrue(res_good["parity"]["ok"])
            self.assertGreater(res_good["perf"]["tok_per_s"], 0.0)
            self.assertGreater(res_good["perf"]["step_ms"], 0.0)
            self.assertFalse(good_stage.exists())

    def test_stage_tarball_packs_scripts_without_pycache(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        data = client._build_stage_tarball(repo_root, [])
        with tempfile.NamedTemporaryFile(suffix=".tar.gz") as tmp:
            tmp.write(data)
            tmp.flush()
            with tarfile.open(tmp.name, "r:gz") as tar:
                names = tar.getnames()
        self.assertIn("scripts/model_v2.py", names)
        self.assertIn("scripts/train_zlm_1b.py", names)
        self.assertFalse(any("__pycache__" in n for n in names))

    def test_should_use_flash_varlen_helper_exists(self) -> None:
        self.assertFalse(mv2._should_use_flash_varlen(torch.zeros(2, 4)))

    def test_append_progress_run_updates_dashboard_runs_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "runs.json"
            client._append_progress_run(
                p,
                {
                    "run_id": "r1",
                    "label": "baseline",
                    "status": "PASS",
                    "perf": {"micro_batch_blocks": 4, "tok_per_s": 32000.0, "mfu_pct": 42.5, "peak_vram_gib": 58.1},
                    "parity": {"grad_min_cos": 0.9999},
                },
            )
            client._append_progress_run(
                p,
                {
                    "run_id": "r2",
                    "label": "oom_test",
                    "status": "OOM",
                },
            )
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0]["label"], "baseline")
            self.assertEqual(data[0]["tok_per_s"], 32000.0)
            self.assertEqual(data[1]["status"], "OOM")


if __name__ == "__main__":
    unittest.main()
