"""Persistent single-GPU benchmark queue worker for isolated A100 optimization trials."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _gpu_name() -> str:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip().splitlines()[0]
    return "cpu"


def run_one_request(
    req_path: Path,
    *,
    queue_dir: Path,
    bench_script: Path,
    default_ref_model: Path,
    scratch_root: Path,
    python_exe: str,
    device: str,
) -> dict[str, Any]:
    """Execute one benchmark request in an isolated subprocess and atomically write its result JSON."""
    req = json.loads(req_path.read_text(encoding="utf-8"))
    run_id = str(req["run_id"])
    stage_dir = Path(str(req["stage_dir"])).resolve()
    ref_model = Path(str(req.get("ref_model", default_ref_model))).resolve()
    timeout_s = float(req.get("timeout_s", 360.0))

    run_scratch = scratch_root / f"run_{run_id}"
    shared_cache = scratch_root / "shared_cache"
    inductor_dir = shared_cache / "inductor"
    triton_dir = shared_cache / "triton"
    tmp_dir = run_scratch / "tmp"
    for d in (inductor_dir, triton_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    sub_out_json = run_scratch / "bench_out.json"
    stdout_path = run_scratch / "stdout.log"
    stderr_path = run_scratch / "stderr.log"

    cmd = [
        python_exe,
        str(bench_script),
        "--candidate-dir",
        str(stage_dir),
        "--ref-model",
        str(ref_model),
        "--output-json",
        str(sub_out_json),
        "--device",
        device,
        "--seq-len",
        str(int(req.get("seq_len", 4096))),
        "--blocks-per-step",
        str(int(req.get("blocks_per_step", 64))),
        "--micro-batch-blocks",
        str(int(req.get("micro_batch_blocks", 4))),
        "--chunk-tokens",
        str(int(req.get("chunk_tokens", 8192))),
        "--warmup-steps",
        str(int(req.get("warmup_steps", 1))),
        "--bench-steps",
        str(int(req.get("bench_steps", 2))),
        "--loss-tol",
        str(float(req.get("loss_tol", 0.05))),
        "--grad-cos-min",
        str(float(req.get("grad_cos_min", 0.995))),
        "--profile-top-ops",
        str(int(req.get("profile_top_ops", 0))),
    ]
    if bool(req.get("compile", True)):
        cmd.append("--compile")
    else:
        cmd.append("--no-compile")
    if bool(req.get("activation_checkpointing", False)):
        cmd.append("--activation-checkpointing")
    if bool(req.get("tiny", False)):
        cmd.append("--tiny")
    if bool(req.get("skip_parity", False)):
        cmd.append("--skip-parity")
    if bool(req.get("skip_bench", False)):
        cmd.append("--skip-bench")

    env = dict(os.environ)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    env["TRITON_CACHE_DIR"] = str(triton_dir)
    env["TMPDIR"] = str(tmp_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = f"{stage_dir}:{bench_script.parent.parent}"

    t0 = time.perf_counter()
    timed_out = False
    with stdout_path.open("w", encoding="utf-8") as out_f, stderr_path.open("w", encoding="utf-8") as err_f:
        proc = subprocess.Popen(cmd, env=env, stdout=out_f, stderr=err_f)
        while proc.poll() is None:
            if time.perf_counter() - t0 > timeout_s:
                timed_out = True
                proc.kill()
                proc.wait()
                break
            time.sleep(0.25)
    elapsed_s = time.perf_counter() - t0

    stdout_txt = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    stderr_txt = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""

    if timed_out:
        result: dict[str, Any] = {
            "run_id": run_id,
            "label": req.get("label", ""),
            "status": "TIMEOUT",
            "returncode": -9,
            "wall_seconds": elapsed_s,
            "stderr_tail": stderr_txt[-2000:],
            "stdout_tail": stdout_txt[-1000:],
        }
    elif proc.returncode == 0 and sub_out_json.is_file():
        result = json.loads(sub_out_json.read_text(encoding="utf-8"))
        result["run_id"] = run_id
        result["label"] = req.get("label", "")
        result["returncode"] = 0
        result["wall_seconds"] = elapsed_s
    else:
        lower_err = stderr_txt.lower()
        status = "OOM" if ("out of memory" in lower_err or "cuda error: out of memory" in lower_err) else "ERROR"
        result = {
            "run_id": run_id,
            "label": req.get("label", ""),
            "status": status,
            "returncode": int(proc.returncode if proc.returncode is not None else -1),
            "wall_seconds": elapsed_s,
            "stderr_tail": stderr_txt[-3000:],
            "stdout_tail": stdout_txt[-1000:],
        }

    res_path = queue_dir / f"res_{run_id}.json"
    _atomic_write_json(res_path, result)
    req_path.unlink()
    shutil.rmtree(run_scratch, ignore_errors=True)
    if bool(req.get("cleanup_stage", True)) and stage_dir.is_dir():
        shutil.rmtree(stage_dir, ignore_errors=True)
    return result


def serve_queue(
    *,
    queue_dir: Path,
    bench_script: Path,
    default_ref_model: Path,
    scratch_root: Path,
    python_exe: str,
    device: str,
    poll_interval_s: float = 0.5,
    max_runs: int = 0,
) -> int:
    """Poll queue_dir for req_*.json files until STOP file appears or max_runs is reached."""
    queue_dir.mkdir(parents=True, exist_ok=True)
    scratch_root.mkdir(parents=True, exist_ok=True)
    status_path = queue_dir / "worker_status.json"
    stop_path = queue_dir / "STOP"
    node = socket.gethostname()
    gpu = _gpu_name()
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    started_at = time.time()
    runs_completed = 0

    def _write_status(state: str, active_run: str | None = None) -> None:
        _atomic_write_json(
            status_path,
            {
                "state": state,
                "node": node,
                "gpu": gpu,
                "job_id": job_id,
                "device": device,
                "pid": os.getpid(),
                "started_at": started_at,
                "heartbeat_at": time.time(),
                "runs_completed": runs_completed,
                "active_run": active_run,
            },
        )

    _write_status("ready")
    print(f"[bench-worker] ready node={node} gpu={gpu!r} job_id={job_id} queue={queue_dir}", flush=True)
    last_hb = time.time()

    try:
        while True:
            if stop_path.is_file():
                print("[bench-worker] STOP file detected, exiting cleanly.", flush=True)
                stop_path.unlink()
                break
            pending = sorted(queue_dir.glob("req_*.json"))
            if pending:
                req_path = pending[0]
                run_tag = req_path.stem[len("req_") :]
                _write_status("busy", active_run=run_tag)
                print(f"[bench-worker] running {req_path.name}", flush=True)
                res = run_one_request(
                    req_path,
                    queue_dir=queue_dir,
                    bench_script=bench_script,
                    default_ref_model=default_ref_model,
                    scratch_root=scratch_root,
                    python_exe=python_exe,
                    device=device,
                )
                runs_completed += 1
                print(
                    f"[bench-worker] finished run_id={res.get('run_id')} status={res.get('status')} "
                    f"tok_s={res.get('perf', {}).get('tok_per_s', 0.0):,.0f} "
                    f"vram={res.get('perf', {}).get('peak_vram_gib', 0.0):.2f}GiB "
                    f"wall={res.get('wall_seconds', 0.0):.1f}s",
                    flush=True,
                )
                _write_status("ready")
                last_hb = time.time()
                if max_runs > 0 and runs_completed >= max_runs:
                    break
            else:
                now = time.time()
                if now - last_hb >= 10.0:
                    _write_status("ready")
                    last_hb = now
                time.sleep(poll_interval_s)
    finally:
        _write_status("stopped")
    return runs_completed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--bench-script", type=Path, required=True)
    parser.add_argument("--ref-model", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--python-exe", type=str, default=sys.executable)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--max-runs", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    serve_queue(
        queue_dir=args.queue_dir,
        bench_script=args.bench_script,
        default_ref_model=args.ref_model,
        scratch_root=args.scratch_root,
        python_exe=args.python_exe,
        device=args.device,
        poll_interval_s=args.poll_interval,
        max_runs=args.max_runs,
    )


if __name__ == "__main__":
    main()
