"""Local CLI client to submit isolated 1.19B optimization benchmarks to the Altay A100 worker."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

SYNC_EXTENSIONS = frozenset({".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".c"})
DEFAULT_SYNC_DIRS = ("scripts", "kernels")


def _ssh(host: str, remote_cmd: str, *, stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", host, remote_cmd],
        input=stdin_bytes,
        capture_output=True,
        check=False,
    )


def _build_stage_tarball(repo_root: Path, extra_paths: list[str]) -> bytes:
    """Pack candidate source files into an in-memory gzip tarball without touching remote ~/ZLM/scripts."""
    candidates: list[Path] = []
    for rel_dir in DEFAULT_SYNC_DIRS:
        base = repo_root / rel_dir
        if base.is_dir():
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix in SYNC_EXTENSIONS and "__pycache__" not in p.parts:
                    candidates.append(p)
    for raw in extra_paths:
        p = (repo_root / raw).resolve()
        if p.is_file():
            candidates.append(p)
        elif p.is_dir():
            for sub in sorted(p.rglob("*")):
                if sub.is_file() and "__pycache__" not in sub.parts:
                    candidates.append(sub)

    seen: set[Path] = set()
    unique: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(rp)

    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tarfile.open(tmp_path, "w:gz") as tar:
            for p in unique:
                arcname = str(p.relative_to(repo_root.resolve()))
                tar.add(p, arcname=arcname)
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink()


def check_worker_status(host: str, remote_root: str) -> dict[str, Any] | None:
    proc = _ssh(host, f"cat {remote_root}/bench_queue/worker_status.json 2>/dev/null || true")
    if proc.returncode != 0:
        raise RuntimeError(f"SSH check failed: {proc.stderr.decode('utf-8', errors='replace')}")
    raw = proc.stdout.decode("utf-8", errors="replace").strip()
    if not raw:
        return None
    return json.loads(raw)


def run_local_parity(repo_root: Path, ref_model: Path | None, *, compile_model: bool) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = Path(tmp.name)
    try:
        cmd = [
            sys.executable,
            str(repo_root / "scripts" / "bench_zlm_1b.py"),
            "--candidate-dir",
            str(repo_root),
            "--output-json",
            str(out_path),
            "--device",
            "cpu",
            "--tiny",
            "--skip-bench",
            "--compile" if compile_model else "--no-compile",
        ]
        if ref_model is not None:
            cmd.extend(["--ref-model", str(ref_model)])
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f"Local parity check failed (exit={proc.returncode})")
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        if out_path.is_file():
            out_path.unlink()


def _append_progress_run(progress_json: Path, result: dict[str, Any]) -> None:
    """Atomically append one summary trial entry to benchmarks/pretrain/runs.json for the live dashboard."""
    progress_json.parent.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    if progress_json.is_file():
        raw = progress_json.read_text(encoding="utf-8").strip()
        if raw:
            loaded = json.loads(raw)
            if isinstance(loaded, list):
                runs = loaded
    perf = result.get("perf", {})
    parity = result.get("parity", {})
    runs.append(
        {
            "run_id": result.get("run_id", ""),
            "label": result.get("label", ""),
            "status": result.get("status", "UNKNOWN"),
            "submitted_at_utc": result.get("submitted_at_utc", ""),
            "micro_batch_blocks": perf.get("micro_batch_blocks"),
            "tok_per_s": perf.get("tok_per_s"),
            "mfu_pct": perf.get("mfu_pct"),
            "fwd_bwd_ms": perf.get("fwd_bwd_ms"),
            "clip_ms": perf.get("clip_ms"),
            "opt_ms": perf.get("opt_ms"),
            "step_ms": perf.get("step_ms"),
            "peak_vram_gib": perf.get("peak_vram_gib"),
            "grad_min_cos": parity.get("grad_min_cos"),
            "wall_seconds": result.get("wall_seconds"),
        }
    )
    tmp_path = progress_json.parent / f".{progress_json.name}.tmp.{os.getpid()}"
    tmp_path.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, progress_json)


def submit_remote_bench(
    *,
    repo_root: Path,
    host: str,
    remote_root: str,
    label: str,
    micro_batch_blocks: int,
    blocks_per_step: int,
    seq_len: int,
    chunk_tokens: int,
    compile_model: bool,
    activation_checkpointing: bool,
    warmup_steps: int,
    bench_steps: int,
    skip_parity: bool,
    profile_top_ops: int,
    timeout_s: int,
    extra_sync: list[str],
    results_log: Path,
    progress_json: Path,
) -> dict[str, Any]:
    status = check_worker_status(host, remote_root)
    if status is None or status.get("state") == "stopped":
        raise RuntimeError(
            "Altay benchmark worker is not running. Start it with: "
            "ssh uhem 'sbatch ~/ZLM/uhem/stage7_bench_worker.sbatch'"
        )
    age_s = time.time() - float(status.get("heartbeat_at", 0.0))
    if age_s > 60.0 and status.get("state") == "ready":
        print(f"[bench-altay] WARN worker heartbeat is {age_s:.0f}s old (node={status.get('node')})", flush=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in label)[:32] or "trial"
    run_id = f"{ts}_{safe_label}"
    remote_stage = f"{remote_root}/bench_stage/{run_id}"

    tar_bytes = _build_stage_tarball(repo_root, extra_sync)
    up = _ssh(host, f"mkdir -p {remote_stage} && tar xzf - -C {remote_stage}", stdin_bytes=tar_bytes)
    if up.returncode != 0:
        raise RuntimeError(f"Failed to stage candidate files: {up.stderr.decode('utf-8', errors='replace')}")

    req = {
        "run_id": run_id,
        "label": label,
        "stage_dir": remote_stage,
        "seq_len": seq_len,
        "blocks_per_step": blocks_per_step,
        "micro_batch_blocks": micro_batch_blocks,
        "chunk_tokens": chunk_tokens,
        "compile": compile_model,
        "activation_checkpointing": activation_checkpointing,
        "warmup_steps": warmup_steps,
        "bench_steps": bench_steps,
        "skip_parity": skip_parity,
        "profile_top_ops": profile_top_ops,
        "timeout_s": timeout_s,
        "cleanup_stage": True,
    }
    req_bytes = (json.dumps(req, indent=2) + "\n").encode("utf-8")
    req_remote = f"{remote_root}/bench_queue/req_{run_id}.json"
    req_tmp = f"{remote_root}/bench_queue/.req_{run_id}.json.tmp"
    drop = _ssh(host, f"cat > {req_tmp} && mv {req_tmp} {req_remote}", stdin_bytes=req_bytes)
    if drop.returncode != 0:
        raise RuntimeError(f"Failed to queue benchmark request: {drop.stderr.decode('utf-8', errors='replace')}")

    print(
        f"[bench-altay] queued run_id={run_id} on {status.get('node')} ({status.get('gpu')}) "
        f"mb={micro_batch_blocks} seq={seq_len} compile={compile_model} ckpt={activation_checkpointing}",
        flush=True,
    )

    res_remote = f"{remote_root}/bench_queue/res_{run_id}.json"
    deadline = time.perf_counter() + float(timeout_s) + 120.0
    result_raw = ""
    while time.perf_counter() < deadline:
        poll = _ssh(host, f"if [ -f {res_remote} ]; then cat {res_remote}; fi")
        if poll.returncode == 0 and poll.stdout.strip():
            result_raw = poll.stdout.decode("utf-8", errors="replace")
            break
        time.sleep(4.0)

    if not result_raw:
        raise TimeoutError(f"Timed out waiting for {res_remote} on {host}")

    result = json.loads(result_raw)
    result["submitted_at_utc"] = ts
    results_log.parent.mkdir(parents=True, exist_ok=True)
    with results_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")
    _append_progress_run(progress_json, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", type=str, default="trial")
    parser.add_argument("--host", type=str, default="uhem")
    parser.add_argument("--remote-root", type=str, default="~/ZLM")
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--blocks-per-step", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--chunk-tokens", type=int, default=8192)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--bench-steps", type=int, default=2)
    parser.add_argument("--check-parity", action="store_true", help="Run fast ~1-2s eager forward+backward parity check")
    parser.add_argument("--profile", type=int, default=0, help="Print top-N CUDA ops via torch.profiler")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--sync", nargs="*", default=[], help="Extra relative files/dirs to stage")
    parser.add_argument("--results-log", type=Path, default=Path("bench_results.jsonl"))
    parser.add_argument("--progress-json", type=Path, default=Path("benchmarks/pretrain/runs.json"))
    parser.add_argument("--status", action="store_true", help="Check Altay worker status and exit")
    parser.add_argument("--local-check", action="store_true", help="Run fast CPU parity check locally")
    parser.add_argument("--ref-model", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    if args.status:
        st = check_worker_status(args.host, args.remote_root)
        print(json.dumps(st or {"state": "missing"}, indent=2))
        return

    if args.local_check:
        res = run_local_parity(repo_root, args.ref_model, compile_model=args.compile)
        print(json.dumps(res, indent=2))
        if res.get("status") != "PASS":
            sys.exit(1)
        return

    res = submit_remote_bench(
        repo_root=repo_root,
        host=args.host,
        remote_root=args.remote_root,
        label=args.label,
        micro_batch_blocks=args.micro_batch,
        blocks_per_step=args.blocks_per_step,
        seq_len=args.seq_len,
        chunk_tokens=args.chunk_tokens,
        compile_model=args.compile,
        activation_checkpointing=args.activation_checkpointing,
        warmup_steps=args.warmup_steps,
        bench_steps=args.bench_steps,
        skip_parity=not args.check_parity,
        profile_top_ops=args.profile,
        timeout_s=args.timeout,
        extra_sync=args.sync,
        results_log=repo_root / args.results_log,
        progress_json=repo_root / args.progress_json,
    )
    perf = res.get("perf", {})
    parity = res.get("parity", {})
    print(
        f"RESULT status={res.get('status')} label={res.get('label')} "
        f"tok_s={perf.get('tok_per_s', 0.0):,.0f} mfu={perf.get('mfu_pct', 0.0):.2f}% "
        f"step_ms={perf.get('step_ms', 0.0):.1f} (fb={perf.get('fwd_bwd_ms', 0.0):.1f} "
        f"clip={perf.get('clip_ms', 0.0):.1f} opt={perf.get('opt_ms', 0.0):.1f}) "
        f"vram={perf.get('peak_vram_gib', 0.0):.2f}GiB "
        f"grad_cos={parity.get('grad_min_cos', 0.0):.5f}",
        flush=True,
    )
    if perf.get("profile_table"):
        print(perf["profile_table"], flush=True)
    if res.get("status") != "PASS":
        if res.get("stderr_tail"):
            print(res["stderr_tail"], file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
