"""Download pinned raw sources and upload processed artifacts to Hugging Face Hub."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence

import httpx
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_url, snapshot_download
from huggingface_hub.utils import build_hf_headers


@dataclass(frozen=True)
class SourceSpec:
    repo_id: str
    revision: str
    allow_patterns: tuple[str, ...]
    text_col: str
    min_words: int
    default_batch_files: int = 64


@dataclass(frozen=True)
class StreamBatchJob:
    source: str
    batch_idx: int
    total_batches: int
    files: tuple[str, ...]
    text_col: str
    min_words: int


BASE_SOURCES = ("finewiki", "academic-theses", "finepdfs", "tascib")
BILGE_SOURCES = ("bilge-math", "bilge-stories", "bilge-web")

SOURCES: dict[str, SourceSpec] = {
    "finewiki": SourceSpec(
        repo_id="HuggingFaceFW/finewiki",
        revision="8bd13e72e6a002407649b3e898535f42ceb1aeb9",
        allow_patterns=("data/trwiki/*.parquet",),
        text_col="text",
        min_words=50,
        default_batch_files=2,
    ),
    "academic-theses": SourceSpec(
        repo_id="umutertugrul/turkish-academic-theses-dataset",
        revision="0c0b6fa3028ee9ae553b5ffc0eef40919ef1721f",
        allow_patterns=("tezler.parquet",),
        text_col="abstract_tr",
        min_words=50,
        default_batch_files=1,
    ),
    "finepdfs": SourceSpec(
        repo_id="HuggingFaceFW/finepdfs",
        revision="220bac3acbf07789502c621d2d33952f51ac7f86",
        allow_patterns=("data/tur_Latn/train/*.parquet",),
        text_col="text",
        min_words=100,
        default_batch_files=2,
    ),
    "tascib": SourceSpec(
        repo_id="tascib/turkish-llm-dataset",
        revision="59e3c86a15ee4cd707086957dd335363bf8dd0fa",
        allow_patterns=("data/*.jsonl",),
        text_col="text",
        min_words=100,
        default_batch_files=64,
    ),
    "bilge-math": SourceSpec(
        repo_id="BILGEM-AI/BILGE-Synthetic-Math",
        revision="365c51f53b4837233f2ecff024575ba9d6d75743",
        allow_patterns=("*.json",),
        text_col="text",
        min_words=100,
        default_batch_files=2,
    ),
    "bilge-stories": SourceSpec(
        repo_id="BILGEM-AI/BILGE-Synthetic-Stories",
        revision="ab6ba3710a5064b470a43a23f1d1d5705d11a3ab",
        allow_patterns=("*.json",),
        text_col="text",
        min_words=100,
        default_batch_files=2,
    ),
    "bilge-web": SourceSpec(
        repo_id="BILGEM-AI/BILGE-Synthetic-Web",
        revision="9c63cab2f38c74c7654ce40678f6e02c1c6948e8",
        allow_patterns=("*.json",),
        text_col="text",
        min_words=100,
        default_batch_files=2,
    ),
}


def download_source(source: str, output_dir: Path, workers: int) -> Path:
    """Download one pinned dataset source into <output_dir>/<source>."""
    spec = SOURCES[source]
    target_dir = output_dir / source
    target_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=spec.repo_id,
        repo_type="dataset",
        revision=spec.revision,
        allow_patterns=list(spec.allow_patterns),
        local_dir=str(target_dir),
        max_workers=workers,
    )
    elapsed = time.perf_counter() - t0
    total_bytes = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
    mib = total_bytes / (1024 * 1024)
    rate = mib / elapsed if elapsed > 0 else 0.0
    print(
        f"[download] source={source} repo={spec.repo_id}@{spec.revision[:10]} "
        f"mib={mib:.1f} elapsed_s={elapsed:.1f} speed_mib_s={rate:.2f}",
        flush=True,
    )
    return target_dir


def iter_pending_uploads(
    local_dir: Path,
    path_in_repo: str,
    existing_remote_files: set[str],
) -> list[tuple[Path, str]]:
    """Collect local files not yet present at path_in_repo in the remote repository."""
    prefix = path_in_repo.strip("/")
    pending: list[tuple[Path, str]] = []
    for path in sorted(local_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(local_dir).as_posix()
        remote_path = f"{prefix}/{rel}" if prefix else rel
        if remote_path not in existing_remote_files:
            pending.append((path, remote_path))
    return pending


def upload_directory_resumable(
    local_dir: Path,
    repo_id: str,
    path_in_repo: str,
    batch_size: int,
    workers: int,
    private: bool,
) -> None:
    """Upload a local directory to Hugging Face Hub in resumable batched LFS commits."""
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Upload directory not found: {local_dir}")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    existing = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    pending = iter_pending_uploads(local_dir, path_in_repo, existing)
    if not pending:
        print(f"[upload] repo={repo_id} prefix={path_in_repo}: already up to date")
        return

    total_files = len(pending)
    total_batches = (total_files + batch_size - 1) // batch_size
    for batch_idx in range(total_batches):
        chunk = pending[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        chunk_bytes = sum(p.stat().st_size for p, _ in chunk)
        additions = [
            CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=str(local_path))
            for local_path, remote_path in chunk
        ]
        t0 = time.perf_counter()
        api.preupload_lfs_files(
            repo_id=repo_id,
            additions=additions,
            repo_type="dataset",
            num_threads=workers,
        )
        api.create_commit(
            repo_id=repo_id,
            operations=additions,
            repo_type="dataset",
            commit_message=f"Upload {path_in_repo} batch {batch_idx + 1}/{total_batches}",
        )
        elapsed = time.perf_counter() - t0
        mib = chunk_bytes / (1024 * 1024)
        rate = mib / elapsed if elapsed > 0 else 0.0
        print(
            f"[upload] prefix={path_in_repo} batch={batch_idx + 1}/{total_batches} "
            f"files={len(chunk)} mib={mib:.1f} elapsed_s={elapsed:.1f} speed_mib_s={rate:.2f}",
            flush=True,
        )


def plan_stream_batches(files: Sequence[str], batch_files: int) -> list[list[str]]:
    """Split an ordered list of repo file paths into fixed-size mini-batches."""
    if batch_files <= 0:
        raise ValueError(f"batch_files must be positive, got {batch_files}")
    ordered = sorted(files)
    return [ordered[i : i + batch_files] for i in range(0, len(ordered), batch_files)]


def merge_stage1_reports(batch_reports: Sequence[dict[str, Any]], source: str) -> dict[str, Any]:
    """Aggregate per-batch zlm-prep clean JSON reports into one Stage 1 summary."""
    if not batch_reports:
        raise ValueError("batch_reports must be non-empty")

    drop_reasons: dict[str, int] = {}
    shards: list[dict[str, Any]] = []
    input_files = 0
    input_rows = 0
    kept_rows = 0
    dropped_rows = 0
    boilerplate = 0
    kept_bytes = 0
    kept_words = 0
    elapsed = 0.0

    for batch_idx, rep in enumerate(batch_reports):
        input_files += int(rep["input_files"])
        input_rows += int(rep["input_rows"])
        kept_rows += int(rep["kept_rows"])
        dropped_rows += int(rep["dropped_rows"])
        boilerplate += int(rep["boilerplate_lines_removed"])
        kept_bytes += int(rep["kept_utf8_bytes"])
        kept_words += int(rep["kept_words"])
        elapsed += float(rep["elapsed_seconds"])
        for reason, cnt in rep["drop_reasons"].items():
            drop_reasons[reason] = drop_reasons.get(reason, 0) + int(cnt)
        for sh in rep["shards"]:
            shards.append(
                {
                    "file": f"batch_{batch_idx:04d}/{sh['file']}",
                    "rows": int(sh["rows"]),
                    "bytes": int(sh["bytes"]),
                }
            )

    return {
        "stage": "Stage 1 (Normalize & Heuristic Clean)",
        "source": source,
        "min_words": int(batch_reports[0]["min_words"]),
        "batches": len(batch_reports),
        "input_files": input_files,
        "input_rows": input_rows,
        "kept_rows": kept_rows,
        "dropped_rows": dropped_rows,
        "boilerplate_lines_removed": boilerplate,
        "kept_utf8_bytes": kept_bytes,
        "kept_words": kept_words,
        "drop_reasons": dict(sorted(drop_reasons.items())),
        "shards": shards,
        "elapsed_seconds": elapsed,
    }


def _format_stage1_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Stage 1 Clean Report (`{report['source']}`)",
        "",
        f"- Batches: {report['batches']}",
        f"- Input files: {report['input_files']}",
        f"- Input rows: {report['input_rows']}",
        f"- Kept rows: {report['kept_rows']}",
        f"- Dropped rows: {report['dropped_rows']}",
        f"- Min words threshold: {report['min_words']}",
        f"- Boilerplate lines removed: {report['boilerplate_lines_removed']}",
        f"- Kept UTF-8 bytes: {report['kept_utf8_bytes']}",
        f"- Kept words: {report['kept_words']}",
        f"- Output shards: {len(report['shards'])}",
        f"- Clean compute seconds: {report['elapsed_seconds']:.2f}",
        "",
        "## Drop Reasons",
        "",
        "| Reason | Dropped Rows |",
        "|---|---:|",
    ]
    for reason, count in report["drop_reasons"].items():
        lines.append(f"| `{reason}` | {count} |")
    lines.append("")
    return "\n".join(lines)


def list_repo_prefix_files(
    repo_id: str,
    prefix: str,
    *,
    revision: str = "main",
    repo_type: str = "dataset",
    suffix: str = ".parquet",
) -> list[str]:
    """List sorted files inside a repo prefix matching an optional suffix."""
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type=repo_type, revision=revision)
    norm_prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
    matched = [
        path
        for path in repo_files
        if path.startswith(norm_prefix) and (not suffix or path.endswith(suffix))
    ]
    return sorted(matched)


def _list_source_files(spec: SourceSpec) -> list[str]:
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=spec.repo_id, repo_type="dataset", revision=spec.revision)
    matched = [
        path
        for path in repo_files
        if any(fnmatch(path, pat) for pat in spec.allow_patterns)
    ]
    if not matched:
        raise RuntimeError(f"No files matched {spec.allow_patterns} in {spec.repo_id}@{spec.revision}")
    return sorted(matched)


def _download_hf_batch_repo(
    repo_id: str,
    revision: str,
    batch_files: Sequence[str],
    raw_batch_dir: Path,
    cache_batch_dir: Path,
    workers: int,
    repo_type: str = "dataset",
) -> Path:
    raw_batch_dir.mkdir(parents=True, exist_ok=True)
    cache_batch_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        allow_patterns=list(batch_files),
        local_dir=str(raw_batch_dir),
        cache_dir=str(cache_batch_dir),
        max_workers=workers,
    )
    return raw_batch_dir


def _download_hf_batch(
    spec: SourceSpec,
    batch_files: list[str],
    raw_batch_dir: Path,
    cache_batch_dir: Path,
    workers: int,
) -> Path:
    return _download_hf_batch_repo(
        spec.repo_id,
        spec.revision,
        batch_files,
        raw_batch_dir,
        cache_batch_dir,
        workers,
    )


class _TokenBucket:
    """Thread-safe byte rate limiter preventing NIC bursts above a target Mbps ceiling."""

    def __init__(self, rate_bytes_per_sec: float) -> None:
        if rate_bytes_per_sec <= 0:
            raise ValueError(f"rate_bytes_per_sec must be positive, got {rate_bytes_per_sec}")
        self._rate = float(rate_bytes_per_sec)
        self._capacity = min(max(self._rate * 0.05, 1_048_576.0), 4_194_304.0)
        self._tokens = self._capacity
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, n_bytes: int, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        if n_bytes <= 0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._last)
            self._last = now
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._tokens -= float(n_bytes)
            wait = -self._tokens / self._rate if self._tokens < 0.0 else 0.0
        if wait > 0.0:
            sleep_fn(wait)


def _download_hf_batch_rate_limited(
    repo_id: str,
    revision: str,
    batch_files: Sequence[str],
    raw_batch_dir: Path,
    workers: int,
    max_rate_mbps: float,
    repo_type: str = "dataset",
) -> Path:
    """Download one mini-batch over IPv4 HTTPS with a strict global TokenBucket rate cap."""
    raw_batch_dir.mkdir(parents=True, exist_ok=True)
    rate_bps = max_rate_mbps * 1_000_000.0 / 8.0
    bucket = _TokenBucket(rate_bps)
    headers = build_hf_headers()
    timeout = httpx.Timeout(connect=30.0, read=60.0, write=30.0, pool=30.0)
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    t0 = time.perf_counter()

    with httpx.Client(follow_redirects=True, timeout=timeout, limits=limits, transport=transport) as client:
        def download_one(filename: str) -> int:
            dest = raw_batch_dir / filename
            if dest.is_file() and dest.stat().st_size > 0:
                return 0
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest.parent / f".{dest.name}.incomplete"
            url = hf_hub_url(repo_id, filename, repo_type=repo_type, revision=revision)
            written = 0
            with client.stream("GET", url, headers=headers) as resp:
                resp.raise_for_status()
                content_length = resp.headers.get("content-length")
                expected = int(content_length) if content_length is not None else None
                with tmp_path.open("wb") as handle:
                    for chunk in resp.iter_bytes(chunk_size=524_288):
                        if not chunk:
                            continue
                        bucket.consume(len(chunk))
                        handle.write(chunk)
                        written += len(chunk)
            if expected is not None and written != expected:
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Incomplete download for {filename}: expected {expected} bytes, got {written}"
                )
            os.replace(tmp_path, dest)
            return written

        with ThreadPoolExecutor(max_workers=workers) as pool:
            total_bytes = sum(pool.map(download_one, batch_files))

    elapsed = time.perf_counter() - t0
    mib = total_bytes / (1024 * 1024)
    mbps = (total_bytes * 8.0 / 1_000_000.0) / elapsed if elapsed > 0 else 0.0
    print(
        f"[download-batch] repo={repo_id}@{revision[:10]} "
        f"files={len(batch_files)} mib={mib:.1f} elapsed_s={elapsed:.1f} speed_mbps={mbps:.1f}",
        flush=True,
    )
    return raw_batch_dir


def _cleanup_incomplete_downloads(raw_batch_dir: Path, cache_batch_dir: Path) -> None:
    """Remove per-batch caches and stale incomplete/lock markers while keeping completed files."""
    shutil.rmtree(cache_batch_dir, ignore_errors=True)
    if raw_batch_dir.is_dir():
        for stale in raw_batch_dir.rglob("*.incomplete"):
            if stale.is_file():
                stale.unlink(missing_ok=True)
    hf_cache_dir = raw_batch_dir / ".cache"
    if not hf_cache_dir.is_dir():
        return
    for stale in hf_cache_dir.rglob("*.lock"):
        if stale.is_file():
            stale.unlink(missing_ok=True)


def _run_timed_download_batches(
    label: str,
    selector_args: Sequence[str],
    batch_files: Sequence[str],
    raw_batch_dir: Path,
    cache_batch_dir: Path,
    *,
    workers: int,
    timeout_s: int,
    max_attempts: int,
    disable_xet: bool,
    max_rate_mbps: float,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None,
    sleep_fn: Callable[[float], None],
) -> Path:
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    if timeout_s < 1:
        raise ValueError(f"timeout_s must be >= 1, got {timeout_s}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if max_rate_mbps < 0:
        raise ValueError(f"max_rate_mbps must be >= 0, got {max_rate_mbps}")

    raw_batch_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_batch_dir.parent / f".{raw_batch_dir.name}_files.json"
    manifest_path.write_text(json.dumps(list(batch_files)), encoding="utf-8")

    run_fn = runner or subprocess.run
    script_path = str(Path(__file__).resolve())
    last_rc = 0
    last_stderr = ""
    consecutive_net_unreachable = 0

    for attempt in range(1, max_attempts + 1):
        if max_rate_mbps > 0:
            use_https = True
            attempt_workers = workers
            mode = f"https-cap-{int(round(max_rate_mbps))}mbps"
        else:
            use_https = disable_xet or (attempt >= 3)
            if use_https:
                attempt_workers = max(workers, 16)
            elif attempt == 1:
                attempt_workers = workers
            else:
                attempt_workers = max(1, workers // 2)
            mode = "https" if use_https else "xet"

        env = os.environ.copy()
        env["HF_XET_CACHE"] = str(cache_batch_dir / "xet")
        env["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
        env["HF_HUB_ETAG_TIMEOUT"] = "30"
        if use_https:
            env["HF_HUB_DISABLE_XET"] = "1"
        else:
            env.pop("HF_HUB_DISABLE_XET", None)

        cmd = [
            "timeout",
            "--kill-after=15s",
            f"{timeout_s}s",
            sys.executable,
            script_path,
            "download-batch",
            *selector_args,
            "--files-json",
            str(manifest_path),
            "--raw-dir",
            str(raw_batch_dir),
            "--cache-dir",
            str(cache_batch_dir),
            "--workers",
            str(attempt_workers),
        ]
        if max_rate_mbps > 0:
            cmd.extend(["--max-rate-mbps", str(max_rate_mbps)])

        res = run_fn(cmd, env=env, check=False, capture_output=True, text=True)
        if res.returncode == 0:
            manifest_path.unlink(missing_ok=True)
            if attempt > 1:
                print(
                    f"[stream-clean] source={label} batch_dir={raw_batch_dir.name} "
                    f"recovered attempt={attempt}/{max_attempts} mode={mode}",
                    flush=True,
                )
            return raw_batch_dir

        last_rc = res.returncode
        raw_stderr = res.stderr or ""
        last_stderr = raw_stderr.strip()[-500:]
        reason = "timeout" if res.returncode in (124, 137) else f"exit={res.returncode}"
        print(
            f"[stream-clean] WARN source={label} batch_dir={raw_batch_dir.name} "
            f"attempt={attempt}/{max_attempts} mode={mode} workers={attempt_workers} "
            f"reason={reason} stderr_tail={last_stderr!r}",
            file=sys.stderr,
            flush=True,
        )
        _cleanup_incomplete_downloads(raw_batch_dir, cache_batch_dir)

        if "Network is unreachable" in raw_stderr:
            consecutive_net_unreachable += 1
        else:
            consecutive_net_unreachable = 0
        if consecutive_net_unreachable >= 2:
            print(
                f"[stream-clean] ERROR source={label} batch_dir={raw_batch_dir.name} "
                f"aborting early after {consecutive_net_unreachable} consecutive Network is unreachable failures",
                file=sys.stderr,
                flush=True,
            )
            break

        if attempt < max_attempts:
            sleep_fn(min(60.0, float(5 * (2 ** (attempt - 1)))))

    manifest_path.unlink(missing_ok=True)
    raise RuntimeError(
        f"Batch download failed for {label}/{raw_batch_dir.name} "
        f"after {attempt} attempts (last_rc={last_rc}): {last_stderr}"
    )


def download_hf_batch_resilient(
    source: str,
    batch_files: Sequence[str],
    raw_batch_dir: Path,
    cache_batch_dir: Path,
    *,
    workers: int = 8,
    timeout_s: int = 600,
    max_attempts: int = 5,
    disable_xet: bool = False,
    max_rate_mbps: float = 0.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Download one source mini-batch in an isolated timed subprocess with rate cap and fast-fail protection."""
    if source not in SOURCES:
        raise KeyError(f"Unknown source {source!r}")
    return _run_timed_download_batches(
        source,
        ["--source", source],
        batch_files,
        raw_batch_dir,
        cache_batch_dir,
        workers=workers,
        timeout_s=timeout_s,
        max_attempts=max_attempts,
        disable_xet=disable_xet,
        max_rate_mbps=max_rate_mbps,
        runner=runner,
        sleep_fn=sleep_fn,
    )


def download_repo_files_resilient(
    repo_id: str,
    files: Sequence[str],
    raw_batch_dir: Path,
    cache_batch_dir: Path,
    *,
    revision: str = "main",
    repo_type: str = "dataset",
    workers: int = 4,
    timeout_s: int = 900,
    max_attempts: int = 5,
    disable_xet: bool = False,
    max_rate_mbps: float = 800.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Download arbitrary repo files in an isolated timed subprocess with rate cap."""
    return _run_timed_download_batches(
        repo_id,
        ["--repo-id", repo_id, "--revision", revision, "--repo-type", repo_type],
        files,
        raw_batch_dir,
        cache_batch_dir,
        workers=workers,
        timeout_s=timeout_s,
        max_attempts=max_attempts,
        disable_xet=disable_xet,
        max_rate_mbps=max_rate_mbps,
        runner=runner,
        sleep_fn=sleep_fn,
    )


def download_repo_matching_resilient(
    repo_id: str,
    output_dir: Path,
    cache_dir: Path,
    *,
    repo_type: str = "dataset",
    revision: str = "main",
    allow_patterns: Sequence[str] | None = None,
    workers: int = 4,
    timeout_s: int = 900,
    max_attempts: int = 5,
    max_rate_mbps: float = 800.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """List files in a model/dataset HF repo, optionally filter, and download under IPv4 rate cap."""
    api = HfApi()
    repo_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type=repo_type, revision=revision))
    if allow_patterns:
        matched = [
            path
            for path in repo_files
            if any(fnmatch(path, pat) for pat in allow_patterns)
        ]
    else:
        matched = repo_files
    if not matched:
        raise FileNotFoundError(
            f"No files matched {list(allow_patterns or [])} in {repo_type}:{repo_id}@{revision}"
        )
    return download_repo_files_resilient(
        repo_id,
        matched,
        output_dir,
        cache_dir,
        revision=revision,
        repo_type=repo_type,
        workers=workers,
        timeout_s=timeout_s,
        max_attempts=max_attempts,
        max_rate_mbps=max_rate_mbps,
        runner=runner,
        sleep_fn=sleep_fn,
    )


def run_unified_stream_clean(
    jobs: Sequence[StreamBatchJob],
    raw_root: Path,
    output_root: Path,
    zlm_prep: Path,
    *,
    shard_rows: int = 100_000,
    seed: int = 137,
    threads: int | None = None,
    workers: int = 8,
    batch_timeout: int = 600,
    download_retries: int = 5,
    disable_xet: bool = False,
    max_rate_mbps: float = 0.0,
    prefetch_depth: int = 3,
    per_source_subdirs: bool = True,
    download_batch_fn: Callable[[StreamBatchJob, Path, Path], Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run a unified bounded-queue producer-consumer clean pipeline across all sources."""
    if not jobs:
        raise ValueError("jobs must be non-empty")
    if prefetch_depth < 1:
        raise ValueError(f"prefetch_depth must be >= 1, got {prefetch_depth}")

    expected_counts: dict[str, int] = {}
    for job in jobs:
        expected_counts[job.source] = expected_counts.get(job.source, 0) + 1

    raw_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    for source in expected_counts:
        src_out = output_root / source if per_source_subdirs else output_root
        src_raw = raw_root / source if per_source_subdirs else raw_root
        if src_out.exists() and any(src_out.iterdir()):
            raise FileExistsError(f"Output directory already exists and is non-empty: {src_out}")
        src_out.mkdir(parents=True, exist_ok=True)
        src_raw.mkdir(parents=True, exist_ok=True)

    def fetch(job: StreamBatchJob) -> tuple[Path, Path]:
        src_raw = raw_root / job.source if per_source_subdirs else raw_root
        batch_raw = src_raw / f"batch_{job.batch_idx:04d}"
        batch_cache = src_raw / f"cache_{job.batch_idx:04d}"
        if download_batch_fn is not None:
            download_batch_fn(job, batch_raw, batch_cache)
        else:
            download_hf_batch_resilient(
                job.source,
                job.files,
                batch_raw,
                batch_cache,
                workers=workers,
                timeout_s=batch_timeout,
                max_attempts=download_retries,
                disable_xet=disable_xet,
                max_rate_mbps=max_rate_mbps,
            )
        return batch_raw, batch_cache

    reports_by_source: dict[str, list[dict[str, Any]]] = {s: [] for s in expected_counts}
    id_offsets: dict[str, int] = {s: 0 for s in expected_counts}
    source_start_ts: dict[str, float] = {}
    merged_by_source: dict[str, dict[str, Any]] = {}

    job_iter = iter(jobs)
    pending: deque[tuple[StreamBatchJob, Future[tuple[Path, Path]]]] = deque()

    with ThreadPoolExecutor(max_workers=1) as prefetch_exec:
        while len(pending) < prefetch_depth:
            next_job = next(job_iter, None)
            if next_job is None:
                break
            pending.append((next_job, prefetch_exec.submit(fetch, next_job)))

        while pending:
            job, fut = pending.popleft()
            batch_raw, batch_cache = fut.result()

            while len(pending) < prefetch_depth:
                next_job = next(job_iter, None)
                if next_job is None:
                    break
                pending.append((next_job, prefetch_exec.submit(fetch, next_job)))

            source_start_ts.setdefault(job.source, time.perf_counter())
            src_out = output_root / job.source if per_source_subdirs else output_root
            batch_out = src_out / f"batch_{job.batch_idx:04d}"
            cmd = [
                str(zlm_prep),
                "clean",
                "--input",
                str(batch_raw),
                "--source",
                job.source,
                "--output",
                str(batch_out),
                "--text-col",
                job.text_col,
                "--min-words",
                str(job.min_words),
                "--shard-rows",
                str(shard_rows),
                "--emit-minhash",
                "--seed",
                str(seed),
                "--id-offset",
                str(id_offsets[job.source]),
            ]
            if threads is not None:
                cmd.extend(["--threads", str(threads)])

            res = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if res.returncode != 0:
                for _, queued_fut in pending:
                    queued_fut.cancel()
                stderr_tail = (res.stderr or "").strip()[-500:]
                raise RuntimeError(
                    f"zlm-prep clean failed for {job.source} batch {job.batch_idx} "
                    f"(rc={res.returncode}): {stderr_tail}"
                )

            rep = json.loads(res.stdout.strip())
            reports_by_source[job.source].append(rep)
            id_offsets[job.source] += int(rep["kept_rows"])

            shutil.rmtree(batch_raw, ignore_errors=True)
            shutil.rmtree(batch_cache, ignore_errors=True)
            print(
                f"[stream-clean] source={job.source} batch={job.batch_idx + 1}/{job.total_batches} "
                f"kept={rep['kept_rows']} total_kept={id_offsets[job.source]} "
                f"clean_s={rep['elapsed_seconds']:.2f}",
                flush=True,
            )

            if len(reports_by_source[job.source]) == expected_counts[job.source]:
                merged = merge_stage1_reports(reports_by_source[job.source], job.source)
                merged["wall_elapsed_seconds"] = time.perf_counter() - source_start_ts[job.source]
                (src_out / "stage1-report.json").write_text(
                    json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (src_out / "stage1-report.md").write_text(
                    _format_stage1_markdown(merged),
                    encoding="utf-8",
                )
                merged_by_source[job.source] = merged
                if per_source_subdirs:
                    shutil.rmtree(raw_root / job.source, ignore_errors=True)

    return merged_by_source


def run_stream_clean_batches(
    source: str,
    batches: Sequence[Sequence[str]],
    raw_dir: Path,
    output_dir: Path,
    zlm_prep: Path,
    *,
    text_col: str,
    min_words: int,
    shard_rows: int = 100_000,
    seed: int = 137,
    threads: int | None = None,
    workers: int = 8,
    batch_timeout: int = 600,
    download_retries: int = 5,
    disable_xet: bool = False,
    max_rate_mbps: float = 0.0,
    prefetch_depth: int = 3,
    download_batch_fn: Callable[[list[str], Path, Path], Path] | None = None,
) -> dict[str, Any]:
    """Overlap batch downloads with parallel zlm-prep clean --emit-minhash and immediate raw cleanup."""
    if not batches:
        raise ValueError("batches must be non-empty")

    total = len(batches)
    jobs = [
        StreamBatchJob(
            source=source,
            batch_idx=idx,
            total_batches=total,
            files=tuple(batch_files),
            text_col=text_col,
            min_words=min_words,
        )
        for idx, batch_files in enumerate(batches)
    ]
    adapter = (
        None
        if download_batch_fn is None
        else (lambda job, b_raw, b_cache: download_batch_fn(list(job.files), b_raw, b_cache))
    )
    results = run_unified_stream_clean(
        jobs,
        raw_dir,
        output_dir,
        zlm_prep,
        shard_rows=shard_rows,
        seed=seed,
        threads=threads,
        workers=workers,
        batch_timeout=batch_timeout,
        download_retries=download_retries,
        disable_xet=disable_xet,
        max_rate_mbps=max_rate_mbps,
        prefetch_depth=prefetch_depth,
        per_source_subdirs=False,
        download_batch_fn=adapter,
    )
    return results[source]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    dl = subparsers.add_parser("download", help="Download one or all pinned raw sources")
    dl.add_argument("--source", choices=[*SOURCES.keys(), "all"], required=True)
    dl.add_argument("--output-dir", type=Path, required=True)
    dl.add_argument("--workers", type=int, default=16)

    ul = subparsers.add_parser("upload", help="Resumably upload a local directory to HF Hub")
    ul.add_argument("--local-dir", type=Path, required=True)
    ul.add_argument("--repo-id", type=str, required=True)
    ul.add_argument("--path-in-repo", type=str, required=True)
    ul.add_argument("--batch-size", type=int, default=50)
    ul.add_argument("--workers", type=int, default=8)
    ul.add_argument("--public", action="store_true", help="Create repo as public instead of private")

    sc = subparsers.add_parser("stream-clean", help="Overlap mini-batch downloads with zlm-prep clean --emit-minhash")
    sc.add_argument("--source", choices=list(SOURCES.keys()), required=True)
    sc.add_argument("--raw-dir", type=Path, required=True)
    sc.add_argument("--output-dir", type=Path, required=True)
    sc.add_argument("--zlm-prep", type=Path, required=True)
    sc.add_argument("--batch-files", type=int, default=None)
    sc.add_argument("--prefetch-depth", type=int, default=3)
    sc.add_argument("--workers", type=int, default=8)
    sc.add_argument("--batch-timeout", type=int, default=600)
    sc.add_argument("--download-retries", type=int, default=5)
    sc.add_argument("--disable-xet", action="store_true")
    sc.add_argument("--max-rate-mbps", type=float, default=0.0)
    sc.add_argument("--shard-rows", type=int, default=100_000)
    sc.add_argument("--seed", type=int, default=137)
    sc.add_argument("--threads", type=int, default=64)

    sca = subparsers.add_parser(
        "stream-clean-all",
        help="Run unified bounded-queue streaming clean across multiple sources without cross-source waits",
    )
    sca.add_argument(
        "--sources",
        nargs="+",
        choices=list(SOURCES.keys()),
        default=BASE_SOURCES,
    )
    sca.add_argument("--raw-root", type=Path, required=True)
    sca.add_argument("--output-root", type=Path, required=True)
    sca.add_argument("--zlm-prep", type=Path, required=True)
    sca.add_argument("--prefetch-depth", type=int, default=3)
    sca.add_argument("--workers", type=int, default=8)
    sca.add_argument("--batch-timeout", type=int, default=600)
    sca.add_argument("--download-retries", type=int, default=5)
    sca.add_argument("--disable-xet", action="store_true")
    sca.add_argument("--max-rate-mbps", type=float, default=0.0)
    sca.add_argument("--shard-rows", type=int, default=100_000)
    sca.add_argument("--seed", type=int, default=137)
    sca.add_argument("--threads", type=int, default=64)

    db = subparsers.add_parser("download-batch", help="Download a single batch manifest into raw-dir")
    db.add_argument("--source", choices=list(SOURCES.keys()), default=None)
    db.add_argument("--repo-id", type=str, default=None)
    db.add_argument("--revision", type=str, default="main")
    db.add_argument("--repo-type", choices=["dataset", "model"], default="dataset")
    db.add_argument("--files-json", type=Path, required=True)
    db.add_argument("--raw-dir", type=Path, required=True)
    db.add_argument("--cache-dir", type=Path, required=True)
    db.add_argument("--workers", type=int, default=8)
    db.add_argument("--max-rate-mbps", type=float, default=0.0)

    dr = subparsers.add_parser("download-repo", help="Download matching HF dataset/model repo files under rate cap")
    dr.add_argument("--repo-id", type=str, required=True)
    dr.add_argument("--repo-type", choices=["dataset", "model"], default="dataset")
    dr.add_argument("--revision", type=str, default="main")
    dr.add_argument("--allow-pattern", action="append", default=None)
    dr.add_argument("--output-dir", type=Path, required=True)
    dr.add_argument("--cache-dir", type=Path, required=True)
    dr.add_argument("--workers", type=int, default=4)
    dr.add_argument("--batch-timeout", type=int, default=900)
    dr.add_argument("--download-retries", type=int, default=5)
    dr.add_argument("--max-rate-mbps", type=float, default=800.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "download":
        targets = BASE_SOURCES if args.source == "all" else [args.source]
        for source in targets:
            download_source(source, args.output_dir, args.workers)
    elif args.command == "upload":
        upload_directory_resumable(
            local_dir=args.local_dir,
            repo_id=args.repo_id,
            path_in_repo=args.path_in_repo,
            batch_size=args.batch_size,
            workers=args.workers,
            private=not args.public,
        )
    elif args.command == "stream-clean":
        spec = SOURCES[args.source]
        files = _list_source_files(spec)
        batch_files = args.batch_files if args.batch_files is not None else spec.default_batch_files
        batches = plan_stream_batches(files, batch_files)
        merged = run_stream_clean_batches(
            source=args.source,
            batches=batches,
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            zlm_prep=args.zlm_prep,
            text_col=spec.text_col,
            min_words=spec.min_words,
            shard_rows=args.shard_rows,
            seed=args.seed,
            threads=args.threads,
            workers=args.workers,
            batch_timeout=args.batch_timeout,
            download_retries=args.download_retries,
            disable_xet=args.disable_xet,
            max_rate_mbps=args.max_rate_mbps,
            prefetch_depth=args.prefetch_depth,
        )
        print(json.dumps(merged), flush=True)
    elif args.command == "stream-clean-all":
        jobs: list[StreamBatchJob] = []
        for source in args.sources:
            spec = SOURCES[source]
            files = _list_source_files(spec)
            batches = plan_stream_batches(files, spec.default_batch_files)
            total = len(batches)
            for idx, batch_files in enumerate(batches):
                jobs.append(
                    StreamBatchJob(
                        source=source,
                        batch_idx=idx,
                        total_batches=total,
                        files=tuple(batch_files),
                        text_col=spec.text_col,
                        min_words=spec.min_words,
                    )
                )
        merged_all = run_unified_stream_clean(
            jobs,
            args.raw_root,
            args.output_root,
            args.zlm_prep,
            shard_rows=args.shard_rows,
            seed=args.seed,
            threads=args.threads,
            workers=args.workers,
            batch_timeout=args.batch_timeout,
            download_retries=args.download_retries,
            disable_xet=args.disable_xet,
            max_rate_mbps=args.max_rate_mbps,
            prefetch_depth=args.prefetch_depth,
        )
        print(json.dumps(merged_all), flush=True)
    elif args.command == "download-batch":
        if bool(args.source) == bool(args.repo_id):
            raise ValueError("Specify exactly one of --source or --repo-id for download-batch")
        if args.source is not None:
            spec = SOURCES[args.source]
            repo_id, revision, repo_type = spec.repo_id, spec.revision, "dataset"
        else:
            repo_id, revision, repo_type = args.repo_id, args.revision, args.repo_type
        batch_files = json.loads(args.files_json.read_text(encoding="utf-8"))
        if args.max_rate_mbps > 0:
            _download_hf_batch_rate_limited(
                repo_id,
                revision,
                batch_files,
                args.raw_dir,
                args.workers,
                args.max_rate_mbps,
                repo_type=repo_type,
            )
        else:
            _download_hf_batch_repo(
                repo_id,
                revision,
                batch_files,
                args.raw_dir,
                args.cache_dir,
                args.workers,
                repo_type=repo_type,
            )
    elif args.command == "download-repo":
        download_repo_matching_resilient(
            repo_id=args.repo_id,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            repo_type=args.repo_type,
            revision=args.revision,
            allow_patterns=args.allow_pattern,
            workers=args.workers,
            timeout_s=args.batch_timeout,
            max_attempts=args.download_retries,
            max_rate_mbps=args.max_rate_mbps,
        )


if __name__ == "__main__":
    main()
