"""Merge Stage 5 scores into clean shards and split into curated/ and filtered_out/ on HF Hub."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi

if __package__:
    from .label_common import GENRE_LABELS, QUALITY_LEVELS, TOPIC_LABELS
    from .stage0_io import (
        download_repo_files_resilient,
        list_repo_prefix_files,
        plan_stream_batches,
        upload_directory_resumable,
    )
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label_common import GENRE_LABELS, QUALITY_LEVELS, TOPIC_LABELS
    from stage0_io import (
        download_repo_files_resilient,
        list_repo_prefix_files,
        plan_stream_batches,
        upload_directory_resumable,
    )

CURATED_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.uint64(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_doc_id", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("char_len", pa.uint32(), nullable=False),
        pa.field("word_len", pa.uint32(), nullable=False),
        pa.field("text_hash", pa.uint64(), nullable=False),
        pa.field("quality_score", pa.float32(), nullable=False),
        pa.field("quality_probs", pa.list_(pa.float16(), len(QUALITY_LEVELS)), nullable=False),
        pa.field("nsfw_prob", pa.float32(), nullable=False),
        pa.field("genre_label", pa.string(), nullable=False),
        pa.field("genre_prob", pa.float32(), nullable=False),
        pa.field("genre_probs", pa.list_(pa.float16(), len(GENRE_LABELS)), nullable=False),
        pa.field("topic_label", pa.string(), nullable=False),
        pa.field("topic_prob", pa.float32(), nullable=False),
        pa.field("topic_probs", pa.list_(pa.float16(), len(TOPIC_LABELS)), nullable=False),
    ]
)

_GENRE_ARROW = pa.array(list(GENRE_LABELS), type=pa.string())
_TOPIC_ARROW = pa.array(list(TOPIC_LABELS), type=pa.string())


@dataclass(frozen=True)
class CurationRule:
    min_quality: float = 2.50
    max_nsfw_prob: float = 0.25
    commercial_min_quality: float = 2.80
    exclude_genres: tuple[str, ...] = ("other_unclear",)

    def __post_init__(self) -> None:
        for name in self.exclude_genres:
            if name not in GENRE_LABELS:
                raise ValueError(f"Unknown genre {name!r}; expected one of {GENRE_LABELS}")

    def keep_mask(
        self,
        quality_scores: np.ndarray,
        nsfw_probs: np.ndarray,
        genre_ids: np.ndarray,
    ) -> np.ndarray:
        mask = (quality_scores >= self.min_quality) & (nsfw_probs < self.max_nsfw_prob)
        if self.exclude_genres:
            excluded_ids = [GENRE_LABELS.index(g) for g in self.exclude_genres]
            mask &= ~np.isin(genre_ids, excluded_ids)
        comm_id = GENRE_LABELS.index("commercial")
        if self.commercial_min_quality > self.min_quality:
            mask &= (genre_ids != comm_id) | (quality_scores >= self.commercial_min_quality)
        return mask

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_quality": self.min_quality,
            "max_nsfw_prob": self.max_nsfw_prob,
            "commercial_min_quality": self.commercial_min_quality,
            "exclude_genres": list(self.exclude_genres),
        }


def compute_score_only_stats(score_path: Path, rule: CurationRule) -> dict[str, Any]:
    """Compute exact keep/drop document and word counts from a score sidecar alone."""
    cols = ["source", "word_len", "quality_score", "nsfw_prob", "genre_id"]
    tbl = pq.read_table(score_path, columns=cols)
    sources = tbl["source"].to_pylist()
    w_arr = tbl["word_len"].to_numpy(zero_copy_only=False).astype(np.int64)
    q_arr = tbl["quality_score"].to_numpy(zero_copy_only=False).astype(np.float64)
    n_arr = tbl["nsfw_prob"].to_numpy(zero_copy_only=False).astype(np.float64)
    g_arr = tbl["genre_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    keep = rule.keep_mask(q_arr, n_arr, g_arr)
    return _summarize_split(sources, w_arr, keep)


def _summarize_split(sources: Sequence[str], words: np.ndarray, keep: np.ndarray) -> dict[str, Any]:
    by_source: dict[str, dict[str, int]] = {}
    for idx, src in enumerate(sources):
        st = by_source.get(src)
        if st is None:
            st = {"curated_docs": 0, "curated_words": 0, "filtered_docs": 0, "filtered_words": 0}
            by_source[src] = st
        w = int(words[idx])
        if keep[idx]:
            st["curated_docs"] += 1
            st["curated_words"] += w
        else:
            st["filtered_docs"] += 1
            st["filtered_words"] += w

    curated_docs = int(np.sum(keep))
    curated_words = int(np.sum(words[keep])) if curated_docs > 0 else 0
    total_docs = len(words)
    total_words = int(np.sum(words))
    return {
        "input_docs": total_docs,
        "curated_docs": curated_docs,
        "filtered_docs": total_docs - curated_docs,
        "curated_words": curated_words,
        "filtered_words": total_words - curated_words,
        "by_source": by_source,
    }


def _write_table_atomic(table: pa.Table, out_path: Path, row_group_size: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.partial")
    pq.write_table(
        table,
        tmp_path,
        compression="zstd",
        compression_level=3,
        row_group_size=row_group_size,
        write_page_index=True,
    )
    os.replace(tmp_path, out_path)


def curate_shard_pair(
    clean_path: Path,
    score_path: Path,
    curated_out: Path,
    filtered_out: Path,
    rule: CurationRule,
    *,
    row_group_size: int = 1000,
) -> dict[str, Any]:
    """Merge one clean + score shard pair, split by rule, and write HF-Viewer-friendly Parquets."""
    clean_tbl = pq.read_table(
        clean_path,
        columns=["doc_id", "source", "source_doc_id", "text", "char_len", "word_len", "text_hash"],
    )
    score_tbl = pq.read_table(
        score_path,
        columns=[
            "doc_id",
            "quality_score",
            "quality_probs",
            "nsfw_prob",
            "genre_id",
            "genre_prob",
            "genre_probs",
            "topic_id",
            "topic_prob",
            "topic_probs",
        ],
    )
    if clean_tbl.num_rows != score_tbl.num_rows:
        raise ValueError(
            f"Row count mismatch for {clean_path.name}: clean={clean_tbl.num_rows}, scores={score_tbl.num_rows}"
        )

    c_ids = clean_tbl["doc_id"].to_numpy(zero_copy_only=False)
    s_ids = score_tbl["doc_id"].to_numpy(zero_copy_only=False)
    if not np.array_equal(c_ids, s_ids):
        raise ValueError(f"doc_id alignment mismatch in {clean_path.name}")

    q_arr = score_tbl["quality_score"].to_numpy(zero_copy_only=False).astype(np.float64)
    n_arr = score_tbl["nsfw_prob"].to_numpy(zero_copy_only=False).astype(np.float64)
    g_arr = score_tbl["genre_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    w_arr = clean_tbl["word_len"].to_numpy(zero_copy_only=False).astype(np.int64)
    sources = clean_tbl["source"].to_pylist()
    keep = rule.keep_mask(q_arr, n_arr, g_arr)

    genre_labels = pc.take(_GENRE_ARROW, score_tbl["genre_id"].combine_chunks())
    topic_labels = pc.take(_TOPIC_ARROW, score_tbl["topic_id"].combine_chunks())

    merged = pa.Table.from_arrays(
        [
            clean_tbl["doc_id"].combine_chunks(),
            clean_tbl["source"].combine_chunks(),
            clean_tbl["source_doc_id"].combine_chunks(),
            clean_tbl["text"].combine_chunks(),
            clean_tbl["char_len"].combine_chunks(),
            clean_tbl["word_len"].combine_chunks(),
            clean_tbl["text_hash"].combine_chunks(),
            score_tbl["quality_score"].combine_chunks(),
            score_tbl["quality_probs"].combine_chunks(),
            score_tbl["nsfw_prob"].combine_chunks(),
            genre_labels,
            score_tbl["genre_prob"].combine_chunks(),
            score_tbl["genre_probs"].combine_chunks(),
            topic_labels,
            score_tbl["topic_prob"].combine_chunks(),
            score_tbl["topic_probs"].combine_chunks(),
        ],
        schema=CURATED_SCHEMA,
    )

    keep_pa = pa.array(keep, type=pa.bool_())
    drop_pa = pa.array(~keep, type=pa.bool_())
    _write_table_atomic(merged.filter(keep_pa), curated_out, row_group_size)
    _write_table_atomic(merged.filter(drop_pa), filtered_out, row_group_size)
    return _summarize_split(sources, w_arr, keep)


def _curate_pair_task(args: tuple[Path, Path, Path, Path, CurationRule, int]) -> tuple[str, dict[str, Any]]:
    clean_p, score_p, curated_p, filtered_p, rule, rg_size = args
    stats = curate_shard_pair(clean_p, score_p, curated_p, filtered_p, rule, row_group_size=rg_size)
    return clean_p.name, stats


def _aggregate_curation_report(
    shard_stats: dict[str, dict[str, Any]],
    rule: CurationRule,
    elapsed_s: float,
) -> dict[str, Any]:
    input_docs = 0
    curated_docs = 0
    filtered_docs = 0
    curated_words = 0
    filtered_words = 0
    by_source: dict[str, dict[str, int]] = defaultdict(
        lambda: {"curated_docs": 0, "curated_words": 0, "filtered_docs": 0, "filtered_words": 0}
    )
    for st in shard_stats.values():
        input_docs += int(st["input_docs"])
        curated_docs += int(st["curated_docs"])
        filtered_docs += int(st["filtered_docs"])
        curated_words += int(st["curated_words"])
        filtered_words += int(st["filtered_words"])
        for src, sst in st["by_source"].items():
            tgt = by_source[src]
            tgt["curated_docs"] += int(sst["curated_docs"])
            tgt["curated_words"] += int(sst["curated_words"])
            tgt["filtered_docs"] += int(sst["filtered_docs"])
            tgt["filtered_words"] += int(sst["filtered_words"])

    total_words = curated_words + filtered_words
    return {
        "shards": len(shard_stats),
        "rule": rule.to_dict(),
        "input_docs": input_docs,
        "curated_docs": curated_docs,
        "filtered_docs": filtered_docs,
        "curated_doc_share": curated_docs / max(1, input_docs),
        "curated_words": curated_words,
        "filtered_words": filtered_words,
        "curated_word_share": curated_words / max(1, total_words),
        "by_source": {k: dict(v) for k, v in sorted(by_source.items())},
        "elapsed_seconds": elapsed_s,
    }


def _format_curation_markdown(report: dict[str, Any]) -> str:
    r = report["rule"]
    lines = [
        "# ZLM Corpus Curation Report (Option B: `curated/` + `filtered_out/` -> `full`)",
        "",
        f"- Shards: {report['shards']}",
        f"- Rule: `quality_score >= {r['min_quality']}`, `nsfw_prob < {r['max_nsfw_prob']}`, "
        f"`commercial >= {r['commercial_min_quality']}`, `exclude_genres={r['exclude_genres']}`",
        f"- Curated docs: {report['curated_docs']:,} / {report['input_docs']:,} ({report['curated_doc_share']:.2%})",
        f"- Curated words: {report['curated_words']:,} / {report['curated_words'] + report['filtered_words']:,} "
        f"({report['curated_word_share']:.2%})",
        "",
        "## Per-Source Curation Retention",
        "",
        "| Source | Curated Docs | Doc Retention | Curated Words | Word Retention |",
        "|---|---:|---:|---:|---:|",
    ]
    for src, st in report["by_source"].items():
        tot_d = st["curated_docs"] + st["filtered_docs"]
        tot_w = st["curated_words"] + st["filtered_words"]
        lines.append(
            f"| `{src}` | {st['curated_docs']:,} | {st['curated_docs'] / max(1, tot_d):.2%} | "
            f"{st['curated_words']:,} | {st['curated_words'] / max(1, tot_w):.2%} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_hf_dataset_readme(report: dict[str, Any]) -> str:
    """Build HF README.md YAML + overview exposing curated (default), full, and filtered_out configs."""
    r = report["rule"]
    lines = [
        "---",
        "language:",
        "  - tr",
        "pretty_name: ZLM Turkish Pretraining Corpus",
        "task_categories:",
        "  - text-generation",
        "configs:",
        "  - config_name: curated",
        "    default: true",
        "    data_files:",
        "      - split: train",
        "        path: \"curated/*.parquet\"",
        "  - config_name: full",
        "    data_files:",
        "      - split: train",
        "        path:",
        "          - \"curated/*.parquet\"",
        "          - \"filtered_out/*.parquet\"",
        "  - config_name: filtered_out",
        "    data_files:",
        "      - split: train",
        "        path: \"filtered_out/*.parquet\"",
        "  - config_name: teacher_sample",
        "    data_files:",
        "      - split: train",
        "        path: \"teacher_sample/train/*.parquet\"",
        "      - split: validation",
        "        path: \"teacher_sample/cal/*.parquet\"",
        "      - split: test",
        "        path: \"teacher_sample/test/*.parquet\"",
        "  - config_name: teacher_labels",
        "    data_files:",
        "      - split: train",
        "        path: \"teacher_labels/train/*.parquet\"",
        "      - split: validation",
        "        path: \"teacher_labels/cal/*.parquet\"",
        "      - split: test",
        "        path: \"teacher_labels/test/*.parquet\"",
        "  - config_name: scores",
        "    data_files:",
        "      - split: train",
        "        path: \"scores/*.parquet\"",
        "  - config_name: clean_unlabeled",
        "    data_files:",
        "      - split: train",
        "        path: \"clean/*.parquet\"",
        "---",
        "",
        "# ZLM Turkish Pretraining Corpus",
        "",
        "A deduplicated, benchmark-decontaminated, synthetically PII-masked, and 4-head scored Turkish pretraining corpus built for **ZLM**.",
        "",
        "## Dataset Configurations",
        "",
        f"- **`curated` (default)**: {report['curated_docs']:,} documents ({report['curated_words']:,} words, {report['curated_doc_share']:.2%} of full deduplicated corpus) passing `quality_score >= {r['min_quality']}`, `nsfw_prob < {r['max_nsfw_prob']}`, `commercial >= {r['commercial_min_quality']}`, excluding `{', '.join(r['exclude_genres'])}`.",
        f"- **`full`**: All {report['input_docs']:,} documents with inline 4-head predictions (`quality_score`, `quality_probs`, `nsfw_prob`, `genre_label`, `genre_prob`, `genre_probs`, `topic_label`, `topic_prob`, `topic_probs`), formed without duplicating data by combining `curated/` + `filtered_out/`.",
        f"- **`filtered_out`**: {report['filtered_docs']:,} documents below curation thresholds.",
        "- **`teacher_sample` / `teacher_labels`**: 600K stratified sample labeled by `baselabs/elephant-1` (560K train / 20K cal / 20K test).",
        "- **`scores`**: Lightweight Option 3A sidecar predictions from the calibrated 4-head `ytu-ce-cosmos/modernbert-tr-base` student model.",
        "",
        "## Upstream Sources & Curation Retention",
        "",
        "All upstream sources are pinned by Git commit revision and subject to their respective upstream licenses and terms (including gated access terms for `umutertugrul/turkish-academic-theses-dataset`):",
        "",
        "| Source | Curated Docs | Doc Retention | Curated Words | Word Retention |",
        "|---|---:|---:|---:|---:|",
    ]
    for src, st in report["by_source"].items():
        tot_d = st["curated_docs"] + st["filtered_docs"]
        tot_w = st["curated_words"] + st["filtered_words"]
        lines.append(
            f"| `{src}` | {st['curated_docs']:,} | {st['curated_docs'] / max(1, tot_d):.2%} | "
            f"{st['curated_words']:,} | {st['curated_words'] / max(1, tot_w):.2%} |"
        )
    lines.append("")
    return "\n".join(lines)


def curate_local_directory(
    clean_dir: Path,
    scores_dir: Path,
    output_dir: Path,
    rule: CurationRule,
    *,
    workers: int = 8,
    row_group_size: int = 1000,
) -> dict[str, Any]:
    """Curate paired local clean/ and scores/ directories into curated/ and filtered_out/."""
    clean_by_name = {p.name: p for p in sorted(clean_dir.glob("*.parquet"))}
    score_by_name = {p.name: p for p in sorted(scores_dir.glob("*.parquet"))}
    common = sorted(clean_by_name.keys() & score_by_name.keys())
    if not common:
        raise FileNotFoundError(f"No matching shards between {clean_dir} and {scores_dir}")

    curated_dir = output_dir / "curated"
    filtered_dir = output_dir / "filtered_out"
    curated_dir.mkdir(parents=True, exist_ok=True)
    filtered_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tasks = [
        (clean_by_name[name], score_by_name[name], curated_dir / name, filtered_dir / name, rule, row_group_size)
        for name in common
    ]
    shard_stats: dict[str, dict[str, Any]] = {}
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for name, st in pool.map(_curate_pair_task, tasks):
                shard_stats[name] = st
    else:
        for task in tasks:
            name, st = _curate_pair_task(task)
            shard_stats[name] = st

    report = _aggregate_curation_report(shard_stats, rule, time.perf_counter() - t0)
    (output_dir / "curation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "curation_report.md").write_text(_format_curation_markdown(report), encoding="utf-8")
    (output_dir / "README.md").write_text(build_hf_dataset_readme(report), encoding="utf-8")
    return report


def run_streaming_curation(
    repo_id: str,
    work_dir: Path,
    rule: CurationRule,
    *,
    revision: str = "main",
    clean_prefix: str = "clean",
    scores_prefix: str = "scores",
    curated_prefix: str = "curated",
    filtered_prefix: str = "filtered_out",
    report_prefix: str = "reports/curation",
    chunk_files: int = 25,
    prefetch_depth: int = 2,
    workers: int = 16,
    row_group_size: int = 1000,
    download_workers: int = 4,
    batch_timeout: int = 900,
    download_retries: int = 5,
    max_rate_mbps: float = 800.0,
    upload_workers: int = 4,
    update_readme: bool = True,
    public: bool = True,
    list_files_fn: Callable[[str, str], list[str]] | None = None,
    download_fn: Callable[[Sequence[str], Path, Path], Path] | None = None,
    upload_fn: Callable[[Path, str], None] | None = None,
    update_readme_fn: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Stream clean + scores pairs from HF, split into curated/ and filtered_out/, upload, and update README."""
    list_fn = list_files_fn or (lambda r_id, pfx: list_repo_prefix_files(r_id, pfx, revision=revision, suffix=".parquet"))
    dl_fn = download_fn or (
        lambda files, raw_dir, cache_dir: download_repo_files_resilient(
            repo_id,
            files,
            raw_dir,
            cache_dir,
            revision=revision,
            workers=download_workers,
            timeout_s=batch_timeout,
            max_attempts=download_retries,
            max_rate_mbps=max_rate_mbps,
        )
    )
    ul_fn = upload_fn or (
        lambda local_dir, path_in_repo: upload_directory_resumable(
            local_dir=local_dir,
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            batch_size=50,
            workers=upload_workers,
            private=not public,
        )
    )

    clean_files = list_fn(repo_id, clean_prefix)
    score_files = list_fn(repo_id, scores_prefix)
    clean_by_name = {Path(p).name: p for p in clean_files}
    score_by_name = {Path(p).name: p for p in score_files}
    common_names = sorted(clean_by_name.keys() & score_by_name.keys())
    if not common_names:
        raise FileNotFoundError(f"No matching shards between {repo_id}/{clean_prefix} and {repo_id}/{scores_prefix}")

    done_curated = {Path(p).name for p in list_fn(repo_id, curated_prefix)}
    done_filtered = {Path(p).name for p in list_fn(repo_id, filtered_prefix)}
    already_done = done_curated & done_filtered
    pending_names = [name for name in common_names if name not in already_done]
    chunks = plan_stream_batches(pending_names, chunk_files) if pending_names else []

    stats_dir = work_dir / "shard_stats"
    chunks_dir = work_dir / "chunks"
    report_dir = work_dir / "report"
    stats_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[curate-stream] repo={repo_id} total_shards={len(common_names)} "
        f"already_done={len(already_done)} pending_chunks={len(chunks)} workers={workers}",
        flush=True,
    )

    t_start = time.perf_counter()

    def fetch_chunk(c_idx: int, shard_names: Sequence[str]) -> tuple[int, Path, Path, Path]:
        c_dir = chunks_dir / f"chunk_{c_idx:05d}"
        raw_dir = c_dir / "raw"
        cache_dir = c_dir / "cache"
        repo_paths = [clean_by_name[n] for n in shard_names] + [score_by_name[n] for n in shard_names]
        dl_fn(repo_paths, raw_dir, cache_dir)
        return c_idx, c_dir, raw_dir, cache_dir

    def upload_chunk(cur_dir: Path, flt_dir: Path, c_dir: Path) -> None:
        ul_fn(cur_dir, curated_prefix)
        ul_fn(flt_dir, filtered_prefix)
        shutil.rmtree(c_dir, ignore_errors=True)

    if chunks:
        chunk_iter = iter(enumerate(chunks))
        pending_dl: deque[tuple[Sequence[str], Future[tuple[int, Path, Path, Path]]]] = deque()
        upload_future: Future[None] | None = None

        with (
            ThreadPoolExecutor(max_workers=1) as dl_exec,
            ThreadPoolExecutor(max_workers=1) as ul_exec,
            ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as proc_pool,
        ):
            while len(pending_dl) < prefetch_depth:
                nxt = next(chunk_iter, None)
                if nxt is None:
                    break
                pending_dl.append((nxt[1], dl_exec.submit(fetch_chunk, nxt[0], nxt[1])))

            while pending_dl:
                shard_names, fut = pending_dl.popleft()
                c_idx, c_dir, raw_dir, cache_dir = fut.result()
                while len(pending_dl) < prefetch_depth:
                    nxt = next(chunk_iter, None)
                    if nxt is None:
                        break
                    pending_dl.append((nxt[1], dl_exec.submit(fetch_chunk, nxt[0], nxt[1])))

                clean_local = {p.name: p for p in sorted((raw_dir / clean_prefix).rglob("*.parquet"))}
                score_local = {p.name: p for p in sorted((raw_dir / scores_prefix).rglob("*.parquet"))}
                cur_out_dir = c_dir / "curated"
                flt_out_dir = c_dir / "filtered_out"

                t_chunk = time.perf_counter()
                tasks = [
                    (
                        clean_local[name],
                        score_local[name],
                        cur_out_dir / name,
                        flt_out_dir / name,
                        rule,
                        row_group_size,
                    )
                    for name in shard_names
                ]
                for name, st in proc_pool.map(_curate_pair_task, tasks):
                    (stats_dir / f"{name}.json").write_text(json.dumps(st), encoding="utf-8")

                shutil.rmtree(raw_dir, ignore_errors=True)
                shutil.rmtree(cache_dir, ignore_errors=True)

                if upload_future is not None:
                    upload_future.result()
                upload_future = ul_exec.submit(upload_chunk, cur_out_dir, flt_out_dir, c_dir)
                print(
                    f"[curate-stream] chunk={c_idx + 1}/{len(chunks)} processed_and_queued_upload "
                    f"shards={len(shard_names)} elapsed_s={time.perf_counter() - t_chunk:.1f}",
                    flush=True,
                )

            if upload_future is not None:
                upload_future.result()

    shard_stats: dict[str, dict[str, Any]] = {}
    for name in common_names:
        st_path = stats_dir / f"{name}.json"
        if st_path.is_file():
            shard_stats[name] = json.loads(st_path.read_text(encoding="utf-8"))

    missing_score_names = [name for name in common_names if name not in shard_stats]
    if missing_score_names:
        res_raw = work_dir / "resumed_scores"
        res_cache = work_dir / "resumed_scores_cache"
        for sub_batch in plan_stream_batches([score_by_name[n] for n in missing_score_names], 200):
            dl_fn(sub_batch, res_raw, res_cache)
        score_paths_by_name = {p.name: p for p in sorted(res_raw.rglob("*.parquet"))}
        for name in missing_score_names:
            st = compute_score_only_stats(score_paths_by_name[name], rule)
            shard_stats[name] = st
            (stats_dir / f"{name}.json").write_text(json.dumps(st), encoding="utf-8")
        shutil.rmtree(res_raw, ignore_errors=True)
        shutil.rmtree(res_cache, ignore_errors=True)

    report = _aggregate_curation_report(shard_stats, rule, time.perf_counter() - t_start)
    (report_dir / "curation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (report_dir / "curation_report.md").write_text(_format_curation_markdown(report), encoding="utf-8")
    ul_fn(report_dir, report_prefix)

    readme_text = build_hf_dataset_readme(report)
    (work_dir / "README.md").write_text(readme_text, encoding="utf-8")
    if update_readme:
        if update_readme_fn is not None:
            update_readme_fn(repo_id, readme_text)
        else:
            api = HfApi()
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=[CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(work_dir / "README.md"))],
                commit_message="Update README dataset configs for curated, full, and filtered_out splits",
            )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("curate-local", "stream-curate"):
        p = sub.add_parser(name)
        if name == "curate-local":
            p.add_argument("--clean-dir", type=Path, required=True)
            p.add_argument("--scores-dir", type=Path, required=True)
            p.add_argument("--output-dir", type=Path, required=True)
        else:
            p.add_argument("--repo-id", type=str, required=True)
            p.add_argument("--revision", type=str, default="main")
            p.add_argument("--clean-prefix", type=str, default="clean")
            p.add_argument("--scores-prefix", type=str, default="scores")
            p.add_argument("--curated-prefix", type=str, default="curated")
            p.add_argument("--filtered-prefix", type=str, default="filtered_out")
            p.add_argument("--report-prefix", type=str, default="reports/curation")
            p.add_argument("--work-dir", type=Path, required=True)
            p.add_argument("--chunk-files", type=int, default=25)
            p.add_argument("--prefetch-depth", type=int, default=2)
            p.add_argument("--download-workers", type=int, default=4)
            p.add_argument("--batch-timeout", type=int, default=900)
            p.add_argument("--download-retries", type=int, default=5)
            p.add_argument("--max-rate-mbps", type=float, default=800.0)
            p.add_argument("--upload-workers", type=int, default=4)
            p.add_argument("--update-readme", action="store_true")
            p.add_argument("--public", action="store_true")
        p.add_argument("--min-quality", type=float, default=2.50)
        p.add_argument("--max-nsfw-prob", type=float, default=0.25)
        p.add_argument("--commercial-min-quality", type=float, default=2.80)
        p.add_argument("--exclude-genres", nargs="*", default=["other_unclear"])
        p.add_argument("--workers", type=int, default=16)
        p.add_argument("--row-group-size", type=int, default=1000)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rule = CurationRule(
        min_quality=args.min_quality,
        max_nsfw_prob=args.max_nsfw_prob,
        commercial_min_quality=args.commercial_min_quality,
        exclude_genres=tuple(args.exclude_genres),
    )
    if args.command == "curate-local":
        rep = curate_local_directory(
            args.clean_dir,
            args.scores_dir,
            args.output_dir,
            rule,
            workers=args.workers,
            row_group_size=args.row_group_size,
        )
    else:
        rep = run_streaming_curation(
            repo_id=args.repo_id,
            work_dir=args.work_dir,
            rule=rule,
            revision=args.revision,
            clean_prefix=args.clean_prefix,
            scores_prefix=args.scores_prefix,
            curated_prefix=args.curated_prefix,
            filtered_prefix=args.filtered_prefix,
            report_prefix=args.report_prefix,
            chunk_files=args.chunk_files,
            prefetch_depth=args.prefetch_depth,
            workers=args.workers,
            row_group_size=args.row_group_size,
            download_workers=args.download_workers,
            batch_timeout=args.batch_timeout,
            download_retries=args.download_retries,
            max_rate_mbps=args.max_rate_mbps,
            upload_workers=args.upload_workers,
            update_readme=args.update_readme,
            public=args.public,
        )
    print(
        f"STAGE_5_5_CURATION_DONE curated={rep['curated_docs']}/{rep['input_docs']} "
        f"({rep['curated_doc_share']:.2%}) curated_words={rep['curated_words']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
