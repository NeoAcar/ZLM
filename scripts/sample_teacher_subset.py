"""Sample a deterministic 600K source- and length-stratified teacher subset."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

K = TypeVar("K")

DEFAULT_SOURCE_TARGETS: dict[str, int] = {
    "tascib": 420_000,
    "finepdfs": 90_000,
    "finewiki": 45_000,
    "academic-theses": 45_000,
}

SPLITS: tuple[str, str, str] = ("train", "cal", "test")
DEFAULT_SPLIT_COUNTS: tuple[int, int, int] = (560_000, 20_000, 20_000)

OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.uint64(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_doc_id", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("char_len", pa.uint32(), nullable=False),
        pa.field("word_len", pa.uint32(), nullable=False),
        pa.field("text_hash", pa.uint64(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
    ]
)

READ_COLUMNS = [
    "doc_id",
    "source",
    "source_doc_id",
    "text",
    "char_len",
    "word_len",
    "text_hash",
]


def length_bin(word_len: int) -> str:
    """Assign word count to one of the four length strata."""
    if word_len < 150:
        return "short_lt_150"
    if word_len < 400:
        return "medium_150_399"
    if word_len < 1000:
        return "long_400_999"
    return "xlong_ge_1000"


def allocate_proportional(counts: dict[K, int], target: int) -> dict[K, int]:
    """Allocate target integer units across keys proportionally, bounded by counts."""
    if target < 0:
        raise ValueError(f"target must be non-negative, got {target}")
    total_avail = sum(counts.values())
    if target == 0 or total_avail == 0:
        return {k: 0 for k in counts}
    if target >= total_avail:
        return dict(counts)

    alloc = {k: 0 for k in counts}
    remaining = target
    active = {k: v for k, v in counts.items() if v > 0}
    while remaining > 0 and active:
        active_total = sum(active.values())
        if remaining >= active_total:
            for k, cap in active.items():
                alloc[k] += cap
            remaining -= active_total
            break

        quotas = {k: remaining * cap / active_total for k, cap in active.items()}
        floors = {k: min(active[k], int(q)) for k, q in quotas.items()}
        step_used = 0
        for k, val in floors.items():
            alloc[k] += val
            active[k] -= val
            step_used += val
        leftover = remaining - step_used

        order = sorted(
            [k for k, cap in active.items() if cap > 0],
            key=lambda k: (-(quotas[k] - floors[k]), str(k)),
        )
        for k in order[:leftover]:
            alloc[k] += 1
            active[k] -= 1
            step_used += 1

        remaining -= step_used
        active = {k: cap for k, cap in active.items() if cap > 0}

    return alloc


def compute_source_targets(
    available: dict[str, int],
    requested: dict[str, int],
    rollover_source: str = "tascib",
) -> dict[str, int]:
    """Take requested targets per source and roll any shortfall into rollover_source."""
    targets: dict[str, int] = {}
    shortfall = 0
    for src, req in requested.items():
        avail = available.get(src, 0)
        if src == rollover_source:
            targets[src] = min(avail, req)
        else:
            taken = min(avail, req)
            targets[src] = taken
            shortfall += req - taken

    if shortfall > 0 and rollover_source in requested:
        avail_rollover = available.get(rollover_source, 0)
        extra_cap = max(0, avail_rollover - targets[rollover_source])
        targets[rollover_source] += min(shortfall, extra_cap)

    extra_sources = [s for s in sorted(available) if s not in requested]
    req_total = sum(requested.values())
    current_total = sum(targets.values())
    if current_total < req_total and extra_sources:
        extra_avail = {s: available[s] for s in extra_sources}
        extra_alloc = allocate_proportional(extra_avail, req_total - current_total)
        targets.update(extra_alloc)

    return {k: v for k, v in targets.items() if v > 0}


class SplitShardWriter:
    """Buffered Zstd Parquet shard writer for one dataset split."""

    def __init__(self, split_dir: Path, split_name: str, shard_rows: int) -> None:
        self.split_dir = split_dir
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.split_name = split_name
        self.shard_rows = shard_rows
        self.shard_idx = 0
        self.rows_written = 0
        self.shards: list[dict[str, Any]] = []
        self._buf: dict[str, list[Any]] = {col: [] for col in READ_COLUMNS}

    def append(self, row: dict[str, Any]) -> None:
        for col in READ_COLUMNS:
            self._buf[col].append(row[col])
        if len(self._buf["doc_id"]) >= self.shard_rows:
            self.flush()

    def flush(self) -> None:
        n = len(self._buf["doc_id"])
        if n == 0:
            return
        columns = [
            pa.array(self._buf["doc_id"], type=pa.uint64()),
            pa.array(self._buf["source"], type=pa.string()),
            pa.array(self._buf["source_doc_id"], type=pa.string()),
            pa.array(self._buf["text"], type=pa.string()),
            pa.array(self._buf["char_len"], type=pa.uint32()),
            pa.array(self._buf["word_len"], type=pa.uint32()),
            pa.array(self._buf["text_hash"], type=pa.uint64()),
            pa.array([self.split_name] * n, type=pa.string()),
        ]
        table = pa.Table.from_arrays(columns, schema=OUTPUT_SCHEMA)
        out_path = self.split_dir / f"shard_{self.shard_idx:05d}.parquet"
        pq.write_table(table, out_path, compression="zstd", compression_level=3)
        self.shards.append(
            {
                "path": f"{self.split_name}/{out_path.name}",
                "rows": n,
                "bytes": out_path.stat().st_size,
            }
        )
        self.shard_idx += 1
        self.rows_written += n
        self._buf = {col: [] for col in READ_COLUMNS}


def _collect_stratum_counts(parquet_files: list[Path]) -> tuple[dict[str, int], dict[tuple[str, str], int], int]:
    available_by_source: dict[str, int] = defaultdict(int)
    stratum_counts: dict[tuple[str, str], int] = defaultdict(int)
    total_rows = 0
    for path in parquet_files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=["source", "word_len"], batch_size=65_536):
            sources = batch.column(0).to_pylist()
            word_lens = batch.column(1).to_pylist()
            for src, wlen in zip(sources, word_lens):
                available_by_source[src] += 1
                stratum_counts[(src, length_bin(wlen))] += 1
                total_rows += 1
    return dict(available_by_source), dict(stratum_counts), total_rows


def sample_teacher_subset(
    input_dir: Path,
    output_dir: Path,
    source_targets: dict[str, int],
    split_counts: tuple[int, int, int],
    seed: int = 137,
    shard_rows: int = 100_000,
) -> dict[str, Any]:
    """Run 2-pass exact source- and length-stratified sampling into train/cal/test Parquet."""
    parquet_files = sorted(input_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found under {input_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must not exist or must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    available_by_source, stratum_counts, corpus_rows = _collect_stratum_counts(parquet_files)
    resolved_sources = compute_source_targets(available_by_source, source_targets)
    total_selected = sum(resolved_sources.values())
    if total_selected == 0:
        raise RuntimeError("No documents available to sample")

    split_req = {"train": split_counts[0], "cal": split_counts[1], "test": split_counts[2]}
    resolved_splits = allocate_proportional(split_req, total_selected)

    rng = random.Random(seed)
    selected_indices: dict[tuple[str, str], set[int]] = {}
    stratum_targets: dict[str, dict[str, int]] = {}
    for src in sorted(resolved_sources):
        src_bins = {
            b: count
            for (s, b), count in stratum_counts.items()
            if s == src
        }
        bin_alloc = allocate_proportional(src_bins, resolved_sources[src])
        stratum_targets[src] = bin_alloc
        for b, quota in bin_alloc.items():
            if quota > 0:
                chosen = rng.sample(range(src_bins[b]), quota)
                selected_indices[(src, b)] = set(chosen)

    cal_by_src = allocate_proportional(resolved_sources, resolved_splits["cal"])
    rem_after_cal = {s: resolved_sources[s] - cal_by_src[s] for s in resolved_sources}
    test_by_src = allocate_proportional(rem_after_cal, resolved_splits["test"])
    train_by_src = {s: rem_after_cal[s] - test_by_src[s] for s in resolved_sources}

    split_queues: dict[str, list[str]] = {}
    split_cursors: dict[str, int] = {}
    for src in sorted(resolved_sources):
        labels = (
            ["train"] * train_by_src[src]
            + ["cal"] * cal_by_src[src]
            + ["test"] * test_by_src[src]
        )
        rng.shuffle(labels)
        split_queues[src] = labels
        split_cursors[src] = 0

    writers = {
        sp: SplitShardWriter(output_dir / sp, sp, shard_rows)
        for sp in SPLITS
    }
    seen_stratum: dict[tuple[str, str], int] = defaultdict(int)

    for path in parquet_files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=READ_COLUMNS, batch_size=32_768):
            col_lists = {col: batch.column(i).to_pylist() for i, col in enumerate(READ_COLUMNS)}
            n_rows = len(col_lists["doc_id"])
            for i in range(n_rows):
                src = col_lists["source"][i]
                if src not in resolved_sources:
                    continue
                b = length_bin(col_lists["word_len"][i])
                key = (src, b)
                ordinal = seen_stratum[key]
                seen_stratum[key] = ordinal + 1
                chosen_set = selected_indices.get(key)
                if chosen_set is None or ordinal not in chosen_set:
                    continue

                cursor = split_cursors[src]
                split_name = split_queues[src][cursor]
                split_cursors[src] = cursor + 1
                row = {col: col_lists[col][i] for col in READ_COLUMNS}
                writers[split_name].append(row)

    for writer in writers.values():
        writer.flush()

    report = {
        "seed": seed,
        "corpus_rows": corpus_rows,
        "selected_rows": total_selected,
        "available_by_source": available_by_source,
        "selected_by_source": resolved_sources,
        "selected_by_stratum": stratum_targets,
        "splits": {
            sp: {
                "rows": writers[sp].rows_written,
                "shards": writers[sp].shards,
                "by_source": {
                    s: (train_by_src if sp == "train" else cal_by_src if sp == "cal" else test_by_src)[s]
                    for s in sorted(resolved_sources)
                },
            }
            for sp in SPLITS
        },
    }
    (output_dir / "teacher_sample_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input directory with deduplicated Parquet shards")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for train/cal/test Parquet shards")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--shard-rows", type=int, default=100_000)
    parser.add_argument("--train-count", type=int, default=DEFAULT_SPLIT_COUNTS[0])
    parser.add_argument("--cal-count", type=int, default=DEFAULT_SPLIT_COUNTS[1])
    parser.add_argument("--test-count", type=int, default=DEFAULT_SPLIT_COUNTS[2])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = sample_teacher_subset(
        input_dir=args.input,
        output_dir=args.output,
        source_targets=DEFAULT_SOURCE_TARGETS,
        split_counts=(args.train_count, args.cal_count, args.test_count),
        seed=args.seed,
        shard_rows=args.shard_rows,
    )
    print(
        f"TEACHER_SAMPLE_READY corpus_rows={report['corpus_rows']} "
        f"selected_rows={report['selected_rows']} "
        f"train={report['splits']['train']['rows']} "
        f"cal={report['splits']['cal']['rows']} "
        f"test={report['splits']['test']['rows']}"
    )


if __name__ == "__main__":
    main()
