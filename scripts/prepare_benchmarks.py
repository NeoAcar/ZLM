"""Download and normalize the 14 Turkish evaluation benchmarks for decontamination."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
import pyarrow.parquet as pq

csv.field_size_limit(sys.maxsize)

BENCHMARKS: tuple[tuple[str, str, str], ...] = (
    ("malhajar_mmlu-tr", "malhajar/mmlu-tr", "b5db9b541feaabe5c85e597b8c18b1d4fc077755"),
    ("malhajar_mmlu_tr-v0.2", "malhajar/mmlu_tr-v0.2", "788b93cfaf0f6ae81114dc082fe7126c1c78b6fb"),
    ("malhajar_arc-tr", "malhajar/arc-tr", "78d26235b8b7422e8d809bfd4daca08debd8e2ff"),
    ("malhajar_arc-tr-v0.2", "malhajar/arc-tr-v0.2", "2c00c58144e0b914c9015e4a8107fab7d0ca66e4"),
    ("malhajar_hellaswag-tr", "malhajar/hellaswag-tr", "2d8bac7fbd62f1ad2c7ae36b6a0f56b2b4bf8e6d"),
    ("malhajar_hellaswag_tr-v0.2", "malhajar/hellaswag_tr-v0.2", "d8eb77b89a04781aa2136c060f9c8b8c8e3485d3"),
    ("malhajar_truthful_qa-tr-v0.2", "malhajar/truthful_qa-tr-v0.2", "4c597b2937fdfb7438af2b3a13f4ad9d9b408a6f"),
    ("malhajar_winogrande-tr-v0.2", "malhajar/winogrande-tr-v0.2", "6d798a4b8a603f8c5ed5628383baeba98910e01b"),
    ("malhajar_gsm8k_tr-v0.2", "malhajar/gsm8k_tr-v0.2", "12ff5702fdc4d5dc43991b8b4ffdcb5ec9cb8cd0"),
    ("ytu-ce-cosmos_gsm8k_tr", "ytu-ce-cosmos/gsm8k_tr", "163fdec001a3d7048d4c2f87675446fe25b32285"),
    ("ytu-ce-cosmos_aime24-tr", "ytu-ce-cosmos/aime24-tr", "b32a73cf482f91a770626f493c80a1bf6665e166"),
    ("ytu-ce-cosmos_aime25-tr", "ytu-ce-cosmos/aime25-tr", "52d181892722b2323634f2f2fab385026b5fd123"),
    ("ytu-ce-cosmos_gpqa-extended_tr", "ytu-ce-cosmos/gpqa-extended_tr", "cc652fba3bb237c0dc719082ee6e04ac6e6318f6"),
    (
        "ytu-ce-cosmos_tubitak-science-olympiad-tr",
        "ytu-ce-cosmos/tubitak-science-olympiad-tr",
        "6dfc186530910a27794c95af94292c2cfeec1327",
    ),
)

IGNORED_KEYS = frozenset(
    {
        "id",
        "idx",
        "ind",
        "index",
        "url",
        "source_url",
        "source_id",
        "subject",
        "category",
        "split",
        "source",
        "answerkey",
        "answer_key",
        "label",
        "correct_option",
        "year",
        "number",
    }
)


def _is_meaningful_text(value: str) -> bool:
    stripped = " ".join(value.split())
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith(("http://", "https://", "www.")):
        return False
    tokens = stripped.split(" ")
    if len(tokens) == 1 and len(stripped) <= 4:
        return False
    return True


def _collect_strings(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        cleaned = " ".join(value.split())
        if _is_meaningful_text(cleaned):
            out.append(cleaned)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_strings(item, out)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.strip().lower() in IGNORED_KEYS:
                continue
            _collect_strings(item, out)


def extract_row_texts(row: dict[str, Any]) -> list[str]:
    """Extract ordered meaningful text fragments from one benchmark row."""
    texts: list[str] = []
    _collect_strings(row, texts)
    seen: set[str] = set()
    unique: list[str] = []
    for text in texts:
        if text not in seen:
            seen.add(text)
            unique.append(text)
    return unique


def _iter_raw_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".parquet":
        return pq.read_table(path).to_pylist()
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    return []


def export_benchmark_dir(raw_dir: Path, out_jsonl: Path) -> dict[str, int]:
    """Convert all .parquet and .csv benchmark files in raw_dir to one JSONL file."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".parquet", ".csv")
    )
    row_count = 0
    string_count = 0
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for path in files:
            for row in _iter_raw_rows(path):
                texts = extract_row_texts(row)
                if texts:
                    handle.write(json.dumps({"texts": texts}, ensure_ascii=False) + "\n")
                    row_count += 1
                    string_count += len(texts)
    return {"files": len(files), "rows": row_count, "strings": string_count}


def prepare_all_benchmarks(output_dir: Path, staging_dir: Path, workers: int) -> dict[str, Any]:
    """Download all 14 pinned benchmarks and normalize them into JSONL files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"benchmarks": []}
    total_rows = 0
    total_strings = 0

    for slug, repo_id, revision in BENCHMARKS:
        raw_dir = staging_dir / slug
        raw_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=["*.parquet", "*.csv"],
            local_dir=str(raw_dir),
            max_workers=workers,
        )
        out_jsonl = output_dir / f"{slug}.jsonl"
        stats = export_benchmark_dir(raw_dir, out_jsonl)
        total_rows += stats["rows"]
        total_strings += stats["strings"]
        manifest["benchmarks"].append(
            {
                "slug": slug,
                "repo_id": repo_id,
                "revision": revision,
                "jsonl": out_jsonl.name,
                **stats,
            }
        )
        print(
            f"[bench] {repo_id}@{revision[:10]}: files={stats['files']} "
            f"rows={stats['rows']} strings={stats['strings']}"
        )

    manifest["total_benchmarks"] = len(BENCHMARKS)
    manifest["total_rows"] = total_rows
    manifest["total_strings"] = total_strings
    (output_dir / "benchmarks_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for normalized .jsonl files")
    parser.add_argument("--staging-dir", type=Path, required=True, help="Scratch directory for raw benchmark files")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download workers per benchmark")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = prepare_all_benchmarks(args.output, args.staging_dir, args.workers)
    print(
        f"BENCHMARKS_READY count={manifest['total_benchmarks']} "
        f"rows={manifest['total_rows']} strings={manifest['total_strings']}"
    )


if __name__ == "__main__":
    main()
