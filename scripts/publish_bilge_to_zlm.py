"""Curate BILGE scored shards into ZLM pretrain Parquets and merge bit-matched uint16 tokens."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import yaml

if __package__:
    from .curate_corpus_hf import CurationRule, curate_shard_pair
    from .label_common import GENRE_LABELS, TOPIC_LABELS
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from curate_corpus_hf import CurationRule, curate_shard_pair
    from label_common import GENRE_LABELS, TOPIC_LABELS

QUALITY_BIN_EDGES = (0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.01)
QUALITY_BIN_NAMES = ("0.0-1.0", "1.0-2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", "3.5-4.0", "4.0-5.0")
NSFW_BIN_EDGES = (0.0, 0.05, 0.25, 0.50, 1.01)
NSFW_BIN_NAMES = ("<0.05", "0.05-0.25", "0.25-0.50", ">=0.50")


def _hist_counts(values: np.ndarray, edges: tuple[float, ...], names: tuple[str, ...]) -> dict[str, int]:
    if values.size == 0:
        return {name: 0 for name in names}
    clipped = np.clip(values, edges[0], edges[-1] - 1e-6)
    counts, _ = np.histogram(clipped, bins=np.asarray(edges, dtype=np.float64))
    return {name: int(c) for name, c in zip(names, counts)}


def _compute_shard_analytics(
    clean_path: Path,
    score_path: Path,
    rule: CurationRule,
) -> dict[str, Any]:
    clean_tbl = pq.read_table(clean_path, columns=["source", "word_len"])
    score_tbl = pq.read_table(score_path, columns=["quality_score", "nsfw_prob", "genre_id", "topic_id"])
    sources = clean_tbl["source"].to_pylist()
    words = clean_tbl["word_len"].to_numpy(zero_copy_only=False).astype(np.int64)
    quality = score_tbl["quality_score"].to_numpy(zero_copy_only=False).astype(np.float64)
    nsfw = score_tbl["nsfw_prob"].to_numpy(zero_copy_only=False).astype(np.float64)
    genre_id = score_tbl["genre_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    topic_id = score_tbl["topic_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    keep = rule.keep_mask(quality, nsfw, genre_id)

    by_source: dict[str, dict[str, int]] = {}
    for idx, src in enumerate(sources):
        entry = by_source.get(src)
        if entry is None:
            entry = {
                "full_docs": 0,
                "full_words": 0,
                "curated_docs": 0,
                "curated_words": 0,
                "filtered_docs": 0,
                "filtered_words": 0,
            }
            by_source[src] = entry
        w = int(words[idx])
        entry["full_docs"] += 1
        entry["full_words"] += w
        if keep[idx]:
            entry["curated_docs"] += 1
            entry["curated_words"] += w
        else:
            entry["filtered_docs"] += 1
            entry["filtered_words"] += w

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        q_s = quality[mask]
        n_s = nsfw[mask]
        w_s = words[mask]
        g_s = genre_id[mask]
        t_s = topic_id[mask]
        g_docs = np.bincount(g_s, minlength=len(GENRE_LABELS))
        g_words = np.bincount(g_s, weights=w_s, minlength=len(GENRE_LABELS))
        t_docs = np.bincount(t_s, minlength=len(TOPIC_LABELS))
        t_words = np.bincount(t_s, weights=w_s, minlength=len(TOPIC_LABELS))
        return {
            "docs": int(q_s.size),
            "words": int(w_s.sum()) if w_s.size else 0,
            "quality_sum": float(q_s.sum()) if q_s.size else 0.0,
            "quality_sum_sq": float(np.square(q_s).sum()) if q_s.size else 0.0,
            "nsfw_sum": float(n_s.sum()) if n_s.size else 0.0,
            "quality_bins": _hist_counts(q_s, QUALITY_BIN_EDGES, QUALITY_BIN_NAMES),
            "nsfw_bins": _hist_counts(n_s, NSFW_BIN_EDGES, NSFW_BIN_NAMES),
            "genre": {
                name: {"docs": int(g_docs[i]), "words": int(round(float(g_words[i])))}
                for i, name in enumerate(GENRE_LABELS)
            },
            "topic": {
                name: {"docs": int(t_docs[i]), "words": int(round(float(t_words[i])))}
                for i, name in enumerate(TOPIC_LABELS)
            },
        }

    all_mask = np.ones(quality.size, dtype=bool)
    return {
        "by_source": by_source,
        "full": _slice_stats(all_mask),
        "curated": _slice_stats(keep),
    }


def _curate_and_analyze_one(
    args: tuple[Path, Path, Path, Path, CurationRule, int],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    clean_p, score_p, curated_p, filtered_p, rule, rg_size = args
    split_stats = curate_shard_pair(clean_p, score_p, curated_p, filtered_p, rule, row_group_size=rg_size)
    analytics = _compute_shard_analytics(clean_p, score_p, rule)
    return curated_p.name, split_stats, analytics


def _merge_analytics(shard_analytics: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "full_docs": 0,
            "full_words": 0,
            "curated_docs": 0,
            "curated_words": 0,
            "filtered_docs": 0,
            "filtered_words": 0,
        }
    )

    def _empty_slice() -> dict[str, Any]:
        return {
            "docs": 0,
            "words": 0,
            "quality_sum": 0.0,
            "quality_sum_sq": 0.0,
            "nsfw_sum": 0.0,
            "quality_bins": {name: 0 for name in QUALITY_BIN_NAMES},
            "nsfw_bins": {name: 0 for name in NSFW_BIN_NAMES},
            "genre": {name: {"docs": 0, "words": 0} for name in GENRE_LABELS},
            "topic": {name: {"docs": 0, "words": 0} for name in TOPIC_LABELS},
        }

    agg = {"full": _empty_slice(), "curated": _empty_slice()}
    for item in shard_analytics:
        for src, vals in item["by_source"].items():
            dst = by_source[src]
            for k, v in vals.items():
                dst[k] += int(v)
        for key in ("full", "curated"):
            s_in = item[key]
            s_out = agg[key]
            s_out["docs"] += int(s_in["docs"])
            s_out["words"] += int(s_in["words"])
            s_out["quality_sum"] += float(s_in["quality_sum"])
            s_out["quality_sum_sq"] += float(s_in["quality_sum_sq"])
            s_out["nsfw_sum"] += float(s_in["nsfw_sum"])
            for k, v in s_in["quality_bins"].items():
                s_out["quality_bins"][k] += int(v)
            for k, v in s_in["nsfw_bins"].items():
                s_out["nsfw_bins"][k] += int(v)
            for name in GENRE_LABELS:
                s_out["genre"][name]["docs"] += int(s_in["genre"][name]["docs"])
                s_out["genre"][name]["words"] += int(s_in["genre"][name]["words"])
            for name in TOPIC_LABELS:
                s_out["topic"][name]["docs"] += int(s_in["topic"][name]["docs"])
                s_out["topic"][name]["words"] += int(s_in["topic"][name]["words"])

    for key in ("full", "curated"):
        s_out = agg[key]
        docs = max(s_out["docs"], 1)
        mean_q = s_out["quality_sum"] / docs
        var_q = max(0.0, (s_out["quality_sum_sq"] / docs) - mean_q * mean_q)
        s_out["quality_mean"] = mean_q
        s_out["quality_std"] = float(np.sqrt(var_q))
        s_out["nsfw_mean"] = s_out["nsfw_sum"] / docs

    return {
        "by_source": dict(sorted(by_source.items())),
        "full": agg["full"],
        "curated": agg["curated"],
    }


def curate_bilge_shards(
    *,
    clean_dir: Path,
    scores_dir: Path,
    output_dir: Path,
    reports_dir: Path,
    start_index: int,
    workers: int,
    row_group_size: int = 1000,
) -> dict[str, Any]:
    """Curate all BILGE clean+score shard pairs into seamlessly numbered curated/ and filtered_out/ Parquets."""
    t0 = time.perf_counter()
    clean_files = sorted(clean_dir.glob("part-*.parquet"))
    if not clean_files:
        raise FileNotFoundError(f"No part-*.parquet shards found in {clean_dir}")

    rule = CurationRule()
    curated_dir = output_dir / "curated"
    filtered_dir = output_dir / "filtered_out"
    curated_dir.mkdir(parents=True, exist_ok=True)
    filtered_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[Path, Path, Path, Path, CurationRule, int]] = []
    for offset, clean_p in enumerate(clean_files):
        score_p = scores_dir / clean_p.name
        if not score_p.is_file():
            raise FileNotFoundError(f"Missing matching score shard: {score_p}")
        out_name = f"part-{start_index + offset:06d}.parquet"
        tasks.append((clean_p, score_p, curated_dir / out_name, filtered_dir / out_name, rule, row_group_size))

    shard_stats: dict[str, dict[str, Any]] = {}
    shard_analytics: list[dict[str, Any]] = []
    if workers <= 1:
        results = [_curate_and_analyze_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_curate_and_analyze_one, tasks))

    for out_name, st, an in results:
        shard_stats[out_name] = st
        shard_analytics.append(an)

    analytics = _merge_analytics(shard_analytics)
    elapsed_s = time.perf_counter() - t0
    curation_report = {
        "rule": rule.to_dict(),
        "start_index": start_index,
        "end_index": start_index + len(clean_files) - 1,
        "shards": len(clean_files),
        "input_docs": analytics["full"]["docs"],
        "curated_docs": analytics["curated"]["docs"],
        "filtered_docs": analytics["full"]["docs"] - analytics["curated"]["docs"],
        "curated_words": analytics["curated"]["words"],
        "filtered_words": analytics["full"]["words"] - analytics["curated"]["words"],
        "by_source": analytics["by_source"],
        "elapsed_seconds": elapsed_s,
    }
    (reports_dir / "bilge_curation_report.json").write_text(
        json.dumps(curation_report, indent=2) + "\n", encoding="utf-8"
    )
    (reports_dir / "bilge_analytics.json").write_text(
        json.dumps(analytics, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"BILGE_CURATE_DONE shards={len(clean_files)} range={start_index}..{start_index + len(clean_files) - 1} "
        f"curated_docs={curation_report['curated_docs']:,} full_docs={curation_report['input_docs']:,} "
        f"elapsed_s={elapsed_s:.1f}",
        flush=True,
    )
    return curation_report


def publish_pretrain_parquets(
    *,
    parquet_dir: Path,
    reports_dir: Path,
    corpus_repo: str,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Upload curated/, filtered_out/, and reports/bilge_extension/ shards to the main pretrain HF repo."""
    t0 = time.perf_counter()
    api = HfApi()
    existing_sizes: dict[str, int] = {}
    for entry in api.list_repo_tree(corpus_repo, repo_type="dataset", recursive=True):
        size = getattr(entry, "size", None)
        if size is not None:
            existing_sizes[entry.path] = int(size)

    pairs: list[tuple[str, Path, int]] = []
    for sub in ("curated", "filtered_out"):
        for local_p in sorted((parquet_dir / sub).glob("part-*.parquet")):
            remote_p = f"{sub}/{local_p.name}"
            pairs.append((remote_p, local_p, local_p.stat().st_size))
    for local_p in sorted(reports_dir.rglob("*")):
        if local_p.is_file():
            rel = local_p.relative_to(reports_dir).as_posix()
            pairs.append((f"reports/bilge_extension/{rel}", local_p, local_p.stat().st_size))

    pending = [(r, lp, sz) for r, lp, sz in pairs if existing_sizes.get(r) != sz]
    total_batches = (len(pending) + batch_size - 1) // batch_size
    for batch_idx in range(total_batches):
        batch = pending[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(lp)) for r, lp, _ in batch]
        api.create_commit(
            repo_id=corpus_repo,
            repo_type="dataset",
            operations=ops,
            commit_message=f"Add BILGE curated/filtered Parquet shards batch {batch_idx + 1}/{total_batches}",
        )
        print(
            f"[pretrain-upload] batch={batch_idx + 1}/{total_batches} files={len(batch)} "
            f"mib={sum(x[2] for x in batch) / (1024**2):.1f}",
            flush=True,
        )

    final_sizes: dict[str, int] = {}
    for entry in api.list_repo_tree(corpus_repo, repo_type="dataset", recursive=True):
        size = getattr(entry, "size", None)
        if size is not None:
            final_sizes[entry.path] = int(size)
    for remote_p, _, sz in pairs:
        if final_sizes.get(remote_p) != sz:
            raise RuntimeError(f"Upload verification failed for {remote_p}: got {final_sizes.get(remote_p)}, expected {sz}")

    elapsed_s = time.perf_counter() - t0
    print(f"PRETRAIN_PUBLISH_DONE repo={corpus_repo} files={len(pairs)} elapsed_s={elapsed_s:.1f}", flush=True)
    return {"repo": corpus_repo, "files": len(pairs), "uploaded": len(pending), "elapsed_seconds": elapsed_s}


def _render_tokens_readme(merged: dict[str, dict[str, Any]]) -> str:
    rows = []
    tot_docs = tot_words = tot_tokens = tot_bytes = tot_shards = 0
    for split in ("train", "cooldown", "val"):
        m = merged[split]
        docs = int(m["documents"])
        words = int(m["words"])
        tokens = int(m["tokens"])
        nbytes = int(m["bytes"])
        shards = len(m["shards"])
        tot_docs += docs
        tot_words += words
        tot_tokens += tokens
        tot_bytes += nbytes
        tot_shards += shards
        rows.append(
            f"| `{split}` | {docs:,} | {words:,} | {tokens:,} | "
            f"{nbytes / (1024**3):.2f} | {shards} | {tokens / words:.3f} |"
        )
    rows.append(
        f"| **Total** | **{tot_docs:,}** | **{tot_words:,}** | **{tot_tokens:,}** | "
        f"**{tot_bytes / (1024**3):.2f}** | **{tot_shards}** | **{tot_tokens / tot_words:.3f}** |"
    )
    table = "\n".join(rows)
    return f"""---
license: cc-by-sa-4.0
language:
  - tr
pretty_name: ZLM Turkish Pretraining Tokens v2
tags:
  - turkish
  - pretraining
  - tokens
  - uint16
  - bpe
---

# ZLM Turkish Pretraining Tokens v2 (`tokens_v2`)

Pre-tokenized, leak-free, contiguous little-endian `uint16` (`<u2`) pretraining binary shards and the companion 65,536-vocab Turkish ByteLevel BPE tokenizer produced from [`137N/zlm-turkish-pretrain`](https://huggingface.co/datasets/137N/zlm-turkish-pretrain) (including curated `BILGEM-AI` synthetic Math, Stories, and Web sources, cross-corpus deduplicated and decontaminated against 18 Turkish benchmarks).

**Code & Pipeline Repository:** [github.com/NeoAcar/ZLM](https://github.com/NeoAcar/ZLM)

## Tokenization & Framing

- **Tokenizer:** `tokenizer/tokenizer.json` (`vocab_size=65,536`, ByteLevel BPE trained on `7.5 GB` stratified curated text, `encode_special_tokens=True`, SHA-256 `cc791a40f6c44b0bdd53b1f5a0727fe89315f7b563efeececdf6d95d6740b742`).
- **Control Token Framing:** Every document is framed as `[<|bos|>=0, ...doc_tokens, <|eos|>=1]` (`0..63` reserved control block; document tokens `>= 64`).
- **Storage Format:** Contiguous `<u2` (`uint16`) rolling `256 MiB` `.bin` shards with `manifest.json` per split.

## Curation & 3-Way Split Summary

- **Curation Filter (`1A`):** `quality_score >= 2.50`, `nsfw_prob < 0.25`, `genre != "other_unclear"`, and `genre == "commercial" -> quality_score >= 2.80`.
- **Splits (`2A`):**
  - `val`: deterministic `blake2b` (`~0.12%` of curated docs)
  - `cooldown`: remaining curated docs with `quality_score >= 3.20`
  - `train`: remaining curated docs (`2.50 <= quality_score < 3.20`)

| Split | Docs | Words | Tokens (`uint16`) | GiB | Shards | Tokens / Word |
|---|---:|---:|---:|---:|---:|---:|
{table}

## Related Repositories

- **Curated & Full Text Corpus:** [`137N/zlm-turkish-pretrain`](https://huggingface.co/datasets/137N/zlm-turkish-pretrain)
- **4-Head Corpus Scorer Model:** [`137N/modernbert-tr-corpus-scorer`](https://huggingface.co/137N/modernbert-tr-corpus-scorer)

## License & Citation

Released under **`CC-BY-SA-4.0`**, derived from [`137N/zlm-turkish-pretrain`](https://huggingface.co/datasets/137N/zlm-turkish-pretrain) and `BILGEM-AI` (`Apache-2.0`: `BILGE-Synthetic-Math`, `BILGE-Synthetic-Stories`, `BILGE-Synthetic-Web`) upstream sources (commercial use allowed; attribution required; ShareAlike preserved).

```bibtex
@dataset{{zlm_tokens_v2_2026,
  title = {{ZLM Turkish Pretraining Tokens v2}},
  author = {{137N}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  url = {{https://huggingface.co/datasets/137N/zlm-tokens-v2}}
}}
```
"""


def merge_local_bilge_tokens(
    *,
    bilge_tokens_dir: Path,
    tokens_repo: str,
    base_revision: str,
    scratch_dir: Path,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Upload locally generated BILGE uint16 shards into zlm-tokens-v2 and atomically update manifests + README."""
    t0 = time.perf_counter()
    api = HfApi()
    scratch_dir.mkdir(parents=True, exist_ok=True)

    uploads: list[tuple[str, Path, int]] = []
    merged_manifests: dict[str, dict[str, Any]] = {}
    expected_shard_paths: dict[str, set[str]] = {}

    for split in ("train", "cooldown", "val"):
        p_base = hf_hub_download(
            tokens_repo,
            f"{split}/manifest.json",
            repo_type="dataset",
            revision=base_revision,
            force_download=True,
            cache_dir=str(scratch_dir / "hf_cache"),
        )
        mb = json.loads(Path(p_base).read_text(encoding="utf-8"))
        me = json.loads((bilge_tokens_dir / split / "manifest.json").read_text(encoding="utf-8"))

        if mb["tokenizer_sha256"] != me["tokenizer_sha256"]:
            raise RuntimeError(f"Tokenizer SHA mismatch on {split}")
        if mb["dtype"] != me["dtype"] or mb["bos_token_id"] != me["bos_token_id"] or mb["eos_token_id"] != me["eos_token_id"]:
            raise RuntimeError(f"Token format mismatch on {split}")

        base_count = len(mb["shards"])
        new_shards = list(mb["shards"])
        for offset, shard in enumerate(me["shards"]):
            local_bin = bilge_tokens_dir / split / shard["file"]
            expected_bytes = int(shard["bytes"])
            if not local_bin.is_file() or local_bin.stat().st_size != expected_bytes:
                raise RuntimeError(f"Local shard missing or size mismatch: {local_bin}")
            new_name = f"part-{base_count + offset:06d}.bin"
            new_shards.append({"file": new_name, "tokens": int(shard["tokens"]), "bytes": expected_bytes})
            uploads.append((f"{split}/{new_name}", local_bin, expected_bytes))

        merged_by_source = dict(mb.get("by_source") or {})
        for src_name, stats in (me.get("by_source") or {}).items():
            merged_by_source[src_name] = stats

        merged = dict(mb)
        merged["tokens"] = int(mb["tokens"]) + int(me["tokens"])
        merged["bytes"] = int(mb["bytes"]) + int(me["bytes"])
        merged["documents"] = int(mb["documents"]) + int(me["documents"])
        merged["words"] = int(mb["words"]) + int(me["words"])
        merged["shards"] = new_shards
        merged["by_source"] = merged_by_source
        merged_manifests[split] = merged
        expected_shard_paths[split] = {f"{split}/{s['file']}" for s in new_shards}

    total_batches = (len(uploads) + batch_size - 1) // batch_size
    for batch_idx in range(total_batches):
        batch = uploads[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(lp)) for r, lp, _ in batch]
        api.create_commit(
            repo_id=tokens_repo,
            repo_type="dataset",
            operations=ops,
            commit_message=f"Upload bit-matched BILGE token shards batch {batch_idx + 1}/{total_batches}",
        )
        print(
            f"[tokens-upload] batch={batch_idx + 1}/{total_batches} files={len(batch)} "
            f"mib={sum(x[2] for x in batch) / (1024**2):.1f}",
            flush=True,
        )

    final_sizes: dict[str, int] = {}
    for entry in api.list_repo_tree(tokens_repo, repo_type="dataset", recursive=True):
        size = getattr(entry, "size", None)
        if size is not None:
            final_sizes[entry.path] = int(size)

    for split, m in merged_manifests.items():
        for shard in m["shards"]:
            path = f"{split}/{shard['file']}"
            if final_sizes.get(path) != int(shard["bytes"]):
                raise RuntimeError(
                    f"Missing or mismatched token shard on HF: {path} "
                    f"(got {final_sizes.get(path)}, expected {shard['bytes']})"
                )

    orphan_deletes: list[CommitOperationDelete] = []
    for path in sorted(final_sizes):
        for split in ("train", "cooldown", "val"):
            if path.startswith(f"{split}/part-") and path.endswith(".bin") and path not in expected_shard_paths[split]:
                orphan_deletes.append(CommitOperationDelete(path_in_repo=path))

    meta_ops: list[CommitOperationAdd | CommitOperationDelete] = list(orphan_deletes)
    for split, m in merged_manifests.items():
        mp = scratch_dir / f"{split}_manifest.json"
        mp.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        meta_ops.append(CommitOperationAdd(path_in_repo=f"{split}/manifest.json", path_or_fileobj=str(mp)))

    readme_text = _render_tokens_readme(merged_manifests)
    fm = yaml.safe_load(readme_text.split("---", 2)[1])
    if fm.get("license") != "cc-by-sa-4.0":
        raise RuntimeError("Invalid tokens README YAML frontmatter")
    rp = scratch_dir / "README.md"
    rp.write_text(readme_text, encoding="utf-8")
    meta_ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(rp)))

    commit = api.create_commit(
        repo_id=tokens_repo,
        repo_type="dataset",
        operations=meta_ops,
        commit_message="Update unified zlm-tokens-v2 manifests and card with bit-matched BILGE shards",
    )
    elapsed_s = time.perf_counter() - t0
    print(
        f"TOKENS_MERGE_DONE repo={tokens_repo} commit={commit.oid} "
        f"train_tokens={merged_manifests['train']['tokens']:,} "
        f"cooldown_tokens={merged_manifests['cooldown']['tokens']:,} "
        f"val_tokens={merged_manifests['val']['tokens']:,} "
        f"orphans_deleted={len(orphan_deletes)} elapsed_s={elapsed_s:.1f}",
        flush=True,
    )
    return {"repo": tokens_repo, "commit": commit.oid, "orphans_deleted": len(orphan_deletes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cur = sub.add_parser("curate", help="Curate BILGE clean+scores into seamlessly numbered Parquets + analytics")
    p_cur.add_argument("--clean-dir", type=Path, required=True)
    p_cur.add_argument("--scores-dir", type=Path, required=True)
    p_cur.add_argument("--output-dir", type=Path, required=True)
    p_cur.add_argument("--reports-dir", type=Path, required=True)
    p_cur.add_argument("--start-index", type=int, default=1104)
    p_cur.add_argument("--workers", type=int, default=16)

    p_pub = sub.add_parser("publish-pretrain", help="Upload curated/filtered Parquets + reports to zlm-turkish-pretrain")
    p_pub.add_argument("--parquet-dir", type=Path, required=True)
    p_pub.add_argument("--reports-dir", type=Path, required=True)
    p_pub.add_argument("--corpus-repo", type=str, default="137N/zlm-turkish-pretrain")
    p_pub.add_argument("--batch-size", type=int, default=16)

    p_tok = sub.add_parser("merge-tokens", help="Upload local BILGE uint16 shards and atomically update zlm-tokens-v2")
    p_tok.add_argument("--bilge-tokens-dir", type=Path, required=True)
    p_tok.add_argument("--tokens-repo", type=str, default="137N/zlm-tokens-v2")
    p_tok.add_argument("--base-revision", type=str, required=True)
    p_tok.add_argument("--scratch-dir", type=Path, required=True)
    p_tok.add_argument("--batch-size", type=int, default=8)

    args = parser.parse_args()
    if args.cmd == "curate":
        curate_bilge_shards(
            clean_dir=args.clean_dir,
            scores_dir=args.scores_dir,
            output_dir=args.output_dir,
            reports_dir=args.reports_dir,
            start_index=args.start_index,
            workers=args.workers,
        )
    elif args.cmd == "publish-pretrain":
        publish_pretrain_parquets(
            parquet_dir=args.parquet_dir,
            reports_dir=args.reports_dir,
            corpus_repo=args.corpus_repo,
            batch_size=args.batch_size,
        )
    elif args.cmd == "merge-tokens":
        merge_local_bilge_tokens(
            bilge_tokens_dir=args.bilge_tokens_dir,
            tokens_repo=args.tokens_repo,
            base_revision=args.base_revision,
            scratch_dir=args.scratch_dir,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
