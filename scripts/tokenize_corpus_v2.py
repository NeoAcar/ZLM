"""Tokenize the curated corpus into contiguous little-endian uint16 .bin shards using v2 65K BPE."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Callable, Sequence

import numpy as np
import pyarrow.parquet as pq

if __package__:
    from .curate_corpus_hf import CurationRule
    from .stage0_io import download_repo_files_resilient, list_repo_prefix_files, upload_directory_resumable
    from .train_tokenizer_v2 import load_tokenizer
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from curate_corpus_hf import CurationRule
    from stage0_io import download_repo_files_resilient, list_repo_prefix_files, upload_directory_resumable
    from train_tokenizer_v2 import load_tokenizer

BOS_ID = 0
EOS_ID = 1
RESERVED_SLOTS = 64
UINT16_MAX = 65_535
DEFAULT_SHARD_BYTES = 256 * 1024 * 1024  # 256 MiB -> 134,217,728 uint16 tokens
DEFAULT_UPLOAD_BATCH_SHARDS = 8
DEFAULT_COOLDOWN_MIN_QUALITY = 3.20
DEFAULT_VAL_RATIO = 0.0012
_UINT16_LE = np.dtype("<u2")


def _deterministic_is_val(doc_id: int, val_ratio: float, seed: int) -> bool:
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    threshold = int(round(val_ratio * 1_000_000))
    digest = hashlib.blake2b(f"{seed}:{doc_id}".encode("ascii"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "little") % 1_000_000
    return bucket < threshold


class RollingUint16Writer:
    """Stream uint16 token arrays into rolling <=max_shard_bytes little-endian .bin shards."""

    def __init__(
        self,
        split_name: str,
        output_dir: Path,
        *,
        max_shard_bytes: int = DEFAULT_SHARD_BYTES,
        on_shard_closed: Callable[[str, Path], None] | None = None,
    ) -> None:
        if max_shard_bytes < 2 or max_shard_bytes % 2 != 0:
            raise ValueError(f"max_shard_bytes must be a positive even integer, got {max_shard_bytes}")
        self.split_name = split_name
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_tokens = max_shard_bytes // 2
        self.on_shard_closed = on_shard_closed

        self._handle: Any = None
        self._partial_path: Path | None = None
        self._final_path: Path | None = None
        self._current_tokens = 0
        self.shards: list[dict[str, Any]] = []
        self.total_tokens = 0
        self.total_docs = 0

    def _open_next(self) -> None:
        name = f"part-{len(self.shards):06d}.bin"
        self._final_path = self.output_dir / name
        self._partial_path = self.output_dir / f".{name}.partial"
        self._handle = self._partial_path.open("wb")
        self._current_tokens = 0

    def _close_current(self) -> None:
        if self._handle is None:
            return
        self._handle.flush()
        self._handle.close()
        self._handle = None
        assert self._partial_path is not None and self._final_path is not None
        os.replace(self._partial_path, self._final_path)
        n_tok = self._current_tokens
        n_bytes = n_tok * 2
        actual_bytes = self._final_path.stat().st_size
        if actual_bytes != n_bytes:
            raise RuntimeError(f"Shard byte mismatch for {self._final_path}: {actual_bytes} != {n_bytes}")
        self.shards.append({"file": self._final_path.name, "tokens": n_tok, "bytes": n_bytes})
        closed = self._final_path
        self._partial_path = None
        self._final_path = None
        self._current_tokens = 0
        if self.on_shard_closed is not None:
            self.on_shard_closed(self.split_name, closed)

    def write_tokens(self, arr: np.ndarray, doc_count: int = 0) -> None:
        arr_u2 = np.ascontiguousarray(arr, dtype=_UINT16_LE)
        self.total_docs += int(doc_count)
        n = int(arr_u2.size)
        if n == 0:
            return
        offset = 0
        while offset < n:
            if self._handle is None:
                self._open_next()
            room = self.max_shard_tokens - self._current_tokens
            take = min(room, n - offset)
            self._handle.write(arr_u2[offset : offset + take].tobytes())
            self._current_tokens += take
            self.total_tokens += take
            offset += take
            if self._current_tokens >= self.max_shard_tokens:
                self._close_current()

    def finish(self) -> dict[str, Any]:
        self._close_current()
        return {
            "split": self.split_name,
            "tokens": self.total_tokens,
            "bytes": self.total_tokens * 2,
            "documents": self.total_docs,
            "shards": list(self.shards),
        }


def _verify_tokenizer_v2(tokenizer: Any) -> tuple[int, int]:
    vocab_size = int(tokenizer.get_vocab_size())
    if vocab_size > UINT16_MAX + 1:
        raise ValueError(f"Tokenizer vocab_size={vocab_size} exceeds uint16 capacity ({UINT16_MAX + 1})")
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    if bos_id != BOS_ID or eos_id != EOS_ID:
        raise ValueError(f"Expected (<|bos|>=0, <|eos|>=1), got ({bos_id}, {eos_id})")
    if not getattr(tokenizer, "encode_special_tokens", False):
        raise ValueError("tokenizer.encode_special_tokens must be True to preserve literal text")
    return vocab_size, RESERVED_SLOTS


def _encode_doc_batch(
    texts: Sequence[str],
    tokenizer: Any,
    reserved_slots: int,
) -> tuple[np.ndarray, list[int]]:
    encode_fn = getattr(tokenizer, "encode_batch_fast", None) or tokenizer.encode_batch
    encs = encode_fn(list(texts), add_special_tokens=False)
    ids_list = [enc.ids for enc in encs]
    lens = [len(ids) for ids in ids_list]
    n_tok = sum(lens)
    n_docs = len(lens)
    out = np.empty(n_tok + 2 * n_docs, dtype=_UINT16_LE)
    if n_docs:
        lens_arr = np.asarray(lens, dtype=np.int64)
        starts = np.zeros(n_docs, dtype=np.int64)
        if n_docs > 1:
            starts[1:] = np.cumsum(lens_arr[:-1] + 2)
        ends = starts + lens_arr + 1
        out[starts] = BOS_ID
        out[ends] = EOS_ID
        if n_tok:
            ids_flat = np.fromiter(chain.from_iterable(ids_list), dtype=np.uint32, count=n_tok)
            if int(ids_flat.min()) < reserved_slots or int(ids_flat.max()) > UINT16_MAX:
                raise ValueError("Encoded document contains out-of-range or reserved control token ID")
            mask = np.ones(out.size, dtype=bool)
            mask[starts] = False
            mask[ends] = False
            out[mask] = ids_flat.astype(_UINT16_LE, copy=False)
    return out, [n + 2 for n in lens]


def _route_and_encode_shard(
    clean_path: Path,
    score_path: Path,
    tokenizer: Any,
    writers: dict[str, RollingUint16Writer],
    rule: CurationRule,
    *,
    cooldown_min_quality: float,
    val_ratio: float,
    seed: int,
    reserved_slots: int,
    encode_batch_size: int = 8192,
) -> dict[str, Any]:
    clean_tbl = pq.read_table(clean_path, columns=["doc_id", "source", "word_len", "text"])
    score_tbl = pq.read_table(score_path, columns=["doc_id", "quality_score", "nsfw_prob", "genre_id"])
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
    texts = clean_tbl["text"].to_pylist()

    keep = rule.keep_mask(q_arr, n_arr, g_arr)
    kept_indices = np.flatnonzero(keep).tolist()
    random.Random(f"{seed}:{clean_path.name}").shuffle(kept_indices)

    split_batches: dict[str, list[str]] = {"train": [], "cooldown": [], "val": []}
    split_stats: dict[str, dict[str, int]] = {
        sp: {"docs": 0, "words": 0, "tokens": 0} for sp in ("train", "cooldown", "val")
    }
    by_source: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {sp: {"docs": 0, "words": 0, "tokens": 0} for sp in ("train", "cooldown", "val")}
    )

    def flush_split(sp: str, pending_texts: list[str], pending_srcs: list[str], pending_words: list[int]) -> None:
        if not pending_texts:
            return
        arr, doc_lengths = _encode_doc_batch(pending_texts, tokenizer, reserved_slots)
        for doc_toks, src, wlen in zip(doc_lengths, pending_srcs, pending_words):
            split_stats[sp]["docs"] += 1
            split_stats[sp]["words"] += wlen
            split_stats[sp]["tokens"] += doc_toks
            st_src = by_source[src][sp]
            st_src["docs"] += 1
            st_src["words"] += wlen
            st_src["tokens"] += doc_toks
        writers[sp].write_tokens(arr, doc_count=len(pending_texts))
        pending_texts.clear()
        pending_srcs.clear()
        pending_words.clear()

    pending_srcs: dict[str, list[str]] = {"train": [], "cooldown": [], "val": []}
    pending_words: dict[str, list[int]] = {"train": [], "cooldown": [], "val": []}

    for idx in kept_indices:
        doc_id = int(c_ids[idx])
        if _deterministic_is_val(doc_id, val_ratio, seed):
            sp = "val"
        elif q_arr[idx] >= cooldown_min_quality:
            sp = "cooldown"
        else:
            sp = "train"
        split_batches[sp].append(str(texts[idx]))
        pending_srcs[sp].append(str(sources[idx]))
        pending_words[sp].append(int(w_arr[idx]))
        if len(split_batches[sp]) >= encode_batch_size:
            flush_split(sp, split_batches[sp], pending_srcs[sp], pending_words[sp])

    for sp in ("train", "cooldown", "val"):
        flush_split(sp, split_batches[sp], pending_srcs[sp], pending_words[sp])

    return {
        "input_docs": int(clean_tbl.num_rows),
        "kept_docs": len(kept_indices),
        "splits": split_stats,
        "by_source": {k: dict(v) for k, v in by_source.items()},
    }


def _build_split_manifest(
    summary: dict[str, Any],
    *,
    vocab_size: int,
    tokenizer_sha256: str,
    rule: CurationRule,
    cooldown_min_quality: float,
    val_ratio: float,
    seed: int,
    words: int,
    by_source: dict[str, dict[str, int]],
) -> dict[str, Any]:
    return {
        "status": "complete",
        "format_version": 1,
        "dtype": "<u2",
        "split": summary["split"],
        "tokens": summary["tokens"],
        "bytes": summary["bytes"],
        "documents": summary["documents"],
        "words": words,
        "shards": summary["shards"],
        "vocab_size": vocab_size,
        "bos_token_id": BOS_ID,
        "eos_token_id": EOS_ID,
        "tokenizer_sha256": tokenizer_sha256,
        "rule": rule.to_dict(),
        "cooldown_min_quality": cooldown_min_quality,
        "val_ratio": val_ratio,
        "seed": seed,
        "by_source": by_source,
    }


def _format_tokenization_markdown(report: dict[str, Any]) -> str:
    r = report["rule"]
    lines = [
        "# ZLM v2 Corpus Tokenization Report (`uint16` `tokens_v2`)",
        "",
        f"- Clean shards processed: {report['shards_processed']}",
        f"- Total kept docs: {report['kept_docs']:,} / {report['input_docs']:,}",
        f"- Rule: `q >= {r['min_quality']}`, `nsfw < {r['max_nsfw_prob']}`, `commercial >= {r['commercial_min_quality']}`, `exclude={r['exclude_genres']}`",
        f"- Split rule (`2A`): `val` ~`{report['val_ratio']:.4%}` deterministic hash; `cooldown` `q >= {report['cooldown_min_quality']}`; `train` remaining curated",
        f"- Framing (`1A`): `[BOS={BOS_ID}, ...doc_tokens, EOS={EOS_ID}]` in little-endian `uint16` (`<u2`)",
        f"- Tokenizer SHA-256: `{report['tokenizer_sha256']}` (`vocab_size={report['vocab_size']:,}`)",
        "",
        "## Split Totals",
        "",
        "| Split | Docs | Words | Tokens (`uint16`) | GiB | Shards | Tokens / Word |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in ("train", "cooldown", "val"):
        s = report["splits"][sp]
        gib = s["bytes"] / (1024**3)
        tpw = s["tokens"] / max(1, s["words"])
        lines.append(
            f"| `{sp}` | {s['documents']:,} | {s['words']:,} | {s['tokens']:,} | "
            f"{gib:.2f} | {len(s['shards'])} | {tpw:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def tokenize_local_directory(
    clean_dir: Path,
    scores_dir: Path,
    tokenizer_path: Path,
    output_dir: Path,
    rule: CurationRule,
    *,
    cooldown_min_quality: float = DEFAULT_COOLDOWN_MIN_QUALITY,
    val_ratio: float = DEFAULT_VAL_RATIO,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    seed: int = 137,
) -> dict[str, Any]:
    """Tokenize local paired clean/ and scores/ directories into tokens_v2/{train,cooldown,val}/."""
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size, reserved_slots = _verify_tokenizer_v2(tokenizer)
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()

    clean_by_name = {p.name: p for p in sorted(clean_dir.glob("*.parquet"))}
    score_by_name = {p.name: p for p in sorted(scores_dir.glob("*.parquet"))}
    common_names = sorted(clean_by_name.keys() & score_by_name.keys())
    if not common_names:
        raise FileNotFoundError(f"No matching shards between {clean_dir} and {scores_dir}")
    random.Random(seed).shuffle(common_names)

    writers = {
        sp: RollingUint16Writer(sp, output_dir / sp, max_shard_bytes=shard_bytes)
        for sp in ("train", "cooldown", "val")
    }
    t0 = time.perf_counter()
    input_docs = 0
    kept_docs = 0
    split_words = {"train": 0, "cooldown": 0, "val": 0}
    source_totals: dict[str, dict[str, dict[str, int]]] = {
        sp: defaultdict(lambda: {"docs": 0, "words": 0, "tokens": 0}) for sp in ("train", "cooldown", "val")
    }

    for name in common_names:
        res = _route_and_encode_shard(
            clean_by_name[name],
            score_by_name[name],
            tokenizer,
            writers,
            rule,
            cooldown_min_quality=cooldown_min_quality,
            val_ratio=val_ratio,
            seed=seed,
            reserved_slots=reserved_slots,
        )
        input_docs += res["input_docs"]
        kept_docs += res["kept_docs"]
        for sp in ("train", "cooldown", "val"):
            split_words[sp] += res["splits"][sp]["words"]
        for src, per_sp in res["by_source"].items():
            for sp, st in per_sp.items():
                if st["docs"] > 0:
                    dst = source_totals[sp][src]
                    dst["docs"] += st["docs"]
                    dst["words"] += st["words"]
                    dst["tokens"] += st["tokens"]

    splits_out: dict[str, Any] = {}
    for sp in ("train", "cooldown", "val"):
        summary = writers[sp].finish()
        manifest = _build_split_manifest(
            summary,
            vocab_size=vocab_size,
            tokenizer_sha256=tokenizer_sha256,
            rule=rule,
            cooldown_min_quality=cooldown_min_quality,
            val_ratio=val_ratio,
            seed=seed,
            words=split_words[sp],
            by_source={k: dict(v) for k, v in sorted(source_totals[sp].items())},
        )
        (output_dir / sp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        splits_out[sp] = manifest

    report = {
        "shards_processed": len(common_names),
        "input_docs": input_docs,
        "kept_docs": kept_docs,
        "vocab_size": vocab_size,
        "tokenizer_sha256": tokenizer_sha256,
        "rule": rule.to_dict(),
        "cooldown_min_quality": cooldown_min_quality,
        "val_ratio": val_ratio,
        "seed": seed,
        "splits": splits_out,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (output_dir / "tokenization_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "tokenization_report.md").write_text(_format_tokenization_markdown(report), encoding="utf-8")
    return report


def run_streaming_tokenization(
    repo_id: str,
    work_dir: Path,
    rule: CurationRule,
    *,
    revision: str = "main",
    clean_prefix: str = "clean",
    scores_prefix: str = "scores",
    tokenizer_file: str = "tokenizer/tokenizer.json",
    tokens_prefix: str = "tokens_v2",
    report_prefix: str = "reports/tokens_v2",
    cooldown_min_quality: float = DEFAULT_COOLDOWN_MIN_QUALITY,
    val_ratio: float = DEFAULT_VAL_RATIO,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    chunk_files: int = 25,
    prefetch_depth: int = 2,
    download_workers: int = 4,
    batch_timeout: int = 900,
    download_retries: int = 5,
    max_rate_mbps: float = 800.0,
    upload_workers: int = 4,
    upload_batch_shards: int = DEFAULT_UPLOAD_BATCH_SHARDS,
    seed: int = 137,
    public: bool = True,
    list_files_fn: Callable[[str, str], list[str]] | None = None,
    download_fn: Callable[[Sequence[str], Path, Path], Path] | None = None,
    upload_fn: Callable[[Path, str], None] | None = None,
) -> dict[str, Any]:
    """Stream clean+scores chunks from HF, tokenize to uint16 shards, and upload incrementally."""
    if upload_batch_shards < 1:
        raise ValueError(f"upload_batch_shards must be >= 1, got {upload_batch_shards}")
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
            batch_size=max(16, upload_batch_shards),
            workers=upload_workers,
            private=not public,
        )
    )

    tok_dl_dir = work_dir / "tok_dl"
    dl_fn([tokenizer_file], tok_dl_dir, work_dir / "tok_cache")
    tokenizer_path = tok_dl_dir / tokenizer_file
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size, reserved_slots = _verify_tokenizer_v2(tokenizer)
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()

    clean_files = list_fn(repo_id, clean_prefix)
    score_files = list_fn(repo_id, scores_prefix)
    clean_by_name = {Path(p).name: p for p in clean_files}
    score_by_name = {Path(p).name: p for p in score_files}
    common_names = sorted(clean_by_name.keys() & score_by_name.keys())
    if not common_names:
        raise FileNotFoundError(f"No matching shards between {repo_id}/{clean_prefix} and {repo_id}/{scores_prefix}")
    random.Random(seed).shuffle(common_names)

    chunks = [common_names[i : i + chunk_files] for i in range(0, len(common_names), chunk_files)]
    tokens_root = work_dir / "tokens_out"
    pending_upload_root = work_dir / "pending_upload"
    chunks_dir = work_dir / "chunks"
    report_dir = work_dir / "report"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[tokenize-v2] repo={repo_id} shards={len(common_names)} chunks={len(chunks)} "
        f"vocab={vocab_size} cooldown>={cooldown_min_quality} val_ratio={val_ratio} "
        f"shard_mib={shard_bytes / (1024 * 1024):.0f} upload_batch_shards={upload_batch_shards}",
        flush=True,
    )

    t_start = time.perf_counter()
    input_docs = 0
    kept_docs = 0
    split_words = {"train": 0, "cooldown": 0, "val": 0}
    source_totals: dict[str, dict[str, dict[str, int]]] = {
        sp: defaultdict(lambda: {"docs": 0, "words": 0, "tokens": 0}) for sp in ("train", "cooldown", "val")
    }

    with ThreadPoolExecutor(max_workers=1) as dl_exec, ThreadPoolExecutor(max_workers=1) as ul_exec:
        upload_futures: deque[Future[None]] = deque()
        batch_counter = 0
        staged_dir: Path | None = None
        staged_count = 0

        def upload_and_cleanup_dir(stage_dir: Path, remote_prefix: str) -> None:
            ul_fn(stage_dir, remote_prefix)
            shutil.rmtree(stage_dir, ignore_errors=True)

        def flush_staged_uploads() -> None:
            nonlocal staged_dir, staged_count
            if staged_dir is None or staged_count == 0:
                return
            while len(upload_futures) >= 2:
                upload_futures.popleft().result()
            upload_futures.append(ul_exec.submit(upload_and_cleanup_dir, staged_dir, tokens_prefix))
            staged_dir = None
            staged_count = 0

        def enqueue_closed_shard(sp: str, shard_path: Path) -> None:
            nonlocal batch_counter, staged_dir, staged_count
            if staged_dir is None:
                batch_counter += 1
                staged_dir = pending_upload_root / f"batch_{batch_counter:05d}"
            dest_dir = staged_dir / sp
            dest_dir.mkdir(parents=True, exist_ok=True)
            os.replace(shard_path, dest_dir / shard_path.name)
            staged_count += 1
            if staged_count >= upload_batch_shards:
                flush_staged_uploads()

        writers = {
            sp: RollingUint16Writer(
                sp,
                tokens_root / sp,
                max_shard_bytes=shard_bytes,
                on_shard_closed=enqueue_closed_shard,
            )
            for sp in ("train", "cooldown", "val")
        }

        def fetch_chunk(c_idx: int, shard_names: Sequence[str]) -> tuple[int, Path, Path, Path]:
            c_dir = chunks_dir / f"chunk_{c_idx:05d}"
            raw_dir = c_dir / "raw"
            cache_dir = c_dir / "cache"
            repo_paths = [clean_by_name[n] for n in shard_names] + [score_by_name[n] for n in shard_names]
            dl_fn(repo_paths, raw_dir, cache_dir)
            return c_idx, c_dir, raw_dir, cache_dir

        chunk_iter = iter(enumerate(chunks))
        pending_dl: deque[tuple[Sequence[str], Future[tuple[int, Path, Path, Path]]]] = deque()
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
            t_chunk = time.perf_counter()

            for name in shard_names:
                res = _route_and_encode_shard(
                    clean_local[name],
                    score_local[name],
                    tokenizer,
                    writers,
                    rule,
                    cooldown_min_quality=cooldown_min_quality,
                    val_ratio=val_ratio,
                    seed=seed,
                    reserved_slots=reserved_slots,
                )
                input_docs += res["input_docs"]
                kept_docs += res["kept_docs"]
                for sp in ("train", "cooldown", "val"):
                    split_words[sp] += res["splits"][sp]["words"]
                for src, per_sp in res["by_source"].items():
                    for sp, st in per_sp.items():
                        if st["docs"] > 0:
                            dst = source_totals[sp][src]
                            dst["docs"] += st["docs"]
                            dst["words"] += st["words"]
                            dst["tokens"] += st["tokens"]

            shutil.rmtree(c_dir, ignore_errors=True)
            print(
                f"[tokenize-v2] chunk={c_idx + 1}/{len(chunks)} train_toks={writers['train'].total_tokens:,} "
                f"cooldown_toks={writers['cooldown'].total_tokens:,} val_toks={writers['val'].total_tokens:,} "
                f"elapsed_s={time.perf_counter() - t_chunk:.1f}",
                flush=True,
            )

        splits_out: dict[str, Any] = {}
        manifests_stage_dir = tokens_root / "_manifests"
        manifests_stage_dir.mkdir(parents=True, exist_ok=True)
        for sp in ("train", "cooldown", "val"):
            summary = writers[sp].finish()
            manifest = _build_split_manifest(
                summary,
                vocab_size=vocab_size,
                tokenizer_sha256=tokenizer_sha256,
                rule=rule,
                cooldown_min_quality=cooldown_min_quality,
                val_ratio=val_ratio,
                seed=seed,
                words=split_words[sp],
                by_source={k: dict(v) for k, v in sorted(source_totals[sp].items())},
            )
            mdir = manifests_stage_dir / sp
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            splits_out[sp] = manifest

        flush_staged_uploads()
        while upload_futures:
            upload_futures.popleft().result()

        ul_fn(manifests_stage_dir, tokens_prefix)

    report = {
        "shards_processed": len(common_names),
        "input_docs": input_docs,
        "kept_docs": kept_docs,
        "vocab_size": vocab_size,
        "tokenizer_sha256": tokenizer_sha256,
        "rule": rule.to_dict(),
        "cooldown_min_quality": cooldown_min_quality,
        "val_ratio": val_ratio,
        "seed": seed,
        "splits": splits_out,
        "elapsed_seconds": time.perf_counter() - t_start,
    }
    (report_dir / "tokenization_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (report_dir / "tokenization_report.md").write_text(_format_tokenization_markdown(report), encoding="utf-8")
    ul_fn(report_dir, report_prefix)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("tokenize-local", "stream-tokenize"):
        p = sub.add_parser(name)
        if name == "tokenize-local":
            p.add_argument("--clean-dir", type=Path, required=True)
            p.add_argument("--scores-dir", type=Path, required=True)
            p.add_argument("--tokenizer", type=Path, required=True)
            p.add_argument("--output-dir", type=Path, required=True)
        else:
            p.add_argument("--repo-id", type=str, required=True)
            p.add_argument("--revision", type=str, default="main")
            p.add_argument("--clean-prefix", type=str, default="clean")
            p.add_argument("--scores-prefix", type=str, default="scores")
            p.add_argument("--tokenizer-file", type=str, default="tokenizer/tokenizer.json")
            p.add_argument("--tokens-prefix", type=str, default="tokens_v2")
            p.add_argument("--report-prefix", type=str, default="reports/tokens_v2")
            p.add_argument("--work-dir", type=Path, required=True)
            p.add_argument("--chunk-files", type=int, default=25)
            p.add_argument("--prefetch-depth", type=int, default=2)
            p.add_argument("--download-workers", type=int, default=4)
            p.add_argument("--batch-timeout", type=int, default=900)
            p.add_argument("--download-retries", type=int, default=5)
            p.add_argument("--max-rate-mbps", type=float, default=800.0)
            p.add_argument("--upload-workers", type=int, default=4)
            p.add_argument("--upload-batch-shards", type=int, default=DEFAULT_UPLOAD_BATCH_SHARDS)
            p.add_argument("--public", action="store_true")

        p.add_argument("--min-quality", type=float, default=2.50)
        p.add_argument("--max-nsfw-prob", type=float, default=0.25)
        p.add_argument("--commercial-min-quality", type=float, default=2.80)
        p.add_argument("--exclude-genres", nargs="*", default=["other_unclear"])
        p.add_argument("--cooldown-min-quality", type=float, default=DEFAULT_COOLDOWN_MIN_QUALITY)
        p.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
        p.add_argument("--shard-bytes", type=int, default=DEFAULT_SHARD_BYTES)
        p.add_argument("--seed", type=int, default=137)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rule = CurationRule(
        min_quality=args.min_quality,
        max_nsfw_prob=args.max_nsfw_prob,
        commercial_min_quality=args.commercial_min_quality,
        exclude_genres=tuple(args.exclude_genres),
    )
    if args.command == "tokenize-local":
        rep = tokenize_local_directory(
            args.clean_dir,
            args.scores_dir,
            args.tokenizer,
            args.output_dir,
            rule,
            cooldown_min_quality=args.cooldown_min_quality,
            val_ratio=args.val_ratio,
            shard_bytes=args.shard_bytes,
            seed=args.seed,
        )
    else:
        rep = run_streaming_tokenization(
            repo_id=args.repo_id,
            work_dir=args.work_dir,
            rule=rule,
            revision=args.revision,
            clean_prefix=args.clean_prefix,
            scores_prefix=args.scores_prefix,
            tokenizer_file=args.tokenizer_file,
            tokens_prefix=args.tokens_prefix,
            report_prefix=args.report_prefix,
            cooldown_min_quality=args.cooldown_min_quality,
            val_ratio=args.val_ratio,
            shard_bytes=args.shard_bytes,
            chunk_files=args.chunk_files,
            prefetch_depth=args.prefetch_depth,
            download_workers=args.download_workers,
            batch_timeout=args.batch_timeout,
            download_retries=args.download_retries,
            max_rate_mbps=args.max_rate_mbps,
            upload_workers=args.upload_workers,
            upload_batch_shards=args.upload_batch_shards,
            seed=args.seed,
            public=args.public,
        )
    sp = rep["splits"]
    print(
        f"STAGE_6_5_TOKENIZE_DONE train={sp['train']['tokens']:,} "
        f"cooldown={sp['cooldown']['tokens']:,} val={sp['val']['tokens']:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
