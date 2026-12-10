"""Sample Stage 5 quality-scored clean corpus and train the v2 65K byte-level BPE tokenizer."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import shutil
import sys
import time
from typing import Any, Iterator, Sequence
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

if __package__:
    from .label_common import GENRE_LABELS
    from .stage0_io import (
        download_repo_files_resilient,
        list_repo_prefix_files,
        plan_stream_batches,
        upload_directory_resumable,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label_common import GENRE_LABELS
    from stage0_io import (
        download_repo_files_resilient,
        list_repo_prefix_files,
        plan_stream_batches,
        upload_directory_resumable,
    )

DEFAULT_VOCAB_SIZE = 65_536
DEFAULT_TRAIN_BYTES = 5_000_000_000
DEFAULT_VAL_BYTES = 100_000_000
DEFAULT_MIN_QUALITY = 2.0
DEFAULT_MAX_NSFW_PROB = 0.3

# Exact 64-slot reserved control block (IDs 0..63).
SPECIAL_TOKENS: tuple[str, ...] = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|unk|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|think|>",
    "<|/think|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|/tool_response|>",
    *(f"<|reserved_{i}|>" for i in range(52)),
)

DEFAULT_SOURCE_WEIGHTS: dict[str, float] = {
    "tascib": 0.50,
    "finepdfs": 0.25,
    "academic-theses": 0.15,
    "finewiki": 0.10,
}

REPEATED_LETTER_PATTERN = r" ?['’]?(\p{L})\1{4,}"
PRETOKEN_PATTERN = (
    r" ?['’]?(\p{L})\1{3}(?=\1|\z)|"
    r"(?:\r\n|[\r\n\v\f\x{0085}\x{2028}\x{2029}])+"
    r"|\t+"
    r"| ?['’]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| +(?= )| +"
    r"|[^\S \t\r\n\v\f\x{0085}\x{2028}\x{2029}]+"
    r"|[^\p{L}\p{M}\p{N}\s'’]{1,4}|['’]"
)

SAMPLE_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.uint64(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("utf8_bytes", pa.uint32(), nullable=False),
    ]
)


def make_tokenizer() -> Tokenizer:
    """Create an untrained NFC + Turkish-aware pre-tokenized ByteLevel BPE tokenizer."""
    tokenizer = Tokenizer(
        models.BPE(
            dropout=None,
            unk_token=None,
            fuse_unk=False,
            byte_fallback=False,
            ignore_merges=False,
        )
    )
    model_cfg = json.loads(tokenizer.to_str())["model"]
    if model_cfg["continuing_subword_prefix"] is not None or model_cfg["end_of_word_suffix"] is not None:
        raise ValueError("Subword prefix and suffix must both be disabled.")
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(REPEATED_LETTER_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.Split(Regex(PRETOKEN_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False, trim_offsets=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.encode_special_tokens = True
    return tokenizer


def load_tokenizer(path: Path) -> Tokenizer:
    """Load tokenizer.json with literal-text special-token handling enabled."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.encode_special_tokens = True
    return tokenizer


def _resolve_excluded_genre_ids(exclude_genres: Sequence[str] | None) -> tuple[int, ...]:
    if not exclude_genres:
        return ()
    ids: list[int] = []
    for name in exclude_genres:
        if name not in GENRE_LABELS:
            raise ValueError(f"Unknown genre label {name!r}; expected one of {GENRE_LABELS}")
        ids.append(GENRE_LABELS.index(name))
    return tuple(sorted(set(ids)))


def scan_scores_by_shard(
    scores_dir: Path,
    *,
    min_quality: float = DEFAULT_MIN_QUALITY,
    max_nsfw_prob: float = DEFAULT_MAX_NSFW_PROB,
    exclude_genres: Sequence[str] = (),
) -> dict[str, dict[str, dict[str, int]]]:
    """Scan scores/*.parquet to estimate qualifying docs and UTF-8 bytes per shard and source."""
    shards = sorted(scores_dir.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No score .parquet files found under {scores_dir}")

    excluded_ids = _resolve_excluded_genre_ids(exclude_genres)
    cols = ["source", "word_len", "quality_score", "nsfw_prob"]
    if excluded_ids:
        cols.append("genre_id")

    stats: dict[str, dict[str, dict[str, int]]] = {}
    for shard in shards:
        pf = pq.ParquetFile(shard)
        per_source: dict[str, dict[str, int]] = {}
        for batch in pf.iter_batches(columns=cols, batch_size=65_536):
            sources = batch.column(0).to_pylist()
            w_arr = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64)
            q_arr = batch.column(2).to_numpy(zero_copy_only=False).astype(np.float64)
            n_arr = batch.column(3).to_numpy(zero_copy_only=False).astype(np.float64)
            mask = (q_arr >= min_quality) & (n_arr < max_nsfw_prob)
            if excluded_ids:
                g_arr = batch.column(4).to_numpy(zero_copy_only=False).astype(np.int64)
                mask &= ~np.isin(g_arr, excluded_ids)
            if not np.any(mask):
                continue
            est_bytes = w_arr[mask] * 8
            kept_idx = np.flatnonzero(mask)
            for idx, b_est in zip(kept_idx.tolist(), est_bytes.tolist()):
                src = str(sources[idx])
                entry = per_source.get(src)
                if entry is None:
                    per_source[src] = {"docs": 1, "est_bytes": int(b_est)}
                else:
                    entry["docs"] += 1
                    entry["est_bytes"] += int(b_est)
        stats[shard.name] = per_source
    return stats


def _compute_effective_budgets(
    avail_by_source: dict[str, int],
    total_target_bytes: int,
    source_weights: dict[str, float],
) -> dict[str, int]:
    """Distribute target byte budget proportionally while reallocating deficit from small sources."""
    active_weights = {
        src: float(w)
        for src, w in source_weights.items()
        if w > 0.0 and avail_by_source.get(src, 0) > 0
    }
    if not active_weights:
        active_weights = {src: float(b) for src, b in avail_by_source.items() if b > 0}
    if not active_weights:
        raise ValueError("No qualifying bytes available across any source.")

    total_avail = sum(avail_by_source[src] for src in active_weights)
    target = min(total_target_bytes, total_avail)
    effective: dict[str, int] = {}
    uncapped = dict(active_weights)
    remaining = target

    while uncapped and remaining > 0:
        w_sum = sum(uncapped.values())
        provisional = {src: int(remaining * (w / w_sum)) for src, w in uncapped.items()}
        newly_capped = [src for src, quota in provisional.items() if avail_by_source[src] <= quota]
        if not newly_capped:
            effective.update(provisional)
            break
        for src in newly_capped:
            effective[src] = avail_by_source[src]
            remaining -= avail_by_source[src]
            uncapped.pop(src)

    assigned = sum(effective.values())
    if assigned < target:
        room = sorted(
            (src for src in active_weights if effective.get(src, 0) < avail_by_source[src]),
            key=lambda s: avail_by_source[s] - effective.get(s, 0),
            reverse=True,
        )
        leftover = target - assigned
        for src in room:
            add = min(leftover, avail_by_source[src] - effective.get(src, 0))
            effective[src] = effective.get(src, 0) + add
            leftover -= add
            if leftover == 0:
                break
    return {src: b for src, b in sorted(effective.items()) if b > 0}


def select_shards_for_budget(
    shard_stats: dict[str, dict[str, dict[str, int]]],
    total_target_bytes: int,
    source_weights: dict[str, float] | None = None,
    *,
    seed: int = 137,
    oversample_factor: float = 2.0,
) -> tuple[list[str], dict[str, int]]:
    """Select a minimal deterministic subset of shards covering per-source byte budgets."""
    if total_target_bytes <= 0:
        raise ValueError(f"total_target_bytes must be positive, got {total_target_bytes}")
    weights = source_weights or DEFAULT_SOURCE_WEIGHTS

    avail_by_source: dict[str, int] = {}
    for per_src in shard_stats.values():
        for src, info in per_src.items():
            avail_by_source[src] = avail_by_source.get(src, 0) + int(info["est_bytes"])

    budgets = _compute_effective_budgets(avail_by_source, total_target_bytes, weights)
    selected: set[str] = set()
    for src, target_b in budgets.items():
        candidates = sorted(
            shard_name
            for shard_name, per_src in shard_stats.items()
            if per_src.get(src, {}).get("est_bytes", 0) > 0
        )
        random.Random(f"{seed}:{src}").shuffle(candidates)
        cum = 0
        need = int(math.ceil(target_b * oversample_factor))
        for shard_name in candidates:
            selected.add(shard_name)
            cum += int(shard_stats[shard_name][src]["est_bytes"])
            if cum >= need:
                break
    return sorted(selected), budgets


def _write_sample_shard(out_path: Path, rows: list[dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.Table.from_pylist(rows, schema=SAMPLE_SCHEMA)
    pq.write_table(tbl, out_path, compression="zstd", compression_level=3)


def _iter_qualifying_shard_docs(
    clean_path: Path,
    score_path: Path,
    *,
    min_quality: float,
    max_nsfw_prob: float,
    excluded_genre_ids: tuple[int, ...] = (),
    allowed_sources: set[str],
    seed: int,
) -> Iterator[tuple[int, str, str, int, str]]:
    clean_tbl = pq.read_table(clean_path, columns=["doc_id", "source", "text"])
    score_cols = ["doc_id", "source", "quality_score", "nsfw_prob"]
    if excluded_genre_ids:
        score_cols.append("genre_id")
    score_tbl = pq.read_table(score_path, columns=score_cols)
    if clean_tbl.num_rows != score_tbl.num_rows:
        raise ValueError(
            f"Row count mismatch for {clean_path.name}: clean={clean_tbl.num_rows}, scores={score_tbl.num_rows}"
        )

    c_ids = clean_tbl["doc_id"].to_numpy(zero_copy_only=False)
    s_ids = score_tbl["doc_id"].to_numpy(zero_copy_only=False)
    if not np.array_equal(c_ids, s_ids):
        raise ValueError(f"doc_id alignment mismatch in {clean_path.name}")

    q_arr = score_tbl["quality_score"].to_numpy(zero_copy_only=False)
    n_arr = score_tbl["nsfw_prob"].to_numpy(zero_copy_only=False)
    sources = clean_tbl["source"].to_pylist()
    texts = clean_tbl["text"].to_pylist()
    doc_ids = c_ids.tolist()

    mask = (q_arr >= min_quality) & (n_arr < max_nsfw_prob)
    if excluded_genre_ids:
        g_arr = score_tbl["genre_id"].to_numpy(zero_copy_only=False)
        mask &= ~np.isin(g_arr, excluded_genre_ids)
    indices = [idx for idx in np.flatnonzero(mask).tolist() if sources[idx] in allowed_sources]
    random.Random(f"{seed}:{clean_path.name}").shuffle(indices)
    for idx in indices:
        text = str(texts[idx])
        nfc_bytes = unicodedata.normalize("NFC", text).encode("utf-8")
        nfc_sha = hashlib.sha256(nfc_bytes).hexdigest()
        yield int(doc_ids[idx]), str(sources[idx]), text, len(text.encode("utf-8")), nfc_sha


def sample_scored_corpus(
    clean_dir: Path,
    scores_dir: Path,
    output_dir: Path,
    *,
    train_bytes: int = DEFAULT_TRAIN_BYTES,
    val_bytes: int = DEFAULT_VAL_BYTES,
    min_quality: float = DEFAULT_MIN_QUALITY,
    max_nsfw_prob: float = DEFAULT_MAX_NSFW_PROB,
    exclude_genres: Sequence[str] = (),
    source_weights: dict[str, float] | None = None,
    seed: int = 137,
    max_shard_bytes: int = 128_000_000,
) -> dict[str, Any]:
    """Sample leak-free, source-weighted validation and train splits from scored clean shards."""
    if train_bytes <= 0 or val_bytes <= 0:
        raise ValueError("train_bytes and val_bytes must be positive.")

    excluded_ids = _resolve_excluded_genre_ids(exclude_genres)
    clean_by_name = {p.name: p for p in sorted(clean_dir.rglob("*.parquet"))}
    score_by_name = {p.name: p for p in sorted(scores_dir.rglob("*.parquet"))}
    common = sorted(clean_by_name.keys() & score_by_name.keys())
    if not common:
        raise FileNotFoundError(f"No matching shards found between {clean_dir} and {scores_dir}")

    weights = source_weights or DEFAULT_SOURCE_WEIGHTS
    all_stats = scan_scores_by_shard(
        scores_dir,
        min_quality=min_quality,
        max_nsfw_prob=max_nsfw_prob,
        exclude_genres=exclude_genres,
    )
    paired_stats = {name: all_stats[name] for name in common if name in all_stats}

    avail_by_source: dict[str, int] = {}
    for per_src in paired_stats.values():
        for src, info in per_src.items():
            avail_by_source[src] = avail_by_source.get(src, 0) + int(info["est_bytes"])

    val_budgets = _compute_effective_budgets(avail_by_source, val_bytes, weights)
    train_avail = {src: max(0, avail_by_source[src] - val_budgets.get(src, 0)) for src in avail_by_source}
    train_budgets = _compute_effective_budgets(train_avail, train_bytes, weights)

    shard_order = list(common)
    random.Random(seed).shuffle(shard_order)

    output_dir.mkdir(parents=True, exist_ok=True)
    seen_doc_ids: set[int] = set()
    blocked_hashes: set[str] = set()

    def collect_split(
        split: str,
        budgets: dict[str, int],
        pass_seed: int,
    ) -> dict[str, Any]:
        remaining = dict(budgets)
        collected_bytes: dict[str, int] = {src: 0 for src in budgets}
        collected_docs: dict[str, int] = {src: 0 for src in budgets}
        buf: list[dict[str, Any]] = []
        buf_bytes = 0
        shard_idx = 0
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        for name in shard_order:
            needed_sources = {src for src, rem in remaining.items() if rem > 0}
            if not needed_sources:
                break
            st = paired_stats.get(name, {})
            if not any(st.get(src, {}).get("docs", 0) > 0 for src in needed_sources):
                continue

            for doc_id, src, text, n_bytes, nfc_sha in _iter_qualifying_shard_docs(
                clean_by_name[name],
                score_by_name[name],
                min_quality=min_quality,
                max_nsfw_prob=max_nsfw_prob,
                excluded_genre_ids=excluded_ids,
                allowed_sources=needed_sources,
                seed=pass_seed,
            ):
                if remaining.get(src, 0) <= 0:
                    continue
                if doc_id in seen_doc_ids or nfc_sha in blocked_hashes:
                    continue
                seen_doc_ids.add(doc_id)
                blocked_hashes.add(nfc_sha)
                remaining[src] -= n_bytes
                collected_bytes[src] += n_bytes
                collected_docs[src] += 1
                buf.append(
                    {
                        "doc_id": doc_id,
                        "source": src,
                        "text": text,
                        "utf8_bytes": n_bytes,
                    }
                )
                buf_bytes += n_bytes
                if buf_bytes >= max_shard_bytes:
                    _write_sample_shard(split_dir / f"part-{shard_idx:06d}.parquet", buf)
                    shard_idx += 1
                    buf.clear()
                    buf_bytes = 0
                if not any(v > 0 for v in remaining.values()):
                    break

        if buf:
            _write_sample_shard(split_dir / f"part-{shard_idx:06d}.parquet", buf)
            shard_idx += 1

        return {
            "target_bytes": dict(budgets),
            "bytes_by_source": collected_bytes,
            "docs_by_source": collected_docs,
            "bytes": sum(collected_bytes.values()),
            "documents": sum(collected_docs.values()),
            "shards": shard_idx,
        }

    t0 = time.perf_counter()
    val_summary = collect_split("validation", val_budgets, seed)
    train_summary = collect_split("train", train_budgets, seed + 1)

    report = {
        "status": "complete",
        "min_quality": min_quality,
        "max_nsfw_prob": max_nsfw_prob,
        "exclude_genres": list(exclude_genres),
        "source_weights": weights,
        "seed": seed,
        "validation": val_summary,
        "train": train_summary,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (output_dir / "sample_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def iter_text_batches(directory: Path, batch_size: int = 1024) -> Iterator[list[str]]:
    """Yield text lists across sorted Parquet shards inside directory."""
    paths = sorted(Path(directory).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No Parquet shards found in {directory}")
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
            yield batch.column(0).to_pylist()


def evaluate_tokenizer(tokenizer: Tokenizer, validation_dir: Path) -> dict[str, Any]:
    """Measure compression, entropy, vocabulary usage, and round-trip invariants."""
    histogram: Counter[int] = Counter()
    text_bytes = 0
    text_chars = 0
    documents = 0
    started = time.perf_counter()

    for batch in iter_text_batches(validation_dir):
        encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
        for text, enc in zip(batch, encodings):
            normalized = unicodedata.normalize("NFC", text)
            ids = enc.ids
            if any(idx < len(SPECIAL_TOKENS) for idx in ids):
                raise ValueError("Literal text encoded into reserved special token IDs.")
            if tokenizer.decode(ids, skip_special_tokens=False) != normalized:
                raise ValueError("NFC text failed exact encode-decode round-trip.")
            histogram.update(ids)
            text_bytes += len(normalized.encode("utf-8"))
            text_chars += len(normalized)
            documents += 1

    total_tokens = histogram.total()
    if total_tokens == 0:
        raise ValueError("Validation evaluation produced zero tokens.")

    probs = [freq / total_tokens for freq in histogram.values()]
    vocab_size = tokenizer.get_vocab_size()
    ordinary_vocab = vocab_size - len(SPECIAL_TOKENS)

    return {
        "documents": documents,
        "nfc_utf8_bytes": text_bytes,
        "nfc_chars": text_chars,
        "tokens": total_tokens,
        "utf8_bytes_per_token": text_bytes / total_tokens,
        "chars_per_token": text_chars / total_tokens,
        "shannon_bits_per_token": -math.fsum(p * math.log2(p) for p in probs),
        "renyi_alpha": 2.5,
        "renyi_bits_per_token": math.log2(math.fsum(p**2.5 for p in probs)) / (1.0 - 2.5),
        "used_ordinary_tokens": len(histogram),
        "ordinary_vocabulary_size": ordinary_vocab,
        "ordinary_vocabulary_usage": len(histogram) / ordinary_vocab,
        "evaluation_seconds": time.perf_counter() - started,
    }


def _verify_trained_tokenizer(
    tokenizer: Tokenizer,
    output_dir: Path,
    vocab_size: int,
    max_token_length: int,
) -> None:
    if tokenizer.get_vocab_size() != vocab_size:
        raise ValueError(f"Expected vocab_size={vocab_size}, got {tokenizer.get_vocab_size()}")
    for expected_id, token in enumerate(SPECIAL_TOKENS):
        if tokenizer.token_to_id(token) != expected_id:
            raise ValueError(f"Special token {token!r} expected at ID {expected_id}, got {tokenizer.token_to_id(token)}")
    if any(len(piece) > max_token_length for piece, idx in tokenizer.get_vocab().items() if idx >= len(SPECIAL_TOKENS)):
        raise ValueError(f"An ordinary token exceeds max_token_length={max_token_length}")

    for digit in "0123456789":
        d_ids = tokenizer.encode(digit, add_special_tokens=False).ids
        if len(d_ids) != 1:
            raise ValueError(f"Single digit {digit!r} must encode to 1 token, got {d_ids}")
    if len(tokenizer.encode("2026", add_special_tokens=False).ids) != 4:
        raise ValueError("Multi-digit string '2026' must split into 4 single-digit tokens")

    reloaded = AutoTokenizer.from_pretrained(str(output_dir))
    probe = "Türkiye 2026'da İstanbul, Ağrı ve Şanlıurfa'da <test> üretimiyle büyüyor."
    probe_nfd = "Tu\u0308rkiye 2026'da"
    if len(reloaded.encode("2026", add_special_tokens=False)) != 4:
        raise ValueError("HF AutoTokenizer reload failed single-digit splitting check")
    if reloaded.decode(reloaded.encode(probe, add_special_tokens=False), skip_special_tokens=False) != unicodedata.normalize("NFC", probe):
        raise ValueError("HF AutoTokenizer failed NFC round-trip check")
    if reloaded.encode(probe_nfd, add_special_tokens=False) != reloaded.encode("Türkiye 2026'da", add_special_tokens=False):
        raise ValueError("HF AutoTokenizer NFC normalization check failed")


def train_bpe_v2(
    sample_dir: Path,
    output_dir: Path,
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = 2,
    max_token_length: int = 32,
) -> dict[str, Any]:
    """Train, save in HF Fast format, verify, and benchmark the v2 BPE tokenizer."""
    if vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError(f"vocab_size must be >= {len(SPECIAL_TOKENS) + 256}, got {vocab_size}")

    tokenizer = make_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        max_token_length=max_token_length,
        show_progress=True,
        special_tokens=[
            AddedToken(token, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
            for token in SPECIAL_TOKENS
        ],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    for attr in ("limit_alphabet", "continuing_subword_prefix", "end_of_word_suffix"):
        if getattr(trainer, attr) is not None:
            raise ValueError(f"{attr} must remain disabled.")

    t_train = time.perf_counter()
    tokenizer.train_from_iterator(iter_text_batches(sample_dir / "train"), trainer=trainer)
    tokenizer.encode_special_tokens = True
    train_s = time.perf_counter() - t_train

    output_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
        additional_special_tokens=list(SPECIAL_TOKENS[4:]),
    )
    hf_tok.save_pretrained(str(output_dir))
    saved_tok = load_tokenizer(output_dir / "tokenizer.json")
    _verify_trained_tokenizer(saved_tok, output_dir, vocab_size, max_token_length)

    metrics = evaluate_tokenizer(saved_tok, sample_dir / "validation")
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    report = {
        "status": "complete",
        "vocab_size": vocab_size,
        "special_tokens_count": len(SPECIAL_TOKENS),
        "special_tokens": list(SPECIAL_TOKENS[:12]),
        "reserved_slots": len(SPECIAL_TOKENS) - 12,
        "min_frequency": min_frequency,
        "max_token_length": max_token_length,
        "single_digit_splitting": True,
        "unicode_normalizer": "NFC",
        "pre_tokenizer": "NFC + Turkish apostrophe/repeat-safe regex + single-digit + ByteLevel",
        "encode_special_tokens": True,
        "training_seconds": train_s,
        "peak_rss_bytes": peak_rss,
        "validation_metrics": metrics,
    }
    (output_dir / "tokenizer_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md = [
        "# ZLM Tokenizer v2 Report",
        "",
        f"- Vocab size: {vocab_size:,} ({len(SPECIAL_TOKENS)} reserved control slots, IDs 0..{len(SPECIAL_TOKENS) - 1})",
        "- Normalizer: `NFC`",
        "- Algorithm: ByteLevel BPE (`min_frequency=2`, `max_token_length=32`, single digits `0..9` isolated)",
        f"- Training time: {train_s:.1f}s (peak RSS {peak_rss / (1024 ** 3):.2f} GiB)",
        "",
        "## Held-Out Validation Metrics",
        "",
        f"- Documents: {metrics['documents']:,}",
        f"- NFC UTF-8 bytes: {metrics['nfc_utf8_bytes']:,}",
        f"- Total tokens: {metrics['tokens']:,}",
        f"- UTF-8 bytes / token: {metrics['utf8_bytes_per_token']:.4f}",
        f"- Chars / token: {metrics['chars_per_token']:.4f}",
        f"- Shannon bits / token: {metrics['shannon_bits_per_token']:.4f}",
        f"- Renyi (alpha=2.5) bits / token: {metrics['renyi_bits_per_token']:.4f}",
        f"- Ordinary vocabulary usage: {metrics['used_ordinary_tokens']:,} / {metrics['ordinary_vocabulary_size']:,} ({metrics['ordinary_vocabulary_usage']:.2%})",
        "",
    ]
    (output_dir / "tokenizer_report.md").write_text("\n".join(md), encoding="utf-8")
    return report


def run_stage6_from_hf(
    repo_id: str,
    work_dir: Path,
    output_dir: Path,
    *,
    revision: str = "main",
    clean_prefix: str = "clean",
    scores_prefix: str = "scores",
    tokenizer_prefix: str = "tokenizer",
    report_prefix: str = "reports/tokenizer",
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    train_bytes: int = DEFAULT_TRAIN_BYTES,
    val_bytes: int = DEFAULT_VAL_BYTES,
    min_quality: float = DEFAULT_MIN_QUALITY,
    max_nsfw_prob: float = DEFAULT_MAX_NSFW_PROB,
    exclude_genres: Sequence[str] = (),
    seed: int = 137,
    download_workers: int = 4,
    max_rate_mbps: float = 800.0,
    upload: bool = False,
    public: bool = True,
) -> dict[str, Any]:
    """Download Stage 5 scores, fetch only selected clean shards, sample text, and train tokenizer v2."""
    scores_dl_dir = work_dir / "scores_dl"
    clean_dl_dir = work_dir / "clean_dl"
    cache_dir = work_dir / "dl_cache"
    sample_dir = work_dir / "sample"

    score_files = list_repo_prefix_files(repo_id, scores_prefix, revision=revision, suffix=".parquet")
    if not score_files:
        raise FileNotFoundError(f"No score .parquet files found under {repo_id}/{scores_prefix}")
    clean_files = list_repo_prefix_files(repo_id, clean_prefix, revision=revision, suffix=".parquet")
    clean_by_name = {Path(p).name: p for p in clean_files}

    for sub_batch in plan_stream_batches(score_files, 200):
        download_repo_files_resilient(
            repo_id,
            sub_batch,
            scores_dl_dir,
            cache_dir / "scores",
            revision=revision,
            workers=download_workers,
            max_rate_mbps=max_rate_mbps,
        )

    stats = scan_scores_by_shard(
        scores_dl_dir,
        min_quality=min_quality,
        max_nsfw_prob=max_nsfw_prob,
        exclude_genres=exclude_genres,
    )
    paired_stats = {name: info for name, info in stats.items() if name in clean_by_name}
    selected_names, effective_budgets = select_shards_for_budget(
        paired_stats,
        train_bytes + val_bytes,
        DEFAULT_SOURCE_WEIGHTS,
        seed=seed,
        oversample_factor=1.6,
    )
    selected_repo_files = [clean_by_name[name] for name in selected_names]
    print(
        f"[stage6] selected_clean_shards={len(selected_repo_files)}/{len(clean_files)} "
        f"exclude_genres={list(exclude_genres)} effective_budgets={effective_budgets}",
        flush=True,
    )

    for sub_batch in plan_stream_batches(selected_repo_files, 50):
        download_repo_files_resilient(
            repo_id,
            sub_batch,
            clean_dl_dir,
            cache_dir / "clean",
            revision=revision,
            workers=download_workers,
            max_rate_mbps=max_rate_mbps,
        )

    sample_report = sample_scored_corpus(
        clean_dl_dir,
        scores_dl_dir,
        sample_dir,
        train_bytes=train_bytes,
        val_bytes=val_bytes,
        min_quality=min_quality,
        max_nsfw_prob=max_nsfw_prob,
        exclude_genres=exclude_genres,
        seed=seed,
    )
    shutil.rmtree(clean_dl_dir, ignore_errors=True)
    shutil.rmtree(scores_dl_dir, ignore_errors=True)
    shutil.rmtree(cache_dir, ignore_errors=True)
    gc.collect()

    tok_report = train_bpe_v2(sample_dir, output_dir, vocab_size=vocab_size)
    (output_dir / "sample_report.json").write_text(
        json.dumps(sample_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if upload:
        upload_directory_resumable(
            local_dir=output_dir,
            repo_id=repo_id,
            path_in_repo=tokenizer_prefix,
            batch_size=50,
            workers=4,
            private=not public,
        )
        report_dir = work_dir / "report_upload"
        report_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("tokenizer_report.json", "tokenizer_report.md", "sample_report.json"):
            src = output_dir / fname
            (report_dir / fname).write_bytes(src.read_bytes())
        upload_directory_resumable(
            local_dir=report_dir,
            repo_id=repo_id,
            path_in_repo=report_prefix,
            batch_size=50,
            workers=4,
            private=not public,
        )

    return {"sample_report": sample_report, "tokenizer_report": tok_report}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    tl = sub.add_parser("train-local", help="Sample local clean+scores dirs and train tokenizer v2")
    tl.add_argument("--clean-dir", type=Path, required=True)
    tl.add_argument("--scores-dir", type=Path, required=True)
    tl.add_argument("--sample-dir", type=Path, required=True)
    tl.add_argument("--output-dir", type=Path, required=True)
    tl.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    tl.add_argument("--train-bytes", type=int, default=DEFAULT_TRAIN_BYTES)
    tl.add_argument("--val-bytes", type=int, default=DEFAULT_VAL_BYTES)
    tl.add_argument("--min-quality", type=float, default=DEFAULT_MIN_QUALITY)
    tl.add_argument("--max-nsfw-prob", type=float, default=DEFAULT_MAX_NSFW_PROB)
    tl.add_argument("--exclude-genres", nargs="*", default=[])
    tl.add_argument("--seed", type=int, default=137)

    st = sub.add_parser("sample-and-train", help="Fetch scores + selected clean shards from HF and train tokenizer v2")
    st.add_argument("--repo-id", type=str, required=True)
    st.add_argument("--revision", type=str, default="main")
    st.add_argument("--clean-prefix", type=str, default="clean")
    st.add_argument("--scores-prefix", type=str, default="scores")
    st.add_argument("--tokenizer-prefix", type=str, default="tokenizer")
    st.add_argument("--report-prefix", type=str, default="reports/tokenizer")
    st.add_argument("--work-dir", type=Path, required=True)
    st.add_argument("--output-dir", type=Path, required=True)
    st.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    st.add_argument("--train-bytes", type=int, default=DEFAULT_TRAIN_BYTES)
    st.add_argument("--val-bytes", type=int, default=DEFAULT_VAL_BYTES)
    st.add_argument("--min-quality", type=float, default=DEFAULT_MIN_QUALITY)
    st.add_argument("--max-nsfw-prob", type=float, default=DEFAULT_MAX_NSFW_PROB)
    st.add_argument("--exclude-genres", nargs="*", default=[])
    st.add_argument("--seed", type=int, default=137)
    st.add_argument("--download-workers", type=int, default=4)
    st.add_argument("--max-rate-mbps", type=float, default=800.0)
    st.add_argument("--upload", action="store_true")
    st.add_argument("--public", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "train-local":
        sample_scored_corpus(
            args.clean_dir,
            args.scores_dir,
            args.sample_dir,
            train_bytes=args.train_bytes,
            val_bytes=args.val_bytes,
            min_quality=args.min_quality,
            max_nsfw_prob=args.max_nsfw_prob,
            exclude_genres=args.exclude_genres,
            seed=args.seed,
        )
        rep = train_bpe_v2(args.sample_dir, args.output_dir, vocab_size=args.vocab_size)
        m = rep["validation_metrics"]
        print(
            f"TOKENIZER_V2_DONE vocab={rep['vocab_size']} bpt={m['utf8_bytes_per_token']:.4f} "
            f"usage={m['ordinary_vocabulary_usage']:.2%}",
            flush=True,
        )
    elif args.command == "sample-and-train":
        res = run_stage6_from_hf(
            repo_id=args.repo_id,
            work_dir=args.work_dir,
            output_dir=args.output_dir,
            revision=args.revision,
            clean_prefix=args.clean_prefix,
            scores_prefix=args.scores_prefix,
            tokenizer_prefix=args.tokenizer_prefix,
            report_prefix=args.report_prefix,
            vocab_size=args.vocab_size,
            train_bytes=args.train_bytes,
            val_bytes=args.val_bytes,
            min_quality=args.min_quality,
            max_nsfw_prob=args.max_nsfw_prob,
            exclude_genres=args.exclude_genres,
            seed=args.seed,
            download_workers=args.download_workers,
            max_rate_mbps=args.max_rate_mbps,
            upload=args.upload,
            public=args.public,
        )
        m = res["tokenizer_report"]["validation_metrics"]
        print(
            f"STAGE6_TOKENIZER_DONE vocab={res['tokenizer_report']['vocab_size']} "
            f"bpt={m['utf8_bytes_per_token']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
