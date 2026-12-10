"""Audit local and remote Turkish pretraining sources without downloading full shards."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

SEED = 137
TASCIB_SAMPLE = Path(__file__).resolve().parents[1] / "outputs" / "elephant-distribution" / "sample.parquet"
REVISIONS = {
    "tascib": "59e3c86a15ee4cd707086957dd335363bf8dd0fa",
    "finepdfs": "220bac3acbf07789502c621d2d33952f51ac7f86",
    "finewiki": "8bd13e72e6a002407649b3e898535f42ceb1aeb9",
    "academic-theses": "0c0b6fa3028ee9ae553b5ffc0eef40919ef1721f",
}
ALL_SOURCES = ("tascib", "finepdfs", "finewiki", "academic-theses")
SAMPLE_TARGETS = {
    "tascib": 5000,
    "finepdfs": 1000,
    "finewiki": 1000,
    "academic-theses": 1000,
}

ZERO_WIDTH_CHARS = frozenset(("\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad"))
TR_DIACRITICS = frozenset("çğıöşüÇĞİÖŞÜ")
TR_STOPWORDS = frozenset((
    "ve", "bir", "bu", "da", "de", "için", "ile", "olan", "olarak", "gibi",
    "daha", "çok", "en", "ne", "var", "yok", "ama", "fakat", "ancak", "veya",
    "ya", "hem", "ki", "mi", "mı", "mu", "mü", "o", "ben", "sen", "biz",
    "siz", "onlar", "her", "kadar", "sonra", "önce", "göre", "karşı",
    "üzerinde", "arasında", "ilgili", "tarafından",
))

MOJIBAKE_RE = re.compile(r"(?:Ã§|Ã¶|Ã¼|Ä±|ÄŸ|ÅŸ|Ã‡|Ã–|Ãœ|Ä°|Äž|Åž)")
HTML_RE = re.compile(
    r"(?:</?(?:div|span|p|br|a|img|table|tr|td|th|ul|ol|li|h[1-6]|script|style|"
    r"html|head|body|meta|link|iframe|form|input|button)\b[^>]*>|"
    r"&(?:nbsp|amp|quot|lt|gt);|&#\d+;)",
    re.IGNORECASE,
)
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_TR_RE = re.compile(
    r"(?<!\d)(?:\+90[\s.-]?|0[\s.-]?)(?:\(\s*[2-5]\d{2}\s*\)|[2-5]\d{2})"
    r"[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?!\d)"
)
TCKN_CANDIDATE_RE = re.compile(r"(?<!\d)([1-9]\d{10})(?!\d)")
IPV4_CANDIDATE_RE = re.compile(r"(?<!\d)((?:\d{1,3}\.){3}\d{1,3})(?!\d)")

BOILERPLATE_RE = re.compile(
    r"(?:çerez politikası|gizlilik politikası|tüm hakları saklıdır|"
    r"abone ol|yorum yap|devamını oku|kvkk|sepete ekle)"
)
ESCORT_ADULT_RE = re.compile(
    r"\b(?:escort\w*|eskort\w*|jigolo\w*|masaj\s+salonu\w*|mutlu\s+son\w*|"
    r"erotik\w*|porno\w*|sex\s+shop|seks\s+(?:sohbet|hikaye\w*)|"
    r"yetişkin\s+(?:içerik|sohbet|film\w*)|cinsel\s+sohbet)\b"
)
DATING_CHAT_RE = re.compile(
    r"\b(?:sohbet\s+hattı|görüntülü\s+sohbet|canlı\s+sohbet|sesli\s+sohbet|"
    r"bayan\s+arkadaş\w*|arkadaşlık\s+site\w*|evlilik\s+site\w*|dul\s+bayan\w*|"
    r"çöpçatan\w*|kameralı\s+sohbet|ücretsiz\s+sohbet\s+oda\w*)\b"
)
GAMBLING_BETTING_RE = re.compile(
    r"\b(?:deneme\s+bonusu|hoş\s*geldin\s+bonusu|yatırım\s+şartsız|"
    r"çevrim\s+şartsız|kaçak\s+bahis|canlı\s+bahis|bahis\s+site\w*|"
    r"canlı\s+casino|slot\s+oyun\w*|free\s*spin|freespin|sweet\s+bonanza|"
    r"gates\s+of\s+olympus|giriş\s+adresi|güncel\s+giriş|bet\s+site\w*)\b"
)
COMMERCIAL_LISTING_RE = re.compile(
    r"\b(?:sepete\s+ekle|hemen\s+satın\s+al|ücretsiz\s+kargo|kapıda\s+ödeme|"
    r"taksit\s+seçenekleri|en\s+ucuz\s+fiyat\w*|fiyatları\s+ve\s+modelleri|"
    r"satılık\s+(?:daire|arsa|villa|otomobil|araba)|"
    r"kiralık\s+(?:daire|ev|ofis|araç)|indirim\s+kodu|kampanya\s+koşulları)\b"
)

SAMPLE_ISSUE_KEYS = (
    "mojibake",
    "low_tr_stopword",
    "escort_adult",
    "dating_chat_spam",
    "gambling_betting",
    "dup_5gram_gt_20",
    "boilerplate_phrase",
)


def tr_lower(text: str) -> str:
    """Lowercase text using Turkish I/İ mapping."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def is_valid_tckn(value: str) -> bool:
    """Return True if 11-digit string passes the Turkish ID checksum rules."""
    if len(value) != 11 or not value.isdigit() or value[0] == "0":
        return False
    digits = [int(ch) for ch in value]
    odd_sum = sum(digits[0:9:2])
    even_sum = sum(digits[1:8:2])
    d10 = (odd_sum * 7 - even_sum) % 10
    d11 = sum(digits[:10]) % 10
    return digits[9] == d10 and digits[10] == d11


def is_valid_ipv4(value: str) -> bool:
    """Return True if dotted-quad octets are in [0, 255]."""
    parts = value.split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)


def redact_pii(text: str) -> str:
    """Redact matched email, Turkish phone, valid TCKN, and IPv4 spans in sample excerpts."""
    out = EMAIL_RE.sub("[EMAIL]", text)
    out = PHONE_TR_RE.sub("[PHONE]", out)
    out = TCKN_CANDIDATE_RE.sub(lambda m: "[TCKN]" if is_valid_tckn(m.group(1)) else m.group(0), out)
    out = IPV4_CANDIDATE_RE.sub(lambda m: "[IP]" if is_valid_ipv4(m.group(1)) else m.group(0), out)
    return out


def format_excerpt(text: str, limit: int = 300) -> str:
    """Collapse whitespace and redact PII for safe single-line Markdown inspection."""
    collapsed = re.sub(r"\s+", " ", text).strip()
    redacted = redact_pii(collapsed)
    if len(redacted) > limit:
        return redacted[:limit] + "..."
    return redacted


def analyze_text(text: str) -> dict:
    """Compute normalization, PII, length, repetition, language, and spam flags for one document."""
    lowered = tr_lower(text)
    words = text.split()
    word_count = len(words)
    all_lines = text.splitlines()
    nonempty_lines = [ln.strip() for ln in all_lines if ln.strip()]

    non_space = [ch for ch in text if not ch.isspace()]
    non_space_count = len(non_space)
    digit_count = sum(ch.isdigit() for ch in non_space)
    symbol_count = sum((not ch.isalnum()) for ch in non_space)
    alpha_chars = [ch for ch in text if ch.isalpha()]

    dup_line_gt_30 = False
    if len(nonempty_lines) >= 3:
        norm_lines = [tr_lower(ln) for ln in nonempty_lines]
        dup_line_gt_30 = (len(norm_lines) - len(set(norm_lines))) / len(norm_lines) > 0.30

    dup_5gram_gt_20 = False
    if word_count >= 20:
        lower_words = [tr_lower(w) for w in words]
        ngrams = [tuple(lower_words[i:i + 5]) for i in range(word_count - 4)]
        dup_5gram_gt_20 = (len(ngrams) - len(set(ngrams))) / len(ngrams) > 0.20

    short_line_gt_50 = False
    if len(nonempty_lines) >= 5:
        short_lines = sum(len(ln.split()) <= 3 for ln in nonempty_lines)
        short_line_gt_50 = (short_lines / len(nonempty_lines)) > 0.50

    ge_30_words = word_count >= 30
    zero_tr_diacritic = False
    low_tr_stopword = False
    if ge_30_words:
        zero_tr_diacritic = not any(ch in TR_DIACRITICS for ch in text)
        clean_words = [tr_lower(w).strip(".,;:!?\"'()[]{}-–—/\\") for w in words]
        sw_hits = sum(w in TR_STOPWORDS for w in clean_words if w)
        low_tr_stopword = (sw_hits / word_count) < 0.02

    url_count = len(URL_RE.findall(text))
    tckn_valid = any(is_valid_tckn(m.group(1)) for m in TCKN_CANDIDATE_RE.finditer(text))
    ipv4_valid = any(is_valid_ipv4(m.group(1)) for m in IPV4_CANDIDATE_RE.finditer(text))

    return {
        "lengths": {
            "chars": len(text),
            "utf8_bytes": len(text.encode("utf-8")),
            "words": word_count,
            "lines": len(all_lines),
        },
        "ge_30_words": ge_30_words,
        "flags": {
            "non_nfc": not unicodedata.is_normalized("NFC", text),
            "replacement_char": "\ufffd" in text,
            "control_char": any(unicodedata.category(ch) == "Cc" and ch not in "\n\r\t" for ch in text),
            "zero_width_char": any(ch in ZERO_WIDTH_CHARS for ch in text),
            "crlf": "\r" in text,
            "mojibake": bool(MOJIBAKE_RE.search(text)),
            "html_tag": bool(HTML_RE.search(text)),
            "url_any": url_count >= 1,
            "url_ge_3": url_count >= 3,
            "email": bool(EMAIL_RE.search(text)),
            "phone_tr": bool(PHONE_TR_RE.search(text)),
            "tckn_valid": tckn_valid,
            "ipv4": ipv4_valid,
            "words_lt_50": word_count < 50,
            "words_lt_100": word_count < 100,
            "words_gt_10000": word_count > 10000,
            "dup_line_gt_30": dup_line_gt_30,
            "dup_5gram_gt_20": dup_5gram_gt_20,
            "digit_ratio_gt_25": bool(non_space_count and (digit_count / non_space_count) > 0.25),
            "symbol_ratio_gt_25": bool(non_space_count and (symbol_count / non_space_count) > 0.25),
            "upper_ratio_gt_40": bool(len(alpha_chars) >= 20 and (sum(ch.isupper() for ch in alpha_chars) / len(alpha_chars)) > 0.40),
            "short_line_gt_50": short_line_gt_50,
            "boilerplate_phrase": bool(BOILERPLATE_RE.search(lowered)),
            "zero_tr_diacritic": zero_tr_diacritic,
            "low_tr_stopword": low_tr_stopword,
            "escort_adult": bool(ESCORT_ADULT_RE.search(lowered)),
            "dating_chat_spam": bool(DATING_CHAT_RE.search(lowered)),
            "gambling_betting": bool(GAMBLING_BETTING_RE.search(lowered)),
            "commercial_listing": bool(COMMERCIAL_LISTING_RE.search(lowered)),
        },
    }


def quantiles(values: list[float]) -> dict[str, float]:
    """Return exact summary quantiles for a non-empty numeric sequence."""
    ordered = sorted(values)
    n = len(ordered)

    def pct(p: float) -> float:
        idx = (n - 1) * p
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return float(ordered[lo])
        return float(ordered[lo] * (hi - idx) + ordered[hi] * (idx - lo))

    return {
        "min": float(ordered[0]),
        "p5": pct(0.05),
        "p25": pct(0.25),
        "p50": pct(0.50),
        "p75": pct(0.75),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": float(ordered[-1]),
        "mean": float(sum(ordered) / n),
    }


def sample_tascib(seed: int, target: int = SAMPLE_TARGETS["tascib"]) -> list[dict]:
    """Sample unique documents deterministically from the existing tascib Parquet audit sample."""
    table = pq.read_table(TASCIB_SAMPLE, columns=["text", "text_sha256", "record_byte_length"])
    texts = table["text"].to_pylist()
    hashes = table["text_sha256"].to_pylist()
    seen = set()
    unique_texts = []
    for text, digest in zip(texts, hashes):
        if digest not in seen and isinstance(text, str):
            seen.add(digest)
            unique_texts.append(text)
    rng = random.Random(seed)
    chosen = rng.sample(unique_texts, min(target, len(unique_texts)))
    return [{"text": t} for t in chosen]


def sample_remote_parquet_shards(
    repo: str,
    revision: str,
    shard_paths: list[str],
    columns: list[str],
    per_shard_target: int,
    groups_per_shard: int,
    seed: int,
    text_col: str = "text",
) -> list[dict]:
    """Sample rows from random row groups across remote Parquet shards via HTTP range requests."""
    fs = HfFileSystem()
    rng = random.Random(seed)
    records = []
    for shard in shard_paths:
        uri = f"datasets/{repo}@{revision}/{shard}"
        with fs.open(uri, "rb") as handle:
            pf = pq.ParquetFile(handle)
            rg_indices = list(range(pf.num_row_groups))
            rng.shuffle(rg_indices)
            pool = []
            for rg_idx in rg_indices[:groups_per_shard]:
                table = pf.read_row_group(rg_idx, columns=columns)
                for row in table.to_pylist():
                    val = row.get(text_col)
                    if isinstance(val, str) and val.strip():
                        if text_col != "text":
                            row["text"] = val
                        pool.append(row)
            idx = groups_per_shard
            while len(pool) < per_shard_target and idx < len(rg_indices):
                table = pf.read_row_group(rg_indices[idx], columns=columns)
                for row in table.to_pylist():
                    val = row.get(text_col)
                    if isinstance(val, str) and val.strip():
                        if text_col != "text":
                            row["text"] = val
                        pool.append(row)
                idx += 1
            chosen = rng.sample(pool, min(per_shard_target, len(pool)))
            records.extend(chosen)
    return records


def load_source_records(source: str, seed: int) -> tuple[list[dict], dict]:
    """Fetch sample records and source metadata for one configured source."""
    if source == "tascib":
        rows = sample_tascib(seed)
        return rows, {"repo": "tascib/turkish-llm-dataset", "revision": REVISIONS["tascib"], "target": SAMPLE_TARGETS["tascib"], "sampled": len(rows)}

    api = HfApi()
    if source == "finepdfs":
        rev = REVISIONS["finepdfs"]
        shards = sorted(
            f.path
            for f in api.list_repo_tree("HuggingFaceFW/finepdfs", path_in_repo="data/tur_Latn/train", revision=rev, repo_type="dataset")
            if getattr(f, "path", "").endswith(".parquet")
        )
        rows = sample_remote_parquet_shards(
            "HuggingFaceFW/finepdfs",
            rev,
            shards,
            ["text", "full_doc_lid_score", "ocr_quality_scores", "is_truncated", "extractor"],
            per_shard_target=100,
            groups_per_shard=2,
            seed=seed,
        )
        return rows, {"repo": "HuggingFaceFW/finepdfs", "subset": "data/tur_Latn/train", "revision": rev, "shards": len(shards), "target": SAMPLE_TARGETS["finepdfs"], "sampled": len(rows)}

    if source == "finewiki":
        rev = REVISIONS["finewiki"]
        shards = ["data/trwiki/000_00000.parquet", "data/trwiki/000_00001.parquet"]
        rows = sample_remote_parquet_shards(
            "HuggingFaceFW/finewiki",
            rev,
            shards,
            ["text"],
            per_shard_target=500,
            groups_per_shard=5,
            seed=seed,
        )
        return rows, {"repo": "HuggingFaceFW/finewiki", "subset": "data/trwiki", "revision": rev, "shards": len(shards), "target": SAMPLE_TARGETS["finewiki"], "sampled": len(rows)}

    if source == "academic-theses":
        rev = REVISIONS["academic-theses"]
        rows = sample_remote_parquet_shards(
            "umutertugrul/turkish-academic-theses-dataset",
            rev,
            ["tezler.parquet"],
            ["abstract_tr"],
            per_shard_target=SAMPLE_TARGETS["academic-theses"],
            groups_per_shard=5,
            seed=seed,
            text_col="abstract_tr",
        )
        return rows, {"repo": "umutertugrul/turkish-academic-theses-dataset", "column": "abstract_tr", "revision": rev, "target": SAMPLE_TARGETS["academic-theses"], "sampled": len(rows)}

    raise ValueError(f"Unsupported source: {source}")


def summarize_source(source: str, rows: list[dict], seed: int) -> tuple[dict, dict]:
    """Aggregate all 6 metric groups and sample excerpts for one source."""
    n = len(rows)
    if n == 0:
        raise ValueError(f"No rows sampled for {source}.")

    flag_counts: Counter[str] = Counter()
    ge_30_count = 0
    lengths: dict[str, list[float]] = {"chars": [], "utf8_bytes": [], "words": [], "lines": []}
    issue_examples: dict[str, list[str]] = {key: [] for key in SAMPLE_ISSUE_KEYS}

    lid_scores = []
    ocr_means = []
    ocr_mins = []
    truncated_count = 0
    extractors: Counter[str] = Counter()

    for row in rows:
        text = row["text"]
        res = analyze_text(text)
        for key, val in res["lengths"].items():
            lengths[key].append(float(val))
        if res["ge_30_words"]:
            ge_30_count += 1
        for flag, active in res["flags"].items():
            if active:
                flag_counts[flag] += 1
                if flag in issue_examples and len(issue_examples[flag]) < 5:
                    issue_examples[flag].append(format_excerpt(text))

        if source == "finepdfs":
            if row.get("full_doc_lid_score") is not None:
                lid_scores.append(float(row["full_doc_lid_score"]))
            ocr = row.get("ocr_quality_scores") or []
            if ocr:
                vals = [float(x) for x in ocr]
                ocr_means.append(sum(vals) / len(vals))
                ocr_mins.append(min(vals))
            if row.get("is_truncated"):
                truncated_count += 1
            if row.get("extractor") is not None:
                extractors[str(row["extractor"])] += 1

    lang_flags = {"zero_tr_diacritic", "low_tr_stopword"}
    rates = {}
    for flag in analyze_text("x")["flags"]:
        denom = ge_30_count if flag in lang_flags else n
        count = flag_counts[flag]
        rates[flag] = {
            "count": count,
            "denominator": denom,
            "pct": round(100.0 * count / denom, 2) if denom else 0.0,
        }

    summary = {
        "documents": n,
        "docs_ge_30_words": ge_30_count,
        "lengths": {k: {m: round(v, 2) for m, v in quantiles(vals).items()} for k, vals in lengths.items()},
        "rates": rates,
    }
    if source == "finepdfs":
        summary["finepdfs_metadata"] = {
            "full_doc_lid_score": {k: round(v, 4) for k, v in quantiles(lid_scores).items()} if lid_scores else {},
            "lid_lt_0_80_pct": round(100.0 * sum(x < 0.8 for x in lid_scores) / len(lid_scores), 2) if lid_scores else 0.0,
            "lid_lt_0_90_pct": round(100.0 * sum(x < 0.9 for x in lid_scores) / len(lid_scores), 2) if lid_scores else 0.0,
            "ocr_mean_score": {k: round(v, 4) for k, v in quantiles(ocr_means).items()} if ocr_means else {},
            "ocr_min_score": {k: round(v, 4) for k, v in quantiles(ocr_mins).items()} if ocr_mins else {},
            "is_truncated_pct": round(100.0 * truncated_count / n, 2),
            "extractors": dict(extractors.most_common()),
        }

    rng = random.Random(seed)
    random_samples = [format_excerpt(r["text"]) for r in rng.sample(rows, min(5, n))]
    samples = {"random": random_samples, "issues": issue_examples}
    return summary, samples


def render_rate_table(sources: list[str], report: dict, flags: list[tuple[str, str]]) -> list[str]:
    """Render a cross-source Markdown percentage table for a metric group."""
    header = "| Metric | " + " | ".join(sources) + " |"
    sep = "|---|" + "|".join("---:" for _ in sources) + "|"
    lines = [header, sep]
    for flag, label in flags:
        cells = []
        for src in sources:
            entry = report["results"][src]["rates"][flag]
            cells.append(f"{entry['pct']:.2f}% ({entry['count']}/{entry['denominator']})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def render_report_md(report: dict) -> str:
    """Render concise cross-source Markdown summary tables."""
    sources = list(report["results"].keys())
    out = [
        "# Cleaning Audit Report",
        "",
        f"- Generated UTC: `{report['generated_utc']}`",
        f"- Seed: `{report['seed']}`",
        "",
        "## Sampled Sources",
        "",
        "| Source | Repo | Revision | Sampled | Docs >= 30 words |",
        "|---|---|---|---:|---:|",
    ]
    for src in sources:
        meta = report["sources"][src]
        res = report["results"][src]
        out.append(f"| `{src}` | `{meta['repo']}` | `{meta['revision'][:10]}` | {res['documents']} | {res['docs_ge_30_words']} |")

    out.extend(["", "## 1. Normalization & Character Hygiene", ""])
    out.extend(render_rate_table(sources, report, [
        ("non_nfc", "Non-NFC"),
        ("replacement_char", "Replacement char (U+FFFD)"),
        ("control_char", "Control chars (Cc excl. \\n\\r\\t)"),
        ("zero_width_char", "Zero-width / soft-hyphen chars"),
        ("crlf", "Contains CR (\\r)"),
        ("mojibake", "UTF-8/CP1254 mojibake"),
    ]))

    out.extend(["", "## 2. Format & PII Signals", ""])
    out.extend(render_rate_table(sources, report, [
        ("html_tag", "HTML tags / entities"),
        ("url_any", "Contains URL (>=1)"),
        ("url_ge_3", "URL count >= 3"),
        ("email", "Email address"),
        ("phone_tr", "Turkish phone number"),
        ("tckn_valid", "Checksum-valid TCKN"),
        ("ipv4", "Valid IPv4 address"),
    ]))

    out.extend(["", "## 3. Length & Structure", "", "| Source | Chars p5/p50/p95 | Words min/p50/p95/max | Words mean | <50 words | <100 words | >10,000 words |", "|---|---:|---:|---:|---:|---:|---:|"])
    for src in sources:
        res = report["results"][src]
        c = res["lengths"]["chars"]
        w = res["lengths"]["words"]
        rates = res["rates"]
        out.append(
            f"| `{src}` | {c['p5']:.0f} / {c['p50']:.0f} / {c['p95']:.0f} | "
            f"{w['min']:.0f} / {w['p50']:.0f} / {w['p95']:.0f} / {w['max']:.0f} | "
            f"{w['mean']:.1f} | {rates['words_lt_50']['pct']:.2f}% | "
            f"{rates['words_lt_100']['pct']:.2f}% | {rates['words_gt_10000']['pct']:.2f}% |"
        )

    out.extend(["", "## 4. Repetition & Noise", ""])
    out.extend(render_rate_table(sources, report, [
        ("dup_line_gt_30", "Duplicate non-empty lines > 30%"),
        ("dup_5gram_gt_20", "Duplicate 5-grams > 20%"),
        ("digit_ratio_gt_25", "Digit ratio > 25%"),
        ("symbol_ratio_gt_25", "Symbol/punct ratio > 25%"),
        ("upper_ratio_gt_40", "Uppercase alpha ratio > 40%"),
        ("short_line_gt_50", "Short lines (<=3 words) > 50%"),
        ("boilerplate_phrase", "Web boilerplate phrase"),
    ]))

    out.extend(["", "## 5. Turkish Language Confidence (Docs >= 30 words)", ""])
    out.extend(render_rate_table(sources, report, [
        ("zero_tr_diacritic", "Zero Turkish diacritics (çğıöşü)"),
        ("low_tr_stopword", "Turkish stopword share < 2%"),
    ]))

    out.extend(["", "## 6. Spam / NSFW / Gambling / Commercial SEO", ""])
    out.extend(render_rate_table(sources, report, [
        ("escort_adult", "Escort / adult / erotic"),
        ("dating_chat_spam", "Dating / chat spam"),
        ("gambling_betting", "Gambling / betting / bonus"),
        ("commercial_listing", "Commercial / e-commerce listing"),
    ]))

    if "finepdfs" in report["results"]:
        meta = report["results"]["finepdfs"]["finepdfs_metadata"]
        out.extend(["", "## FinePDFs Built-in Metadata Summary", ""])
        lid = meta.get("full_doc_lid_score", {})
        ocr_m = meta.get("ocr_mean_score", {})
        ocr_min = meta.get("ocr_min_score", {})
        if lid:
            out.append(f"- `full_doc_lid_score`: min={lid['min']}, p5={lid['p5']}, p50={lid['p50']}, p95={lid['p95']}, max={lid['max']} (`<0.80`: {meta['lid_lt_0_80_pct']}%, `<0.90`: {meta['lid_lt_0_90_pct']}%)")
        if ocr_m:
            out.append(f"- `ocr_quality_scores` (doc mean): min={ocr_m['min']}, p5={ocr_m['p5']}, p50={ocr_m['p50']}, p95={ocr_m['p95']}")
        if ocr_min:
            out.append(f"- `ocr_quality_scores` (doc min): min={ocr_min['min']}, p5={ocr_min['p5']}, p50={ocr_min['p50']}, p95={ocr_min['p95']}")
        out.append(f"- `is_truncated`: {meta['is_truncated_pct']}%")
        out.append(f"- `extractors`: `{json.dumps(meta['extractors'])}`")

    out.extend(["", "## Limitations", ""])
    for item in report["limitations"]:
        out.append(f"- {item}")
    out.append("")
    return "\n".join(out)


def render_samples_md(samples_by_source: dict[str, dict]) -> str:
    """Render PII-redacted 300-character excerpts for manual inspection."""
    out = [
        "# Cleaning Audit Sample Excerpts (PII Redacted)",
        "",
        "Excerpts are single-line normalized, PII-redacted (`[EMAIL]`, `[PHONE]`, `[TCKN]`, `[IP]`), and truncated to 300 characters.",
        "",
    ]
    for src, data in samples_by_source.items():
        out.extend([f"## Source: `{src}`", "", "### Random Samples", ""])
        for idx, excerpt in enumerate(data["random"], 1):
            out.append(f"{idx}. `{excerpt}`")
        for issue in SAMPLE_ISSUE_KEYS:
            items = data["issues"][issue]
            out.extend(["", f"### Flagged: `{issue}` ({len(items)} shown)", ""])
            if not items:
                out.append("- *(none)*")
            else:
                for idx, excerpt in enumerate(items, 1):
                    out.append(f"{idx}. `{excerpt}`")
        out.append("")
    return "\n".join(out)


def run_audit(sources: list[str], seed: int, output: Path, overwrite: bool = False) -> dict:
    """Run the multi-source cleaning audit and write report.json, report.md, and samples.md."""
    if output.exists() and not overwrite:
        for name in ("report.json", "report.md", "samples.md"):
            if (output / name).exists():
                raise FileExistsError(f"Output file already exists without --overwrite: {output / name}")
    output.mkdir(parents=True, exist_ok=True)

    source_meta = {}
    results = {}
    samples_by_source = {}
    for idx, src in enumerate(sources):
        rows, meta = load_source_records(src, seed + idx)
        summary, samples = summarize_source(src, rows, seed + idx)
        source_meta[src] = meta
        results[src] = summary
        samples_by_source[src] = samples

    limitations = [
        "tascib records come from outputs/elephant-distribution/sample.parquet, which used uniform-byte-offset draws (length-weighted rather than uniform document sampling).",
        "finepdfs and finewiki records are sampled from random Parquet row groups across train shards via HTTP range requests.",
        "Regex-based spam, PII, and language heuristics measure surface signals and do not replace semantic classification.",
    ]
    if "academic-theses" in sources:
        limitations.append("academic-theses samples uniformly from non-empty abstract_tr rows in the single-row-group tezler.parquet.")
    else:
        limitations.append("umutertugrul/turkish-academic-theses-dataset is auto-gated on Hugging Face and must be accepted before auditing.")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "sources": source_meta,
        "results": results,
        "limitations": limitations,
    }

    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "report.md").write_text(render_report_md(report), encoding="utf-8")
    (output / "samples.md").write_text(render_samples_md(samples_by_source), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=ALL_SOURCES, default=["tascib", "finepdfs", "finewiki"])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=Path("outputs/cleaning-audit"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = run_audit(args.sources, args.seed, args.output, overwrite=args.overwrite)
    print(json.dumps({src: res["documents"] for src, res in report["results"].items()}))


if __name__ == "__main__":
    main()
