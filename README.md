<div align="center">

# ZLM

**End-to-end Turkish-primary dense decoder language model (`1.19B`, `4K → 16K` YaRN) — from Rust corpus curation and 4-head neural scoring to iso-FLOP architecture ablations.**

[![Corpus](https://img.shields.io/badge/🤗_Dataset-137N%2Fzlm--turkish--pretrain-10b981?style=flat-square)](https://huggingface.co/datasets/137N/zlm-turkish-pretrain)
[![Tokens](https://img.shields.io/badge/🤗_Tokens-45.43B_uint16-3b82f6?style=flat-square)](https://huggingface.co/datasets/137N/zlm-tokens-v2)
[![Scorer](https://img.shields.io/badge/🤗_Scorer-ModernBERT--TR-6366f1?style=flat-square)](https://huggingface.co/137N/modernbert-tr-corpus-scorer)
[![License](https://img.shields.io/badge/Data_License-CC--BY--SA--4.0-fbbf24?style=flat-square)](https://huggingface.co/datasets/137N/zlm-turkish-pretrain#license--attribution)
[![Rust](https://img.shields.io/badge/Prep_CLI-Rust_64--Core-f97316?style=flat-square)](prep/)
[![PyTorch](https://img.shields.io/badge/Training-PyTorch_+_FlashAttn-ee4c2c?style=flat-square)](scripts/model_v2.py)

</div>

---

## Pipeline Overview

<p align="center">
  <img src="assets/zlm-pipeline.svg" alt="ZLM End-to-End Turkish Pretraining Pipeline" width="100%" />
</p>

1. **Stages 0–3 — Rust Cleaning, Dedup, Decontamination & PII Masking ([`prep/`](prep/), [`scripts/stage0_io.py`](scripts/stage0_io.py)):**
   Streams pinned upstream Turkish corpora (`academic-theses`, `finepdfs`, `finewiki`, `tascib` — `541.4 GB` raw) through a 64-core Rust CLI (`zlm-prep`): URL/boilerplate/entropy filtering, inline `.mhb` MinHash emission + 256-bucket MapReduce LSH near-deduplication (`132.62M → 110.34M` docs), 14-benchmark n-gram decontamination (`85,947` dropped), and deterministic synthetic PII masking (`5.78M` entities) in **`04:15:05`** at **`13.12 GB`** peak RAM.
2. **Stage 4A — Teacher Labeling ([`scripts/label_teacher_elephant.py`](scripts/label_teacher_elephant.py)):**
   Labels a stratified `600K` subset (`560K` train / `20K` cal / `20K` test) across `quality` (`0–5`), `nsfw`, `genre` (`10` classes), and `topic` (`15` classes) using `baselabs/elephant-1` (`Qwen3.5-9B`) with shared prefix KV caching (`48.2 docs/s` on `4× A100`).
3. **Stages 4B & 5 — Student Distillation & Full-Corpus Scoring ([`scripts/train_student_modernbert.py`](scripts/train_student_modernbert.py), [`scripts/score_corpus_modernbert.py`](scripts/score_corpus_modernbert.py), [`scripts/export_student_hf_model.py`](scripts/export_student_hf_model.py)):**
   Distills teacher soft distributions into [`137N/modernbert-tr-corpus-scorer`](https://huggingface.co/137N/modernbert-tr-corpus-scorer) (`LP-FT + LLRD + L-BFGS-B` calibration), then scores all `110.34M` documents with zero-padding `flash_attn_varlen_func` (`6,520 docs/s`, **`2.4×`** speedup).
4. **Stage 5.5 — Calibrated Curation ([`scripts/curate_corpus_hf.py`](scripts/curate_corpus_hf.py)):**
   Publishes [`137N/zlm-turkish-pretrain`](https://huggingface.co/datasets/137N/zlm-turkish-pretrain) with `default` (`68,647,658` curated docs / `29.30B` words passing `quality_score >= 2.50`, `nsfw_prob < 0.25`, `commercial >= 2.80`, excluding `other_unclear`) and `full` (`110,338,095` scored docs / `49.63B` words).
5. **Stages 6 & 6.5 — 65K BPE Tokenizer & Contiguous Token Shards ([`scripts/train_tokenizer_v2.py`](scripts/train_tokenizer_v2.py), [`scripts/tokenize_corpus_v2.py`](scripts/tokenize_corpus_v2.py)):**
   Trains a `65,536`-vocab ByteLevel BPE tokenizer on `7.5 GB` stratified text (`5.30` UTF-8 bytes/token, `99.75%` vocabulary usage) and encodes all curated documents into `340` `256 MiB` `<u2` (`uint16`) shards (`45.43B` tokens across `train`, `q >= 3.20` `cooldown`, and `val`) in **`03:01:04`**.
6. **Stage 7 — Decoder Architecture & Iso-FLOP Ablations ([`scripts/model_v2.py`](scripts/model_v2.py), [`scripts/run_stage7_ablations.py`](scripts/run_stage7_ablations.py)):**
   Validates architectural gains on a `~126M` proxy over `1.5B` tokens before locking the `1.19B` (`L=24`, `hidden=2048`, `4K → 16K` YaRN) pretraining run.

---

## Model Architecture

<p align="center">
  <img src="assets/zlm-architecture.svg" alt="ZLM 1.19B Decoder Architecture" width="100%" />
</p>

- **Strict Document Isolation:** Every packed sequence resets RoPE positions at `<|bos|>=0`, routes attention through document-bounded `flash_attn_varlen_func(cu_seqlens)`, and masks `EOS → BOS` cross-document targets to `-100` (verified `< 1e-5` cross-document difference).
- **Graph-Break-Free `torch.compile`:** `compile_blocks()` wraps variable-length `cu_seqlens` behind an opaque `_VarlenContext` with a `@torch.compiler.disable` boundary around `flash_attn_varlen_func`, yielding zero Dynamo recompiles across changing packed document counts.
- **Bit-Exact Dual Optimization:** 2D hidden matrices use decoupled 5-step Newton-Schulz `Muon` (`max_diff = 0.000e+00` against native PyTorch Muon), paired with `AdamW` on embeddings, norms, and scalars.

---

## Ablations

<p align="center">
  <img src="assets/zlm-ablations.svg" alt="ZLM Stage 7 ablations: validation loss vs. baseline" width="100%" />
</p>

| Variant (`126M`, `1.5B` Tokens, `5,722` Steps) | Final `val_loss` | `Δ` vs Baseline | Final `val_ppl` |
|---|---:|---:|---:|
| **`gated_vr_mtp_nope_canon`** (all five additions) | **`3.31528`** | **`-0.04002`** | **`27.530`** |
| `gated_vr_mtp_nope` (`G1` + `value_residual` + `mtp_k=1` + `3:1` NoPE) | `3.32320` | `-0.03210` | `27.749` |
| `gated_vr_mtp` (`G1` + `value_residual` + `mtp_k=1`) | `3.33289` | `-0.02241` | `28.019` |
| `vr_mtp` (`value_residual` + `mtp_k=1`) | `3.33822` | `-0.01708` | `28.169` |
| `nope_3to1` (`3:1` layer-wise NoPE) | `3.34088` | `-0.01442` | `28.244` |
| `canon_conv4` (doc-isolated causal `conv1d k=4`) | `3.34368` | `-0.01162` | `28.323` |
| `value_residual` | `3.34458` | `-0.01072` | `28.349` |
| `mtp_k1` (multi-token prediction, `k=1`) | `3.34824` | `-0.00706` | `28.453` |
| `gated_attn` (`G1` iso-parameter) | `3.34947` | `-0.00583` | `28.488` |
| `baseline` (`ReLU² + QK-Norm + RoPE + Muon`) | `3.35530` | `0.00000` | `28.654` |

The final `1.19B` recipe is the top row: `G1` gated attention, `value_residual`, `mtp_k=1`, `3:1` NoPE, and `canon_conv4` stacked on the baseline.

---

## Corpus Scorer

A `Qwen3.5-9B` teacher labels a `600K` stratified sample; a calibrated 4-head [`ModernBERT-TR`](https://huggingface.co/137N/modernbert-tr-corpus-scorer) student learns its soft labels and scores all `110.34M` documents.

<p align="center">
  <img src="assets/zlm-scorer-distillation.svg" alt="Scorer distillation: teacher labels, train/calibration/test split, student, calibration, full-corpus scoring" width="100%" />
</p>

<p align="center">
  <img src="assets/zlm-scorer-architecture.svg" alt="ModernBERT-TR scorer architecture with four calibrated heads" width="100%" />
</p>

<p align="center">
  <img src="assets/zlm-scorer-eval.svg" alt="Scorer held-out evaluation on 20,000 documents" width="100%" />
</p>

---

## Public Hugging Face Artifacts

| Artifact | Repository | Key Metrics |
|---|---|---|
| **Pretraining Corpus** | [`137N/zlm-turkish-pretrain`](https://huggingface.co/datasets/137N/zlm-turkish-pretrain) | `110,338,095` deduplicated, benchmark-decontaminated, PII-masked, 4-head scored docs (`49.63B` words); `68,647,658` curated docs (`29.30B` words); `600K` `Qwen3.5-9B` teacher split (`CC-BY-SA-4.0`) |
| **Token Shards & Tokenizer** | [`137N/zlm-tokens-v2`](https://huggingface.co/datasets/137N/zlm-tokens-v2) | `45,429,330,673` contiguous `<u2` (`uint16`) tokens (`36.60B` `train` / `8.78B` `cooldown` / `54.32M` `val`) + `65,536`-vocab Turkish ByteLevel BPE tokenizer (`5.30` UTF-8 bytes/token) |
| **4-Head Corpus Scorer** | [`137N/modernbert-tr-corpus-scorer`](https://huggingface.co/137N/modernbert-tr-corpus-scorer) | Calibrated `ModernBERT-TR` scorer (`Quality` Spearman `0.9371` / MAE `0.1250`, `NSFW` Acc `99.74%` / F1 `95.85%`, `Genre` Acc `93.14%`, `Topic` Acc `91.62%`) |

---

## Repository Layout

- [`assets/`](assets/): SVG diagrams for the pipeline, corpus scorer, decoder architecture, and ablation results.
- [`prep/`](prep/): Rust preprocessing, deduplication, benchmark decontamination, and PII masking CLI (`zlm-prep`).
- [`scripts/`](scripts/): Python data streaming, teacher labeling, student training/export, corpus scoring, curation, tokenization, decoder architecture, and ablation runner.
- [`tests/`](tests/): Python unit and regression test suite (`unittest`).
- [`uhem/`](uhem/): SLURM batch templates and environment lockfiles for HPC execution (parameterized with `YOUR_ACCOUNT` and relative `logs/`).
- [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md): Detailed engineering catalog of throughput, memory, I/O, and compiler optimizations across every stage.
- [`Dockerfile`](Dockerfile), [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock): Reproducible Python `3.13` / CUDA runtime environment.

---

## Quickstart & Verification

```bash
# Install Python dependencies with uv (use uhem/pyproject.toml for GPU + transformers/flash-attn)
uv sync --directory uhem

# Run Rust preprocessing unit & integration tests (and build static CLI for end-to-end Python tests)
cargo test --manifest-path prep/Cargo.toml
cargo build --release --target x86_64-unknown-linux-musl --manifest-path prep/Cargo.toml

# Run Python test suite
PYTHONPATH=. uhem/.venv/bin/python -m unittest discover -s tests -v
```
