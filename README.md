# ZLM

**ZLM** is a Turkish-primary dense decoder language model project built end-to-end from scratch — spanning Rust corpus preprocessing, LLM-to-ModernBERT 4-head quality/safety distillation, calibrated curation, ByteLevel BPE tokenization, and PyTorch pretraining architecture ablations targeting a `1.19B`-parameter (`4K -> 16K` YaRN) dense decoder.

## Public Hugging Face Artifacts

| Artifact | Repository | Key Metrics |
|---|---|---|
| **Pretraining Corpus** | [`137N/zlm-turkish-pretrain`](https://huggingface.co/datasets/137N/zlm-turkish-pretrain) | `110,338,095` deduplicated, benchmark-decontaminated, PII-masked, 4-head scored docs (`49.63B` words); `68,647,658` curated docs (`29.30B` words); `600K` `Qwen3.5-9B` teacher split (`CC-BY-SA-4.0`) |
| **Token Shards & Tokenizer** | [`137N/zlm-tokens-v2`](https://huggingface.co/datasets/137N/zlm-tokens-v2) | `45,429,330,673` contiguous `<u2` (`uint16`) tokens (`36.60B` `train` / `8.78B` `cooldown` / `54.32M` `val`) + `65,536`-vocab Turkish ByteLevel BPE tokenizer (`5.30` UTF-8 bytes/token) |
| **4-Head Corpus Scorer** | [`137N/modernbert-tr-corpus-scorer`](https://huggingface.co/137N/modernbert-tr-corpus-scorer) | Calibrated `ModernBERT-TR` scorer (`Quality` Spearman `0.9371` / MAE `0.1250`, `NSFW` Acc `99.74%` / F1 `95.85%`, `Genre` Acc `93.14%`, `Topic` Acc `91.62%`) |

## End-to-End Pipeline

1. **Stages 0–3 — Rust Cleaning, Dedup, Decontamination & PII Masking (`prep/`):**
   Streams pinned upstream Turkish datasets (`academic-theses`, `finepdfs`, `finewiki`, `tascib`) over rate-limited IPv4 connections through a 64-core Rust CLI (`zlm-prep`): URL/boilerplate/line-dedup/entropy filtering, inline `.mhb` MinHash emission + 256-bucket MapReduce LSH near-deduplication (`132.62M -> 110.34M` docs), 14-benchmark n-gram decontamination (`85,947` dropped), and synthetic PII masking (`email`, `phone`, `TCKN`, `IPv4`).
2. **Stage 4A — Teacher Labeling (`scripts/label_teacher_elephant.py`):**
   Generates calibrated soft probability distributions across `quality` (`0–5`), `nsfw`, `genre` (`10` classes), and `topic` (`15` classes) for a stratified `600K` subset (`560K` train / `20K` val / `20K` test) using `baselabs/elephant-1` (`Qwen3.5-9B`) with shared prefix KV caching.
3. **Stages 4B & 5 — Student Distillation & Full-Corpus Scoring (`scripts/train_student_modernbert.py`, `scripts/score_corpus_modernbert.py`, `scripts/export_student_hf_model.py`):**
   Distills the teacher distributions into `ytu-ce-cosmos/modernbert-tr-base` with LP-FT + LLRD + L-BFGS-B temperature/Platt calibration, then scores all `110.34M` documents with zero-padding `flash_attn_varlen_func`.
4. **Stage 5.5 — Curation (`scripts/curate_corpus_hf.py`):**
   Produces [`137N/zlm-turkish-pretrain`](https://huggingface.co/datasets/137N/zlm-turkish-pretrain) with `default` (`68.65M` curated docs: `quality_score >= 2.50`, `nsfw_prob < 0.25`, `commercial >= 2.80`, excluding `other_unclear`) and `full` (`110.34M` docs combining `curated/` + `filtered_out/`).
5. **Stages 6 & 6.5 — Tokenizer & Contiguous Tokenization (`scripts/train_tokenizer_v2.py`, `scripts/tokenize_corpus_v2.py`):**
   Trains the `65,536`-vocab ByteLevel BPE tokenizer on `7.5 GB` stratified text and encodes all `68.65M` curated documents into `340` `256 MiB` `<u2` `.bin` shards (`45.43B` tokens, split into `train`, `q >= 3.20` `cooldown`, and `val`).
6. **Stage 7 — Decoder Architecture & Iso-FLOP Ablations (`scripts/model_v2.py`, `scripts/run_stage7_ablations.py`):**
   Validates architectural components on a `~126M` proxy over `1.5B` tokens (`5,722` steps, `262K` global batch, `Muon + AdamW`, document-packed `flash_attn_varlen_func`, `EOS->BOS` target masking) before locking the `1.19B` (`L=24, hidden=2048, GQA 16:4, head_dim=128, ReLU², QK-Norm, YaRN 4K->16K`) production run.

## Stage 7 Ablation Results (`126M`, `1.5B` Tokens)

| Variant | Final `val_loss` | `Δ` vs Baseline | Final `val_ppl` | Mode / Throughput |
|---|---:|---:|---:|---|
| **`gated_vr_mtp`** (`G1` + `value_residual` + `mtp_k=1`) | **`3.33289`** | **`-0.02241`** | **`28.019`** | `compile_blocks` (`64.6K tok/s`) |
| `vr_mtp` (`value_residual` + `mtp_k=1`) | `3.33822` | `-0.01708` | `28.169` | `compile_blocks` (`66.1K tok/s`) |
| `nope_3to1` (`3:1` layer-wise NoPE) | `3.34088` | `-0.01442` | `28.244` | `compile_blocks` (`103.3K tok/s`) |
| `canon_conv4` (doc-isolated causal `conv1d k=4`) | `3.34368` | `-0.01162` | `28.323` | `compile_blocks` (`95.0K tok/s`) |
| `value_residual` | `3.34458` | `-0.01072` | `28.349` | Eager `mb=8` (`70.8K tok/s`) |
| `gated_attn` (`G1` iso-parameter) | `3.34947` | `-0.00583` | `28.488` | Eager `mb=8` (`70.3K tok/s`) |
| `baseline` (`ReLU² + QK-Norm + RoPE + Muon`) | `3.35530` | `0.00000` | `28.654` | Eager `mb=8` (`71.4K tok/s`) |

*(Wave 3 confirmation runs `gated_vr_mtp_nope` vs `gated_vr_mtp_nope_canon` in `2x` DDP on A100-80GB to finalize `canon_conv4` inclusion.)*

## Repository Layout

- [`prep/`](prep/): Rust preprocessing, deduplication, benchmark decontamination, and PII masking CLI (`zlm-prep`).
- [`scripts/`](scripts/): Python data streaming, teacher labeling, student training/export, corpus scoring, curation, tokenization, decoder architecture, and ablation runner.
- [`tests/`](tests/): Python unit and regression test suite (`unittest`).
- [`uhem/`](uhem/): SLURM batch templates and environment lockfiles for HPC execution (parameterized with `YOUR_ACCOUNT` and relative `logs/`).
- [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md): Detailed engineering catalog of throughput, memory, I/O, and compiler optimizations across every stage.
- [`Dockerfile`](Dockerfile), [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock): Reproducible Python `3.13` / CUDA runtime environment.

## Quickstart & Verification

```bash
# Install Python dependencies with uv
uv sync

# Run Rust preprocessing unit & integration tests (and build static CLI for end-to-end Python tests)
cargo test --manifest-path prep/Cargo.toml
cargo build --release --target x86_64-unknown-linux-musl --manifest-path prep/Cargo.toml

# Run Python test suite
PYTHONPATH=. uv run python -m unittest discover -s tests -v
```
