# ZLM Engineering Optimizations Reference

This document catalogs every performance, memory, I/O, numerical, and cluster-efficiency optimization implemented across the ZLM data pipeline, Rust preprocessing CLI, neural labeling/distillation/scoring stack, tokenization layout, and PyTorch pretraining engine.

---

## 1. High-Impact Optimizations & Measured Gains

| Subsystem | Key Optimization | Before -> After | Verified Scope & Source |
|---|---|---|---|
| **Stage 0–3 CPU Pipeline** (`584401`, `a100q`) | `800 Mbps` IPv4 token-bucket streaming + 64-core Rust `zlm-prep` + inline `.mhb` emission + 256-bucket MapReduce LSH + fused Stage 3 | `541.4 GB` raw -> `110,338,093` clean docs (`1,104` shards) + `600K` teacher sample in **`04:15:05`**, **`13.12 GB`** peak RAM, `544` core-hours | Full run (`584401`), [`prep/`](prep/), [`scripts/stage0_io.py`](scripts/stage0_io.py) |
| **Stage 4A Teacher Labeling** (`585192` -> `585224`, `4x A100`) | Batched prefix KV-cache sharing + `B=32` + length sorting + hybrid `583`-tok prompt compression + 10K LPT chunk balancing | `9.78 -> 12.03-12.10 docs/s`/GPU (`~48.2 docs/s` total); `600K` docs in `03:46:00` | Full run (`585224`), [`scripts/label_teacher_elephant.py`](scripts/label_teacher_elephant.py) |
| **Stage 4B Student Distillation** (`585224` -> `585810`, `4x A100 DDP`) | Single-rank (`rank 0`) tokenization to `PackedTokenStore` memmap + `use_kernels=False` + Phase-1 memory free + LP-FT LLRD | Peak RAM **`872 GB -> 215.60 GB`** (`~4x` reduction); full 560K/20K/20K DDP + L-BFGS in `01:03:33` | Full run (`585810`), [`scripts/train_student_modernbert.py`](scripts/train_student_modernbert.py) |
| **Stage 5 Corpus Scoring** (`585962` -> `585992`, `4x A100-SXM4-80GB`) | Single-pass zero-padding `PackedMultiHeadModernBert` + direct `flash_attn_varlen_func` + `bf16` weights + selective `torch.compile` + GPU `index_copy_` accumulation + `tok_workers=12` | **`685 -> 1,600-1,668 docs/s`** per GPU (`~6,520 docs/s` total, **`~2.4x` speedup**); full-corpus `110.3M` docs in **`~4.7h`**; `max \|delta_p\| = 0.00748` | Full run (`585992`), [`scripts/score_corpus_modernbert.py`](scripts/score_corpus_modernbert.py) |
| **Stage 6.5 Corpus Tokenization** (`586816` -> `587040`, `core40q`) | `256 MiB` shards + `upload_batch_shards=8` parallel LFS commits + `encode_batch_fast` (`batch=8192`) + vectorized NumPy validation | Chunk time **`~485s -> ~240s`** (**`~2x` speedup**); **`45.43B` tokens (`84.62 GiB`, `340` shards)** in **`03:01:04`**, `10.8 GiB` peak RAM | Full run (`587040`), [`scripts/tokenize_corpus_v2.py`](scripts/tokenize_corpus_v2.py) |
| **HF Dataset Viewer** (`137N/zlm-turkish-pretrain`) | Merged `teacher_sample` + `teacher_labels` (`row_group_size=1000`, `write_page_index=True`) | Max uncompressed row-group scan **`704.5 MB -> 27.14 MB`** (under HF's `300 MB` limit -> live `HTTP 200`) | Verified on HF `datasets-server` |
| **Stage 7 Ablation Engine** (`587323` -> `587653`, `4x A100`) | Block-level `compile_blocks()` + `@torch.compiler.disable` varlen boundary + `mb=16` + `chunk_tokens=8192` + pinned non-blocking H2D + TF32 | Throughput **`+30%` to `+44%`** (`50.3K -> 66.1K tok/s` with `vr+mtp`; up to `103.3K tok/s` on `nope_3to1`) with zero Dynamo recompiles | Completed Wave 2 (`587653`), [`scripts/model_v2.py`](scripts/model_v2.py), [`scripts/run_stage7_ablations.py`](scripts/run_stage7_ablations.py) |

---

## 2. Cluster I/O, Networking & Storage

**Files:** [`scripts/stage0_io.py`](scripts/stage0_io.py), [`uhem/`](uhem/)

1. **`800 Mbps` IPv4 Token-Bucket Downloader (`_TokenBucket`, `_download_hf_batch_rate_limited`)**
   - Compute nodes experience TCP/NIC stalls and drops during uncapped `>1 Gbps` bursts or Xet/IPv6 connections.
   - Uses `httpx.Client` bound to `httpx.HTTPTransport(local_address="0.0.0.0")` (forcing IPv4) and a thread-safe `_TokenBucket` metering every 512 KiB streamed chunk at a global `800 Mbps` ceiling (`max_rate_mbps=800.0`).
   - Downloads atomically to `.<filename>.incomplete`, verifies `Content-Length`, and commits via `os.replace`.
2. **Isolated Timed Subprocess Retries (`_run_timed_download_batches`)**
   - Each batch download executes inside `timeout --kill-after=15s <timeout_s>s` as a fresh subprocess so stuck sockets never hang the pipeline.
   - On failure, `_cleanup_incomplete_downloads` removes partial files and `.lock` artifacts, retries with exponential backoff, and aborts early after 2 consecutive `Network is unreachable` errors rather than wasting node allocation time.
3. **Unified Bounded-Queue Producer-Consumer Streaming (`run_unified_stream_clean`, `stream-clean-all`)**
   - Flattens all four pinned sources (`finewiki`, `academic-theses`, `finepdfs`, `tascib`) into a single continuous job stream with `prefetch_depth=3`.
   - Eliminates cross-source barrier stalls while keeping local raw disk footprint bounded: each mini-batch is cleaned by `zlm-prep clean` and deleted immediately (`shutil.rmtree(batch_raw)` / `shutil.rmtree(batch_cache)`).
4. **Resumable Batched LFS Uploads (`upload_directory_resumable`)**
   - Diffs local files against `api.list_repo_files(...)` so interrupted uploads never re-upload completed shards.
   - Stages binaries in parallel via `api.preupload_lfs_files(..., num_threads=workers)` and commits atomically in 50-file batches (`api.create_commit`).
5. **HPC Scratch, Quota & Offline Hardening (`uhem/*.sbatch`)**
   - Automatically selects `/YEREL/${USER}_${SLURM_JOB_ID}` on local-NVMe nodes or `/dev/shm/${USER}_${SLURM_JOB_ID}` on diskless multi-GPU nodes, avoiding home directory quotas and never referencing `/tmp`.
   - Forces `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` inside `torchrun` compute steps and registers `trap 'rm -rf "${WORKDIR}"' EXIT`.
6. **HF Dataset Viewer Row-Group Sizing**
   - HF `datasets-server` enforces a `300 MB` uncompressed scan limit per request. Writing merged `teacher_sample` + `teacher_labels` Parquet shards with `row_group_size=1000` and `write_page_index=True` reduced the maximum row-group scan size from `704.5 MB` to `27.14 MB`, restoring `HTTP 200` preview responses.

---

## 3. Rust CPU Pipeline (`prep/` — `zlm-prep`, Stages 1–3)

**Files:** [`prep/Cargo.toml`](prep/Cargo.toml), [`prep/src/main.rs`](prep/src/main.rs), [`prep/src/io.rs`](prep/src/io.rs), [`prep/src/text.rs`](prep/src/text.rs), [`prep/src/dedup.rs`](prep/src/dedup.rs), [`prep/src/decontam.rs`](prep/src/decontam.rs), [`prep/src/pii.rs`](prep/src/pii.rs)

1. **Release Optimization & Lock-Free Allocator**
   - Built with `lto = "thin"` and `codegen-units = 1` in `prep/Cargo.toml`, and `#[global_allocator] static GLOBAL: mimalloc::MiMalloc` in `prep/src/main.rs` to eliminate glibc `malloc` arena contention across 64 Rayon threads.
2. **Row-Group Work Splitting & Arrow Column Projection (`prep/src/io.rs`)**
   - `expand_clean_work_units` splits Parquet files into individual row-group tasks (`CleanWorkUnit::ParquetRowGroup`), saturating all 64 CPU threads even on single-file datasets such as `tezler.parquet`.
   - `read_parquet_records_inner` and Stage 2 metadata/text scans apply `ProjectionMask::roots(...)` to decode only needed columns (`batch_size=8192` in Stage 1, `16_384` for Stage 2 metadata); JSONL ingestion uses a `1 MiB` `BufReader`.
3. **Single-Pass Turkish Normalization & Lowercasing Reuse (`prep/src/text.rs`, `prep/src/main.rs`)**
   - `filter_document_and_lower` runs Turkish-aware lowercasing (`tr_lower`: `I -> ı`, `İ -> i`) once per kept document and returns the lowered `String`, which `run_clean` reuses for duplicate-line filtering, XXH3-64 5-gram filtering, `normalized_text_hash_lowered`, and `MinHashHasher::band_hashes_lowered`.
4. **Static Automata & Zero-Copy PII Fast Path (`prep/src/text.rs`, `prep/src/pii.rs`)**
   - Boilerplate filtering compiles a static `OnceLock<AhoCorasick>` automaton gated to short lines (`<= 20` whitespace words); mojibake and HTML regexes are also `OnceLock`-cached.
   - `mask_pii` uses `Cow<'a, str>` with cheap character pre-checks (`cur.contains('@')` before email regex, `cur.contains('.')` before IPv4 regex) and exact validation (`is_valid_tckn` checksum, `is_valid_ipv4` octet parse, `has_digit_boundaries`), incurring zero heap allocations on clean documents.
5. **Decoupled Bounded-Channel Parquet Writer (`mpsc::sync_channel(64)`)**
   - 64 Rayon worker threads push `2,048`-doc batches (`CleanBatch`) into a bounded channel drained by a dedicated writer thread running `ParquetShardWriter` (`ZSTD` level 3, `max_row_group_size=32_768`, `16_384`-row Arrow `RecordBatch` flushes).
6. **Inline `.mhb` MinHash Sidecar Emission (`prep/src/dedup.rs`)**
   - Stage 1 (`--emit-minhash`) computes `14 x 8 = 112` MinHash permutations over 5-word shingles using XXH3-64 and branchless Mersenne-61 (`MERSENNE_61 = (1 << 61) - 1`) bitshift modular reduction (`mod_mersenne61`), writing `112 bytes/doc` into compact `.mhb` sidecars (`ZLMMHB01` header) concurrently with Parquet output.
   - Stage 2 validates and streams `.mhb` directly (`read_mhb_header`), avoiding Parquet text decompression and 5-gram re-shingling across >110M documents.
7. **Exact-First + 256-Bucket Out-of-Core MapReduce LSH + Fused Stage 3 (`prep/src/dedup.rs`, `prep/src/decontam.rs`)**
   - Scans only `doc_id`, `source`, `char_len`, `text_hash` into compact `DocMeta` structs (`u32` local IDs, `u16` interned source indices).
   - Resolves exact duplicates first (preferring `finewiki > academic-theses > finepdfs > tascib`, longest `char_len`, lowest `doc_id`) and skips MinHash LSH emission for dropped documents (`!alive[local_id]`).
   - Threads buffer `12`-byte `(band_hash, local_id)` pairs locally (`16 KiB` initial, flushed at `64 KiB`) before locking one of 256 NVMe bucket files (`lsh-bucket-XXXX.bin`).
   - Bucket reduction reads each bucket, immediately `fs::remove_file`s it, runs `sort_unstable()`, emits linear `O(k)` star edges `(first_id, entries[j].1)` instead of `O(k^2)` cliques, and merges clusters via a path-compressed `DisjointSet` tracking `best[root]`.
   - Fused Stage 3 reads surviving shards once (skipping dead shards and `!alive` rows) and applies `DecontamIndex` (`HashSet<u64>` 13-grams + 6..12-gram short eval texts) and deterministic `ChaCha8Rng` synthetic PII masking without a Stage 2 -> Stage 3 Parquet round-trip.

---

## 4. Stage 4A Teacher Labeling Inference (`baselabs/elephant-1` / `Qwen3.5-9B`)

**Files:** [`scripts/label_teacher_elephant.py`](scripts/label_teacher_elephant.py), [`scripts/label_common.py`](scripts/label_common.py), [`scripts/bench_elephant_teacher.py`](scripts/bench_elephant_teacher.py)

1. **Batched Left-Padded Prefill + Shared Prefix KV-Cache (`BatchedDecisionRunner`)**
   - Computes the `<= 512`-token head+middle+tail document excerpt prefix once (`batch_size=32`, `allow_tf32=True`, `logits_to_keep=1` skipping full-vocabulary logit projections on non-final tokens) with OneJev non-causal `block_sequence_ids` (`build_left_padded_block_ids`).
   - Reuses `base_cache = pref_out.past_key_values` across all 4 questions (`copy.deepcopy` for `q_idx < 3`, consumed directly on `q_idx == 3`), avoiding 4x redundant 9B prefix forward passes. Verified against `engine.decide()` (`max |delta_p| <= 0.01475`).
2. **Length-Sorted Micro-Batching & Fast Prompt Splitting**
   - Pre-renders fixed question suffixes and GPU slot IDs once in `__init__`, asserts `fast_probe == probe_prefix` against `engine._split`, and length-sorts documents (`order = sorted(range(n), key=lengths.__getitem__)`) inside each chunk to minimize left-padding waste.
3. **Benchmark-Guided Hybrid Prompt Compression (`585192`)**
   - Microbenchmarking (`scripts/bench_elephant_teacher.py`) showed compact prompts yielded `+33%` throughput with `nsfw@0.3 = 100%`, `genre top-1 = 97.1%`, `topic top-1 = 93.0%` agreement, while `quality` had a `+0.18` mean shift (`r = 0.956`).
   - Production kept the original `179`-token `quality` rubric and compacted `nsfw`, `genre`, and `topic` (`831 -> 583` suffix tokens), raising sustained throughput from `9.78` to `12.03-12.10 docs/s` per GPU (`+23%`).
4. **10K LPT Load Balancing & Atomic Persistent Checkpointing (`plan_balanced_chunks`)**
   - Splits `560K/20K/20K` shards into `<= 10,000`-row chunks and uses Longest-Processing-Time-First greedy bin packing across 4 GPUs (`150,000` docs/GPU), writing `.parquet.partial` -> `.parquet` checkpoints cleanly.
5. **Measured Anti-Optimizations Avoided (`585192`)**
   - Rejected `batch_size=64` (padding expansion outweighed batching gains on 9B) and rejected `torch.compile` on `elephant-1` (`AttributeError: module 'torch.compiler' has no attribute 'is_exporting'` under `torch 2.6 + transformers 5.26`).

---

## 5. Stage 4B Student Distillation (`ytu-ce-cosmos/modernbert-tr-base`)

**Files:** [`scripts/train_student_modernbert.py`](scripts/train_student_modernbert.py), [`scripts/label_common.py`](scripts/label_common.py), [`uhem/stage4b_gpu_train.sbatch`](uhem/stage4b_gpu_train.sbatch)

1. **Single-Rank Memmap `PackedTokenStore`**
   - Rank 0 tokenizes the 560K train split once (`ProcessPoolExecutor`), writes contiguous `int32` tokens (`_tokens.npy`) + `int64` offsets (`_offsets.npy`), releases Python objects (`gc.collect()`), and barrier-syncs DDP ranks to attach read-only via `np.load(..., mmap_mode="r")`.
   - Reduced peak host RAM on 4x A100 from `872 GB` (near OOM) to `215.60 GB`.
2. **Offline Kernel Bypass (`use_kernels=False`)**
   - Passing `use_kernels=False` and calling `backbone.set_use_kernels(False)` avoids runtime download checks for `kernels-community/rotary` in offline compute jobs.
3. **Noisy Length-Bucketed 8-Aligned Collating & DDP `no_sync()`**
   - `_make_length_batches` adds `[-16, +16]` uniform jitter before sorting and shuffles batches per epoch; `_collate_batch` pads only to multiples of `8` (`min(max_tokens, ((max_len + 7) // 8) * 8)`).
   - Uses `BF16` autocast + `flash_attention_2`, skips cross-GPU AllReduce on gradient-accumulation microsteps via `train_model.no_sync()`, and explicitly `del`s the frozen-backbone DDP wrapper/optimizer before Phase-2 LLRD `0.95` unfreezing.

---

## 6. Stage 5 Corpus Scoring (`110.3M` Docs — `2.4x` Speedup)

**Files:** [`scripts/score_corpus_modernbert.py`](scripts/score_corpus_modernbert.py), [`scripts/label_common.py`](scripts/label_common.py), [`uhem/stage5_gpu_score.sbatch`](uhem/stage5_gpu_score.sbatch)

1. **3-Lane Streaming Pipeline (`run_streaming_corpus_score`, `serve_chunk_dirs`)**
   - **Lane 1:** `800 Mbps` IPv4 chunked downloads (`chunk_files=50`, `prefetch_depth=2`) diffed against existing `scores/` files on HF for automatic resume.
   - **Lane 2:** 4 persistent GPU worker processes stay warm (model loaded and compiled once) and poll `chunk_XXXXX/READY` without per-chunk startup or compilation overhead.
   - **Lane 3:** Async HF LFS upload of completed score chunks overlapped with scoring of the next chunk, while deleting consumed raw/cache chunks immediately inside `/dev/shm`.
2. **Zero-Padding `PackedMultiHeadModernBert` + Direct `flash_attn_varlen_func`**
   - Standard `transformers` `ModernBertModel` with `flash_attention_2` unpads and re-pads with blocking `.max().item()` host syncs inside every layer.
   - `PackedMultiHeadModernBert` flattens entire token-budget batches (`token_budget=131_072`, `max_batch_docs=2_048`) once on CPU into packed 1D `[total_tokens]` tensors (`build_packed_token_batches`, `_collate_packed`) and calls `flash_attn_varlen_func` directly per layer with exact `(sliding_window, sliding_window)` or `(-1, -1)` windows and precomputed FP32 RoPE tables.
3. **Selective Sub-Op `torch.compile(dynamic=True)`**
   - Compiles only pure-PyTorch `_apply_packed_rope` and each `layer.mlp` (`TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1`), eliminating graph breaks around `flash_attn_varlen_func`.
4. **Native `bf16` Weights + GPU-Side Accumulation + Async CPU Prefetch**
   - `load_student_model` casts model weights directly to `torch.bfloat16` on CUDA.
   - Mean pooling uses exact FP32 `pooled.index_add_(0, seq_idx, hidden.float())`; calibrated probabilities stay on GPU via `q_out.index_copy_(0, row_idx, qp)` so each 100K-doc shard incurs 1 `.cpu().numpy()` sync instead of thousands.
   - Overlaps next-shard Parquet loading + `12`-worker BPE tokenization (`prefetch_exec`, with redundant per-token `int()` list comprehension removed in `encode_modernbert_excerpts_batch`) and next-batch pinned-memory collation (`collate_exec`) behind GPU execution.
   - Startup `verify_packed_parity` confirmed `max |delta_p| = 0.00748` (`tol=0.015`), boosting throughput from `685` to `1,600-1,668 docs/s` per GPU (`~2.4x`).
5. **Compact Option 3A Sidecar Format (`SCORE_SCHEMA`)**
   - Stores probability distributions as `float16` fixed-size lists and argmax class IDs as `uint8` in Zstd-3 Parquet sidecars, avoiding duplicating raw document text.

---

## 7. Stages 6 & 6.5 Tokenizer & Contiguous Tokenization

**Files:** [`scripts/train_tokenizer_v2.py`](scripts/train_tokenizer_v2.py), [`scripts/tokenize_corpus_v2.py`](scripts/tokenize_corpus_v2.py), [`scripts/training_data.py`](scripts/training_data.py)

1. **Score-Sidecar Pre-Scan Shard Pruning (`scan_scores_by_shard`, `select_shards_for_budget`)**
   - Scans only lightweight Stage 5 `scores/*.parquet` sidecars to estimate qualifying bytes per source/shard and deterministically downloads only the minimal clean shards (`oversample_factor=2.0`) required to fill the `7.5 GB` train / `100 MB` validation budget.
2. **Batched `256 MiB` Shard Tokenization & Parallel LFS Commits (`tokenize_corpus_v2.py`)**
   - Switched from `1 GiB` single-file LFS uploads (`4.5–10 MiB/s`) to rolling `256 MiB` `<u2` shards committed in `upload_batch_shards=8` batches (`upload_workers=4`, `15–45 MiB/s`), combined with `encode_batch_fast` (`batch_size=8192`) and vectorized NumPy token-ID range checks (`~2x` speedup: `45.43B` tokens across `340` shards in `03:01:04`).
3. **Exact `65,536` `uint16` Vocabulary & `TokenBlocks` / `EpochShuffle`**
   - Fits `65,536` entries (including the 64-slot reserved control block `0..63`) losslessly in little-endian `uint16` (`<u2`) shards.
   - `TokenBlocks` memory-maps shards via `np.memmap(..., mode="r")` and slices cross-file `sequence_length + 1` input/target pairs without tokenization or shuffling overhead; `EpochShuffle` maintains a `uint`-index `PCG64(137)` permutation across epochs.

---

## 8. Stage 7 Decoder & Iso-FLOP Ablation Engine (`model_v2.py`, `run_stage7_ablations.py`)

**Files:** [`scripts/model_v2.py`](scripts/model_v2.py), [`scripts/run_stage7_ablations.py`](scripts/run_stage7_ablations.py)

1. **Graph-Break-Free Block Compilation Over Varlen Document Packing (`compile_blocks`)**
   - `compute_doc_packing` derives per-document `doc_ids`, reset `position_ids`, and `cu_seqlens` once per micro-batch; `_VarlenContext` wraps variable-length `cu_seqlens` and `_flash_varlen_attention` carries `@torch.compiler.disable` so `torch.compile()` compiles every `DecoderBlockV2` without recompiling when packed document counts vary across batches.
2. **Checkpointed Chunked Cross-Entropy (`chunked_cross_entropy`)**
   - Projects `[B*T, hidden] -> [B*T, 65_536]` in bounded `chunk_tokens=8192` slices wrapped in `checkpoint(..., use_reentrant=False)`, avoiding full `[B*T, V]` BF16/FP32 logit materialization and verifying gradient parity within `< 1e-6`.
3. **Document-Isolated Causal Canon Conv1d (`CanonConv1d`)**
   - Evaluates causal depthwise 1D residual convolutions without crossing packed document boundaries via vectorized `(doc_ids[:, lag:] == doc_ids[:, :-lag])` masking and pure out-of-place concatenation compatible with `torch.compile` and autograd.
4. **Bit-Exact Pure-PyTorch `MuonOptimizer`**
   - Implements decoupled Newton-Schulz orthogonalization (`5` quintic steps) matching PyTorch's native `torch.optim.Muon` (`max_diff = 0.000e+00`) so `torch 2.6+cu124` cluster runtimes run identical Muon + AdamW optimization without upgrading PyTorch or breaking `flash_attn` ABI compatibility.
5. **Throughput Tuning (`587323 -> 587653`)**
   - Combining `compile_blocks()`, `micro_batch_blocks=16` (halving `grad_accum` from `8` to `4`), `chunk_tokens=8192`, TF32 matmuls, and pinned `non_blocking=True` H2D transfers boosted `126M` ablation throughput by **`+30%` to `+44%`** (`50.3K -> 66.1K tok/s` for `vr+mtp`, and `103.3K tok/s` for `nope_3to1`).
