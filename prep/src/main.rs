use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Instant;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use xxhash_rust::xxh3::xxh3_64;

use zlm_prep::decontam::DecontamIndex;
use zlm_prep::dedup::{run_dedup_against, run_finalize, MinHashHasher, NUM_BANDS};
use zlm_prep::io::{
    expand_clean_work_units, expand_input_files, read_jsonl_records,
    read_parquet_row_group_records, CleanWorkUnit, Document, ParquetShardWriter,
};
use zlm_prep::report::{write_clean_report, write_dedup_report, CleanReport};
use zlm_prep::text::{
    default_min_words_for_source, filter_document_and_lower, normalize_text,
    normalized_text_hash_lowered, DropReason,
};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(name = "zlm-prep", version, about = "ZLM Turkish corpus preprocessing CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Stage 1: Normalize cased text, apply heuristic filters, and write Zstd Parquet shards.
    Clean {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        #[arg(long, required = true)]
        source: String,
        #[arg(long, required = true)]
        output: PathBuf,
        #[arg(long, default_value = "text")]
        text_col: String,
        #[arg(long)]
        id_col: Option<String>,
        #[arg(long)]
        min_words: Option<usize>,
        #[arg(long, default_value_t = 100_000)]
        shard_rows: usize,
        #[arg(long)]
        emit_minhash: bool,
        #[arg(long, default_value_t = 137)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        id_offset: u64,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Stage 2 (+ optional fused Stage 3): Exact + MinHash LSH dedup, optional decontam and PII masking.
    Dedup {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        /// Clean Parquet inputs kept as read-only deduplication references.
        #[arg(long, num_args = 1..)]
        reference: Vec<PathBuf>,
        #[arg(long, required = true)]
        output: PathBuf,
        #[arg(long, required = true)]
        work_dir: PathBuf,
        #[arg(long, default_value_t = 256)]
        buckets: usize,
        #[arg(long, default_value_t = 137)]
        seed: u64,
        #[arg(long, default_value_t = 100_000)]
        shard_rows: usize,
        #[arg(long)]
        benchmarks: Option<PathBuf>,
        #[arg(long)]
        mask_pii: bool,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Stage 3 standalone: 13-gram benchmark decontamination and synthetic PII masking.
    Finalize {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        #[arg(long, required = true)]
        output: PathBuf,
        #[arg(long)]
        benchmarks: Option<PathBuf>,
        #[arg(long)]
        mask_pii: bool,
        #[arg(long, default_value_t = 137)]
        seed: u64,
        #[arg(long, default_value_t = 100_000)]
        shard_rows: usize,
        #[arg(long)]
        threads: Option<usize>,
    },
}

fn configure_threads(threads: Option<usize>) -> Result<()> {
    if let Some(n) = threads {
        if n == 0 {
            bail!("--threads must be positive");
        }
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global()?;
    }
    Ok(())
}

fn ensure_clean_output_dir(output: &std::path::Path) -> Result<()> {
    if output.exists() && std::fs::read_dir(output)?.next().is_some() {
        bail!("output directory already exists and is non-empty: {}", output.display());
    }
    Ok(())
}

struct CleanBatch {
    docs: Vec<Document>,
    bands: Option<Vec<[u64; NUM_BANDS]>>,
}

fn run_clean(
    inputs: Vec<PathBuf>,
    source: String,
    output: PathBuf,
    text_col: String,
    id_col: Option<String>,
    min_words_opt: Option<usize>,
    shard_rows: usize,
    emit_minhash: bool,
    seed: u64,
    id_offset: u64,
) -> Result<()> {
    ensure_clean_output_dir(&output)?;
    let started = Instant::now();
    let min_words = min_words_opt.unwrap_or_else(|| default_min_words_for_source(&source));
    let files = expand_input_files(&inputs, &["jsonl", "json", "parquet"])?;
    let work_units = expand_clean_work_units(&files)?;

    let source_prefix = (xxh3_64(source.as_bytes()) & 0xFFFF) << 48;
    let next_seq = AtomicU64::new(id_offset);
    let input_rows = AtomicU64::new(0);
    let kept_rows = AtomicU64::new(0);
    let boilerplate_removed = AtomicU64::new(0);
    let kept_bytes = AtomicU64::new(0);
    let kept_words = AtomicU64::new(0);

    let drop_map: Mutex<BTreeMap<String, u64>> = Mutex::new(
        DropReason::ALL
            .iter()
            .map(|r| (r.as_str().to_string(), 0u64))
            .collect(),
    );

    let minhasher = emit_minhash.then(|| MinHashHasher::new(seed));
    let writer = ParquetShardWriter::new_with_minhash(&output, shard_rows, emit_minhash.then_some(seed))?;
    let (tx, rx) = mpsc::sync_channel::<CleanBatch>(64);

    let shards = std::thread::scope(|scope| -> Result<Vec<zlm_prep::io::ShardInfo>> {
        let writer_handle = scope.spawn(move || -> Result<Vec<zlm_prep::io::ShardInfo>> {
            let mut w = writer;
            for batch in rx {
                w.write_docs_with_bands(&batch.docs, batch.bands.as_deref())?;
            }
            w.finish()
        });

        work_units.par_iter().try_for_each(|unit| -> Result<()> {
            let mut batch_docs = Vec::with_capacity(2048);
            let mut batch_bands = emit_minhash.then(|| Vec::with_capacity(2048));
            let mut local_drops: [u64; 12] = [0; 12];
            let mut local_bp = 0u64;
            let mut local_in = 0u64;
            let mut local_kept = 0u64;
            let mut local_bytes = 0u64;
            let mut local_words = 0u64;

            let mut handle_record = |source_doc_id: String, raw_text: String| -> Result<()> {
                local_in += 1;
                let (norm, bp) = normalize_text(&raw_text);
                local_bp += bp as u64;
                match filter_document_and_lower(&norm, min_words) {
                    Ok(lowered) => {
                        let seq = next_seq.fetch_add(1, Ordering::Relaxed);
                        let doc_id = source_prefix | (seq & ((1u64 << 48) - 1));
                        let utf8_len = norm.len() as u64;
                        let char_len = norm.chars().count() as u32;
                        let word_len = norm.split_whitespace().count() as u32;
                        let text_hash = normalized_text_hash_lowered(&lowered);

                        if let (Some(hasher), Some(bands_vec)) = (&minhasher, &mut batch_bands) {
                            bands_vec.push(hasher.band_hashes_lowered(&lowered));
                        }

                        local_kept += 1;
                        local_bytes += utf8_len;
                        local_words += word_len as u64;

                        batch_docs.push(Document {
                            doc_id,
                            source: source.clone(),
                            source_doc_id,
                            text: norm,
                            char_len,
                            word_len,
                            text_hash,
                        });
                        if batch_docs.len() >= 2048 {
                            let send_docs = std::mem::take(&mut batch_docs);
                            let send_bands = batch_bands.as_mut().map(std::mem::take);
                            tx.send(CleanBatch {
                                docs: send_docs,
                                bands: send_bands,
                            })
                            .map_err(|e| anyhow::anyhow!("writer channel closed: {e}"))?;
                        }
                    }
                    Err(reason) => {
                        let idx = DropReason::ALL
                            .iter()
                            .position(|r| *r == reason)
                            .expect("known reason");
                        local_drops[idx] += 1;
                    }
                }
                Ok(())
            };

            match unit {
                CleanWorkUnit::Jsonl(path) => {
                    read_jsonl_records(path, &text_col, id_col.as_deref(), &mut handle_record)?;
                }
                CleanWorkUnit::ParquetRowGroup {
                    path,
                    row_group,
                    row_offset,
                } => {
                    read_parquet_row_group_records(
                        path,
                        *row_group,
                        *row_offset,
                        &text_col,
                        id_col.as_deref(),
                        &mut handle_record,
                    )?;
                }
            }

            if !batch_docs.is_empty() {
                tx.send(CleanBatch {
                    docs: batch_docs,
                    bands: batch_bands,
                })
                .map_err(|e| anyhow::anyhow!("writer channel closed: {e}"))?;
            }

            input_rows.fetch_add(local_in, Ordering::Relaxed);
            kept_rows.fetch_add(local_kept, Ordering::Relaxed);
            boilerplate_removed.fetch_add(local_bp, Ordering::Relaxed);
            kept_bytes.fetch_add(local_bytes, Ordering::Relaxed);
            kept_words.fetch_add(local_words, Ordering::Relaxed);
            let mut guard = drop_map.lock().expect("drop mutex");
            for (idx, reason) in DropReason::ALL.iter().enumerate() {
                *guard.get_mut(reason.as_str()).expect("reason key") += local_drops[idx];
            }
            Ok(())
        })?;

        drop(tx);
        writer_handle
            .join()
            .map_err(|_| anyhow::anyhow!("parquet writer thread panicked"))?
    })?;

    let in_total = input_rows.load(Ordering::Relaxed);
    let kept_total = kept_rows.load(Ordering::Relaxed);
    let report = CleanReport {
        stage: "Stage 1 (Normalize & Heuristic Clean)".to_string(),
        source,
        min_words,
        input_files: files.len(),
        input_rows: in_total,
        kept_rows: kept_total,
        dropped_rows: in_total.saturating_sub(kept_total),
        boilerplate_lines_removed: boilerplate_removed.load(Ordering::Relaxed),
        kept_utf8_bytes: kept_bytes.load(Ordering::Relaxed),
        kept_words: kept_words.load(Ordering::Relaxed),
        drop_reasons: drop_map.into_inner().expect("drop mutex"),
        shards,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    };
    write_clean_report(&output, &report)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Clean {
            input,
            source,
            output,
            text_col,
            id_col,
            min_words,
            shard_rows,
            emit_minhash,
            seed,
            id_offset,
            threads,
        } => {
            configure_threads(threads)?;
            run_clean(
                input,
                source,
                output,
                text_col,
                id_col,
                min_words,
                shard_rows,
                emit_minhash,
                seed,
                id_offset,
            )?;
        }
        Commands::Dedup {
            input,
            reference,
            output,
            work_dir,
            buckets,
            seed,
            shard_rows,
            benchmarks,
            mask_pii,
            threads,
        } => {
            configure_threads(threads)?;
            ensure_clean_output_dir(&output)?;
            let decontam = match benchmarks {
                Some(dir) => Some(DecontamIndex::from_dir(&dir)?),
                None => None,
            };
            let report = run_dedup_against(
                &input,
                &reference,
                &output,
                &work_dir,
                buckets,
                seed,
                shard_rows,
                decontam.as_ref(),
                mask_pii,
            )?;
            write_dedup_report(&output, "stage2-report", &report)?;
            println!("{}", serde_json::to_string(&report)?);
        }
        Commands::Finalize {
            input,
            output,
            benchmarks,
            mask_pii,
            seed,
            shard_rows,
            threads,
        } => {
            configure_threads(threads)?;
            ensure_clean_output_dir(&output)?;
            let decontam = match benchmarks {
                Some(dir) => Some(DecontamIndex::from_dir(&dir)?),
                None => None,
            };
            let report = run_finalize(
                &input,
                &output,
                seed,
                shard_rows,
                decontam.as_ref(),
                mask_pii,
            )?;
            write_dedup_report(&output, "stage3-report", &report)?;
            println!("{}", serde_json::to_string(&report)?);
        }
    }
    Ok(())
}
