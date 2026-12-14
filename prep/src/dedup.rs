use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use arrow::array::{Array, UInt32Array, UInt64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use xxhash_rust::xxh3::Xxh3;

use crate::decontam::DecontamIndex;
use crate::io::{expand_input_files, extract_str, Document, ParquetShardWriter};
use crate::pii::{mask_pii, PiiStats};
use crate::report::{DedupAndFinalizeReport, MinHashParams, SourceCount};
use crate::text::{normalized_text_hash, tr_lower};

pub const NUM_BANDS: usize = 14;
pub const ROWS_PER_BAND: usize = 8;
pub const NUM_PERMS: usize = NUM_BANDS * ROWS_PER_BAND;
pub const SHINGLE_WORDS: usize = 5;
pub const MERSENNE_61: u64 = (1u64 << 61) - 1;
pub const MHB_MAGIC: &[u8; 8] = b"ZLMMHB01";
pub const MHB_HEADER_BYTES: usize = 24;
pub const MHB_RECORD_BYTES: usize = NUM_BANDS * 8;

#[inline]
pub fn mod_mersenne61(v: u128) -> u64 {
    let m = MERSENNE_61 as u128;
    let s1 = (v & m) + (v >> 61);
    let s2 = (s1 & m) + (s1 >> 61);
    let mut res = ((s2 & m) + (s2 >> 61)) as u64;
    if res >= MERSENNE_61 {
        res -= MERSENNE_61;
    }
    res
}

pub fn mhb_path_for_parquet(parquet_path: &Path) -> PathBuf {
    let mut os = parquet_path.as_os_str().to_os_string();
    os.push(".mhb");
    PathBuf::from(os)
}

pub fn read_mhb_header(path: &Path) -> Result<(u64, u64)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hdr = [0u8; MHB_HEADER_BYTES];
    file.read_exact(&mut hdr)?;
    if &hdr[0..8] != MHB_MAGIC {
        bail!("invalid .mhb magic in {}", path.display());
    }
    let seed = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    let rows = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    Ok((seed, rows))
}

#[derive(Debug, Clone)]
struct DocMeta {
    doc_id: u64,
    text_hash: u64,
    char_len: u32,
    priority: u8,
    source_idx: u16,
}

pub fn source_priority(source: &str) -> u8 {
    match source {
        "finewiki" => 0,
        "academic-theses" => 1,
        "finepdfs" => 2,
        "tascib" => 3,
        _ => 4,
    }
}

fn is_better(a: &DocMeta, b: &DocMeta) -> bool {
    (a.priority, Reverse(a.char_len), a.doc_id) < (b.priority, Reverse(b.char_len), b.doc_id)
}

pub struct MinHashHasher {
    a: [u64; NUM_PERMS],
    b: [u64; NUM_PERMS],
}

impl MinHashHasher {
    pub fn new(seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut a = [0u64; NUM_PERMS];
        let mut b = [0u64; NUM_PERMS];
        for i in 0..NUM_PERMS {
            let raw_a = rng.gen_range(1..MERSENNE_61);
            a[i] = raw_a | 1;
            b[i] = rng.gen_range(0..MERSENNE_61);
        }
        Self { a, b }
    }

    pub fn band_hashes(&self, text: &str) -> [u64; NUM_BANDS] {
        self.band_hashes_lowered(&tr_lower(text))
    }

    pub fn band_hashes_lowered(&self, lowered: &str) -> [u64; NUM_BANDS] {
        let words: Vec<&str> = lowered.split_whitespace().collect();
        let mut sig = [u64::MAX; NUM_PERMS];

        if words.len() >= SHINGLE_WORDS {
            for win in words.windows(SHINGLE_WORDS) {
                let mut h = Xxh3::new();
                for (idx, w) in win.iter().enumerate() {
                    if idx > 0 {
                        h.update(b"\x1f");
                    }
                    h.update(w.as_bytes());
                }
                let x = mod_mersenne61(h.digest() as u128) as u128;
                for i in 0..NUM_PERMS {
                    let val = mod_mersenne61((self.a[i] as u128) * x + (self.b[i] as u128));
                    if val < sig[i] {
                        sig[i] = val;
                    }
                }
            }
        } else {
            let mut h = Xxh3::new();
            h.update(lowered.as_bytes());
            let x = mod_mersenne61(h.digest() as u128) as u128;
            for i in 0..NUM_PERMS {
                sig[i] = mod_mersenne61((self.a[i] as u128) * x + (self.b[i] as u128));
            }
        }

        let mut bands = [0u64; NUM_BANDS];
        for band_idx in 0..NUM_BANDS {
            let mut h = Xxh3::new();
            h.update(&[band_idx as u8]);
            for row in 0..ROWS_PER_BAND {
                h.update(&sig[band_idx * ROWS_PER_BAND + row].to_le_bytes());
            }
            bands[band_idx] = h.digest();
        }
        bands
    }
}

struct DisjointSet {
    parent: Vec<u32>,
    best: Vec<u32>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        let ids: Vec<u32> = (0..n as u32).collect();
        Self {
            parent: ids.clone(),
            best: ids,
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[x as usize] != root {
            let next = self.parent[x as usize];
            self.parent[x as usize] = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32, docs: &[DocMeta]) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let best_a = self.best[ra as usize];
        let best_b = self.best[rb as usize];
        let winner = if is_better(&docs[best_a as usize], &docs[best_b as usize]) {
            best_a
        } else {
            best_b
        };
        if ra < rb {
            self.parent[rb as usize] = ra;
            self.best[ra as usize] = winner;
        } else {
            self.parent[ra as usize] = rb;
            self.best[rb as usize] = winner;
        }
    }
}

fn mark_reference_matches(
    files: &[PathBuf],
    file_ranges: &[(usize, usize)],
    docs: &[DocMeta],
    alive: &[bool],
    references: &[PathBuf],
    hasher: &MinHashHasher,
    seed: u64,
    mask_pii_flag: bool,
) -> Result<(Vec<bool>, Vec<bool>)> {
    let fingerprints: Vec<Vec<_>> = files
        .par_iter()
        .zip(file_ranges)
        .map(|(path, &(start, end))| -> Result<_> {
            let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
            let text_index = builder.schema().index_of("text")?;
            let mask =
                parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), [text_index]);
            let reader = builder.with_projection(mask).with_batch_size(4096).build()?;
            let mut out = Vec::with_capacity(end - start);
            for batch in reader {
                let batch = batch?;
                for row in 0..batch.num_rows() {
                    let idx = start + out.len();
                    if !alive[idx] {
                        out.push(None);
                        continue;
                    }
                    let text = extract_str(batch.column(0).as_ref(), row).context("missing text")?;
                    let masked;
                    let (text, hash) = if mask_pii_flag {
                        masked = mask_pii(text, seed, docs[idx].doc_id).0;
                        (masked.as_str(), normalized_text_hash(&masked))
                    } else {
                        (text, docs[idx].text_hash)
                    };
                    out.push(Some((hash, hasher.band_hashes(text))));
                }
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;

    // Retain only candidate keys. The reference corpus is streamed through once.
    let mut hashes = HashMap::new();
    let mut bands = HashMap::new();
    for (hash, signature) in fingerprints.iter().flatten().flatten() {
        hashes.entry(*hash).or_insert_with(|| AtomicBool::new(false));
        for band in signature {
            bands.entry(*band).or_insert_with(|| AtomicBool::new(false));
        }
    }
    if hashes.is_empty() {
        return Ok((vec![false; docs.len()], vec![false; docs.len()]));
    }
    references.par_iter().try_for_each(|path| -> Result<()> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
        let schema = builder.schema();
        let columns = [schema.index_of("text_hash")?, schema.index_of("text")?];
        let mask = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), columns);
        let reader = builder.with_projection(mask).with_batch_size(4096).build()?;
        for batch in reader {
            let batch = batch?;
            let hashes_column = batch
                .column_by_name("text_hash")
                .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
                .context("reference text_hash must be UInt64")?;
            let texts = batch.column_by_name("text").context("missing reference text")?;
            for row in 0..batch.num_rows() {
                if let Some(hit) = hashes.get(&hashes_column.value(row)) {
                    hit.store(true, Ordering::Relaxed);
                }
                let text = extract_str(texts.as_ref(), row).context("missing reference text")?;
                for band in hasher.band_hashes(text) {
                    if let Some(hit) = bands.get(&band) {
                        hit.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
        Ok(())
    })?;

    Ok(fingerprints
        .into_iter()
        .flatten()
        .map(|row| {
            row.map_or((false, false), |(hash, signature)| {
                let exact = hashes[&hash].load(Ordering::Relaxed);
                let near = signature
                    .iter()
                    .any(|band| bands[band].load(Ordering::Relaxed));
                (exact, near)
            })
        })
        .unzip())
}

pub fn run_dedup(
    inputs: &[PathBuf],
    output_dir: &Path,
    work_dir: &Path,
    buckets: usize,
    seed: u64,
    shard_rows: usize,
    decontam: Option<&DecontamIndex>,
    mask_pii_flag: bool,
) -> Result<DedupAndFinalizeReport> {
    run_dedup_against(
        inputs,
        &[],
        output_dir,
        work_dir,
        buckets,
        seed,
        shard_rows,
        decontam,
        mask_pii_flag,
    )
}

pub fn run_dedup_against(
    inputs: &[PathBuf],
    reference_inputs: &[PathBuf],
    output_dir: &Path,
    work_dir: &Path,
    buckets: usize,
    seed: u64,
    shard_rows: usize,
    decontam: Option<&DecontamIndex>,
    mask_pii_flag: bool,
) -> Result<DedupAndFinalizeReport> {
    if buckets == 0 {
        bail!("buckets must be positive");
    }
    let started = Instant::now();
    let files = expand_input_files(inputs, &["parquet"])?;
    let references = if reference_inputs.is_empty() {
        Vec::new()
    } else {
        let paths = expand_input_files(reference_inputs, &["parquet"])?;
        let candidate_paths = files
            .iter()
            .map(fs::canonicalize)
            .collect::<std::io::Result<std::collections::HashSet<_>>>()?;
        for path in &paths {
            if candidate_paths.contains(&fs::canonicalize(path)?) {
                bail!("Dedup input is also a reference: {}", path.display());
            }
        }
        paths
    };
    fs::create_dir_all(work_dir)?;

    // Step 1: Index metadata in parallel across Parquet files.
    let per_file_meta: Vec<(Vec<(String, u8, u64, u32, u64)>,)> = files
        .par_iter()
        .map(|path| -> Result<(Vec<(String, u8, u64, u32, u64)>,)> {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
            let schema = builder.schema().clone();
            let col_indices = vec![
                schema.index_of("doc_id")?,
                schema.index_of("source")?,
                schema.index_of("char_len")?,
                schema.index_of("text_hash")?,
            ];
            let mask = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), col_indices);
            let reader = builder.with_projection(mask).with_batch_size(16_384).build()?;
            let mut rows = Vec::new();
            for batch in reader {
                let batch = batch?;
                let doc_ids = batch
                    .column(batch.schema().index_of("doc_id")?)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .context("doc_id must be UInt64")?;
                let sources = batch.column(batch.schema().index_of("source")?);
                let char_lens = batch
                    .column(batch.schema().index_of("char_len")?)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .context("char_len must be UInt32")?;
                let hashes = batch
                    .column(batch.schema().index_of("text_hash")?)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .context("text_hash must be UInt64")?;
                for r in 0..batch.num_rows() {
                    let src = extract_str(sources.as_ref(), r).unwrap_or("unknown").to_string();
                    let prio = source_priority(&src);
                    rows.push((
                        src,
                        prio,
                        doc_ids.value(r),
                        char_lens.value(r),
                        hashes.value(r),
                    ));
                }
            }
            Ok((rows,))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut source_names: Vec<String> = Vec::new();
    let mut source_name_to_idx: HashMap<String, u16> = HashMap::new();
    let mut docs: Vec<DocMeta> = Vec::new();
    let mut file_ranges: Vec<(usize, usize)> = Vec::with_capacity(files.len());
    let mut by_source: BTreeMap<String, SourceCount> = BTreeMap::new();

    for (_file_idx, (rows,)) in per_file_meta.into_iter().enumerate() {
        let start = docs.len();
        for (_row_idx, (src, prio, doc_id, char_len, text_hash)) in rows.into_iter().enumerate() {
            by_source.entry(src.clone()).or_default().input_rows += 1;
            let source_idx = if let Some(&idx) = source_name_to_idx.get(&src) {
                idx
            } else {
                let idx = source_names.len() as u16;
                source_names.push(src.clone());
                source_name_to_idx.insert(src, idx);
                idx
            };
            docs.push(DocMeta {
                doc_id,
                text_hash,
                char_len,
                priority: prio,
                source_idx,
            });
        }
        file_ranges.push((start, docs.len()));
    }

    let total_rows = docs.len();
    if total_rows > u32::MAX as usize {
        bail!("document count exceeds u32 local_id capacity");
    }

    // Step 2A: Exact normalized-hash deduplication.
    let mut alive = vec![false; total_rows];
    let mut exact_winners: HashMap<u64, u32> = HashMap::with_capacity(total_rows);
    for (idx, meta) in docs.iter().enumerate() {
        let local_id = idx as u32;
        exact_winners
            .entry(meta.text_hash)
            .and_modify(|cur| {
                if is_better(meta, &docs[*cur as usize]) {
                    *cur = local_id;
                }
            })
            .or_insert(local_id);
    }
    for &winner_id in exact_winners.values() {
        alive[winner_id as usize] = true;
    }
    let exact_kept = exact_winners.len();
    let mut exact_dup_dropped = (total_rows - exact_kept) as u64;
    drop(exact_winners);

    // Step 2B: MapReduce MinHash LSH over exact-dedup survivors.
    let bucket_paths: Vec<PathBuf> = (0..buckets)
        .map(|k| work_dir.join(format!("lsh-bucket-{k:04}.bin")))
        .collect();
    let bucket_writers: Vec<Mutex<BufWriter<File>>> = bucket_paths
        .iter()
        .map(|p| -> Result<Mutex<BufWriter<File>>> {
            let f = File::create(p)?;
            Ok(Mutex::new(BufWriter::with_capacity(1 << 16, f)))
        })
        .collect::<Result<Vec<_>>>()?;

    let hasher = MinHashHasher::new(seed);
    let alive_ref = &alive;
    let docs_ref = &docs;
    let file_ranges_ref = &file_ranges;

    let push_bands_to_buckets = |local_id: u32,
                                 bands: [u64; NUM_BANDS],
                                 local_bufs: &mut [Vec<u8>]|
     -> Result<()> {
        for (band_idx, band_hash) in bands.into_iter().enumerate() {
            let b = ((band_hash ^ (band_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                % (buckets as u64)) as usize;
            let buf = &mut local_bufs[b];
            buf.extend_from_slice(&band_hash.to_le_bytes());
            buf.extend_from_slice(&local_id.to_le_bytes());
            if buf.len() >= 64 * 1024 {
                let mut guard = bucket_writers[b].lock().expect("bucket mutex");
                guard.write_all(buf)?;
                buf.clear();
            }
        }
        Ok(())
    };

    files.par_iter().enumerate().try_for_each(|(file_idx, path)| -> Result<()> {
        let (start_id, end_id) = file_ranges_ref[file_idx];
        if !(start_id..end_id).any(|id| alive_ref[id]) {
            return Ok(());
        }

        let mut local_bufs: Vec<Vec<u8>> = vec![Vec::with_capacity(16 * 1024); buckets];
        let expected_rows = (end_id - start_id) as u64;
        let mhb_path = mhb_path_for_parquet(path);
        let valid_mhb = if mhb_path.is_file() {
            let file_len = fs::metadata(&mhb_path)?.len();
            if file_len == (MHB_HEADER_BYTES as u64) + expected_rows * (MHB_RECORD_BYTES as u64) {
                let (mhb_seed, mhb_rows) = read_mhb_header(&mhb_path)?;
                mhb_seed == seed && mhb_rows == expected_rows
            } else {
                false
            }
        } else {
            false
        };

        if valid_mhb {
            let mhb_file = File::open(&mhb_path)?;
            let mut reader = BufReader::with_capacity(1 << 20, mhb_file);
            let mut hdr = [0u8; MHB_HEADER_BYTES];
            reader.read_exact(&mut hdr)?;
            let mut rec = [0u8; MHB_RECORD_BYTES];
            for row_cursor in 0..(expected_rows as usize) {
                reader.read_exact(&mut rec)?;
                let local_id = (start_id + row_cursor) as u32;
                if !alive_ref[local_id as usize] {
                    continue;
                }
                let mut bands = [0u64; NUM_BANDS];
                for (band_idx, slot) in bands.iter_mut().enumerate() {
                    let off = band_idx * 8;
                    *slot = u64::from_le_bytes(rec[off..off + 8].try_into().unwrap());
                }
                push_bands_to_buckets(local_id, bands, &mut local_bufs)?;
            }
        } else {
            let file = File::open(path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
            let text_col_idx = builder.schema().index_of("text")?;
            let mask = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), [text_col_idx]);
            let reader = builder.with_projection(mask).with_batch_size(4096).build()?;
            let mut row_cursor = 0usize;

            for batch in reader {
                let batch = batch?;
                let text_arr = batch.column(0);
                for r in 0..batch.num_rows() {
                    let local_id = (start_id + row_cursor) as u32;
                    row_cursor += 1;
                    if !alive_ref[local_id as usize] {
                        continue;
                    }
                    let text = extract_str(text_arr.as_ref(), r).unwrap_or("");
                    push_bands_to_buckets(local_id, hasher.band_hashes(text), &mut local_bufs)?;
                }
            }
        }

        for (b, buf) in local_bufs.iter_mut().enumerate() {
            if !buf.is_empty() {
                let mut guard = bucket_writers[b].lock().expect("bucket mutex");
                guard.write_all(buf)?;
                buf.clear();
            }
        }
        Ok(())
    })?;

    for w in bucket_writers {
        w.into_inner().expect("bucket mutex").flush()?;
    }

    // Reduce buckets in parallel -> collision edges.
    let collision_pairs_count = AtomicU64::new(0);
    let edge_chunks: Vec<Vec<(u32, u32)>> = bucket_paths
        .par_iter()
        .map(|path| -> Result<Vec<(u32, u32)>> {
            let mut raw = Vec::new();
            File::open(path)?.read_to_end(&mut raw)?;
            fs::remove_file(path)?;
            if raw.is_empty() {
                return Ok(Vec::new());
            }
            let count = raw.len() / 12;
            let mut entries = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(12) {
                let bh = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
                let id = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
                entries.push((bh, id));
            }
            entries.sort_unstable();

            let mut edges = Vec::new();
            let mut i = 0usize;
            while i < entries.len() {
                let bh = entries[i].0;
                let first_id = entries[i].1;
                let mut j = i + 1;
                while j < entries.len() && entries[j].0 == bh {
                    if entries[j].1 != first_id {
                        edges.push((first_id, entries[j].1));
                    }
                    j += 1;
                }
                i = j;
            }
            collision_pairs_count.fetch_add(edges.len() as u64, Ordering::Relaxed);
            Ok(edges)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut dsu = DisjointSet::new(total_rows);
    for chunk in edge_chunks {
        for (u, v) in chunk {
            dsu.union(u, v, docs_ref);
        }
    }

    let mut reference_exact = Vec::new();
    let mut blocked_roots = Vec::new();
    if !references.is_empty() {
        let (exact, near) = mark_reference_matches(
            &files, &file_ranges, &docs, &alive, &references, &hasher, seed, mask_pii_flag,
        )?;
        blocked_roots.resize(total_rows, false);
        for (idx, (exact_hit, near_hit)) in exact.iter().zip(near).enumerate() {
            if *exact_hit || near_hit {
                blocked_roots[dsu.find(idx as u32) as usize] = true;
            }
        }
        reference_exact = exact;
    }

    let mut near_dup_dropped = 0u64;
    for idx in 0..total_rows {
        if alive[idx] {
            let root = dsu.find(idx as u32);
            if reference_exact.get(idx) == Some(&true) {
                alive[idx] = false;
                exact_dup_dropped += 1;
            } else if dsu.best[root as usize] != idx as u32
                || blocked_roots.get(root as usize) == Some(&true)
            {
                alive[idx] = false;
                near_dup_dropped += 1;
            }
        }
    }

    // Step 3 (fused): Write surviving docs, applying 13-gram decontamination & synthetic PII masking in one pass.
    let decontam_dropped = AtomicU64::new(0);
    let kept_rows = AtomicU64::new(0);
    let kept_bytes = AtomicU64::new(0);
    let kept_words = AtomicU64::new(0);
    let pii_total = Mutex::new(PiiStats::default());
    let source_kept_counts: Vec<AtomicU64> = source_names.iter().map(|_| AtomicU64::new(0)).collect();
    let source_kept_bytes: Vec<AtomicU64> = source_names.iter().map(|_| AtomicU64::new(0)).collect();

    let writer = ParquetShardWriter::new(output_dir, shard_rows)?;
    let (tx, rx) = mpsc::sync_channel::<Vec<Document>>(64);

    let shards = std::thread::scope(|scope| -> Result<Vec<crate::io::ShardInfo>> {
        let writer_handle = scope.spawn(move || -> Result<Vec<crate::io::ShardInfo>> {
            let mut w = writer;
            for batch in rx {
                w.write_docs(&batch)?;
            }
            w.finish()
        });

        files.par_iter().enumerate().try_for_each(|(file_idx, path)| -> Result<()> {
            let (start_id, end_id) = file_ranges[file_idx];
            if !(start_id..end_id).any(|id| alive[id]) {
                return Ok(());
            }

            let file = File::open(path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
            let schema = builder.schema().clone();
            let col_indices = vec![
                schema.index_of("doc_id")?,
                schema.index_of("source")?,
                schema.index_of("source_doc_id")?,
                schema.index_of("text")?,
            ];
            let mask = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), col_indices);
            let reader = builder.with_projection(mask).with_batch_size(4096).build()?;

            let mut row_cursor = 0usize;
            let mut out_batch = Vec::with_capacity(2048);
            let mut local_pii = PiiStats::default();

            for batch in reader {
                let batch = batch?;
                let doc_ids = batch
                    .column(batch.schema().index_of("doc_id")?)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .context("doc_id must be UInt64")?;
                let sources = batch.column(batch.schema().index_of("source")?);
                let source_doc_ids = batch.column(batch.schema().index_of("source_doc_id")?);
                let texts = batch.column(batch.schema().index_of("text")?);

                for r in 0..batch.num_rows() {
                    let local_id = start_id + row_cursor;
                    row_cursor += 1;
                    if !alive[local_id] {
                        continue;
                    }

                    let doc_id = doc_ids.value(r);
                    let source = extract_str(sources.as_ref(), r).unwrap_or("unknown").to_string();
                    let source_doc_id = extract_str(source_doc_ids.as_ref(), r).unwrap_or("").to_string();
                    let mut text = extract_str(texts.as_ref(), r).unwrap_or("").to_string();

                    if let Some(index) = decontam {
                        if index.is_contaminated(&text) {
                            decontam_dropped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }

                    let mut text_hash = docs[local_id].text_hash;
                    if mask_pii_flag {
                        let (masked, pstats) = mask_pii(&text, seed, doc_id);
                        local_pii.merge(pstats);
                        text = masked;
                        text_hash = normalized_text_hash(&text);
                    }

                    let utf8_len = text.len() as u64;
                    let char_len = text.chars().count() as u32;
                    let word_len = text.split_whitespace().count() as u32;

                    kept_rows.fetch_add(1, Ordering::Relaxed);
                    kept_bytes.fetch_add(utf8_len, Ordering::Relaxed);
                    kept_words.fetch_add(word_len as u64, Ordering::Relaxed);
                    let src_idx = docs[local_id].source_idx as usize;
                    source_kept_counts[src_idx].fetch_add(1, Ordering::Relaxed);
                    source_kept_bytes[src_idx].fetch_add(utf8_len, Ordering::Relaxed);

                    out_batch.push(Document {
                        doc_id,
                        source,
                        source_doc_id,
                        text,
                        char_len,
                        word_len,
                        text_hash,
                    });

                    if out_batch.len() >= 2048 {
                        tx.send(std::mem::take(&mut out_batch))
                            .map_err(|e| anyhow::anyhow!("writer channel closed: {e}"))?;
                    }
                }
            }

            if !out_batch.is_empty() {
                tx.send(out_batch)
                    .map_err(|e| anyhow::anyhow!("writer channel closed: {e}"))?;
            }
            pii_total.lock().expect("pii mutex").merge(local_pii);
            Ok(())
        })?;

        drop(tx);
        writer_handle
            .join()
            .map_err(|_| anyhow::anyhow!("parquet writer thread panicked"))?
    })?;

    for (idx, name) in source_names.iter().enumerate() {
        if let Some(entry) = by_source.get_mut(name) {
            entry.kept_rows = source_kept_counts[idx].load(Ordering::Relaxed);
            entry.kept_utf8_bytes = source_kept_bytes[idx].load(Ordering::Relaxed);
        }
    }

    Ok(DedupAndFinalizeReport {
        stage: if decontam.is_some() || mask_pii_flag {
            "Stage 2 + Stage 3 (Dedup + Decontam + PII)".to_string()
        } else {
            "Stage 2 (Exact + MinHash LSH Dedup)".to_string()
        },
        input_files: files.len(),
        input_rows: total_rows as u64,
        exact_dup_dropped,
        near_dup_dropped,
        decontam_dropped: decontam_dropped.load(Ordering::Relaxed),
        kept_rows: kept_rows.load(Ordering::Relaxed),
        kept_utf8_bytes: kept_bytes.load(Ordering::Relaxed),
        kept_words: kept_words.load(Ordering::Relaxed),
        pii_masked: pii_total.into_inner().expect("pii mutex"),
        minhash_params: Some(MinHashParams {
            shingle_words: SHINGLE_WORDS,
            num_permutations: NUM_PERMS,
            num_bands: NUM_BANDS,
            rows_per_band: ROWS_PER_BAND,
            buckets,
            seed,
            collision_pairs: collision_pairs_count.load(Ordering::Relaxed),
        }),
        by_source,
        shards,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

pub fn run_finalize(
    inputs: &[PathBuf],
    output_dir: &Path,
    seed: u64,
    shard_rows: usize,
    decontam: Option<&DecontamIndex>,
    mask_pii_flag: bool,
) -> Result<DedupAndFinalizeReport> {
    let started = Instant::now();
    let files = expand_input_files(inputs, &["parquet"])?;
    let input_rows = AtomicU64::new(0);
    let decontam_dropped = AtomicU64::new(0);
    let kept_rows = AtomicU64::new(0);
    let kept_bytes = AtomicU64::new(0);
    let kept_words = AtomicU64::new(0);
    let pii_total = Mutex::new(PiiStats::default());
    let by_source: Mutex<BTreeMap<String, SourceCount>> = Mutex::new(BTreeMap::new());

    let writer = ParquetShardWriter::new(output_dir, shard_rows)?;
    let (tx, rx) = mpsc::sync_channel::<Vec<Document>>(64);

    let shards = std::thread::scope(|scope| -> Result<Vec<crate::io::ShardInfo>> {
        let writer_handle = scope.spawn(move || -> Result<Vec<crate::io::ShardInfo>> {
            let mut w = writer;
            for batch in rx {
                w.write_docs(&batch)?;
            }
            w.finish()
        });

        files.par_iter().try_for_each(|path| -> Result<()> {
            let file = File::open(path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
            let schema = builder.schema().clone();
            let col_indices = vec![
                schema.index_of("doc_id")?,
                schema.index_of("source")?,
                schema.index_of("source_doc_id")?,
                schema.index_of("text")?,
                schema.index_of("text_hash")?,
            ];
            let mask = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), col_indices);
            let reader = builder.with_projection(mask).with_batch_size(4096).build()?;

            let mut out_batch = Vec::with_capacity(2048);
            let mut local_pii = PiiStats::default();
            let mut local_sources: BTreeMap<String, SourceCount> = BTreeMap::new();

            for batch in reader {
                let batch = batch?;
                let doc_ids = batch
                    .column(batch.schema().index_of("doc_id")?)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .context("doc_id must be UInt64")?;
                let sources = batch.column(batch.schema().index_of("source")?);
                let source_doc_ids = batch.column(batch.schema().index_of("source_doc_id")?);
                let texts = batch.column(batch.schema().index_of("text")?);
                let hashes = batch
                    .column(batch.schema().index_of("text_hash")?)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .context("text_hash must be UInt64")?;

                for r in 0..batch.num_rows() {
                    input_rows.fetch_add(1, Ordering::Relaxed);
                    let doc_id = doc_ids.value(r);
                    let source = extract_str(sources.as_ref(), r).unwrap_or("unknown").to_string();
                    let source_doc_id = extract_str(source_doc_ids.as_ref(), r).unwrap_or("").to_string();
                    let mut text = extract_str(texts.as_ref(), r).unwrap_or("").to_string();
                    let mut text_hash = hashes.value(r);

                    let src_entry = local_sources.entry(source.clone()).or_default();
                    src_entry.input_rows += 1;

                    if let Some(index) = decontam {
                        if index.is_contaminated(&text) {
                            decontam_dropped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }

                    if mask_pii_flag {
                        let (masked, pstats) = mask_pii(&text, seed, doc_id);
                        local_pii.merge(pstats);
                        text = masked;
                        text_hash = normalized_text_hash(&text);
                    }

                    let utf8_len = text.len() as u64;
                    let char_len = text.chars().count() as u32;
                    let word_len = text.split_whitespace().count() as u32;

                    kept_rows.fetch_add(1, Ordering::Relaxed);
                    kept_bytes.fetch_add(utf8_len, Ordering::Relaxed);
                    kept_words.fetch_add(word_len as u64, Ordering::Relaxed);
                    src_entry.kept_rows += 1;
                    src_entry.kept_utf8_bytes += utf8_len;

                    out_batch.push(Document {
                        doc_id,
                        source,
                        source_doc_id,
                        text,
                        char_len,
                        word_len,
                        text_hash,
                    });
                    if out_batch.len() >= 2048 {
                        tx.send(std::mem::take(&mut out_batch))
                            .map_err(|e| anyhow::anyhow!("writer channel closed: {e}"))?;
                    }
                }
            }

            if !out_batch.is_empty() {
                tx.send(out_batch)
                    .map_err(|e| anyhow::anyhow!("writer channel closed: {e}"))?;
            }
            pii_total.lock().expect("pii mutex").merge(local_pii);
            let mut global_sources = by_source.lock().expect("source mutex");
            for (k, v) in local_sources {
                let e = global_sources.entry(k).or_default();
                e.input_rows += v.input_rows;
                e.kept_rows += v.kept_rows;
                e.kept_utf8_bytes += v.kept_utf8_bytes;
            }
            Ok(())
        })?;

        drop(tx);
        writer_handle
            .join()
            .map_err(|_| anyhow::anyhow!("parquet writer thread panicked"))?
    })?;

    Ok(DedupAndFinalizeReport {
        stage: "Stage 3 (Standalone Decontam + PII)".to_string(),
        input_files: files.len(),
        input_rows: input_rows.load(Ordering::Relaxed),
        exact_dup_dropped: 0,
        near_dup_dropped: 0,
        decontam_dropped: decontam_dropped.load(Ordering::Relaxed),
        kept_rows: kept_rows.load(Ordering::Relaxed),
        kept_utf8_bytes: kept_bytes.load(Ordering::Relaxed),
        kept_words: kept_words.load(Ordering::Relaxed),
        pii_masked: pii_total.into_inner().expect("pii mutex"),
        minhash_params: None,
        by_source: by_source.into_inner().expect("source mutex"),
        shards,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}
