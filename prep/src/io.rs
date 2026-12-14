use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use arrow::array::{Array, Int32Array, Int64Array, LargeStringArray, StringArray, StringViewArray, UInt32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::dedup::{mhb_path_for_parquet, MHB_MAGIC, NUM_BANDS};

#[derive(Debug, Clone)]
pub struct Document {
    pub doc_id: u64,
    pub source: String,
    pub source_doc_id: String,
    pub text: String,
    pub char_len: u32,
    pub word_len: u32,
    pub text_hash: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardInfo {
    pub file: String,
    pub rows: usize,
    pub bytes: u64,
}

pub fn document_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("doc_id", DataType::UInt64, false),
        Field::new("source", DataType::Utf8, false),
        Field::new("source_doc_id", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("char_len", DataType::UInt32, false),
        Field::new("word_len", DataType::UInt32, false),
        Field::new("text_hash", DataType::UInt64, false),
    ]))
}

pub struct ParquetShardWriter {
    output_dir: PathBuf,
    shard_rows: usize,
    schema: SchemaRef,
    props: WriterProperties,
    emit_minhash_seed: Option<u64>,
    writer: Option<ArrowWriter<File>>,
    mhb_writer: Option<BufWriter<File>>,
    current_path: Option<PathBuf>,
    current_rows: usize,
    shards: Vec<ShardInfo>,
}

impl ParquetShardWriter {
    pub fn new(output_dir: impl AsRef<Path>, shard_rows: usize) -> Result<Self> {
        Self::new_with_minhash(output_dir, shard_rows, None)
    }

    pub fn new_with_minhash(
        output_dir: impl AsRef<Path>,
        shard_rows: usize,
        emit_minhash_seed: Option<u64>,
    ) -> Result<Self> {
        if shard_rows == 0 {
            bail!("shard_rows must be positive");
        }
        let output_dir = output_dir.as_ref().to_path_buf();
        fs::create_dir_all(&output_dir)?;
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
            .set_max_row_group_size(32_768.min(shard_rows))
            .build();
        Ok(Self {
            output_dir,
            shard_rows,
            schema: document_schema(),
            props,
            emit_minhash_seed,
            writer: None,
            mhb_writer: None,
            current_path: None,
            current_rows: 0,
            shards: Vec::new(),
        })
    }

    fn open_next_shard(&mut self) -> Result<()> {
        let name = format!("part-{:06}.parquet", self.shards.len());
        let path = self.output_dir.join(&name);
        let file = File::create(&path)
            .with_context(|| format!("failed to create shard {}", path.display()))?;
        let writer = ArrowWriter::try_new(file, self.schema.clone(), Some(self.props.clone()))?;
        self.writer = Some(writer);
        if let Some(seed) = self.emit_minhash_seed {
            let mhb_path = mhb_path_for_parquet(&path);
            let mut mw = BufWriter::with_capacity(
                1 << 20,
                File::create(&mhb_path)
                    .with_context(|| format!("failed to create sidecar {}", mhb_path.display()))?,
            );
            mw.write_all(MHB_MAGIC)?;
            mw.write_all(&seed.to_le_bytes())?;
            mw.write_all(&0u64.to_le_bytes())?;
            self.mhb_writer = Some(mw);
        }
        self.current_path = Some(path);
        self.current_rows = 0;
        Ok(())
    }

    fn close_current_shard(&mut self) -> Result<()> {
        if let Some(writer) = self.writer.take() {
            writer.close()?;
            if let Some(mw) = self.mhb_writer.take() {
                let mut mhb_file = mw.into_inner().map_err(|e| anyhow::anyhow!("flush .mhb failed: {e}"))?;
                mhb_file.seek(SeekFrom::Start(16))?;
                mhb_file.write_all(&(self.current_rows as u64).to_le_bytes())?;
                mhb_file.flush()?;
            }
            let path = self.current_path.take().expect("shard path must exist");
            let bytes = fs::metadata(&path)?.len();
            let file = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string();
            self.shards.push(ShardInfo {
                file,
                rows: self.current_rows,
                bytes,
            });
            self.current_rows = 0;
        }
        Ok(())
    }

    pub fn write_docs(&mut self, docs: &[Document]) -> Result<()> {
        self.write_docs_with_bands(docs, None)
    }

    pub fn write_docs_with_bands(
        &mut self,
        docs: &[Document],
        bands: Option<&[[u64; NUM_BANDS]]>,
    ) -> Result<()> {
        if let Some(b) = bands {
            if b.len() != docs.len() {
                bail!("bands length {} != docs length {}", b.len(), docs.len());
            }
        } else if self.emit_minhash_seed.is_some() {
            bail!("minhash bands are required when emit_minhash_seed is enabled");
        }

        let mut offset = 0;
        while offset < docs.len() {
            if self.writer.is_none() {
                self.open_next_shard()?;
            }
            let remaining = self.shard_rows - self.current_rows;
            let take = remaining.min(docs.len() - offset).min(16_384);
            let slice = &docs[offset..offset + take];

            let batch = build_record_batch(&self.schema, slice)?;
            self.writer
                .as_mut()
                .expect("writer opened")
                .write(&batch)?;
            if let (Some(mw), Some(band_slice)) = (self.mhb_writer.as_mut(), bands) {
                for row_bands in &band_slice[offset..offset + take] {
                    for &bh in row_bands {
                        mw.write_all(&bh.to_le_bytes())?;
                    }
                }
            }
            self.current_rows += take;
            offset += take;

            if self.current_rows >= self.shard_rows {
                self.close_current_shard()?;
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<Vec<ShardInfo>> {
        self.close_current_shard()?;
        Ok(self.shards)
    }
}

fn build_record_batch(schema: &SchemaRef, docs: &[Document]) -> Result<RecordBatch> {
    let doc_ids = UInt64Array::from_iter_values(docs.iter().map(|d| d.doc_id));
    let sources = StringArray::from_iter_values(docs.iter().map(|d| d.source.as_str()));
    let source_doc_ids = StringArray::from_iter_values(docs.iter().map(|d| d.source_doc_id.as_str()));
    let texts = StringArray::from_iter_values(docs.iter().map(|d| d.text.as_str()));
    let char_lens = UInt32Array::from_iter_values(docs.iter().map(|d| d.char_len));
    let word_lens = UInt32Array::from_iter_values(docs.iter().map(|d| d.word_len));
    let text_hashes = UInt64Array::from_iter_values(docs.iter().map(|d| d.text_hash));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(doc_ids),
            Arc::new(sources),
            Arc::new(source_doc_ids),
            Arc::new(texts),
            Arc::new(char_lens),
            Arc::new(word_lens),
            Arc::new(text_hashes),
        ],
    )?;
    Ok(batch)
}

pub fn expand_input_files(inputs: &[PathBuf], exts: &[&str]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for path in inputs {
        collect_files(path, exts, &mut files)?;
    }
    files.sort();
    files.dedup();
    if files.is_empty() {
        bail!("no matching input files found");
    }
    Ok(files)
}

fn collect_files(path: &Path, exts: &[&str], out: &mut Vec<PathBuf>) -> Result<()> {
    if !path.exists() {
        bail!("input path does not exist: {}", path.display());
    }
    if path.is_file() {
        if has_allowed_ext(path, exts) {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    let mut entries = fs::read_dir(path)?
        .map(|res| res.map(|e| e.path()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    entries.sort();
    for entry in entries {
        if entry.is_dir() {
            collect_files(&entry, exts, out)?;
        } else if has_allowed_ext(&entry, exts) {
            out.push(entry);
        }
    }
    Ok(())
}

fn has_allowed_ext(path: &Path, exts: &[&str]) -> bool {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    exts.iter().any(|allowed| ext.eq_ignore_ascii_case(allowed))
}

pub fn read_jsonl_records(
    path: &Path,
    text_col: &str,
    id_col: Option<&str>,
    mut on_record: impl FnMut(String, String) -> Result<()>,
) -> Result<u64> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut line = String::new();
    let mut row_idx: u64 = 0;
    let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("jsonl");

    while reader.read_line(&mut line)? > 0 {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let val: Value = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSON at {}:{}", path.display(), row_idx))?;
            if let Some(obj) = val.as_object() {
                if let Some(text) = obj.get(text_col).and_then(|v| v.as_str()) {
                    let source_id = id_col
                        .and_then(|col| obj.get(col))
                        .and_then(value_to_id_string)
                        .unwrap_or_else(|| format!("{stem}:{row_idx}"));
                    on_record(source_id, text.to_string())?;
                }
            }
        }
        row_idx += 1;
        line.clear();
    }
    Ok(row_idx)
}

fn value_to_id_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub enum CleanWorkUnit {
    Jsonl(PathBuf),
    ParquetRowGroup {
        path: PathBuf,
        row_group: usize,
        row_offset: u64,
    },
}

pub fn expand_clean_work_units(files: &[PathBuf]) -> Result<Vec<CleanWorkUnit>> {
    let mut units = Vec::new();
    for path in files {
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case("jsonl") || ext.eq_ignore_ascii_case("json") {
            units.push(CleanWorkUnit::Jsonl(path.clone()));
        } else {
            let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
            let meta = builder.metadata();
            let mut offset = 0u64;
            for rg in 0..meta.num_row_groups() {
                let rg_rows = meta.row_group(rg).num_rows() as u64;
                units.push(CleanWorkUnit::ParquetRowGroup {
                    path: path.clone(),
                    row_group: rg,
                    row_offset: offset,
                });
                offset += rg_rows;
            }
        }
    }
    Ok(units)
}

pub fn read_parquet_row_group_records(
    path: &Path,
    row_group: usize,
    row_offset: u64,
    text_col: &str,
    id_col: Option<&str>,
    on_record: impl FnMut(String, String) -> Result<()>,
) -> Result<u64> {
    read_parquet_records_inner(path, Some(row_group), row_offset, text_col, id_col, on_record)
}

pub fn read_parquet_records(
    path: &Path,
    text_col: &str,
    id_col: Option<&str>,
    on_record: impl FnMut(String, String) -> Result<()>,
) -> Result<u64> {
    read_parquet_records_inner(path, None, 0, text_col, id_col, on_record)
}

fn read_parquet_records_inner(
    path: &Path,
    row_group: Option<usize>,
    row_offset: u64,
    text_col: &str,
    id_col: Option<&str>,
    mut on_record: impl FnMut(String, String) -> Result<()>,
) -> Result<u64> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let arrow_schema = builder.schema().clone();
    let text_schema_idx = arrow_schema
        .index_of(text_col)
        .with_context(|| format!("column '{text_col}' missing in {}", path.display()))?;

    let mut proj_indices = vec![text_schema_idx];
    let has_id = if let Some(col) = id_col {
        if let Ok(idx) = arrow_schema.index_of(col) {
            if idx != text_schema_idx {
                proj_indices.push(idx);
            }
            true
        } else {
            false
        }
    } else {
        false
    };

    let mask = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), proj_indices);
    builder = builder.with_projection(mask).with_batch_size(8192);
    if let Some(rg) = row_group {
        builder = builder.with_row_groups(vec![rg]);
    }
    let reader = builder.build()?;
    let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("parquet");
    let mut row_idx = row_offset;

    for batch in reader {
        let batch = batch?;
        let text_idx = batch.schema().index_of(text_col)?;
        let text_arr = batch.column(text_idx);
        let id_arr = if has_id {
            id_col
                .and_then(|c| batch.schema().index_of(c).ok())
                .map(|i| batch.column(i))
        } else {
            None
        };

        for row in 0..batch.num_rows() {
            if let Some(text) = extract_str(text_arr.as_ref(), row) {
                let source_id = id_arr
                    .and_then(|arr| extract_any_id(arr.as_ref(), row))
                    .unwrap_or_else(|| format!("{stem}:{row_idx}"));
                on_record(source_id, text.to_string())?;
            }
            row_idx += 1;
        }
    }
    Ok(row_idx - row_offset)
}

pub fn extract_str(arr: &dyn Array, row: usize) -> Option<&str> {
    if arr.is_null(row) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringViewArray>() {
        return Some(a.value(row));
    }
    None
}

pub fn extract_any_id(arr: &dyn Array, row: usize) -> Option<String> {
    if arr.is_null(row) {
        return None;
    }
    if let Some(s) = extract_str(arr, row) {
        return Some(s.to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return Some(a.value(row).to_string());
    }
    None
}
