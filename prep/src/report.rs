use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::io::ShardInfo;
use crate::pii::PiiStats;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanReport {
    pub stage: String,
    pub source: String,
    pub min_words: usize,
    pub input_files: usize,
    pub input_rows: u64,
    pub kept_rows: u64,
    pub dropped_rows: u64,
    pub boilerplate_lines_removed: u64,
    pub kept_utf8_bytes: u64,
    pub kept_words: u64,
    pub drop_reasons: BTreeMap<String, u64>,
    pub shards: Vec<ShardInfo>,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupAndFinalizeReport {
    pub stage: String,
    pub input_files: usize,
    pub input_rows: u64,
    pub exact_dup_dropped: u64,
    pub near_dup_dropped: u64,
    pub decontam_dropped: u64,
    pub kept_rows: u64,
    pub kept_utf8_bytes: u64,
    pub kept_words: u64,
    pub pii_masked: PiiStats,
    pub minhash_params: Option<MinHashParams>,
    pub by_source: BTreeMap<String, SourceCount>,
    pub shards: Vec<ShardInfo>,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinHashParams {
    pub shingle_words: usize,
    pub num_permutations: usize,
    pub num_bands: usize,
    pub rows_per_band: usize,
    pub buckets: usize,
    pub seed: u64,
    pub collision_pairs: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SourceCount {
    pub input_rows: u64,
    pub kept_rows: u64,
    pub kept_utf8_bytes: u64,
}

pub fn write_clean_report(output_dir: &Path, report: &CleanReport) -> Result<()> {
    fs::write(
        output_dir.join("stage1-report.json"),
        serde_json::to_string_pretty(report)? + "\n",
    )?;
    let mut md = vec![
        format!("# Stage 1 Clean Report (`{}`)", report.source),
        String::new(),
        format!("- Input files: {}", report.input_files),
        format!("- Input rows: {}", report.input_rows),
        format!("- Kept rows: {}", report.kept_rows),
        format!("- Dropped rows: {}", report.dropped_rows),
        format!("- Min words threshold: {}", report.min_words),
        format!("- Boilerplate lines removed: {}", report.boilerplate_lines_removed),
        format!("- Kept UTF-8 bytes: {}", report.kept_utf8_bytes),
        format!("- Kept words: {}", report.kept_words),
        format!("- Output shards: {}", report.shards.len()),
        format!("- Elapsed seconds: {:.2}", report.elapsed_seconds),
        String::new(),
        "## Drop Reasons".to_string(),
        String::new(),
        "| Reason | Dropped Rows |".to_string(),
        "|---|---:|".to_string(),
    ];
    for (reason, count) in &report.drop_reasons {
        md.push(format!("| `{reason}` | {count} |"));
    }
    md.push(String::new());
    fs::write(output_dir.join("stage1-report.md"), md.join("\n"))?;
    Ok(())
}

pub fn write_dedup_report(output_dir: &Path, filename_stem: &str, report: &DedupAndFinalizeReport) -> Result<()> {
    fs::write(
        output_dir.join(format!("{filename_stem}.json")),
        serde_json::to_string_pretty(report)? + "\n",
    )?;
    let mut md = vec![
        format!("# {}", report.stage),
        String::new(),
        format!("- Input files: {}", report.input_files),
        format!("- Input rows: {}", report.input_rows),
        format!("- Exact duplicates dropped: {}", report.exact_dup_dropped),
        format!("- Near-duplicates dropped: {}", report.near_dup_dropped),
        format!("- Benchmark contaminated dropped: {}", report.decontam_dropped),
        format!("- Kept rows: {}", report.kept_rows),
        format!("- Kept UTF-8 bytes: {}", report.kept_utf8_bytes),
        format!("- Kept words: {}", report.kept_words),
        format!(
            "- PII masked: emails={}, phones={}, tckns={}, ipv4s={}",
            report.pii_masked.emails,
            report.pii_masked.phones,
            report.pii_masked.tckns,
            report.pii_masked.ipv4s
        ),
        format!("- Output shards: {}", report.shards.len()),
        format!("- Elapsed seconds: {:.2}", report.elapsed_seconds),
        String::new(),
        "## By Source".to_string(),
        String::new(),
        "| Source | Input Rows | Kept Rows | Kept UTF-8 Bytes |".to_string(),
        "|---|---:|---:|---:|".to_string(),
    ];
    for (src, stats) in &report.by_source {
        md.push(format!(
            "| `{src}` | {} | {} | {} |",
            stats.input_rows, stats.kept_rows, stats.kept_utf8_bytes
        ));
    }
    md.push(String::new());
    fs::write(output_dir.join(format!("{filename_stem}.md")), md.join("\n"))?;
    Ok(())
}
