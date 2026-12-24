use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;
use xxhash_rust::xxh3::Xxh3;

use crate::io::{expand_input_files, extract_str};
use crate::text::tr_lower;

const LONG_NGRAM: usize = 13;
const SHORT_MIN_NGRAM: usize = 6;
const PAIR_MIN_NGRAM: usize = 2;

#[derive(Clone, Copy)]
struct PairEntry {
    len: usize,
    full_hash: u64,
    pair_id: u32,
    bit: u8,
}

pub struct DecontamIndex {
    ngrams_13: HashSet<u64>,
    short_ngrams: Vec<(usize, HashSet<u64>)>,
    pair_by_2gram: HashMap<u64, Vec<PairEntry>>,
    pub source_texts: usize,
}

impl DecontamIndex {
    pub fn from_texts<I, S>(texts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::from_texts_and_pairs(texts, std::iter::empty::<(&str, &str)>())
    }

    pub fn from_texts_and_pairs<I, S, P, A, B>(texts: I, pairs: P) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        P: IntoIterator<Item = (A, B)>,
        A: AsRef<str>,
        B: AsRef<str>,
    {
        let mut ngrams_13 = HashSet::new();
        let mut short_map: HashMap<usize, HashSet<u64>> = HashMap::new();
        let mut pair_by_2gram: HashMap<u64, Vec<PairEntry>> = HashMap::new();
        let mut source_texts = 0usize;

        for item in texts {
            let lower = tr_lower(item.as_ref());
            let tokens = tokenize_words_from_lower(&lower);
            if tokens.len() >= LONG_NGRAM {
                source_texts += 1;
                for win in tokens.windows(LONG_NGRAM) {
                    ngrams_13.insert(hash_window(win));
                }
            } else if (SHORT_MIN_NGRAM..LONG_NGRAM).contains(&tokens.len()) {
                source_texts += 1;
                short_map
                    .entry(tokens.len())
                    .or_default()
                    .insert(hash_window(&tokens));
            }
        }

        let mut next_pair_id: u32 = 0;
        for (a, b) in pairs {
            let la = tr_lower(a.as_ref());
            let lb = tr_lower(b.as_ref());
            let ta = tokenize_words_from_lower(&la);
            let tb = tokenize_words_from_lower(&lb);
            if ta.len() >= PAIR_MIN_NGRAM && tb.len() >= PAIR_MIN_NGRAM {
                let ha = hash_window(&ta);
                let hb = hash_window(&tb);
                if ha != hb {
                    source_texts += 1;
                    let pid = next_pair_id;
                    next_pair_id = next_pair_id.saturating_add(1);
                    pair_by_2gram
                        .entry(hash_window(&ta[..PAIR_MIN_NGRAM]))
                        .or_default()
                        .push(PairEntry {
                            len: ta.len(),
                            full_hash: ha,
                            pair_id: pid,
                            bit: 1,
                        });
                    pair_by_2gram
                        .entry(hash_window(&tb[..PAIR_MIN_NGRAM]))
                        .or_default()
                        .push(PairEntry {
                            len: tb.len(),
                            full_hash: hb,
                            pair_id: pid,
                            bit: 2,
                        });
                }
            }
        }

        let mut short_ngrams: Vec<(usize, HashSet<u64>)> = short_map.into_iter().collect();
        short_ngrams.sort_by_key(|(len, _)| *len);

        Self {
            ngrams_13,
            short_ngrams,
            pair_by_2gram,
            source_texts,
        }
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let files = expand_input_files(&[dir.to_path_buf()], &["parquet", "jsonl"])?;
        let mut texts = Vec::new();
        let mut pairs = Vec::new();
        for path in files {
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext.eq_ignore_ascii_case("jsonl") {
                collect_jsonl_texts(&path, &mut texts, &mut pairs)?;
            } else {
                collect_parquet_texts(&path, &mut texts)?;
            }
        }
        Ok(Self::from_texts_and_pairs(texts, pairs))
    }

    pub fn is_contaminated(&self, doc_text: &str) -> bool {
        let lower = tr_lower(doc_text);
        let tokens = tokenize_words_from_lower(&lower);
        if tokens.len() >= LONG_NGRAM {
            for win in tokens.windows(LONG_NGRAM) {
                if self.ngrams_13.contains(&hash_window(win)) {
                    return true;
                }
            }
        }
        for (len, set) in &self.short_ngrams {
            if tokens.len() >= *len {
                for win in tokens.windows(*len) {
                    if set.contains(&hash_window(win)) {
                        return true;
                    }
                }
            }
        }
        if !self.pair_by_2gram.is_empty() && tokens.len() >= PAIR_MIN_NGRAM {
            let mut seen_masks: HashMap<u32, u8> = HashMap::new();
            for i in 0..=tokens.len() - PAIR_MIN_NGRAM {
                if let Some(entries) = self.pair_by_2gram.get(&hash_window(&tokens[i..i + 2])) {
                    for entry in entries {
                        if i + entry.len <= tokens.len()
                            && hash_window(&tokens[i..i + entry.len]) == entry.full_hash
                        {
                            let mask = seen_masks.entry(entry.pair_id).or_insert(0);
                            *mask |= entry.bit;
                            if *mask == 3 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }
}

fn tokenize_words_from_lower(lower: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in lower.char_indices() {
        if ch.is_alphanumeric() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            tokens.push(&lower[s..idx]);
        }
    }
    if let Some(s) = start {
        tokens.push(&lower[s..]);
    }
    tokens
}

fn hash_window(words: &[&str]) -> u64 {
    let mut hasher = Xxh3::new();
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 {
            hasher.update(b"\x1f");
        }
        hasher.update(w.as_bytes());
    }
    hasher.digest()
}

fn collect_jsonl_texts(
    path: &Path,
    out: &mut Vec<String>,
    pairs: &mut Vec<(String, String)>,
) -> Result<()> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let val: Value = serde_json::from_str(trimmed)?;
            if let Some(pair_arr) = val.get("pair").and_then(Value::as_array) {
                if pair_arr.len() == 2 {
                    if let (Some(a), Some(b)) = (pair_arr[0].as_str(), pair_arr[1].as_str()) {
                        pairs.push((a.to_string(), b.to_string()));
                    }
                }
            }
            let mut row_parts = Vec::new();
            collect_json_strings(&val, &mut row_parts);
            if !row_parts.is_empty() {
                if row_parts.len() > 1 {
                    out.push(row_parts.join(" "));
                }
                out.extend(row_parts);
            }
        }
        line.clear();
    }
    Ok(())
}

fn collect_json_strings(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) if !s.trim().is_empty() => out.push(s.clone()),
        Value::Array(items) => {
            for item in items {
                collect_json_strings(item, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if k == "pair" {
                    continue;
                }
                collect_json_strings(v, out);
            }
        }
        _ => {}
    }
}

fn collect_parquet_texts(path: &Path, out: &mut Vec<String>) -> Result<()> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.with_batch_size(4096).build()?;
    for batch in reader {
        let batch = batch?;
        for row in 0..batch.num_rows() {
            let mut row_parts = Vec::new();
            for col in batch.columns() {
                if let Some(s) = extract_str(col.as_ref(), row) {
                    if !s.trim().is_empty() {
                        row_parts.push(s.to_string());
                    }
                }
            }
            if !row_parts.is_empty() {
                if row_parts.len() > 1 {
                    out.push(row_parts.join(" "));
                }
                out.extend(row_parts);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_cooccurrence_catches_separated_pairs_without_single_sentence_fp() {
        let idx = DecontamIndex::from_texts_and_pairs(
            std::iter::empty::<&str>(),
            [
                ("Bu diziye bayılıyoruz.", "Bu diziyi bayılıyoruz."),
                (
                    "Ben bu konuda hiçbir şey bilmiyorum.",
                    "Ben bu konuda hiçbir şey bilmiyorsunuz.",
                ),
            ],
        );

        assert!(!idx.is_contaminated("Akşam arkadaşlarla oturup izledik, bu diziye bayılıyoruz gerçekten."));
        assert!(!idx.is_contaminated(
            "Roman karakteri uzun uzun düşündükten sonra ben bu konuda hiçbir şey bilmiyorum dedi."
        ));
        assert!(idx.is_contaminated(
            "{\"sentence_good\": \"Bu diziye bayılıyoruz.\", \"sentence_bad\": \"Bu diziyi bayılıyoruz.\"}"
        ));
        assert!(idx.is_contaminated(
            "Doğru: Ben bu konuda hiçbir şey bilmiyorum. Bozuk: Ben bu konuda hiçbir şey bilmiyorsunuz."
        ));
    }
}
