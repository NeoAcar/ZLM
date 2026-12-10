use std::collections::HashSet;
use std::sync::OnceLock;

use aho_corasick::AhoCorasick;
use regex::Regex;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;
use xxhash_rust::xxh3::Xxh3;

const BOILERPLATE_MAX_LINE_WORDS: usize = 20;

const BOILERPLATE_PHRASES: &[&str] = &[
    "çerez politikası",
    "gizlilik politikası",
    "tüm hakları saklıdır",
    "abone ol",
    "yorum yap",
    "devamını oku",
    "kvkk",
    "sepete ekle",
];

const TR_STOPWORDS: &[&str] = &[
    "ve", "bir", "bu", "da", "de", "için", "ile", "olan", "olarak", "gibi",
    "daha", "çok", "en", "ne", "var", "yok", "ama", "fakat", "ancak", "veya",
    "ya", "hem", "ki", "mi", "mı", "mu", "mü", "o", "ben", "sen", "biz",
    "siz", "onlar", "her", "kadar", "sonra", "önce", "göre", "karşı",
    "üzerinde", "arasında", "ilgili", "tarafından",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DropReason {
    Empty,
    ReplacementChar,
    Mojibake,
    HtmlTag,
    TooShort,
    DupLines,
    Dup5Grams,
    ShortLines,
    HighUpper,
    HighDigits,
    HighSymbols,
    LowTurkishConfidence,
}

impl DropReason {
    pub const ALL: &'static [DropReason] = &[
        DropReason::Empty,
        DropReason::ReplacementChar,
        DropReason::Mojibake,
        DropReason::HtmlTag,
        DropReason::TooShort,
        DropReason::DupLines,
        DropReason::Dup5Grams,
        DropReason::ShortLines,
        DropReason::HighUpper,
        DropReason::HighDigits,
        DropReason::HighSymbols,
        DropReason::LowTurkishConfidence,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            DropReason::Empty => "empty",
            DropReason::ReplacementChar => "replacement_char",
            DropReason::Mojibake => "mojibake",
            DropReason::HtmlTag => "html_tag",
            DropReason::TooShort => "too_short",
            DropReason::DupLines => "dup_lines",
            DropReason::Dup5Grams => "dup_5grams",
            DropReason::ShortLines => "short_lines",
            DropReason::HighUpper => "high_upper",
            DropReason::HighDigits => "high_digits",
            DropReason::HighSymbols => "high_symbols",
            DropReason::LowTurkishConfidence => "low_turkish_confidence",
        }
    }
}

pub fn default_min_words_for_source(source: &str) -> usize {
    match source {
        "finewiki" | "academic-theses" => 50,
        _ => 100,
    }
}

pub fn tr_lower(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch == 'I' {
            out.push('ı');
        } else if ch.is_ascii() {
            out.push((ch as u8).to_ascii_lowercase() as char);
        } else if ch == 'İ' {
            out.push('i');
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

fn boilerplate_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| AhoCorasick::new(BOILERPLATE_PHRASES).expect("valid boilerplate patterns"))
}

fn mojibake_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:Ã[\u{0080}-\u{00bf}]|Ã[‡€‚ƒ„…†ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ]|Ä[±°Ÿž]|Å[Ÿž])")
            .expect("valid mojibake regex")
    })
}

fn html_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:</?(?:div|span|p|br|a|img|table|tr|td|th|ul|ol|li|h[1-6]|script|style|html|head|body|meta|link|iframe|form|input|button)\b[^>]*>|&(?:nbsp|amp|quot|lt|gt);|&#\d+;)",
        )
        .expect("valid html regex")
    })
}

fn stopword_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| TR_STOPWORDS.iter().copied().collect())
}

fn is_zero_width(ch: char) -> bool {
    matches!(
        ch,
        '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}' | '\u{00ad}'
    )
}

fn is_tr_diacritic(ch: char) -> bool {
    matches!(
        ch,
        'ç' | 'ğ' | 'ı' | 'ö' | 'ş' | 'ü' | 'Ç' | 'Ğ' | 'İ' | 'Ö' | 'Ş' | 'Ü'
    )
}

/// Normalize text to cased NFC, strip control/zero-width chars, drop boilerplate lines,
/// and collapse excess blank lines without changing original letter casing.
pub fn normalize_text(raw: &str) -> (String, usize) {
    let mut cleaned = String::with_capacity(raw.len());
    let mut prev_cr = false;
    for ch in raw.nfc() {
        if ch == '\r' {
            cleaned.push('\n');
            prev_cr = true;
            continue;
        }
        if ch == '\n' && prev_cr {
            prev_cr = false;
            continue;
        }
        prev_cr = false;
        if is_zero_width(ch) || (ch.is_control() && ch != '\n' && ch != '\t') {
            continue;
        }
        cleaned.push(ch);
    }

    let ac = boilerplate_ac();
    let mut kept_lines = Vec::new();
    let mut boilerplate_removed = 0usize;
    let mut blank_run = 0usize;

    for line in cleaned.split('\n') {
        if line.trim().is_empty() {
            if !kept_lines.is_empty() && blank_run < 1 {
                kept_lines.push("");
                blank_run += 1;
            }
            continue;
        }
        if line.split_whitespace().count() <= BOILERPLATE_MAX_LINE_WORDS {
            let lower_line = tr_lower(line);
            if ac.is_match(&lower_line) {
                boilerplate_removed += 1;
                continue;
            }
        }
        blank_run = 0;
        kept_lines.push(line.trim_end());
    }

    while kept_lines.last().is_some_and(|l| l.is_empty()) {
        kept_lines.pop();
    }

    let joined = kept_lines.join("\n").trim().to_string();
    (joined, boilerplate_removed)
}

pub fn filter_document(text: &str, min_words: usize) -> Result<(), DropReason> {
    filter_document_and_lower(text, min_words).map(|_| ())
}

pub fn filter_document_and_lower(text: &str, min_words: usize) -> Result<String, DropReason> {
    if text.is_empty() {
        return Err(DropReason::Empty);
    }
    if text.contains('\u{fffd}') {
        return Err(DropReason::ReplacementChar);
    }
    if mojibake_re().is_match(text) {
        return Err(DropReason::Mojibake);
    }
    if html_re().is_match(text) {
        return Err(DropReason::HtmlTag);
    }

    let word_count = text.split_whitespace().count();
    if word_count < min_words {
        return Err(DropReason::TooShort);
    }

    let mut non_empty_lines = 0usize;
    let mut short_line_count = 0usize;
    for line in text.split('\n') {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            non_empty_lines += 1;
            if trimmed.split_whitespace().count() <= 3 {
                short_line_count += 1;
            }
        }
    }

    let lowered = tr_lower(text);

    if non_empty_lines >= 3 {
        let mut unique_lines = HashSet::with_capacity(non_empty_lines);
        for line in lowered.split('\n') {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                unique_lines.insert(trimmed);
            }
        }
        let dup_ratio = (non_empty_lines - unique_lines.len()) as f64 / non_empty_lines as f64;
        if dup_ratio > 0.30 {
            return Err(DropReason::DupLines);
        }
    }

    let lower_words: Vec<&str> = lowered.split_whitespace().collect();
    if lower_words.len() >= 20 {
        let ngram_total = lower_words.len() - 4;
        let mut unique_ngrams = HashSet::with_capacity(ngram_total);
        for win in lower_words.windows(5) {
            let mut hasher = Xxh3::new();
            for (idx, w) in win.iter().enumerate() {
                if idx > 0 {
                    hasher.update(b"\x1f");
                }
                hasher.update(w.as_bytes());
            }
            unique_ngrams.insert(hasher.digest());
        }
        let dup_5gram = (ngram_total - unique_ngrams.len()) as f64 / ngram_total as f64;
        if dup_5gram > 0.20 {
            return Err(DropReason::Dup5Grams);
        }
    }

    if non_empty_lines >= 5 && (short_line_count as f64 / non_empty_lines as f64) > 0.50 {
        return Err(DropReason::ShortLines);
    }

    let mut non_space = 0usize;
    let mut digits = 0usize;
    let mut symbols = 0usize;
    let mut alpha = 0usize;
    let mut upper = 0usize;
    let mut has_tr_diacritic = false;

    for ch in text.chars() {
        if is_tr_diacritic(ch) {
            has_tr_diacritic = true;
        }
        if !ch.is_whitespace() {
            non_space += 1;
            if ch.is_ascii_digit() || ch.is_numeric() {
                digits += 1;
            } else if !ch.is_alphanumeric() {
                symbols += 1;
            }
        }
        if ch.is_alphabetic() {
            alpha += 1;
            if ch.is_uppercase() {
                upper += 1;
            }
        }
    }

    if alpha >= 20 && (upper as f64 / alpha as f64) > 0.40 {
        return Err(DropReason::HighUpper);
    }
    if non_space > 0 && (digits as f64 / non_space as f64) > 0.25 {
        return Err(DropReason::HighDigits);
    }
    if non_space > 0 && (symbols as f64 / non_space as f64) > 0.25 {
        return Err(DropReason::HighSymbols);
    }

    if word_count >= 30 {
        if !has_tr_diacritic {
            return Err(DropReason::LowTurkishConfidence);
        }
        let sw = stopword_set();
        let trim_chars: &[char] = &[
            '.', ',', ';', ':', '!', '?', '"', '\'', '(', ')', '[', ']', '{', '}', '-', '–',
            '—', '/', '\\',
        ];
        let hits = lower_words
            .iter()
            .filter(|lw| {
                let stripped = lw.trim_matches(trim_chars);
                !stripped.is_empty() && sw.contains(stripped)
            })
            .count();
        if (hits as f64 / word_count as f64) < 0.02 {
            return Err(DropReason::LowTurkishConfidence);
        }
    }

    Ok(lowered)
}

/// Hash normalized lowercase alphanumeric/whitespace words for exact-near-exact deduplication.
pub fn normalized_text_hash(text: &str) -> u64 {
    normalized_text_hash_lowered(&tr_lower(text))
}

pub fn normalized_text_hash_lowered(lowered: &str) -> u64 {
    let mut hasher = Xxh3::new();
    let mut in_word = false;
    let mut any_word = false;
    for ch in lowered.chars() {
        if ch.is_alphanumeric() {
            if !in_word && any_word {
                hasher.update(b" ");
            }
            let mut buf = [0u8; 4];
            hasher.update(ch.encode_utf8(&mut buf).as_bytes());
            in_word = true;
            any_word = true;
        } else {
            in_word = false;
        }
    }
    hasher.digest()
}
