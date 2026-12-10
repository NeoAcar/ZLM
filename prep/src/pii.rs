use std::borrow::Cow;
use std::sync::OnceLock;

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand::SeedableRng;
use regex::Regex;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::Xxh3;

const FIRST_NAMES: &[&str] = &[
    "ahmet", "mehmet", "mustafa", "ali", "hasan", "huseyin", "ibrahim", "ismail",
    "murat", "emre", "burak", "can", "kemal", "yusuf", "omer", "tarik",
    "ayse", "fatma", "zeynep", "elif", "meryem", "emine", "hatice", "selin",
    "deniz", "ece", "gamze", "merve", "buse", "defne", "irem", "melis",
];

const LAST_NAMES: &[&str] = &[
    "yilmaz", "kaya", "demir", "celik", "sahin", "yildiz", "yildirim", "ozturk",
    "aydin", "ozdemir", "arslan", "dogan", "kilic", "aslan", "cetin", "kara",
    "koc", "kurt", "ozkan", "simsek", "polat", "ozcan", "korkmaz", "cakir",
    "erdogan", "yavuz", "can", "acar", "sen", "aksoy", "akbas", "guler",
];

const EMAIL_DOMAINS: &[&str] = &["example.com", "example.org", "example.net"];

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PiiStats {
    pub emails: u64,
    pub phones: u64,
    pub tckns: u64,
    pub ipv4s: u64,
}

impl PiiStats {
    pub fn merge(&mut self, other: PiiStats) {
        self.emails += other.emails;
        self.phones += other.phones;
        self.tckns += other.tckns;
        self.ipv4s += other.ipv4s;
    }
}

fn email_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
            .expect("valid email regex")
    })
}

fn phone_tr_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:\+90[\s.-]?|0[\s.-]?)(?:\(\s*[2-5]\d{2}\s*\)|[2-5]\d{2})[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}",
        )
        .expect("valid phone regex")
    })
}

fn tckn_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[1-9]\d{10}").expect("valid tckn regex"))
}

fn ipv4_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:\d{1,3}\.){3}\d{1,3}").expect("valid ipv4 regex"))
}

pub fn is_valid_tckn(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 11 || !bytes.iter().all(|b| b.is_ascii_digit()) || bytes[0] == b'0' {
        return false;
    }
    let mut d = [0i32; 11];
    for (i, &b) in bytes.iter().enumerate() {
        d[i] = (b - b'0') as i32;
    }
    let odd_sum = d[0] + d[2] + d[4] + d[6] + d[8];
    let even_sum = d[1] + d[3] + d[5] + d[7];
    let d10 = (odd_sum * 7 - even_sum).rem_euclid(10);
    let d11 = d[..10].iter().sum::<i32>() % 10;
    d[9] == d10 && d[10] == d11
}

pub fn is_valid_ipv4(value: &str) -> bool {
    let mut count = 0usize;
    for part in value.split('.') {
        if part.is_empty() || part.len() > 3 || part.parse::<u8>().is_err() {
            return false;
        }
        count += 1;
    }
    count == 4
}

fn rng_for(seed: u64, doc_id: u64, tag: u8, idx: u64) -> ChaCha8Rng {
    let mut h = Xxh3::new();
    h.update(&seed.to_le_bytes());
    h.update(&doc_id.to_le_bytes());
    h.update(&[tag]);
    h.update(&idx.to_le_bytes());
    ChaCha8Rng::seed_from_u64(h.digest())
}

fn has_digit_boundaries(text: &str, start: usize, end: usize) -> bool {
    let bytes = text.as_bytes();
    let left_ok = start == 0 || !bytes[start - 1].is_ascii_digit();
    let right_ok = end == bytes.len() || !bytes[end].is_ascii_digit();
    left_ok && right_ok
}

fn synthetic_email(rng: &mut ChaCha8Rng) -> String {
    let first = FIRST_NAMES[rng.gen_range(0..FIRST_NAMES.len())];
    let last = LAST_NAMES[rng.gen_range(0..LAST_NAMES.len())];
    let domain = EMAIL_DOMAINS[rng.gen_range(0..EMAIL_DOMAINS.len())];
    let sep = if rng.gen_bool(0.75) { "." } else { "_" };
    if rng.gen_bool(0.45) {
        let num: u16 = rng.gen_range(10..999);
        format!("{first}{sep}{last}{num}@{domain}")
    } else {
        format!("{first}{sep}{last}@{domain}")
    }
}

fn synthetic_phone(matched: &str, rng: &mut ChaCha8Rng) -> String {
    let intl = matched.starts_with("+90");
    let has_parens = matched.contains('(');
    let sep = if matched.contains('-') {
        "-"
    } else if matched.contains('.') {
        "."
    } else if matched.contains(' ') {
        " "
    } else {
        ""
    };
    let is_mobile = matched
        .chars()
        .filter(|c| c.is_ascii_digit())
        .skip(if intl { 2 } else { 1 })
        .next()
        == Some('5');

    let prefix = if intl {
        if sep.is_empty() { "+90" } else { "+90 " }
    } else {
        "0"
    };

    let (area, mid) = if is_mobile {
        ("500", format!("{:03}", rng.gen_range(100..999)))
    } else {
        let ac = if rng.gen_bool(0.5) { "212" } else { "312" };
        (ac, "000".to_string())
    };

    let d1: u8 = rng.gen_range(10..99);
    let d2: u8 = rng.gen_range(10..99);
    let area_part = if has_parens {
        format!("({area})")
    } else {
        area.to_string()
    };
    let head = if intl || has_parens {
        format!("{prefix}{area_part}")
    } else {
        format!("0{area_part}")
    };
    if sep.is_empty() {
        format!("{head}{mid}{d1:02}{d2:02}")
    } else {
        format!("{head}{sep}{mid}{sep}{d1:02}{sep}{d2:02}")
    }
}

fn synthetic_tckn(rng: &mut ChaCha8Rng) -> String {
    let mut digits = [0u8; 11];
    digits[0] = rng.gen_range(1..=9);
    for d in &mut digits[1..] {
        *d = rng.gen_range(0..=9);
    }
    let mut s: String = digits.iter().map(|d| (b'0' + *d) as char).collect();
    if is_valid_tckn(&s) {
        digits[10] = (digits[10] + 1) % 10;
        s = digits.iter().map(|d| (b'0' + *d) as char).collect();
    }
    s
}

fn synthetic_ipv4(rng: &mut ChaCha8Rng) -> String {
    let prefix = match rng.gen_range(0..3) {
        0 => "192.0.2",
        1 => "198.51.100",
        _ => "203.0.113",
    };
    let host: u8 = rng.gen_range(1..=254);
    format!("{prefix}.{host}")
}

fn replace_in_place_cow<'a, F>(
    input: Cow<'a, str>,
    re: &Regex,
    check_boundary: bool,
    mut make_replacement: F,
) -> (Cow<'a, str>, u64)
where
    F: FnMut(&str, u64) -> Option<String>,
{
    let text = input.as_ref();
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut count = 0u64;

    for m in re.find_iter(text) {
        if check_boundary && !has_digit_boundaries(text, m.start(), m.end()) {
            continue;
        }
        if let Some(repl) = make_replacement(m.as_str(), count) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..m.start()]);
            buf.push_str(&repl);
            last = m.end();
            count += 1;
        }
    }
    match out {
        None => (input, 0),
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            (Cow::Owned(buf), count)
        }
    }
}

pub fn mask_pii(text: &str, seed: u64, doc_id: u64) -> (String, PiiStats) {
    let mut stats = PiiStats::default();
    let mut cur = Cow::Borrowed(text);

    if cur.contains('@') {
        let (next, emails) = replace_in_place_cow(cur, email_re(), false, |_, idx| {
            let mut rng = rng_for(seed, doc_id, 1, idx);
            Some(synthetic_email(&mut rng))
        });
        cur = next;
        stats.emails = emails;
    }

    let (next, phones) = replace_in_place_cow(cur, phone_tr_re(), true, |matched, idx| {
        let mut rng = rng_for(seed, doc_id, 2, idx);
        Some(synthetic_phone(matched, &mut rng))
    });
    cur = next;
    stats.phones = phones;

    let (next, tckns) = replace_in_place_cow(cur, tckn_re(), true, |matched, idx| {
        if !is_valid_tckn(matched) {
            return None;
        }
        let mut rng = rng_for(seed, doc_id, 3, idx);
        Some(synthetic_tckn(&mut rng))
    });
    cur = next;
    stats.tckns = tckns;

    if cur.contains('.') {
        let (next, ipv4s) = replace_in_place_cow(cur, ipv4_re(), true, |matched, idx| {
            if !is_valid_ipv4(matched) {
                return None;
            }
            let mut rng = rng_for(seed, doc_id, 4, idx);
            Some(synthetic_ipv4(&mut rng))
        });
        cur = next;
        stats.ipv4s = ipv4s;
    }

    (cur.into_owned(), stats)
}
