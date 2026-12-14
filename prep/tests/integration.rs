use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use arrow::array::UInt64Array;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

use zlm_prep::decontam::DecontamIndex;
use zlm_prep::dedup::{
    mhb_path_for_parquet, mod_mersenne61, read_mhb_header, run_dedup, MinHashHasher, MERSENNE_61,
};
use zlm_prep::io::{
    expand_clean_work_units, extract_str, read_parquet_row_group_records, CleanWorkUnit, Document,
    ParquetShardWriter,
};
use zlm_prep::pii::{is_valid_ipv4, is_valid_tckn, mask_pii};
use zlm_prep::text::{filter_document, normalize_text, normalized_text_hash, tr_lower, DropReason};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("zlm_prep_{name}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn valid_turkish_paragraph(extra: &str) -> String {
    format!(
        "Bu uzun Türkçe paragraf içinde birçok temel bağlaç ile açık ve anlaşılır ifadeler yer almaktadır; \
         ayrıca bilimsel çalışmalar ve günlük hayat üzerine yazılmış cümleler de bulunmaktadır. \
         İstanbul Üniversitesi ve Ankara'daki araştırma merkezleri bu konuda önemli projeler yürütmektedir. \
         Veri temizleme süreci için her bir doküman dikkatle incelenir ve kaliteli metinler seçilir. \
         Büyük küçük harf yapısı olduğu gibi korunur ve cümle akışı bozulmaz. {extra}"
    )
}

#[test]
fn test_normalization_and_cased_preservation() {
    let raw = "İSTANBUL ve IĞDIR\r\n\r\n\r\n\u{200b}Türkçe\x07 Metin\u{00ad}\nÇerez Politikası için tıklayın.\nSon satır.";
    let (norm, bp_removed) = normalize_text(raw);
    assert_eq!(bp_removed, 1);
    assert!(norm.contains("İSTANBUL ve IĞDIR"));
    assert!(norm.contains("Türkçe Metin"));
    assert!(!norm.contains('\r'));
    assert!(!norm.contains('\u{200b}'));
    assert!(!norm.contains('\u{00ad}'));
    assert!(!norm.contains('\x07'));
    assert!(!norm.contains("Çerez Politikası"));
    assert!(!norm.contains("\n\n\n"));
    assert_eq!(tr_lower("IĞDIR İSTANBUL"), "ığdır istanbul");
}

#[test]
fn test_boilerplate_guard_preserves_long_single_line_doc() {
    let long_single_line = "Türkiye'de KVKK kapsamında kişisel verilerin korunması hakkında hazırlanan bu uzun makale, \
                            şirketlerin veri işleme süreçlerini ve kullanıcıların haklarını ayrıntılı biçimde incelemektedir; \
                            ayrıca okurlar bültene abone ol bağlantısı hakkında da teknik bilgiler bulabilirler.";
    assert!(long_single_line.split_whitespace().count() > 20);
    let (norm, bp_removed) = normalize_text(long_single_line);
    assert_eq!(bp_removed, 0);
    assert_eq!(norm, long_single_line);
}

#[test]
fn test_all_drop_reasons() {
    assert_eq!(filter_document("", 10), Err(DropReason::Empty));
    assert_eq!(
        filter_document("Bozuk karakter \u{fffd} burada.", 2),
        Err(DropReason::ReplacementChar)
    );
    assert_eq!(
        filter_document("TâbiÃ»n devri ve yaÅŸanan olaylar.", 2),
        Err(DropReason::Mojibake)
    );
    assert_eq!(
        filter_document("<div>Merhaba dünya</div>", 1),
        Err(DropReason::HtmlTag)
    );
    assert_eq!(filter_document("Kısa metin.", 10), Err(DropReason::TooShort));

    let dup_lines = [
        "Bu satır aynen tekrar ediyor.",
        "Bu satır aynen tekrar ediyor.",
        "Bu satır aynen tekrar ediyor.",
        "Farklı bir satır da burada var.",
    ]
    .join("\n");
    assert_eq!(filter_document(&dup_lines, 5), Err(DropReason::DupLines));

    let dup_5gram = vec!["bu tekrar eden çok uzun cümle"; 10].join(" ");
    assert_eq!(filter_document(&dup_5gram, 10), Err(DropReason::Dup5Grams));

    let short_lines = [
        "Bir iki",
        "Üç dört",
        "Beş altı",
        "Yedi sekiz",
        "Dokuz on",
        "Bu tek uzun satır cümlesi.",
    ]
    .join("\n");
    assert_eq!(filter_document(&short_lines, 5), Err(DropReason::ShortLines));

    let high_upper = "BU METİN TAMAMEN BÜYÜK HARFLERDEN OLUŞMAKTADIR VE ÇOK GÜRÜLTÜLÜDÜR.";
    assert_eq!(filter_document(high_upper, 5), Err(DropReason::HighUpper));

    let high_digits = "123456 789012 345678 901234 567890 sayı";
    assert_eq!(filter_document(high_digits, 3), Err(DropReason::HighDigits));

    let high_symbols = "!!! ### $$$ %%% &&& *** +++ === ??? --- kelime";
    assert_eq!(filter_document(high_symbols, 3), Err(DropReason::HighSymbols));

    let english = "Modern distributed data processing pipelines rely on columnar storage formats, \
                   parallel hash partitioning, and deterministic filtering rules to clean massive web corpora \
                   efficiently across dozens of processor cores without sacrificing memory bandwidth or reproducibility.";
    assert_eq!(
        filter_document(&english, 10),
        Err(DropReason::LowTurkishConfidence)
    );

    let ok_doc = valid_turkish_paragraph("");
    assert_eq!(filter_document(&ok_doc, 30), Ok(()));
}

#[test]
fn test_synthetic_pii_masking() {
    assert!(is_valid_tckn("10000000146"));
    assert!(!is_valid_tckn("10000000147"));
    assert!(is_valid_ipv4("192.168.1.10"));
    assert!(!is_valid_ipv4("256.1.1.1"));

    let sample = "İletişim ali.veli@univ.edu.tr ve +90 (532) 123 45 67, ayrıca 0212-555-44-33. \
                  TC: 10000000146 (geçersiz 10000000147 kalmalı), IP: 193.140.10.5.";
    let (masked1, stats1) = mask_pii(sample, 137, 10);
    let (masked1_repeat, _) = mask_pii(sample, 137, 10);
    let (masked2, _) = mask_pii(sample, 137, 99);

    assert_eq!(masked1, masked1_repeat);
    assert_ne!(masked1, masked2);
    assert_eq!(stats1.emails, 1);
    assert_eq!(stats1.phones, 2);
    assert_eq!(stats1.tckns, 1);
    assert_eq!(stats1.ipv4s, 1);

    assert!(!masked1.contains("ali.veli@univ.edu.tr"));
    assert!(
        masked1.contains("@example.com")
            || masked1.contains("@example.org")
            || masked1.contains("@example.net")
    );
    assert!(!masked1.contains("532"));
    assert!(masked1.contains("+90 (500)"));
    assert!(masked1.contains("0212-000-") || masked1.contains("0312-000-"));
    assert!(!masked1.contains("10000000146"));
    assert!(masked1.contains("10000000147"));
    assert!(!masked1.contains("193.140.10.5"));
    assert!(
        masked1.contains("192.0.2.")
            || masked1.contains("198.51.100.")
            || masked1.contains("203.0.113.")
    );
}

#[test]
fn test_decontamination_index() {
    let idx = DecontamIndex::from_texts(vec![
        "Türkiye Cumhuriyeti'nin başkenti hangi şehirdir ve hangi coğrafi bölgede yer almaktadır lütfen belirtiniz",
        "Osmanlı Devleti kaç yılında kurulmuştur belirtiniz",
    ]);
    assert_eq!(idx.source_texts, 2);
    assert!(idx.is_contaminated(
        "Tarih dersinde soruldu: Türkiye Cumhuriyeti'nin başkenti hangi şehirdir ve hangi coğrafi bölgede yer almaktadır lütfen belirtiniz ek bilgi."
    ));
    assert!(idx.is_contaminated(
        "Bu soru şöyleydi: Osmanlı Devleti kaç yılında kurulmuştur belirtiniz, cevabı Ankara değildir."
    ));
    assert!(!idx.is_contaminated(&valid_turkish_paragraph("")));
}

#[test]
fn test_end_to_end_parquet_dedup_priority_decontam_and_pii() {
    let root = temp_dir("e2e");
    let stage1_dir = root.join("stage1");
    let stage2_dir = root.join("stage2");
    let work_dir = root.join("work");

    let shared_base = valid_turkish_paragraph(
        "Kuantum mekaniği ve istatistiksel fizik alanında yapılan bu kapsamlı çalışma temel ilkeleri açıklar."
    );
    let near_dup = format!("{shared_base} Ek olarak birkaç kelime daha eklendi.");
    let contaminated = "Tarih boyunca Anadolu toprakları pek çok medeniyete ev sahipliği yapmıştır ve \
                        zengin kültürel mirasıyla dikkat çekmektedir. Arkeolojik kazılar binlerce yıllık yerleşim \
                        izlerini gün yüzüne çıkarmaya devam etmektedir. Sınav sorusu: Türkiye Cumhuriyeti hangi \
                        kıtalar arasında köprü konumunda yer alan bir ülkedir? Coğrafi konumu nedeniyle stratejik önem taşır.";
    let with_pii = "Üniversitemizin bahar dönemi bilimsel araştırma bursu başvuruları önümüzdeki pazartesi günü \
                    başlayacaktır. Adayların transkript ve referans mektuplarını eksiksiz biçimde sisteme yüklemeleri \
                    gerekmektedir. Başvuru için ahmet@kurum.org adresine yazın veya 10000000146 numarasını kullanın.";

    let docs = vec![
        Document {
            doc_id: 1,
            source: "tascib".to_string(),
            source_doc_id: "t1".to_string(),
            char_len: shared_base.chars().count() as u32,
            word_len: shared_base.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&shared_base),
            text: shared_base.clone(),
        },
        Document {
            doc_id: 2,
            source: "finewiki".to_string(),
            source_doc_id: "w1".to_string(),
            char_len: near_dup.chars().count() as u32,
            word_len: near_dup.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&near_dup),
            text: near_dup,
        },
        Document {
            doc_id: 3,
            source: "tascib".to_string(),
            source_doc_id: "t2".to_string(),
            char_len: shared_base.chars().count() as u32,
            word_len: shared_base.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&shared_base),
            text: shared_base,
        },
        Document {
            doc_id: 4,
            source: "finepdfs".to_string(),
            source_doc_id: "p1".to_string(),
            char_len: contaminated.chars().count() as u32,
            word_len: contaminated.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&contaminated),
            text: contaminated.to_string(),
        },
        Document {
            doc_id: 5,
            source: "finepdfs".to_string(),
            source_doc_id: "p2".to_string(),
            char_len: with_pii.chars().count() as u32,
            word_len: with_pii.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&with_pii),
            text: with_pii.to_string(),
        },
    ];

    let mut writer = ParquetShardWriter::new(&stage1_dir, 10).expect("writer");
    writer.write_docs(&docs).expect("write");
    writer.finish().expect("finish");

    let decontam = DecontamIndex::from_texts(vec![
        "Türkiye Cumhuriyeti hangi kıtalar arasında köprü konumunda yer alan bir ülkedir?",
    ]);

    let report = run_dedup(
        &[stage1_dir],
        &stage2_dir,
        &work_dir,
        8,
        137,
        10,
        Some(&decontam),
        true,
    )
    .expect("run_dedup");

    assert_eq!(report.input_rows, 5);
    assert_eq!(report.exact_dup_dropped, 1);
    assert_eq!(report.near_dup_dropped, 1);
    assert_eq!(report.decontam_dropped, 1);
    assert_eq!(report.kept_rows, 2);
    assert_eq!(report.pii_masked.emails, 1);
    assert_eq!(report.pii_masked.tckns, 1);

    let shard_path = stage2_dir.join("part-000000.parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(shard_path).expect("open"))
        .expect("builder")
        .build()
        .expect("reader");

    let mut kept_ids = Vec::new();
    let mut kept_texts = Vec::new();
    for batch in reader {
        let batch = batch.expect("batch");
        assert_eq!(batch.schema().fields().len(), 7);
        let src_ids = batch.column(batch.schema().index_of("source_doc_id").expect("col"));
        let texts = batch.column(batch.schema().index_of("text").expect("col"));
        for r in 0..batch.num_rows() {
            kept_ids.push(extract_str(src_ids.as_ref(), r).expect("id").to_string());
            kept_texts.push(extract_str(texts.as_ref(), r).expect("text").to_string());
        }
    }
    kept_ids.sort();
    assert_eq!(kept_ids, vec!["p2", "w1"]);
    assert!(kept_texts.iter().all(|t| !t.contains("ahmet@kurum.org") && !t.contains("10000000146")));

    fs::remove_dir_all(&root).ok();
}

#[test]
fn test_json_shards_dedup_against_read_only_reference() {
    let root = temp_dir("reference");
    let old_data = root.join("reference");
    let new_data = root.join("stage1");
    let exact = "Müzelerde sergilenen eserlerin korunması için nem ve sıcaklık düzenli olarak ölçülür. +                 Restorasyon uzmanları vitrinlerdeki aydınlatmayı dikkatle ayarlar.";
    let near = valid_turkish_paragraph(
        "Kuantum mekaniği ve istatistiksel fizik alanında yapılan bu kapsamlı çalışma temel ilkeleri açıklar.",
    );
    let near_candidate = format!("{near} Ek olarak birkaç kelime daha eklendi.");
    assert_ne!(normalized_text_hash(&near), normalized_text_hash(&near_candidate));
    assert!(MinHashHasher::new(137).band_hashes(&near).iter()
        .zip(MinHashHasher::new(137).band_hashes(&near_candidate))
        .any(|(a, b)| *a == b));
    let novel = "Yağmurdan sonra bahçeye çıkan çocuklar küçük salyangozları görünce şaşırdı. +                 Birlikte ağaçların gölgesinde oyun oynayıp topladıkları yapraklarla resim yaptılar.";
    let bin = env!("CARGO_BIN_EXE_zlm-prep");
    for (source, dir, rows) in [
        ("finewiki", old_data.clone(), vec![exact, near.as_str()]),
        ("bilge-math", new_data.join("math"), vec![exact, near_candidate.as_str(), novel]),
        ("bilge-stories", new_data.join("stories"), vec![novel]),
    ] {
        let input = root.join(format!("{source}.json"));
        let jsonl = rows.iter().map(|text| serde_json::json!({ "text": text }).to_string())
            .collect::<Vec<_>>().join("\n");
        fs::write(&input, jsonl).unwrap();
        let clean = Command::new(bin).arg("clean").arg("--input").arg(input)
            .args(["--source", source, "--min-words", "5", "--threads", "1", "--output"])
            .arg(dir).output().unwrap();
        assert!(clean.status.success(), "{}", String::from_utf8_lossy(&clean.stderr));
    }

    let reference_shard = old_data.join("part-000000.parquet");
    let old_bytes = fs::read(&reference_shard).unwrap();
    let output = root.join("clean");
    let result = Command::new(bin).arg("dedup").arg("--input").arg(new_data)
        .arg("--reference").arg(old_data).arg("--output").arg(&output)
        .arg("--work-dir").arg(root.join("work")).args(["--buckets", "8", "--threads", "1"])
        .output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["input_rows"], 4);
    assert_eq!(report["exact_dup_dropped"], 2);
    assert_eq!(report["near_dup_dropped"], 1);
    assert_eq!(report["kept_rows"], 1);
    assert_eq!(old_bytes, fs::read(reference_shard).unwrap());
    let reader = ParquetRecordBatchReaderBuilder::try_new(
        fs::File::open(output.join("part-000000.parquet")).unwrap(),
    ).unwrap().build().unwrap();
    let batch = reader.into_iter().next().unwrap().unwrap();
    assert_eq!(extract_str(batch.column_by_name("text").unwrap().as_ref(), 0), Some(novel));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn test_mersenne61_reduction_matches_u128_mod() {
    let m = MERSENNE_61 as u128;
    let edge_cases = [
        0u128,
        1,
        m - 1,
        m,
        m + 1,
        2 * m - 1,
        2 * m,
        m * m,
        m * m + m - 1,
        u128::MAX - 1,
        u128::MAX,
    ];
    for v in edge_cases {
        assert_eq!(mod_mersenne61(v), (v % m) as u64, "failed on {v}");
    }
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..10_000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let a = ((state >> 3) % MERSENNE_61) | 1;
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = (state >> 2) % MERSENNE_61;
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let b = (state >> 1) % MERSENNE_61;
        let v = (a as u128) * (x as u128) + (b as u128);
        assert_eq!(mod_mersenne61(v), (v % m) as u64);
    }
}

#[test]
fn test_row_group_clean_emit_minhash_matches_plain_dedup() {
    let root = temp_dir("mhb_rg");
    let raw_parquet = root.join("multi_rg.parquet");
    let plain_s1 = root.join("plain_s1");
    let mhb_s1 = root.join("mhb_s1");
    let plain_out = root.join("plain_out");
    let mhb_out = root.join("mhb_out");
    let work_plain = root.join("work_plain");
    let work_mhb = root.join("work_mhb");

    let base = valid_turkish_paragraph(
        "Elektromanyetik dalgalar ve optik sistemler modern haberleşme altyapısının temelini oluşturur.",
    );
    let near = format!("{base} Ek deney sonuçları da rapora dahil edilmiştir.");
    let other1 = valid_turkish_paragraph(
        "Anadolu mutfağının bölgesel çeşitliliği coğrafi iklim koşullarıyla doğrudan bağlantılıdır.",
    );
    let other2 = valid_turkish_paragraph(
        "Deniz taşımacılığı küresel ticaret ağlarının en ekonomik ve yaygın bileşeni olmayı sürdürür.",
    );
    let contam = valid_turkish_paragraph(
        "Türkiye Cumhuriyeti hangi kıtalar arasında köprü konumunda yer alan bir ülkedir?",
    );

    let docs = vec![
        Document {
            doc_id: 10,
            source: "tascib".to_string(),
            source_doc_id: "r0".to_string(),
            char_len: base.chars().count() as u32,
            word_len: base.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&base),
            text: base.clone(),
        },
        Document {
            doc_id: 11,
            source: "finewiki".to_string(),
            source_doc_id: "r1".to_string(),
            char_len: near.chars().count() as u32,
            word_len: near.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&near),
            text: near,
        },
        Document {
            doc_id: 12,
            source: "tascib".to_string(),
            source_doc_id: "r2".to_string(),
            char_len: base.chars().count() as u32,
            word_len: base.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&base),
            text: base,
        },
        Document {
            doc_id: 13,
            source: "finepdfs".to_string(),
            source_doc_id: "r3".to_string(),
            char_len: other1.chars().count() as u32,
            word_len: other1.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&other1),
            text: other1,
        },
        Document {
            doc_id: 14,
            source: "academic-theses".to_string(),
            source_doc_id: "r4".to_string(),
            char_len: other2.chars().count() as u32,
            word_len: other2.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&other2),
            text: other2,
        },
        Document {
            doc_id: 15,
            source: "tascib".to_string(),
            source_doc_id: "r5".to_string(),
            char_len: contam.chars().count() as u32,
            word_len: contam.split_whitespace().count() as u32,
            text_hash: normalized_text_hash(&contam),
            text: contam,
        },
    ];

    {
        let schema = zlm_prep::io::document_schema();
        let props = WriterProperties::builder().set_max_row_group_size(2).build();
        let file = fs::File::create(&raw_parquet).expect("create raw parquet");
        let mut aw = ArrowWriter::try_new(file, schema, Some(props)).expect("aw");
        let tmp_dir = root.join("tmp_split");
        let mut pw = ParquetShardWriter::new(&tmp_dir, 100).expect("pw");
        pw.write_docs(&docs).expect("write");
        pw.finish().expect("finish");
        let reader = ParquetRecordBatchReaderBuilder::try_new(
            fs::File::open(tmp_dir.join("part-000000.parquet")).expect("open"),
        )
        .expect("b")
        .with_batch_size(2)
        .build()
        .expect("r");
        for batch in reader {
            aw.write(&batch.expect("batch")).expect("write rg");
        }
        aw.close().expect("close");
    }

    let units = expand_clean_work_units(&[raw_parquet]).expect("expand");
    assert_eq!(units.len(), 3);
    let mut read_back = Vec::new();
    for unit in units {
        if let CleanWorkUnit::ParquetRowGroup {
            path,
            row_group,
            row_offset,
        } = unit
        {
            read_parquet_row_group_records(&path, row_group, row_offset, "text", Some("source_doc_id"), |id, txt| {
                read_back.push((id, txt));
                Ok(())
            })
            .expect("rg read");
        }
    }
    assert_eq!(read_back.len(), 6);

    let hasher = MinHashHasher::new(137);
    let bands: Vec<[u64; 14]> = docs.iter().map(|d| hasher.band_hashes(&d.text)).collect();

    let mut plain_writer = ParquetShardWriter::new(&plain_s1, 10).expect("pw");
    plain_writer.write_docs(&docs).expect("write");
    plain_writer.finish().expect("finish");

    let mut mhb_writer = ParquetShardWriter::new_with_minhash(&mhb_s1, 10, Some(137)).expect("mw");
    mhb_writer.write_docs_with_bands(&docs, Some(&bands)).expect("write");
    mhb_writer.finish().expect("finish");

    let mhb_sidecar = mhb_path_for_parquet(&mhb_s1.join("part-000000.parquet"));
    assert!(mhb_sidecar.is_file());
    assert_eq!(read_mhb_header(&mhb_sidecar).expect("hdr"), (137, 6));

    let decontam = DecontamIndex::from_texts(vec![
        "Türkiye Cumhuriyeti hangi kıtalar arasında köprü konumunda yer alan bir ülkedir?",
    ]);
    let rep_plain = run_dedup(&[plain_s1], &plain_out, &work_plain, 8, 137, 10, Some(&decontam), true)
        .expect("plain dedup");
    let rep_mhb = run_dedup(&[mhb_s1], &mhb_out, &work_mhb, 8, 137, 10, Some(&decontam), true)
        .expect("mhb dedup");

    assert_eq!(rep_plain.exact_dup_dropped, rep_mhb.exact_dup_dropped);
    assert_eq!(rep_plain.near_dup_dropped, rep_mhb.near_dup_dropped);
    assert_eq!(rep_plain.decontam_dropped, rep_mhb.decontam_dropped);
    assert_eq!(rep_plain.kept_rows, rep_mhb.kept_rows);
    assert_eq!(rep_plain.kept_words, rep_mhb.kept_words);

    let read_ids = |dir: PathBuf| -> Vec<u64> {
        let mut out = Vec::new();
        let r = ParquetRecordBatchReaderBuilder::try_new(
            fs::File::open(dir.join("part-000000.parquet")).expect("open"),
        )
        .expect("b")
        .build()
        .expect("r");
        for batch in r {
            let b = batch.expect("batch");
            let col = b.column(0).as_any().downcast_ref::<UInt64Array>().expect("u64");
            for i in 0..b.num_rows() {
                out.push(col.value(i));
            }
        }
        out.sort();
        out
    };
    assert_eq!(read_ids(plain_out), read_ids(mhb_out));

    fs::remove_dir_all(&root).ok();
}
