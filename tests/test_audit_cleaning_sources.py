import unicodedata
import unittest

from scripts import audit_cleaning_sources as audit


class AuditCleaningSourcesTest(unittest.TestCase):
    def test_is_valid_tckn(self):
        self.assertTrue(audit.is_valid_tckn("10000000146"))
        self.assertFalse(audit.is_valid_tckn("10000000147"))
        self.assertFalse(audit.is_valid_tckn("01234567890"))
        self.assertFalse(audit.is_valid_tckn("1000000014"))
        self.assertFalse(audit.is_valid_tckn("100000001460"))
        self.assertFalse(audit.is_valid_tckn("1000000014a"))

    def test_normalization_hygiene_and_mojibake(self):
        nfd_text = unicodedata.normalize("NFD", "Türkçe çalışma metni ve \r\n satır\u200b sonu\ufffd\x07")
        res = audit.analyze_text(nfd_text)
        flags = res["flags"]
        self.assertTrue(flags["non_nfc"])
        self.assertTrue(flags["replacement_char"])
        self.assertTrue(flags["control_char"])
        self.assertTrue(flags["zero_width_char"])
        self.assertTrue(flags["crlf"])

        moji = audit.analyze_text("TÃ¼rkiye'de yaÅŸayan insanlar iÃ§in gÃ¼zel bir gÃ¼n.")
        self.assertTrue(moji["flags"]["mojibake"])

    def test_format_and_pii_signals(self):
        text = (
            "<div>Merhaba &nbsp; dünya</div> "
            "Detaylar https://example.com ve http://a.tr ve www.test.org adresinde. "
            "E-posta: ali.veli@example.com, tel: +90 (532) 123 45 67, "
            "TC: 10000000146, IP: 192.168.1.10"
        )
        flags = audit.analyze_text(text)["flags"]
        self.assertTrue(flags["html_tag"])
        self.assertTrue(flags["url_any"])
        self.assertTrue(flags["url_ge_3"])
        self.assertTrue(flags["email"])
        self.assertTrue(flags["phone_tr"])
        self.assertTrue(flags["tckn_valid"])
        self.assertTrue(flags["ipv4"])

    def test_repetition_and_boilerplate(self):
        repeated_lines = "\n".join(["Aynı satır burada tekrar ediyor."] * 4 + ["Farklı satır"])
        self.assertTrue(audit.analyze_text(repeated_lines)["flags"]["dup_line_gt_30"])

        repeated_5gram = " ".join(["bu çok uzun bir cümle"] * 8)
        self.assertTrue(audit.analyze_text(repeated_5gram)["flags"]["dup_5gram_gt_20"])

        bp = "Haber metni devamı için Çerez Politikası ve KVKK metnini okuyun."
        self.assertTrue(audit.analyze_text(bp)["flags"]["boilerplate_phrase"])

    def test_turkish_language_confidence(self):
        english = " ".join(["This is a long English paragraph with many common words and no Turkish."] * 5)
        en_flags = audit.analyze_text(english)["flags"]
        self.assertTrue(en_flags["zero_tr_diacritic"])
        self.assertTrue(en_flags["low_tr_stopword"])

        turkish = (
            "Bu paragraf Türkçe dilinde yazılmış olup içinde birçok temel bağlaç ve "
            "Türkçe karakterler barındırmaktadır; ayrıca cümle yapısı da doğaldır ve "
            "okuyucu için gayet anlaşılır bir örnek oluşturmaktadır."
        )
        tr_flags = audit.analyze_text(turkish)["flags"]
        self.assertFalse(tr_flags["zero_tr_diacritic"])
        self.assertFalse(tr_flags["low_tr_stopword"])

    def test_spam_categories_and_redaction(self):
        spam = (
            "İstanbul VIP escort hizmeti ve canlı sohbet hattı! "
            "Hemen deneme bonusu al, sepete ekle ve üye ol. "
            "İletişim ali@test.com 0532 111 22 33 10000000146 10.0.0.1"
        )
        flags = audit.analyze_text(spam)["flags"]
        self.assertTrue(flags["escort_adult"])
        self.assertTrue(flags["dating_chat_spam"])
        self.assertTrue(flags["gambling_betting"])
        self.assertTrue(flags["commercial_listing"])

        excerpt = audit.format_excerpt(spam, limit=400)
        self.assertIn("[EMAIL]", excerpt)
        self.assertIn("[PHONE]", excerpt)
        self.assertIn("[TCKN]", excerpt)
        self.assertIn("[IP]", excerpt)
        self.assertNotIn("ali@test.com", excerpt)
        self.assertNotIn("10000000146", excerpt)
        self.assertNotIn("0532 111 22 33", excerpt)


if __name__ == "__main__":
    unittest.main()
