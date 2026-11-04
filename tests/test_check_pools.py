"""Tests for scripts/check_pools.py. Run: python3 -m unittest discover -s tests"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_pools  # noqa: E402

GOOD = """# Book
## Chapter 9 Question Pool: Test
*Book pages 10–12 · 2 candidate questions · Tick "Keep"*

---

### 1. [Basic] Multiple choice
- [ ] Keep

Question?

A. one
B. two
C. three
D. four

> **Answer:** B. two
> **Page:** 11

---

### 2. [Advanced] True or false
- [x] Keep

Statement.

> **Answer:** False. Because.
> **Page:** 10–12
"""


def run(text):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "Chapter 09 - Test - Question Pool.md"
        p.write_text(text, encoding="utf-8")
        return check_pools.check_pool(p)


class CheckPoolTests(unittest.TestCase):
    def test_good_pool_passes(self):
        errors, count = run(GOOD)
        self.assertEqual(errors, [])
        self.assertEqual(count, 2)

    def test_wrong_count(self):
        errors, _ = run(GOOD.replace("2 candidate", "3 candidate"))
        self.assertTrue(any("candidate questions" in e for e in errors))

    def test_page_out_of_range(self):
        errors, _ = run(GOOD.replace("**Page:** 11", "**Page:** 40"))
        self.assertTrue(any("outside" in e for e in errors))

    def test_missing_label(self):
        errors, _ = run(GOOD.replace("[Basic] ", ""))
        self.assertTrue(any("heading" in e for e in errors))

    def test_answer_letter_mismatch(self):
        errors, _ = run(GOOD.replace("B. two\n> **Page", "C. two\n> **Page"))
        self.assertTrue(any("does not match" in e for e in errors))

    def test_missing_keep_box(self):
        errors, _ = run(GOOD.replace("- [x] Keep\n", ""))
        self.assertTrue(any("Keep" in e for e in errors))

    def test_both_dates(self):
        t = GOOD.replace("> **Answer:** False. Because.",
                         "> **Answer:** False. Because.\n> **Book:** \"In 587 B.C. ...\"").replace(
            "> **Answer:** B. two", "> **Answer:** B. two\n> **Verse:** around 586 BC")
        errors, _ = run(t)
        self.assertEqual(len(errors), 1)
        self.assertIn("586", errors[0])

    def test_one_date_with_note_is_fine(self):
        t = GOOD.replace("> **Page:** 11", "> **Page:** 11\n> **Book:** \"In 587 B.C.\"\n> **Note:** ch 1 says 586 B.C.")
        errors, _ = run(t)
        self.assertEqual(errors, [])

    def test_letter_only_answer(self):
        errors, _ = run(GOOD.replace("B. two\n> **Page", "B.\n> **Page"))
        self.assertTrue(any("only a letter" in e for e in errors))

    def test_answer_with_extra_text_passes(self):
        errors, _ = run(GOOD.replace("B. two\n> **Page", "B. two (see p. 11)\n> **Page"))
        self.assertEqual(errors, [])

    def test_backwards_range(self):
        errors, _ = run(GOOD.replace("**Page:** 10–12", "**Page:** 12–10"))
        self.assertTrue(any("outside" in e for e in errors))

    def test_page_list_and_single_page_header(self):
        t = GOOD.replace("Book pages 10–12", "Book page 11").replace("**Page:** 10–12", "**Page:** 11, 11")
        errors, _ = run(t)
        self.assertEqual(errors, [])

    def test_bad_options_and_types(self):
        t = GOOD.replace("D. four\n", "").replace("True or false", "Essay")
        errors, _ = run(t)
        self.assertTrue(any("expected A–D" in e for e in errors))
        self.assertTrue(any("unknown question type" in e for e in errors))

    def test_true_false_form_and_missing_lines(self):
        t = GOOD.replace("False. Because.", "Maybe.").replace("> **Page:** 11\n", "")
        errors, _ = run(t)
        self.assertTrue(any("True or False" in e for e in errors))
        self.assertTrue(any("missing Page" in e for e in errors))

    def test_numbering_gap(self):
        errors, _ = run(GOOD.replace("### 2.", "### 3."))
        self.assertTrue(any("expected question number" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
