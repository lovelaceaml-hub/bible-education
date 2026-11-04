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
        t = GOOD.replace("B. two\n> **Page", "B. two (586 B.C.)\n> **Page").replace(
            "False. Because.", "False. 587 B.C.")
        errors, _ = run(t)
        self.assertTrue(any("586" in e for e in errors))

    def test_numbering_gap(self):
        errors, _ = run(GOOD.replace("### 2.", "### 3."))
        self.assertTrue(any("expected question number" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
