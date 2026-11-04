#!/usr/bin/env python3
"""Check the question pools in "The Last Plagues and the Seal of God/".

Checks each pool against the spec in CLAUDE.md:
- every question has a [Basic] or [Advanced] label and a known type
- every question has a "- [ ] Keep" / "- [x] Keep" box
- multiple choice has exactly options A-D, and the answer letter is one of them
- every question has an Answer and a Page line
- question numbers run 1, 2, 3 ... with no gaps
- the header's "N candidate questions" matches the real count
- every page cited sits inside the header's page range
- a pool's Answer/Book/Verse lines never mix 586 B.C. and 587 B.C.
  (this can't see a test built from several chapters: ch 1-2 print 586, ch 3 prints 587)

Run: python3 scripts/check_pools.py   (exit code 1 if anything fails)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POOL_DIR = ROOT / "The Last Plagues and the Seal of God"
TYPES = {"Multiple choice", "Fill in the verse", "Give the reference", "True or false"}
HEAD_RE = re.compile(r"^### (\d+)\. \[(Basic|Advanced)\] (.+?)\s*$")
RANGE_RE = re.compile(r"Book pages? (\d+)(?:[–-](\d+))?\s*·\s*(\d+) candidate questions")


def pages_in(text):
    out = []
    for a, b in re.findall(r"(\d+)(?:\s*[–-]\s*(\d+))?", text):
        out.append(int(a))
        if b:
            if int(b) < int(a):
                out.append(-1)  # backwards range, reported as out of range
            out.append(int(b))
    return out


def check_pool(path):
    errors = []
    text = path.read_text(encoding="utf-8")
    m = RANGE_RE.search(text)
    if not m:
        errors.append("header line with 'Book pages X–Y · N candidate questions' not found")
        lo = hi = declared = None
    else:
        lo = int(m.group(1))
        hi = int(m.group(2) or m.group(1))
        declared = int(m.group(3))

    blocks = re.split(r"(?m)^(?=### )", text)[1:]
    expected = 1
    for block in blocks:
        first = block.splitlines()[0]
        h = HEAD_RE.match(first)
        if not h:
            errors.append(f"bad question heading: {first!r}")
            continue
        num, qtype = int(h.group(1)), h.group(3)
        where = f"Q{num}"
        if num != expected:
            errors.append(f"{where}: expected question number {expected}")
        expected = num + 1
        if qtype not in TYPES:
            errors.append(f"{where}: unknown question type {qtype!r}")
        if not re.search(r"(?m)^- \[[ xX]\] Keep\s*$", block):
            errors.append(f"{where}: missing '- [ ] Keep' box")
        ans = re.search(r"(?m)^> \*\*Answer:\*\* (.+)$", block)
        if not ans:
            errors.append(f"{where}: missing Answer line")
        page = re.search(r"(?m)^> \*\*Pages?:\*\* (.+)$", block)
        if not page:
            errors.append(f"{where}: missing Page line")
        elif lo is not None:
            for p in pages_in(page.group(1)):
                if not lo <= p <= hi:
                    errors.append(f"{where}: page {p} is outside the chapter range {lo}–{hi}")
        if qtype == "Multiple choice":
            opts = re.findall(r"(?m)^([A-Z])\. ", block)
            if opts != ["A", "B", "C", "D"]:
                errors.append(f"{where}: options are {opts}, expected A–D")
            if ans and not re.match(r"[A-D]\.", ans.group(1)):
                errors.append(f"{where}: answer does not start with a letter A–D")
            elif ans:
                letter = ans.group(1)[0]
                opt = re.search(rf"(?m)^{letter}\. (.+)$", block)
                ans_txt = ans.group(1)[2:].strip()
                opt_txt = opt.group(1).strip() if opt else ""
                if not ans_txt:
                    errors.append(f"{where}: answer gives only a letter, add the option text")
                elif opt and not (ans_txt.startswith(opt_txt[:20]) or opt_txt.startswith(ans_txt[:20])):
                    errors.append(f"{where}: answer text does not match option {letter}")
        if qtype == "True or false" and ans and not re.match(r"(True|False)\b", ans.group(1)):
            errors.append(f"{where}: true/false answer must start with True or False")

    count = len(blocks)
    if declared is not None and declared != count:
        errors.append(f"header says {declared} candidate questions, file has {count}")

    # Answer, Book and Verse lines are what students see in the key.
    # Note and Pick-one lines may name the other date on purpose, so skip them.
    shown = " ".join(re.findall(r"(?m)^> \*\*(?:Answer|Book|Verse):\*\* (.+)$", text))
    has586 = re.search(r"\b586\s*B\.?\s?C\b", shown)
    has587 = re.search(r"\b587\s*B\.?\s?C\b", shown)
    if has586 and has587:
        errors.append("answer key uses both 586 B.C. and 587 B.C. (CLAUDE.md: never both in one test)")
    return errors, count


def main():
    pools = sorted(POOL_DIR.glob("Chapter * - Question Pool.md"))
    if not pools:
        print("no question pools found")
        return 1
    failed = 0
    total = 0
    for p in pools:
        errors, count = check_pool(p)
        total += count
        if errors:
            failed += 1
            print(f"FAIL {p.name}")
            for e in errors:
                print(f"     {e}")
        else:
            print(f"ok   {p.name} ({count} questions)")
    print(f"\n{len(pools)} pools, {total} questions, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
