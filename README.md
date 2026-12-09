# Bible Education

Study and teaching material built from the truth books of the Church of God.
The rules for sources, quiz format and workflow are in `AGENTS.md` (`CLAUDE.md` points to it). Read it first.

## What is here

| Path | What it is |
| --- | --- |
| `The Last Plagues and the Seal of God/` | One question pool per chapter (18 chapters). Anthony ticks `[x] Keep` on the questions he wants; only those go into the printable quiz. |
| `EA Step 5-9 - The Lesson From the Fig Tree - Study Edition.md` | Study edition of the Fig Tree lesson. |
| `EA Step 5-10 - God's Coming From the East - Study Edition.md` | Study edition of the God's Coming From the East lesson. |
| `Class recaps/` | Word recaps of the Step 5 Elohim Academy classes, written from the Zoom class transcripts as neutral lessons (Fig Tree, Oct 29; God's Coming From the East, Nov 5). |
| `film/` | A short film of EA Step 5-10, computed by one program. Start with `film/README.md`. |
| `The Lesson From the Fig Tree - Teaching Research.md` | Source notes behind the Fig Tree lesson. |
| `Prompt - Cloud-First Compute Rule (Interview).md` | A general AI-tooling prompt, not church content (see `docs/reviews/2026-11-03-review.md`). |
| `scripts/check_pools.py` | Format checker for the question pools. |
| `tests/` | Tests for the checker. |
| `docs/reviews/` | Dated repo reviews. |

## Full test command

Needs only Python 3 (no packages to install). From the repo root:

```sh
python3 -m unittest discover -s tests && python3 scripts/check_pools.py
```

The first part tests the checker. The second checks every question pool: labels,
`Keep` boxes, A–D options, answers, page numbers inside the chapter's range,
question numbering, the header's question count, and that one pool never shows both 586 and 587 B.C. (it can't check a test mixing chapters).
It checks format only. It cannot check wording against the book, so quotes still
have to be checked against the searchable PDF before printing.
