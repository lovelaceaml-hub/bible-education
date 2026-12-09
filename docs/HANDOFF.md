# Handoff: Bible Education

## Current status (2026-12-04)

- **Branch:** `main` (`film-from-the-east`, `study-edition-5-10` and `review/2026-11-03` are fully merged)
- **State:** Active study, quiz, class recap, and short film repo built strictly from the Church of God truth books and official WATV websites (see [AGENTS.md](../AGENTS.md) for allowed sources and quiz rules).
- **Recent work:**
  - Step 5 class recaps added (`Class recaps/`: Fig Tree, Oct 29; God's Coming From the East, Nov 5).
  - Short film for EA Step 5-10 rendered (`film/`, see `film/README.md`).
  - 18 chapter question pools in `The Last Plagues and the Seal of God/`, checked with `python3 -m unittest discover -s tests && python3 scripts/check_pools.py`.

## Open items

- Waiting on Anthony's `[x] Keep` picks in the chapter question pools before building printable `.docx` quizzes.
- `film-from-the-east` merged into `main` on 2026-12-04 (`b9976b7`). The render workflow still triggers from that branch's `film/.render-request`, or runs by hand from the Actions tab.
