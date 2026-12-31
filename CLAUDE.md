# portfolio-lab: start here

Read this first in a new session. It says what the project is, where it stands and what must not
break. Details live in the files it names. **Update "Where it stands" at the end of each piece
of work,** in the same pull request.

## What it is

A pre-registered replication and extension of DeMiguel, Garlappi and Uppal (2009): do minimum
variance and equal risk contribution (ERC) beat 1/N after costs, for a USD and a Canadian
investor? The answer: not detectably. Its readers are recruiters and interviewers for quant
research, asset management and risk roles.

## Where it stands (2026-12-31)

**Complete by its own plan.** All ten steps of `plans/portfolio-lab-blueprint.md` are done, and
[`v1.0.0`](https://github.com/cristian4269/portfolio-lab/releases/tag/v1.0.0) is released. The
latest work, a quality review and the dashboard's redesign as a tear sheet, came with pull
request #21. The app is live at https://portfolio-lab-demo.streamlit.app/ and redeploys on every
merge to `main`.

**Open, for the owner** (a Claude Code cloud session cannot change repository settings or
releases, so these are done on GitHub or on the owner's computer):

- [ ] Back up the data cache (`~/.cache/portfolio-lab`) from the computer that ran the study. The
  sources have since replaced the August 2026 files, so it may be the only way to reproduce the
  published numbers exactly. Never run `--refresh` on it.
- [ ] Turn on "Keep my email addresses private" in GitHub's email settings.
- [ ] About line: "Does portfolio optimization beat 1/N after costs? A pre-registered replication
  of DeMiguel, Garlappi and Uppal (2009) for USD and Canadian investors, with VaR backtests,
  stress tests and a live dashboard." Topics to add: `replication`, `fama-french`,
  `expected-shortfall`, `asset-allocation`.
- [ ] Release `v1.0.0`: remove the two duplicate PDF links at the top of its notes, and attach
  `docs/research-note.pdf` as a file.

**Ideas, none started or promised:** an expected shortfall backtest (F21) and a check of the HAC
standard error against the authors' R code (F22), both in `plans/step-10-polish-plan.md`; the
post-registration months (`research/PLAN.md` §12); `pillow` 13 once Streamlit allows it.

## What must not break

- **`research/PLAN.md` and `src/portfolio_lab/study.py` stay identical to the tag `prereg-v1`.**
  Check: `git diff --quiet prereg-v1 -- research/PLAN.md src/portfolio_lab/study.py`.
- **The holdout ran once.** Its record in `research/results/manifest.json` is never rewritten.
  A rerun is recorded apart, and `--holdout` never runs casually.
- **No history rewrite, and the tag never moves:** the commits are the pre-registration's
  evidence.
- **No result changes quietly.** A correction to `research/REPORT.md` is dated in its Revisions.
  `docs/research-note.html` repeats the report (a test checks it); reprint the PDF after an edit.
- **A null stays a null:** "no detectable difference", never "equal". Anything new is
  exploratory, and says so.
- The blueprint's other invariants: no raw data, no secrets, no look-ahead.

## How to work here

- **Setup and checks:** `uv sync --all-groups`, then `uv run pytest --cov` (99% gate, about 3
  minutes), `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
- **The dashboard:** `uv run --group app streamlit run app/streamlit_app.py`. Look at it in a
  browser, in light, dark and at phone width, before calling a change done.
- **Dependencies:** after changing `uv.lock`, export `app/requirements.txt` with the command in
  its header, using the uv version pinned in `.github/workflows/ci.yml`.
- **Tests first,** with a value worked out by hand for every formula.
- **Every push to `main` goes through a pull request.** The owner approves each merge, tag and
  release. Merge with a merge commit, never a squash: the hashes are cited.
- **A fresh clone has no data.** The committed bundle in `app/data/` is enough for the app and
  the tests. Newly downloaded data give slightly different numbers (NOTES.md, 2026-12-29).

## Where to look

| For | Read |
|---|---|
| Every decision and finding, newest first | `NOTES.md` |
| The design, the invariants, each step's status | `plans/portfolio-lab-blueprint.md` |
| The results and what failed | `research/REPORT.md` |
| What was fixed in advance | `research/PLAN.md` |
| Data sources and their terms | `DATA_SOURCES.md` |
| The app | `app/` (page, `tabs.py`, `common.py`, `charts.py`), `src/portfolio_lab/dashboard.py`, `src/portfolio_lab/report/tearsheet.py` |
