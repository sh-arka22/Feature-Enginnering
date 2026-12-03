# Feature Engineering: from PostgreSQL to leakage-safe features

A practical, first-principles programme for mastering **advanced feature engineering**
when your source data lives in **PostgreSQL**, covering all three problem families:

| Family | Example question (practice data) |
|---|---|
| Classification | Will this order arrive late? Will the customer leave a low review? |
| Regression | How many days will delivery take? What will the order be worth? |
| Time-series forecasting | How many orders will each category receive per day next fortnight? |

## The twin-track method

Learning on data you cannot see is guesswork, and testing on data you must not
damage is reckless. So every technique travels down two tracks:

1. **The practice twin**: the public Olist Brazilian e-commerce database (9 related
   tables) loaded into a throwaway PostgreSQL. Every SQL query and every line of
   Python in the plan is executed against it first, so nothing in this repository is
   untested hearsay.
2. **Your data**: the same, already-proven scripts are then run on your own
   PostgreSQL, **read-only**, and each week closes by transferring that week's
   techniques to your tables.

The pedagogy is deliberately *breadth first, then depth*: each day opens with a map of
the territory before descending into one technique, and closes with an objective
exit test, never a vague "looks fine".

## Repository layout

| Path | Purpose | Arrives in |
|---|---|---|
| `plan/BUILD_PLAN.md` | The agreed checkpoint plan (human-planner format) | CP1 |
| `scripts/check_secrets.py` | Blocks credentials from reaching this public repo | CP1 |
| `.env.example` | Template for your local, gitignored `.env` | CP1 |
| `scripts/load_olist.py` | Downloads Olist and builds the practice twin in PostgreSQL | CP2 |
| `sql/profiling/` | SQL-first dataset understanding (inventory → columns → relationships → time → target) | CP2 |
| `src/fe/` | Read-only DB connection and the automated profiler | CP2 |
| `reports/`, `research_notes/` | Fact-checked deep research on advanced feature engineering | CP3 |
| `plan/30_day_plan.md` | The 30-day plan: intuition, exercise, transfer, exit test per day | CP4 |
| `sql/days/`, `src/days/`, `tests/` | Daily exercises and the runner that proves they all execute | CP4 |

## Safety rules (inviolable, i.e. never to be broken)

* **This repository is public.** Credentials, extracts, profiles and data dictionaries of
  your company data stay on your PC, and out of cloud-synced folders such as OneDrive (see
  below); `.gitignore` enforces it for git and `python scripts/check_secrets.py` must pass
  before every push.
* **Every database session is read-only** with a statement timeout; heavy queries are
  sampled (`TABLESAMPLE`) and checked with `EXPLAIN` first.
* **Fitted statistics are learnt on training folds only** (pipelines inside
  cross-validation), and temporal features are built at an explicit cutoff date.

## Quick start (once CP2 lands)

Before you install, three checks save a confusing afternoon:

* **Python 3.12 or newer.** The pinned numpy 2.5.x publishes nothing for older versions, so
  `pip install -r requirements.txt` fails on 3.11.
* **On Windows, use 64-bit x64 Python (`win_amd64`).** lightgbm, psycopg-binary and pyarrow
  publish no Windows-on-ARM (`win_arm64`) wheels, so on an ARM laptop (Snapdragon / Copilot+ PC)
  install the x64 build of Python from python.org; Windows runs it under emulation.
  `python -c "import sysconfig; print(sysconfig.get_platform())"` must print `win-amd64`
  (a native ARM build prints `win-arm64`). Do not use `platform.machine()` for this: it reports
  the processor, so it says `ARM64` even for a correctly installed x64 Python.
* **Keep `.env`, `outputs/` and `.venv` out of OneDrive.** Windows often backs up Desktop,
  Documents and Pictures to OneDrive, which uploads every file in them to the cloud.
  `.gitignore` only speaks to git, so OneDrive would still upload your credentials and
  unredacted profiles (and churn through thousands of venv files). Clone the repository
  outside any synced folder (for example `C:\dev\Feature-Enginnering`). If it must stay inside
  OneDrive, keep the secrets, outputs and venv elsewhere; in PowerShell:
  `py -m venv "$env:LOCALAPPDATA\fe\venv"`, and run the profiler with
  `--env-file "$env:LOCALAPPDATA\fe\.env" --out "$env:LOCALAPPDATA\fe\outputs"`.

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

On Windows PowerShell use `.venv\Scripts\pip install -r requirements.txt`, then copy
`.env.example` to `.env` and fill in your connection details.

## Profiling a large or shared database

The profiler (`python scripts/profile_db.py --env-file .env --out outputs/`) and the SQL kit in
`sql/profiling/` are built to be polite guests on someone else's server:

* **Big tables are sampled.** A table estimated above 1,000,000 rows (`--sample-threshold`,
  or `fe.sample_threshold` in the SQL kit) is read as a repeatable block sample of about
  200,000 rows (`--sample-rows` / `fe.sample_rows`). Everything measured on a sample is
  labelled as such in the report, with estimates scaled up and lower bounds called lower bounds.
* **Sorting spills to disk.** Each `DISTINCT` and percentile sorts its rows, and sorts larger than
  `work_mem` write temporary files on the server. The report shows `work_mem` and
  `temp_file_limit`; if the limit is unlimited, ask your DBA for
  `ALTER ROLE <your_role> SET temp_file_limit = '2GB'` so no single query can fill the disk.
* **Nobody waits for you.** Every session has `lock_timeout = 5s`; a table another session has
  locked is skipped and listed, never queued behind.
* **What you may not read is listed, not attempted.** Tables without `SELECT`, columns without
  column privileges and schemas without `USAGE` appear in a "Not accessible or skipped" section.
* **Interruptions are safe.** Progress is checkpointed table by table in `profile.partial.jsonl`;
  Ctrl+C, a lost connection or `--max-minutes` produce a report marked INCOMPLETE (exit code 2).
* **Example values are minimised by default.** Only values seen at least 5 times are shown
  (`--min-value-count`), never free-text minima or maxima, never binary data. `--redact` hides
  every non-numeric, non-date, non-category value; `--show-values` restores everything for
  practice data such as Olist.
