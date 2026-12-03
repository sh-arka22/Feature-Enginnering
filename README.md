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
  your company data stay on your PC; `.gitignore` enforces it and
  `python scripts/check_secrets.py` must pass before every push.
* **Every database session is read-only** with a statement timeout; heavy queries are
  sampled (`TABLESAMPLE`) and checked with `EXPLAIN` first.
* **Fitted statistics are learnt on training folds only** (pipelines inside
  cross-validation), and temporal features are built at an explicit cutoff date.

## Quick start (once CP2 lands)

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

On Windows PowerShell use `.venv\Scripts\pip install -r requirements.txt`, then copy
`.env.example` to `.env` and fill in your connection details.
