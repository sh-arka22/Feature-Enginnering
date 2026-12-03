# Build plan (approved at Gate C)

Planned with the human-planner method: no silent assumptions, and nothing passes a
checkpoint without an explicit "yes".

## Goal
You become able to do advanced, leakage-safe feature engineering on your own PostgreSQL
data (classification, regression and time-series) via a tested, intuition-first
30-day plan, with the project folder tidied.

## Confirmed facts
| Fact | Source |
|---|---|
| Data lives in PostgreSQL; credentials sit in the local `Feature Enginnering` folder on your Windows PC | You said |
| All three problem families are in scope | You said |
| Learning style: first principles, breadth first then depth; British English | Your preferences |
| Claude runs the commands on your PC via Remote Control (after a Claude app update) | You said |
| Approach: twin-track (Olist practice twin first, then your data) | Gate B |
| Repo stays public: code, SQL, plan and research only; profiles/extracts of your data stay local | Gate B |
| The repo started empty; the cloud container has PostgreSQL 16; all 9 Olist CSVs (≈125 MB) are downloadable | Verified |

## Open questions
| Question | Blocks |
|---|---|
| Does Remote Control now serve the folder to the cloud session? | CP5–CP7 |
| Which business outcomes in your data are the classification / regression / time-series targets? | CP6 |

## Recommended outcome
Twin-track and test-first: every technique is proven on the Olist twin, then the same
scripts run read-only on your data. This guarantees coverage of all three problem families
even if your database lacks a natural target for one of them, and the weekly transfer step
doubles as retrieval practice.

## Alternatives considered
* **Your data only**: maximally relevant, but blocked until access works and possibly missing a problem family.
* **Olist only**: fully verifiable, but never touches the data that matters to you.

## Avoid
1. **Leaking the SQL password**: the repo is public. `.gitignore` before first commit; secrets never printed; `check_secrets.py` before every push.
2. **Hammering a live company database**: read-only sessions, `statement_timeout`, `TABLESAMPLE`, `EXPLAIN` before heavy queries.
3. **Temporal leakage**: features built at an explicit cutoff with point-in-time (`LATERAL`) joins.
4. **Preprocessing leakage**: all fitted transformers live in scikit-learn Pipelines inside cross-validation.
5. **Feature explosion**: every feature must win a logged ablation that exceeds fold-to-fold noise.
6. **Company data on public GitHub**: extracts/profiles stay local and gitignored.
7. **OneDrive deletion**: syncs everywhere and recovery is time-limited, so it is isolated as its own one-way-door checkpoint.

## Checkpoints

| # | Name | Exit criteria (objective evidence) | Rollback | One-way door |
|---|---|---|---|---|
| 1 | Scaffold & secrets guard | `git check-ignore` matches `.env`, `.venv/x`, `data/x.csv`; secret scan clean; remote branch at pushed commit | `git revert` | No |
| 2 | Practice twin + profiler proven | Row counts = CSV rows (orders = 99,441); every profiling `.sql` runs with 0 errors; profile covers 100 % of columns; a test `INSERT` fails with "read-only transaction" | Revert; drop cluster | No |
| 3 | Research report | Report exists; fact-checker's corrections applied; delivered | Revert | No |
| 4 | 30-day plan, all snippets tested | Runner N/N pass with committed log; 30/30 days have an objective exit test; baselines recorded (ROC-AUC, MAE, MASE vs seasonal-naive) | Revert | No |
| 5 | Attach to PC + read-only profile | Read-only proven; all in-scope tables profiled; secret scan of outputs clean | Detach; delete `outputs/` | No |
| 6 | Tailor plan to your tables | `information_schema` check confirms every referenced table/column exists | Delete `plan/local/` | No |
| 7 | Delete unneeded files on PC | Before/after inventory diff equals the approved list exactly | Recycle Bin (time-limited) | **Yes** |
| 8 | Final verification | Evidence for each Gate A success criterion | n/a | No |

## Final acceptance
CP8 demonstrates: (1) every snippet executed against a real PostgreSQL; (2) the profiler
runs on your PC; (3) 30/30 days carry pass/fail exit tests; (4) everything is pushed.

## Open risks
| Risk | Early warning | Mitigation |
|---|---|---|
| Remote Control still won't serve the folder | Folder remains "not available" | Local Claude session on the PC picks up everything from GitHub |
| Database is a remote company server behind a VPN | Connection timeout | Connect with VPN on |
| OneDrive Files On-Demand placeholders | Inventory shows cloud-only files | Inventory reads metadata only |
| Large tables time out | `statement_timeout` errors | Sampling via `TABLESAMPLE` |
