# Advanced feature engineering from PostgreSQL: the fact-checked report (CP3)

*Compiled 3 December 2026 from the four research notes in
`research_notes/Advanced feature engineering from PostgreSQL/`, then fact-checked.
Every executable claim was re-run against PostgreSQL 16 and the pinned Python stack
(`tests/factcheck_cp3.py`, log in `tests/logs/cp3_factcheck.log`, 19 of 19 confirmed).
Library versions were re-read from PyPI on the same day. The notes keep the
citations; this report keeps the argument.*

How to read it: breadth first, then depth. Part I is the whole map on two pages.
Parts II to VI descend into each region of the map in the order you would meet it
on a real project. Part VII records what the fact-check confirmed and corrected.
Rare words are glossed in brackets the first time they appear.

---

## Part I · The map

### 1. What a feature is, from first principles

A model learns a function from *inputs known at the moment of prediction* to *an
outcome revealed later*. A feature is therefore not merely a column; it is a
**question you could have answered at that moment**. Three consequences follow, and
almost every technique in this report is one of them in disguise.

1. **Time is the axis of honesty.** A feature may use only information that had
   *arrived* before the prediction moment (the *cutoff*). Using anything later is
   **leakage**, and it produces models that dazzle in validation and disappoint
   (indeed, fail) in production.
2. **Grain is the axis of arithmetic.** Every table has a *grain* (what one row
   means). Moving information between grains without aggregating first duplicates
   rows and silently corrupts every sum and count.
3. **Fitted statistics belong to the training data.** Any transformation that
   *learns* something from many rows (a mean, a quantile, a category's target rate)
   must learn it from training rows only, refitted inside every cross-validation fold.

### 2. The three kinds of leakage

| Kind | What leaks | Typical culprit | The cure |
|---|---|---|---|
| **Temporal** | Facts from after the cutoff | Joining "current" customer totals to historical orders | A spine of (entity, cutoff) pairs; features from rows with `known_at < cutoff` |
| **Preprocessing** | Statistics of the test fold | Scaling or imputing before splitting | Every fitted transform inside a scikit-learn `Pipeline`, inside CV |
| **Target** | The label itself, disguised | Target encoding fitted on the same rows it encodes | Cross-fitting (scikit-learn `TargetEncoder.fit_transform`), CatBoost ordered statistics |

### 3. The pipeline, stage by stage

| Stage | Question it answers | Where it runs | Part |
|---|---|---|---|
| Profile | What exists, how big, how clean, how related? | SQL (our CP2 kit) | II |
| Define the problem | What is the target, and *when* is it known? | SQL + a human decision | II |
| Build the spine | Which (entity, cutoff) pairs are training rows? | SQL | III |
| Aggregate | What did each entity do before the cutoff? | SQL (window functions, `LATERAL`) | III |
| Transform | How should each feature be shaped for this model family? | Python `Pipeline` | IV |
| Encode categories | How do labels become numbers without leaking? | Python `Pipeline` | IV |
| Problem-specific work | Imbalance, target transforms, forecasting lags | Python, validated by backtests | V |
| Move the data | How do rows travel from PostgreSQL to Python? | Arrow-native readers | VI |

### 4. The single rule for "SQL or Python?"

> **Does the transformation need a statistic learnt from many rows?**
> No → compute it in SQL, anywhere. Yes → it belongs in the fitted Python pipeline.

*Safe in SQL:* row-wise arithmetic (ratios, differences, logs, date parts), domain-rule
flags, joins, lags, and past-only rolling or expanding aggregates with a correct cutoff.
*Belongs in Python:* means and standard deviations for scaling, medians and IQRs,
quantiles and bin edges, Box-Cox/Yeo-Johnson λ, frequency tables, target means and
WoE, imputers, anomaly detectors. One can compute train-only statistics in SQL with
a `WHERE split = 'train'` CTE, but SQL cannot cross-fit them per fold, so
cross-validated scores come out optimistic (flattering) for target-based features.

### 5. Choices by model family (the cheat sheet)

| Concern | Linear / GLM / SVM / k-NN / neural nets | Gradient-boosted trees (LightGBM, XGBoost, CatBoost, HGB) |
|---|---|---|
| Scaling | Essential | Irrelevant (trees split on order) |
| Skew and outliers in features | Tame them: log, Yeo-Johnson, quantile, clipping | Largely irrelevant |
| Non-linearity | Must be built: splines, bins, interactions | Learnt automatically |
| Missing values | Impute + missing-indicator column | Pass NaN; the trees route it natively |
| Low-cardinality categories | One-hot | Native categorical support |
| High-cardinality categories | Cross-fitted target encoding, hashing, embeddings | Native support, or cross-fitted target/frequency encoding |
| What engineering still pays | Shape and expansions | **New information**: ratios, differences, entity aggregates, recency, missing flags |

The fact-check confirmed the central claim behind the right-hand column: a
gradient-boosted model trained on `x` and on `log(x)` produced predictions correlated
at 1.0000.

---

## Part II · Understanding the data in SQL

**Intuition.** Before engineering a single feature you must know the territory: which
tables exist, what one row of each means, how they join, how far back time goes, and
what could serve as a target. PostgreSQL already holds half of these answers in its
catalogue, free of charge.

**Breadth (the catalogue first).**
- `pg_class.reltuples` and `pg_total_relation_size()` give approximate rows and sizes
  without scanning anything.
- `pg_stats` gives, per column, the null fraction, distinct count, most common values,
  histogram and physical-order correlation, all from the last `ANALYZE` sample. Check
  freshness (`last_analyze`, `n_mod_since_analyze`) before trusting it.
- `pg_constraint` gives declared primary and foreign keys. Treat it as incomplete,
  because many production schemas never declare their relationships.

**Depth (then the data).**
- *One aggregate pass per table* answers most per-column questions: `count(*) - count(col)`
  for nulls, `count(DISTINCT col)`, `min`/`max`, `percentile_cont`, moments for skew and
  kurtosis, regex checks for blank, padded or digit-only text.
- *Generate the SQL from the catalogue* with `format('%I', ...)`, which quotes
  identifiers safely. On a read-only connection you cannot create a PL/pgSQL helper
  function, so run the generated statements with psql's `\gexec` or from Python, as our
  `sql/profiling/05`–`07` and `src/fe/profile_db.py` do.
- *Prove every join before trusting it*: orphan rows, maximum children per parent, and
  the **grain test** `count(*) = count(DISTINCT key-tuple)`. In the research test, a
  naive join turned 75 thousand label rows into 749 thousand.
- *Investigate the target*: base rate, rate by segment (with confidence intervals so
  small segments do not mislead), drift over time, zeros and skew, and calendar gaps.
  Define it relative to an explicit cutoff.

**Sampling, honestly.** `TABLESAMPLE SYSTEM` picks whole pages: very cheap, but clustered,
so it is biased whenever physical order tracks time or load batches. `BERNOULLI` samples
row by row but still reads every page. `ORDER BY random()` sorts the entire table.
`REPEATABLE (seed)` reproduces a sample only while the table is unchanged (confirmed).
For machine learning, prefer deterministic hash-based sampling at the **entity** level,
which keeps all of an entity's rows together.

**Safety on someone else's database.** A dedicated read-only role, with
`default_transaction_read_only`, `statement_timeout`, `lock_timeout` and
`idle_in_transaction_session_timeout`; `pg_read_all_data` (PostgreSQL 14+) for broad read
access; a read replica where possible; `EXPLAIN` before anything heavy. Our `src/fe/db.py`
enforces the first two on every session and refuses to continue without them.

---

## Part III · Relational and temporal aggregation

### 6. Point-in-time correctness: the spine

Every training row is a question asked *at a moment*: "standing at cutoff *t*, knowing
only what had arrived by *t*, what happens in the label window?"

1. Build a **spine** of (entity, cutoff) pairs, often several cutoffs per entity.
2. Compute **features** only from rows whose *known-at* timestamp is `< cutoff` (the
   observation window).
3. Compute **labels** only from `[cutoff + gap, cutoff + gap + horizon)`. The gap
   mirrors the delay between prediction and action in real life.
4. Join features and labels on (entity, cutoff), and split train and test **out of
   time**, with an embargo (a quarantine period) at least as long as the label horizon.

In PostgreSQL the as-of join is a `LATERAL` subquery or an equivalent range join with
`GROUP BY`; the notes found identical results and similar speed when a covering index
exists. At scale, pre-aggregate per entity-day ("tiles") and slide windows over a dense
calendar. Feature stores (Feast, Hopsworks, Databricks, Chronon) automate exactly this
as-of left join.

### 7. Window functions as feature generators

A window function gives each row a summary of *other rows of the same entity* without
collapsing them. The **frame** decides which rows each one may see, so it is where
leakage hides.
- End the frame *before* the current row: `... AND 1 PRECEDING`, or `EXCLUDE GROUP` when
  several events share a timestamp (confirmed: a `GROUPS` frame with `EXCLUDE GROUP`
  sees only earlier peer groups).
- Use `RANGE` with interval offsets for true calendar windows on irregular events
  (confirmed: a two-day window correctly ignored a three-day-old row). `ROWS` counts
  rows, not time.
- Never let a model-facing feature use a whole-partition frame (`UNBOUNDED FOLLOWING`).

### 8. Entity aggregation across one-to-many tables

**Roll each child table up to the parent's grain separately, then join.** Joining two
child tables at once multiplies rows. On the Olist twin, joining orders to both items and
payments produced 117,601 rows from 112,650 item rows, and every one of the 4,951 extra
rows would inflate a `SUM`.

The productive aggregate families: count, sum, mean, min, max, standard deviation,
distinct counts; **recency** (days since last event), **tenure**, **windowed ratios**
(last 30 days ÷ last 90 days), a **trend** via `regr_slope` (confirmed), **category
entropy** (how varied the behaviour is), and **RFM** (recency, frequency, monetary
value). Express windows as `FILTER (WHERE ts >= cutoff - interval '30 days')`.

Featuretools' *Deep Feature Synthesis* is a systematic generator of exactly these
patterns, stacked across relationships (`MEAN(orders.COUNT(items))` is depth 2). Depth
2 is usually the useful limit. The library is stale (last release 14 May 2024) and
fails on pandas 3: the fact-check reproduced `WoodworkNotInitError` at
`EntitySet.add_dataframe` under pandas 3.1.2. Borrow its ideas and write the SQL.

### 9. A reproducible feature table

Treat the feature set as a deterministic, versioned function of (source data, spine):
a readable CTE pipeline, persisted as a table or materialised view keyed by
`(entity_id, cutoff_at)` with a unique index. Refresh fully (`REFRESH MATERIALIZED VIEW
CONCURRENTLY` needs that unique index) or incrementally (dbt `delete+insert`, `merge`,
`microbatch`; or the `pg_ivm` extension). Test it: row counts, uniqueness, agreement
between the `LATERAL` and join versions, and no feature timestamp at or after its cutoff.
On a read-only company database, build such tables in a schema or database you own.

### 10. Dates, text and geography

- Decompose timestamps **in the entity's local time zone** (`ts AT TIME ZONE
  'Europe/London'`): hour, weekday and even the date change with zone and daylight saving.
- Encode cyclical fields as a (sin, cos) pair for linear, distance and neural models;
  trees can use the raw integers.
- Elapsed time: `extract(epoch FROM a - b) / 86400` days (confirmed: 2.5 days).
- Holidays: generate a calendar table in Python and join it.
- Text quick wins in SQL: length, token counts, punctuation, regex flags, "has any text".
  Missingness of free text is often as predictive as its content.
- Geography: a haversine expression or the bundled `earthdistance` extension; PostGIS
  for anything beyond point-to-point distance.

---

## Part IV · Shaping single features (Python, inside the pipeline)

### 11. Numeric features

*For value-driven models* (linear, SVM, k-NN, neural): standardise, or use
`RobustScaler` (median and IQR) when outliers abound. Tame heavy tails with log,
Yeo-Johnson (any sign) or Box-Cox (strictly positive), or a `QuantileTransformer`, which
smooths awkward distributions but distorts distances. Add non-linearity with splines,
bins (`KBinsDiscretizer`, whose 1.9 defaults the fact-check confirmed: quantile strategy,
`averaged_inverted_cdf`, 200,000-row subsample) and interactions.

*For trees:* skip all of that and create new information (ratios, differences,
aggregates, flags). optbinning (1.1.0) and feature-engine (1.9.4) provide monotonic
optimal binning, WoE/IV tables, cyclical features and ratio generators.

### 12. Categorical features

| Cardinality | Linear / neural | Trees |
|---|---|---|
| Low | One-hot | Native categorical support (LightGBM, XGBoost with `enable_categorical=True`, CatBoost) |
| High | Smoothed, cross-fitted target encoding; frequency encoding; hashing; embeddings | Native support, CatBoost ordered target statistics, or cross-fitted target encoding |
| Ordered (e.g. sizes) | Ordinal codes, only where the order is real | Ordinal codes are a cheap baseline |

**The decisive detail.** scikit-learn's `TargetEncoder` (since 1.3) prevents target
leakage by internal cross-fitting, *but only inside `fit_transform`*. The fact-check
showed `fit(X, y).transform(X)` returns different (leaky) values on the training rows.
Inside a `Pipeline` this is handled correctly; called by hand, it is a trap. Rare
categories need more smoothing, and with few positives (imbalance) the category rates
are noisy, so use stratified folds.

### 13. Missing data

Name the mechanism first: missing completely at random (**MCAR**), at random given
observed data (**MAR**), or not at random (**MNAR**, where the missingness depends on
the missing value itself, and is often informative). For *prediction*, the evidence-backed
defaults are (a) a simple imputer **plus a missing-indicator column**, or (b) no
imputation with a GBDT, which routes NaN natively (confirmed: LightGBM learnt a separate
outcome for NaN, 0.89 against 0.01). KNN and iterative (MICE) imputation are expensive
and quickly reach diminishing returns. Every imputer is a fitted model: fit it on
training folds only.

### 14. Outliers

Decide what the extreme value *is* before touching it:
- an **error** → fix it or set it to NaN;
- **rare but real** → keep it, and limit its leverage in linear and neural models (log,
  robust scaling, winsorising, i.e. capping at chosen percentiles);
- **the signal itself** (fraud, large claims) → never clip; consider an anomaly-score
  feature, computed out of fold.

Trees shrug off extreme *features*, but squared-error losses still feel extreme *targets*.

---

## Part V · The three problem families

### 15. Classification and class imbalance

Treat it as two problems: estimate **well-calibrated probabilities**, then choose a
**decision threshold** from the costs of each error. Modern evidence (van den Goorbergh
et al., JAMIA 2022) finds that random over- or under-sampling and SMOTE do not raise
AUROC for capable learners, and badly over-estimate minority-class probabilities. So:
an unweighted, well-regularised model; then `TunedThresholdClassifierCV` (scikit-learn
1.5+, confirmed present in 1.9.1) or a cost-based threshold; check calibration and fix it
with `CalibratedClassifierCV` if needed. If you must resample, do it inside an
imbalanced-learn pipeline so that only training folds are resampled.

### 16. Regression and target transforms

A log or power transform of a skewed target makes errors multiplicative and steadies
the variance. Back-transforming predictions, however, estimates the conditional
**median**, not the mean (confirmed: on log-normal data the back-transformed prediction
was 1.005, against a median of 0.994 and a mean of 1.643). Totals are then
under-forecast. Remedies: Duan's smearing factor from out-of-fold residuals, or fit the
mean directly with a log-link loss (Poisson, Gamma, Tweedie in LightGBM, XGBoost,
CatBoost and HGB). If the business metric is MAE or a quantile, the median may be
exactly what you want.

### 17. Time-series forecasting

**Framing.** A tabular forecaster is supervised learning in which each row is "a series
at time *t*", the features summarise what was knowable before the forecast origin, and
the label is the value *h* steps later.

**Features.**
- Lags, seasonal lags, rolling and expanding statistics, exponentially weighted means,
  differences. **Shift first, then roll.** With horizon *h* > 1, the shift must be at
  least *h* unless predictions are fed back recursively.
- Classify every input as **static** (store type), **known-future** (calendar,
  holidays, planned prices or promotions, weather *forecasts*) or **past-only**
  (anything measured after the fact, including the target). Only known-future inputs may
  be used at their value on the target date.
- For many series, put them on a common scale (per-series target transform), add static
  attributes, and use Fourier terms for long or multiple seasonalities.
- First make the time index **dense and regular** (`generate_series` in SQL).

**Strategies.** *Recursive* (one model, own predictions fed back), *direct* (one model
per horizon), *multi-output*. None wins everywhere; backtest both.

**Validation.** Rolling-origin backtesting: train to a cutoff, forecast *h* steps, slide,
repeat; report error by horizon and against **naive and seasonal-naive baselines**.
scikit-learn's `TimeSeriesSplit` (with its `gap` parameter, confirmed) is safe only when
each row is one time step. On a stacked panel it mixes future into training (the
fact-check reproduced this: training reached day 7 while testing began on day 0), so
split over unique dates instead. Avoid MAPE when values can be zero or near zero. MASE
below 1 means the model beats the in-sample one-step seasonal-naive forecast; see the
correction in Part VII.

**What M5 taught.** M5 (Walmart, 30,490 item-store series aggregated into 42,840
series across 12 levels, 28-day horizon) was won by **global LightGBM models trained on
pooled series** with multi-level lagged sales, horizon-shifted rolling statistics,
calendar, SNAP and event features, and **price features**; a Tweedie-type objective for
intermittent demand; and an average of recursive and direct models. Gains over
statistical benchmarks were large at aggregate levels and small at item-store level.

**Libraries (versions verified on PyPI, 3 December 2026).** mlforecast 1.1.0 for fast
global LightGBM-style forecasting; statsforecast 2.1.1 for baselines and classical
models, always run alongside; skforecast 0.27.0 for teaching recursive against direct;
Darts 0.48.1 for its clear past/future/static covariate model; sktime 1.3.0 for
composition; Prophet 1.5.0 only as a quick interpretable baseline, because its README
declares maintenance mode as of 1.4.0.

**In SQL or Python?** PostgreSQL computes every classic lag and rolling feature with
window functions, matching pandas to within 1e-13 in the research tests. Do heavy
aggregation, gap-filling and point-in-time features in SQL; do recursive multi-step
forecasting, target transforms and anything refitted per backtest fold in Python.

**When each sample is a whole series** (classification or regression of series): catch22
(22 interpretable features), tsfresh (783 features per channel in the fact-check, with
hypothesis-test filtering) or MiniRocket (about 10,000 random-convolution features with a
linear model).

---

## Part VI · Moving data from PostgreSQL to Python

- **Small or parameterised queries:** SQLAlchemy 2.1 + psycopg 3.3 (our
  `readonly_engine`).
- **Bulk extracts into a DataFrame:** an Arrow-native reader, 4 to 10 times faster and
  several times leaner than pandas + SQLAlchemy in the research tests. Choose ADBC
  (`adbc-driver-postgresql` 1.13.0, uses COPY) or ConnectorX 0.4.6 (fastest, parallel
  partitioned reads), via Polars `read_database_uri` or pandas `read_sql(...,
  dtype_backend="pyarrow")`.
- **Larger than memory:** psycopg server-side cursors, `COPY ... TO STDOUT` streaming, or
  SQLAlchemy `stream_results=True` with pandas `chunksize`.
- **Type traps, both confirmed:** ADBC returns `numeric` as an opaque string type unless
  you cast it to `float8`; ConnectorX returns `timestamptz` as naive UTC.
- **Profilers** (ydata-profiling, sweetviz, skimpy) need the data in memory: point them at
  a sample or a feature table. **Great Expectations** (1.25) and **dbt tests** turn
  profiling findings into repeatable assertions that run inside PostgreSQL.

---

## Part VII · Fact-check ledger

**Method.** (1) Every claim that can be executed was executed: 19 checks in
`tests/factcheck_cp3.py`, run against PostgreSQL 16 and the pinned stack (scikit-learn
1.9.1, pandas 3.1.2, LightGBM 4.7.0, tsfresh 0.21.2, ADBC 1.13.0, ConnectorX 0.4.6); all
19 confirmed. (2) Every library version quoted in the notes was compared with PyPI on
3 December 2026; all match. (3) The Featuretools failure was reproduced in an isolated
environment. (4) Prophet's maintenance status was re-read from its README. (5) The
remaining claims are cited literature, already sourced in the notes; they were checked
for internal consistency rather than re-derived.

**Confirmed by execution:** `TargetEncoder` cross-fits only in `fit_transform`;
`TunedThresholdClassifierCV` exists; `KBinsDiscretizer` 1.9 defaults;
`TimeSeriesSplit` `gap`; `TimeSeriesSplit` leaks on stacked panels; native NaN routing in
LightGBM; log-target back-transform estimates the median; monotonic transforms leave
trees unchanged; `RANGE` interval frames; `GROUPS` with `EXCLUDE GROUP`; `date_bin`;
`regr_slope`; `pg_read_all_data`; elapsed days via `extract(epoch ...)`; child-table
fan-out on Olist; `TABLESAMPLE ... REPEATABLE`; ADBC's `numeric` type; ConnectorX's
naive-UTC `timestamptz`; tsfresh's feature count (783, "about 780").

**Corrections and refinements applied in this report:**
1. *MASE.* The notes say MASE below 1 "means the model beats in-sample seasonal naive".
   Strictly, MASE scales by the **in-sample one-step** seasonal-naive error. A forecast
   with MASE 0.9 at horizon 14 may still lose to a seasonal-naive forecast *made at the
   same origin for the same horizon*. Always report the out-of-sample seasonal-naive
   backtest beside MASE (CP4 records both).
2. *M5 series count.* "42,840 hierarchical series" counts all 12 aggregation levels. The
   forecasting unit was 30,490 item-store series. The report states both.
3. *Generated profiling SQL.* The profiling note recommends wrapping the generator in a
   PL/pgSQL function. On a read-only connection to someone else's database you cannot
   create one, so this report (and the CP2 kit) uses `\gexec` or Python instead.
4. *Encoding portability* (found in the CP2 review, not in the notes): a database created
   as `SQL_ASCII` makes psycopg return `bytes` instead of `str`. `src/fe/db.py` now decodes
   such text leniently; any other client you use on such a database needs the same care.

**Known gaps carried forward** (from the notes' own *Gaps* sections): no official
statement on Featuretools' future; some scikit-learn pages were read from source rather
than the rendered site; the Duan (1983) paper was cited through secondary sources.
None changes a recommendation.

---

## Part VIII · What this means for the 30-day plan (CP4)

1. **Week 1 · Profile and frame:** the CP2 kit on Olist; define one target per family
   with an explicit cutoff; out-of-time splits; seasonal-naive, majority-class and
   median baselines recorded first.
2. **Week 2 · Relational and temporal features in SQL:** spine, `LATERAL` as-of joins,
   roll-up-then-join, window frames, recency and trend, a feature table with tests.
3. **Week 3 · Single-feature shaping and encodings in Python:** pipelines inside CV,
   model-family-specific transforms, cross-fitted encoders, missing indicators, imbalance
   and target transforms, each kept only if it wins a logged ablation beyond fold noise.
4. **Week 4 · Forecasting:** dense calendars, lags by horizon, recursive against direct,
   rolling-origin backtests, MASE beside out-of-sample seasonal naive.
5. **Every week ends with a transfer exercise on your own database (read-only).**
