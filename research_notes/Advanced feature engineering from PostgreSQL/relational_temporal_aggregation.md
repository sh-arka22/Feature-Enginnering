# Relational and temporal aggregation feature engineering in PostgreSQL (entity-level, point-in-time correct)

Research date: 3 December 2026. Evidence tags used below: **[LT]** = "local test": the statement or output was produced by actually running the SQL in these notes on a throwaway **PostgreSQL 16.15** server (Ubuntu 24.04 package) loaded with a synthetic customers/orders/order_items/payments schema (2,000 customers, 20,000 orders, 40,001 order items, 20,000 payments; order dates 7 Jan 2023 to 1 Jan 2026). Every ```sql block in these notes was extracted and executed in order against that server; blocks marked "not executed" need PostgreSQL 19 or deliberately raise an error. Web facts carry inline links. Note for the report writer: direct page fetches of postgresql.org, docs.feast.dev and featuretools.alteryx.com were blocked by this session's network policy, so facts from those sites come from search-engine extracts of those pages (URLs given) plus local execution, not from reading the pages in full.

## 1. Window functions for features (LAG/LEAD, running totals, ROWS vs RANGE vs GROUPS, FILTER, ranking functions, first/last_value pitfalls, WINDOW clause)

### Takeaway
A window function gives every row a feature computed from *other rows of the same entity* without collapsing the rows, and the **frame** decides exactly which past (or future) each row is allowed to see. For leakage-safe event-level features, end the frame *before* the current row's timestamp group (for example `EXCLUDE GROUP` or `... AND 1 PRECEDING`), use `RANGE` with `interval` offsets for true calendar windows on irregular event data, `GROUPS` for "last N active days", and never use whole-partition frames (`UNBOUNDED FOLLOWING`) for anything a model will see at prediction time.

### Cited Findings

**Versions and history**
- PostgreSQL 11 added the SQL:2011 framing features: `RANGE offset PRECEDING/FOLLOWING`, the `GROUPS` frame mode (offsets counted in ORDER BY peer groups rather than rows) and the frame-exclusion options — [pgsql-committers commit message (Tom Lane, 2018)](https://postgresql.org/message-id/E1ejHwx-0000GP-8F%40gemulon.postgresql.org); [jOOQ blog: PostgreSQL 11's support for GROUPS and EXCLUDE](https://blog.jooq.org/postgresql-11s-support-for-sql-standard-groups-and-exclude-window-function-clauses/)
- The four exclusion options are `EXCLUDE NO OTHERS` (default), `EXCLUDE CURRENT ROW`, `EXCLUDE GROUP` and `EXCLUDE TIES` — [jOOQ blog](https://blog.jooq.org/postgresql-11s-support-for-sql-standard-groups-and-exclude-window-function-clauses/)
- PostgreSQL 19 was released on 19 November 2026 (headline items include `GROUP BY ALL`, parallel index vacuuming in autovacuum, `WAIT FOR LSN`, `pg_plan_advice`, lz4 as default TOAST compression) — [PostgreSQL news: PostgreSQL 19 released](https://postgresql.org/about/news/postgresql-19-released-3449); [PostgreSQL 19 release notes](https://www.postgresql.org/docs/19/release-19.html); [Phoronix](https://phoronix.com/news/PostgreSQL-19-Released); [InfoQ, Nov 2026](https://infoq.com/news/2026/11/postgresql-19-released)
- `IGNORE NULLS` / `RESPECT NULLS` for `lag`, `lead`, `first_value`, `last_value` and `nth_value` was committed by Tatsuo Ishii on 3 October 2025 and ships in PostgreSQL 19; default remains `RESPECT NULLS`; `nth_value ... FROM LAST` is still not implemented. Before 19 the docs said null treatment was not implemented — [pgsql-committers: "Add IGNORE NULLS/RESPECT NULLS option to Window functions"](https://www.postgresql.org/message-id/E1v4U9B-001BCJ-00%40gemulon.postgresql.org); [PostgreSQL 19 docs, window functions](https://www.postgresql.org/docs/19/functions-window.html); [depesz worked example](https://www.depesz.com/?p=4384)
- On older versions the third-party `extra_window_functions` extension offers `lag_ignore_nulls`, `first_value_ignore_nulls` etc. (README states compatibility 9.6–15) — [xocolatl/extra_window_functions](https://github.com/xocolatl/extra_window_functions)
- On PostgreSQL 16, `lag(v) IGNORE NULLS OVER (...)` fails with `syntax error at or near "NULLS"` — [LT]

**Frame semantics (all [LT] on PostgreSQL 16.15 unless linked)**
- With `ORDER BY` and no explicit frame, the default frame includes the current row's **peers** (rows with an equal sort key). On values (1 Jan:10), (2 Jan:20), (2 Jan:30), (5 Jan:40): `sum(v) OVER (ORDER BY d)` gave 10, **60, 60**, 100 and `count(*) OVER (ORDER BY d)` gave 1, **3, 3**, 4, whereas `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` gave 10, 30, 60, 100 — [LT]
- On the same data: `RANGE BETWEEN interval '2 days' PRECEDING AND CURRENT ROW` gave 10, 60, 60, **40** (5 Jan is 3 days after 2 Jan so the window is empty of earlier rows); adding `EXCLUDE CURRENT ROW` gave NULL, 40, 30, NULL (the tied peer still leaks in); `EXCLUDE GROUP` gave NULL, 10, 10, NULL (strictly earlier timestamps only); `GROUPS BETWEEN 1 PRECEDING AND 1 PRECEDING` gave NULL, 10, 10, **50** (the whole previous distinct-date group, however far back) — [LT]
- `RANGE` with an offset demands exactly one `ORDER BY` column; the error text is `RANGE with offset PRECEDING/FOLLOWING requires exactly one ORDER BY column`; the offset must match the sort column's type, or be an `interval` for date/time columns — [LT]; [third-party Postgres reference (secondary)](https://tessl.io/registry/alonso-skills/postgres/files/references/11-window-functions.md)
- `last_value(v) OVER (ORDER BY d)` returns the **current** row's value (10, 20, 30) because the default frame stops at the current row; widening to `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` returns 30 on every row, i.e. it copies the partition's *future* final value into earlier rows — [LT]
- With ties (1, 2, 2, 3): `percent_rank` = 0, 0.333, 0.333, 1 (formula (rank−1)/(n−1)); `cume_dist` = 0.25, 0.75, 0.75, 1 (rows ≤ current / n); `ntile(2)` = 1, **1, 2**, 2 — `ntile` splits tied values across different buckets — [LT]
- `FILTER` works on aggregate window functions (e.g. `count(*) FILTER (WHERE status = 'returned') OVER w`) but `lag(v) FILTER (...) OVER (...)` errors: `FILTER is not implemented for non-aggregate window functions` — [LT]
- `count(DISTINCT v) OVER (...)` errors: `DISTINCT is not implemented for window functions` — [LT]
- Ordered-set aggregates cannot be windowed: `percentile_cont(0.5) WITHIN GROUP (ORDER BY v) OVER ()` errors with `OVER is not supported for ordered-set aggregate percentile_cont` — [LT]
- A named window can be extended with a frame in `OVER (w ROWS BETWEEN ...)` only if `w` has no frame of its own; otherwise: `cannot copy window "w" because it has a frame clause` — [LT]
- Any ordinary aggregate can be windowed, including `regr_slope`, which yields a rolling trend (e.g. slope of the previous up-to-5 orders' amounts per day: 87.739 and 1.195 at customer 7's 3rd and 4th orders) — [LT]
- **Ties make `ROWS` frames non-deterministic.** For three order items sharing one order timestamp, a running "distinct categories so far" with `ROWS ... CURRENT ROW` returned 3, 2, 4 for the three tied rows (order depends on physical row order), while the `RANGE` version returned 4, 4, 4 — [LT]

### Inferences

**Intuition from first principles.** Think of each entity's events laid out on a timeline. A window function stands on one event and looks along the line; the frame is the torch beam. `ROWS` measures the beam in *events* ("the last 3 orders"), `RANGE` measures it in *units of the sort key* ("the last 30 days of time"), and `GROUPS` measures it in *distinct sort-key values* ("the last 3 days on which anything happened"). Because customer events are irregular, "last 3 orders" can span 3 days for one customer and 3 years for another, so `ROWS` features mix intensity with recency; `RANGE interval` features hold calendar exposure constant and are usually what you want for "spend in the last 30 days". `GROUPS` is the right tool when ties are meaningful units (several items in one basket, several events on one day).

**When to use what**
- `lag`/`lead` → inter-event gaps (`ordered_at - lag(ordered_at)`), "did the previous order get returned", change from previous value. `lead` looks **forward**: legitimate only for *building labels* (e.g. "days until next order"), never as a feature.
- Running aggregates with `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` → "lifetime value before this order", order sequence number (`row_number`), cumulative return count.
- `RANGE BETWEEN interval 'N days' PRECEDING AND CURRENT ROW EXCLUDE GROUP` → calendar-window aggregates that exclude the current event and anything simultaneous with it. This is the event-level analogue of the "strictly before cutoff" rule.
- `percent_rank`/`cume_dist` → scale-free, outlier-robust "where does this customer sit among peers". Prefer them to `ntile` for model inputs because `ntile` breaks ties arbitrarily (the same spend can land in different buckets, which is pure noise); keep `ntile` for human-readable segments such as RFM scores.
- Rolling `regr_slope` → "is this customer's basket growing or shrinking", robust to the irregular spacing because x is real elapsed time.

**When it fails or leaks**
- Whole-partition frames (`UNBOUNDED FOLLOWING`, or `avg(x) OVER (PARTITION BY customer_id)` with no `ORDER BY`) put future information into past rows. They are fine only when the table you are windowing has already been filtered to events before a single cutoff.
- Cross-sectional ranks (`percent_rank() OVER (ORDER BY spend)`) are leaky if computed over the whole history or over train+test together; compute them **per cutoff** (`PARTITION BY cutoff_at`) so each row is ranked only against what was knowable at that moment.
- `ROWS` frames over tied timestamps give different feature values to rows that are informationally identical and can change between runs (non-reproducible features). Either aggregate to one row per timestamp first (for example order grain), add a deterministic tiebreaker that reflects real arrival order, or use `RANGE`/`GROUPS`.
- `EXCLUDE CURRENT ROW` does **not** exclude simultaneous peers; use `EXCLUDE GROUP` when "simultaneous" should count as "not yet known".
- No `count(DISTINCT ...) OVER`: use the first-occurrence flag pattern below, or a `LATERAL` subquery.
- Forecasting: `lag(x, 7)` means "7 rows back", which equals "7 days back" only on a **dense** calendar with one row per day; generate missing days with `generate_series` first. For an h-step-ahead forecast the most recent usable lag is h (a lag-1 feature is unavailable when forecasting 7 days ahead). Partial windows at the start of history should be flagged with a `count(*)` over the same frame.

#### Test harness: toy schema used by every snippet (tested)
```sql
DROP SCHEMA IF EXISTS fe CASCADE;
CREATE SCHEMA fe;
SET search_path = fe;
SELECT setseed(0.42);

CREATE TABLE customers (customer_id int PRIMARY KEY, signup_at timestamptz NOT NULL,
                        country text NOT NULL, lat double precision, lon double precision);
CREATE TABLE orders (order_id bigint PRIMARY KEY, customer_id int NOT NULL REFERENCES customers,
                     ordered_at timestamptz NOT NULL, status text NOT NULL,
                     ship_lat double precision, ship_lon double precision, review_text text);
CREATE TABLE order_items (order_item_id bigint PRIMARY KEY, order_id bigint NOT NULL REFERENCES orders,
                          category text NOT NULL, quantity int NOT NULL, unit_price numeric(10,2) NOT NULL);
CREATE TABLE payments (payment_id bigint PRIMARY KEY, order_id bigint NOT NULL REFERENCES orders,
                       paid_at timestamptz NOT NULL, method text NOT NULL,
                       amount numeric(12,2) NOT NULL, installments int NOT NULL);

INSERT INTO customers
SELECT g, timestamptz '2023-01-01 00:00+00' + random() * interval '500 days',
       (ARRAY['GB','FR','DE','IN','US'])[1 + floor(random()*5)::int],
       51.5 + random()*2 - 1, -0.12 + random()*2 - 1
FROM generate_series(1, 2000) g;

INSERT INTO orders
SELECT o, cid, c.signup_at + random() * interval '600 days',
       (ARRAY['delivered','delivered','delivered','cancelled','returned'])[1 + floor(random()*5)::int],
       c.lat + (random()-0.5), c.lon + (random()-0.5),
       CASE WHEN random() < 0.4 THEN NULL
            ELSE (ARRAY['great product, fast delivery','late and damaged','ok',
                        'terrible service, want refund','love it! will buy again'])[1 + floor(random()*5)::int] END
FROM (SELECT o, 1 + floor(random()*2000)::int AS cid FROM generate_series(1, 20000) o) s
JOIN customers c ON c.customer_id = s.cid;

INSERT INTO order_items
SELECT row_number() OVER (), o.order_id,
       (ARRAY['books','toys','garden','electronics','beauty'])[1 + floor(random()*5)::int],
       1 + floor(random()*3)::int, round((5 + random()*95)::numeric, 2)
FROM orders o, generate_series(1, 1 + ((o.order_id * 7919) % 3)::int) k;

INSERT INTO payments
SELECT row_number() OVER (), o.order_id, o.ordered_at + random() * interval '2 days',
       (ARRAY['card','card','voucher','paypal'])[1 + floor(random()*4)::int], t.total, 1 + floor(random()*6)::int
FROM orders o
JOIN (SELECT order_id, sum(quantity*unit_price) AS total FROM order_items GROUP BY order_id) t USING (order_id);

CREATE INDEX ON orders (customer_id, ordered_at);
CREATE INDEX ON order_items (order_id);
CREATE INDEX ON payments (order_id);
ANALYZE;
```

#### Minimal working SQL: frames side by side (tested)
```sql
SELECT d, v,
  sum(v) OVER (ORDER BY d)                                                             AS default_frame_peers,
  sum(v) OVER (ORDER BY d ROWS   BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)          AS rows_running,
  sum(v) OVER (ORDER BY d RANGE  BETWEEN interval '2 days' PRECEDING AND CURRENT ROW)  AS range_2d,
  sum(v) OVER (ORDER BY d RANGE  BETWEEN interval '2 days' PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW) AS range_2d_excl_row,
  sum(v) OVER (ORDER BY d RANGE  BETWEEN interval '2 days' PRECEDING AND CURRENT ROW EXCLUDE GROUP)       AS range_2d_strictly_before,
  sum(v) OVER (ORDER BY d GROUPS BETWEEN 1 PRECEDING AND 1 PRECEDING)                  AS previous_active_day,
  last_value(v) OVER (ORDER BY d)                                                      AS last_value_default_is_current_row,
  last_value(v) OVER (ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS last_value_LEAKS_FUTURE
FROM (VALUES (timestamptz '2025-01-01',10),(timestamptz '2025-01-02',20),
             (timestamptz '2025-01-02',30),(timestamptz '2025-01-05',40)) t(d, v);
```

#### Minimal working SQL: event-level features with one reusable WINDOW (tested)
```sql
SET search_path = fe;
WITH o AS (
  SELECT o.order_id, o.customer_id, o.ordered_at, o.status, p.amount
  FROM orders o JOIN payments p USING (order_id)
)
SELECT customer_id, order_id, ordered_at::date AS dt, amount,
  row_number() OVER w                                                          AS order_seq,
  round(extract(epoch FROM ordered_at - lag(ordered_at) OVER w) / 86400, 1)    AS days_since_prev_order,
  sum(amount) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)        AS spend_before_this_order,
  sum(amount) OVER (w RANGE BETWEEN interval '30 days' PRECEDING AND CURRENT ROW EXCLUDE GROUP) AS spend_prev_30d,
  count(*) FILTER (WHERE status = 'returned')
           OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)           AS prior_returns,  -- see leakage note on mutable status in section 3
  avg(amount) OVER (w ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING)                AS avg_prev3_orders,
  round(regr_slope(amount, extract(epoch FROM ordered_at) / 86400)
        OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING)::numeric, 3)         AS spend_trend_prev5
FROM o
WHERE customer_id = 7
WINDOW w AS (PARTITION BY customer_id ORDER BY ordered_at)   -- no frame here, so each OVER can add its own
ORDER BY ordered_at
LIMIT 6;
```
[LT] output for customer 7: order_seq 1..6; days_since_prev_order NULL, 2.1, 57.7, 11.4, 94.1, 182.5; spend_before_this_order NULL, 81.19, 348.38, 587.84, 1027.55, 1386.50; spend_prev_30d NULL, 81.19, NULL, 239.46, NULL, NULL; prior_returns 0, 0, 0, 0, 1, 1; spend_trend_prev5 NULL, NULL, 87.739, 1.195, 2.842, 1.253.

#### Minimal working SQL: GROUPS = previous N active days, and a running distinct count (tested)
```sql
SET search_path = fe;
-- orders on the previous 3 distinct order-days (sparse events, calendar gaps ignored)
SELECT customer_id, ordered_at::date AS dt,
       count(*) OVER (PARTITION BY customer_id ORDER BY ordered_at::date
                      GROUPS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS orders_prev3_active_days
FROM orders WHERE customer_id = 7 ORDER BY ordered_at LIMIT 5;

-- count(DISTINCT ...) OVER is not allowed: flag first occurrences, then take a running sum.
-- RANGE (peer-inclusive) keeps tied rows of the same order identical; ROWS would not.
WITH x AS (
  SELECT o.customer_id, o.ordered_at, i.category,
         (row_number() OVER (PARTITION BY o.customer_id, i.category
                             ORDER BY o.ordered_at, i.order_item_id) = 1)::int AS first_time_cat
  FROM orders o JOIN order_items i USING (order_id)
  WHERE o.customer_id = 7)
SELECT ordered_at::date, category,
       sum(first_time_cat) OVER (ORDER BY ordered_at RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS distinct_cats_so_far
FROM x ORDER BY ordered_at LIMIT 6;
```

#### Minimal working SQL: forecasting features on a dense calendar, horizon h = 7 (tested)
```sql
SET search_path = fe;
WITH daily AS (                      -- one row per day, including zero-sales days
  SELECT g::date AS d, coalesce(sum(p.amount), 0) AS revenue
  FROM generate_series(date '2025-01-01', date '2025-06-30', interval '1 day') g
  LEFT JOIN orders   o ON (o.ordered_at AT TIME ZONE 'UTC')::date = g::date
  LEFT JOIN payments p ON p.order_id = o.order_id
  GROUP BY 1)
SELECT d, revenue,
       lag(revenue, 7)  OVER w                                                   AS lag_7,   -- smallest lag usable at h = 7
       lag(revenue, 14) OVER w                                                   AS lag_14,
       round(avg(revenue) OVER (w ROWS BETWEEN 34 PRECEDING AND 7 PRECEDING), 2) AS mean_lag7_to_34,
       count(*)         OVER (w ROWS BETWEEN 34 PRECEDING AND 7 PRECEDING)       AS rows_in_window  -- < 28 means warm-up
FROM daily
WINDOW w AS (ORDER BY d)
ORDER BY d LIMIT 3 OFFSET 30;
```
[LT] At 31 Jan 2025 `rows_in_window` was 24 rather than 28 because the calendar starts on 1 Jan — the warm-up problem made visible.

```sql
-- requires PostgreSQL 19+ (not executed: test server is 16). Last non-null value carried forward:
SELECT i, v, lag(v) IGNORE NULLS OVER (ORDER BY i) AS prev_non_null
FROM (VALUES (1, 10), (2, NULL), (3, 30)) t(i, v);
```

### Gaps
- The official PostgreSQL pages ("Window Function Calls", "Window Functions", "Aggregate Functions") could not be fetched directly in this session (network policy); frame behaviour above is established by local execution on 16.15 and by the PostgreSQL 11 commit message, not by quoting the manual. Behaviour is expected to be identical on 17–19 but this was not executed on those versions.
- I did not benchmark `RANGE interval` window performance at realistic scale (tens of millions of events); the local data set is small.

## 2. Entity aggregation across one-to-many tables (count/sum/mean/min/max/stddev, distinct counts, recency, RFM, trends, window ratios, entropy; Deep Feature Synthesis)

### Takeaway
Entity-level features are "summaries of a child table, grouped to the parent, using only rows known before a cutoff". The core recipe is: **roll every child table up to its parent's grain separately, then join** (never join two child tables at once — it multiplies rows), express windows as `FILTER (WHERE ts >= cutoff - interval ...)`, and add a handful of shape features (recency, tenure, 30/90-day ratio, `regr_slope` trend, category entropy). Featuretools' Deep Feature Synthesis is a systematic generator of exactly these SQL patterns, stacked across relationships; in December 2026 the library itself is stale (last release May 2024) and fails on pandas 3, so the *ideas* transfer better than the package.

### Cited Findings

**Deep Feature Synthesis (DFS)**
- The DFS paper is "Deep Feature Synthesis: Towards Automating Data Science Endeavors", James Max Kanter and Kalyan Veeramachaneni, IEEE International Conference on Data Science and Advanced Analytics (DSAA), October 2015 — [IEEE Xplore 7344858](https://ieeexplore.ieee.org/document/7344858); [MIT DAI Lab listing](https://dai.lids.mit.edu/deep-feature-synthesis-torwards-automating-data-science-endeavors); [MIT CSAIL Data Science Machine page](https://people.csail.mit.edu/kalyan/dsm/index.html)
- DFS follows relationships in the data towards a base (target) table and applies mathematical functions along those paths to create features; the "Data Science Machine" built on it competed in three competitions against 906 other teams, beat 615 of them, and reached 94% of the top score in the third competition — [IEEE Xplore abstract](https://ieeexplore.ieee.org/document/7344858); [MIT DAI Lab](https://dai.lids.mit.edu/deep-feature-synthesis-torwards-automating-data-science-endeavors). A companion MIT master's thesis by Kanter (2015) expands the work — [DSpace@MIT](https://dspace.mit.edu/handle/1721.1/107031)
- In Featuretools, each time a primitive is stacked on another the feature's depth increases, and `max_depth` caps the depth of features DFS returns — [Featuretools docs v1.7.0, Deep Feature Synthesis](https://featuretools.alteryx.com/en/v1.7.0/getting_started/afe.html)
- Secondary source: depth 1 is direct aggregation; depth 2 applies a transform then an aggregation (e.g. mean of order weekday); feature counts grow roughly exponentially with depth, so start at depth 1 or disable transform primitives — [The Neural Base tutorial (secondary)](https://theneuralbase.com/feature-engineering-for-ml/learn/advanced/featuretools-deep-feature-synthesis/)
- Featuretools' latest release is **1.31.0, uploaded 14 May 2024** (requires Python ≥3.9, `pandas>=2.0.0`, `woodwork>=0.28.0`); Woodwork's latest is 0.31.0 of the same date — [PyPI: featuretools](https://pypi.org/project/featuretools/); [PyPI: woodwork](https://pypi.org/project/woodwork/)
- With pandas 3.1.2 + numpy 2.5.5 (the learner's pinned stack), Featuretools 1.31.0 fails at `EntitySet.add_dataframe` with `WoodworkNotInitError`; it also needs `setuptools<81` installed because Woodwork imports `pkg_resources`. With pandas 2.3.3 the same DFS script runs and produces `COUNT(orders)`, `SUM(orders.amount)`, `MEAN(orders.amount)`, `MONTH(signup_at)` correctly respecting per-row cutoff times — [LT, Python 3.13 venv, 3 Dec 2026]

**SQL aggregation behaviour (all [LT])**
- Fan-out: customer 7's true spend is 2,232.60, but `orders JOIN order_items JOIN payments` then `sum(p.amount)` returns 5,698.12, because each payment row is repeated once per order item — [LT]
- After a `LEFT JOIN`, `count(*)` returns 1 for an entity with no children; `count(child.pk)` correctly returns 0 — [LT]
- `regr_slope(Y, X)` takes the dependent variable first: on points (x, y) = (1, 2), (2, 4), (3, 6.5) it returns slope 2.25, intercept −0.333, `regr_r2` 0.996, `regr_count` 3 — [LT]
- `ln(bigint)` returns `double precision`, and `round(double precision, integer)` does not exist (`function round(double precision, integer) does not exist`); cast to `numeric` before two-argument `round` — [LT]
- `any_value()` exists on PostgreSQL 16 — [LT]
- Sample output of the single-cutoff entity query below (cutoff 1 June 2025), customer 1: n_orders 11, n_orders_30d 2, n_orders_90d 3, spend_total 3,293.29, mean items per order 2.45, days_since_last_order 16.6, tenure 510.5 days, ratio_30_to_90 0.667, trend −0.1373 per day, category entropy 1.576 nats (normalised 0.979), favourite category "toys" — [LT]

### Inferences

**Intuition.** A customer is a *bag of events*. A model needs a fixed-length vector, so we summarise the bag. Each summary answers a different behavioural question:
- **How much / how often** (count, sum, mean): engagement and value. Sums mix frequency and basket size; keep both count and mean so the model can separate them.
- **How variable** (stddev, min, max, max/mean): habitual vs erratic customers. Needs ≥2 events; `stddev_samp` is NULL for one event — that NULL is informative and should be kept (or paired with an "n<2" flag), not silently zero-filled.
- **How recently** (cutoff − last event): the single strongest churn/propensity signal in most transactional problems because behaviour is autocorrelated. **Tenure** (cutoff − first event or signup) separates "new and quiet" from "old and lapsing", which recency alone conflates.
- **Which direction** (`regr_slope` of amount on elapsed days; 30-day count ÷ 90-day count): acceleration or decay. A ratio of 0.33 means "the last month looks like an average month"; ≫0.33 is accelerating, 0 means lapsed in the last month. Guard with `nullif(denominator, 0)`; the NULL (no activity in 90 days) is itself a state.
- **How diverse** (distinct counts, Shannon entropy H = −Σ pᵢ ln pᵢ over category shares, normalised by ln k): explorers vs loyalists; diversity often predicts cross-sell and retention. Entropy is undefined for a single category (normalisation divides by ln 1 = 0) — guard it.
- **RFM**: recency, frequency, monetary — the classic marketing triple. For tree models feed the **raw** R, F, M values (trees find their own cut-points); quintile scores (`ntile(5)`) are for human segments and lose information (and break ties arbitrarily, see section 1).

**DFS mapped to SQL.** An *aggregation primitive* is a `GROUP BY` over a child table (COUNT, SUM, MEAN, STD, NUM_UNIQUE, MODE, TREND …); a *transform primitive* is a row-wise expression (MONTH, WEEKDAY, IS_WEEKEND, text length …). Depth is how many times you stack them across relationships: `MEAN(orders.COUNT(order_items))` = "average number of items per order" = roll items up to order grain (depth 1), then average over the customer's orders (depth 2). Practical lessons from DFS: (a) enumerate primitives systematically across *every* relationship path rather than hand-picking; (b) depth 2 is usually the useful limit — feature count explodes with depth and most depth-3 features are noise; (c) DFS's `cutoff_time` mechanism (section 3) is the same point-in-time discipline you implement manually in SQL. Because Featuretools is unmaintained relative to pandas 3, either run it in a separate environment pinned to pandas 2.x for exploration, or generate the equivalent SQL yourself (which also keeps computation inside PostgreSQL where the data lives).

**When it fails or leaks**
- Joining several child tables in one `FROM` before aggregating → silent double counting (fan-out). Always aggregate each child to the parent grain in its own CTE.
- Aggregating without a cutoff (`max(ordered_at)` over all time) → recency and counts include the future; the label leaks in. Every child CTE needs its own *known-at* timestamp filter (for payments that is `paid_at`, not `ordered_at`).
- Population statistics (quintiles, z-scores, target means) computed once over all rows → leak across time and across train/test; compute them per cutoff and fit target-based encodings only on training folds (in Python).
- Ratios and entropies on tiny counts are extremely noisy; consider pairing them with the count, or shrinking (e.g. add-one smoothing on category shares).
- Wide DFS-style generation multiplies false discoveries; select features on a time-respecting validation split.

#### Minimal working SQL: entity features at one cutoff (tested)
```sql
SET search_path = fe;
WITH params AS (SELECT timestamptz '2025-06-01 00:00+00' AS cutoff),
pay AS (   -- payments known before the cutoff, rolled up to ORDER grain
  SELECT p.order_id, sum(p.amount) AS amount, max(p.installments) AS installments
  FROM payments p, params WHERE p.paid_at < params.cutoff GROUP BY p.order_id),
items AS ( -- items rolled up to ORDER grain (depth-1 aggregation)
  SELECT i.order_id, count(*) AS n_items, count(DISTINCT i.category) AS n_cats
  FROM order_items i GROUP BY i.order_id),
ord AS (   -- one row per order, safe to aggregate to customer grain
  SELECT o.customer_id, o.order_id, o.ordered_at, pay.amount, items.n_items
  FROM orders o JOIN params ON o.ordered_at < params.cutoff
  LEFT JOIN pay USING (order_id) LEFT JOIN items USING (order_id)),
cat AS (
  SELECT o.customer_id, i.category, sum(i.quantity) AS q
  FROM orders o JOIN order_items i USING (order_id), params
  WHERE o.ordered_at < params.cutoff GROUP BY 1, 2),
ent AS (
  SELECT customer_id,
         -sum((q / tot) * ln(q / tot))                      AS cat_entropy,
         count(*)                                           AS n_distinct_cats,
         (array_agg(category ORDER BY q DESC, category))[1] AS fav_category   -- deterministic tiebreak
  FROM (SELECT *, sum(q) OVER (PARTITION BY customer_id)::numeric AS tot FROM cat) s
  GROUP BY customer_id)
SELECT c.customer_id,
  count(o.order_id)                                                                   AS n_orders,
  count(o.order_id) FILTER (WHERE o.ordered_at >= p.cutoff - interval '30 days')      AS n_orders_30d,
  count(o.order_id) FILTER (WHERE o.ordered_at >= p.cutoff - interval '90 days')      AS n_orders_90d,
  coalesce(sum(o.amount), 0)                                                          AS spend_total,
  round(avg(o.amount), 2)                                                             AS spend_mean,
  round(stddev_samp(o.amount), 2)                                                     AS spend_sd,
  max(o.amount)                                                                       AS spend_max,
  round(avg(o.n_items), 2)                                                            AS "MEAN(orders.COUNT(order_items))",
  round(extract(epoch FROM p.cutoff - max(o.ordered_at)) / 86400, 1)                  AS days_since_last_order,
  round(extract(epoch FROM p.cutoff - c.signup_at) / 86400, 1)                        AS tenure_days,
  round((count(o.order_id) FILTER (WHERE o.ordered_at >= p.cutoff - interval '30 days'))::numeric
        / nullif(count(o.order_id) FILTER (WHERE o.ordered_at >= p.cutoff - interval '90 days'), 0), 3) AS ratio_30_to_90,
  round(regr_slope(o.amount, extract(epoch FROM o.ordered_at) / 86400)::numeric, 4)   AS spend_trend_per_day,
  round(e.cat_entropy, 3)                                                             AS cat_entropy,
  round(e.cat_entropy / nullif(ln(e.n_distinct_cats::numeric), 0), 3)                 AS cat_entropy_norm,
  e.fav_category
FROM customers c CROSS JOIN params p
LEFT JOIN ord o ON o.customer_id = c.customer_id
LEFT JOIN ent e ON e.customer_id = c.customer_id
WHERE c.signup_at < p.cutoff                       -- entity must exist at the cutoff
GROUP BY c.customer_id, c.signup_at, p.cutoff, e.cat_entropy, e.n_distinct_cats, e.fav_category
ORDER BY c.customer_id
LIMIT 5;
```

#### Minimal working SQL: RFM raw values plus scores (tested)
```sql
SET search_path = fe;
WITH params AS (SELECT timestamptz '2025-06-01 00:00+00' AS cutoff),
base AS (
  SELECT o.customer_id,
         extract(epoch FROM max(p.cutoff) - max(o.ordered_at)) / 86400 AS recency_days,
         count(*) AS frequency, sum(pay.amount) AS monetary
  FROM orders o JOIN payments pay USING (order_id) CROSS JOIN params p
  WHERE o.ordered_at < p.cutoff AND pay.paid_at < p.cutoff
    AND o.ordered_at >= p.cutoff - interval '365 days'
  GROUP BY o.customer_id)
SELECT customer_id, round(recency_days, 1) AS recency_days, frequency, monetary,  -- raw values: feed these to models
       ntile(5) OVER (ORDER BY recency_days DESC) AS r_score,                     -- scores: for humans / segments
       ntile(5) OVER (ORDER BY frequency)         AS f_score,
       ntile(5) OVER (ORDER BY monetary)          AS m_score,
       round(percent_rank() OVER (ORDER BY monetary)::numeric, 3) AS m_pct          -- tie-safe alternative
FROM base ORDER BY customer_id LIMIT 5;
```

#### Minimal working SQL: the fan-out bug, demonstrated (tested)
```sql
SET search_path = fe;
SELECT (SELECT sum(amount) FROM payments p JOIN orders o USING (order_id) WHERE o.customer_id = 7) AS true_spend,
       (SELECT sum(p.amount) FROM orders o JOIN order_items i USING (order_id) JOIN payments p USING (order_id)
         WHERE o.customer_id = 7)                                                                AS fanned_out_spend;
```

#### Minimal working Python: DFS with per-row cutoffs (tested on pandas 2.3.3; fails on pandas 3.1.2)
```python
# pip install "featuretools==1.31.0" "pandas<3" "setuptools<81"   (separate venv)
import pandas as pd, featuretools as ft
customers = pd.DataFrame({"customer_id": [1, 2], "signup_at": pd.to_datetime(["2024-01-01", "2024-02-01"])})
orders = pd.DataFrame({"order_id": [10, 11, 12, 13], "customer_id": [1, 1, 2, 1],
                       "ordered_at": pd.to_datetime(["2024-03-01", "2024-04-01", "2024-04-05", "2024-06-01"]),
                       "amount": [10.0, 20.0, 5.0, 100.0]})
es = ft.EntitySet("shop")
es.add_dataframe(dataframe_name="customers", dataframe=customers, index="customer_id", time_index="signup_at")
es.add_dataframe(dataframe_name="orders", dataframe=orders, index="order_id", time_index="ordered_at")
es.add_relationship("customers", "customer_id", "orders", "customer_id")
cutoffs = pd.DataFrame({"customer_id": [1, 1, 2], "time": pd.to_datetime(["2024-05-01", "2024-07-01", "2024-05-01"])})
fm, defs = ft.dfs(entityset=es, target_dataframe_name="customers", cutoff_time=cutoffs,
                  agg_primitives=["count", "sum", "mean"], trans_primitives=["month"], max_depth=2,
                  include_cutoff_time=False, cutoff_time_in_index=True)
# customer 1 @ 2024-05-01 -> COUNT 2, SUM 30;  @ 2024-07-01 -> COUNT 3, SUM 130 (order 13 now visible)
```

### Gaps
- I could not read the full DFS paper text (only abstract/metadata), so primitive lists and the exact depth definition are taken from the Featuretools docs and a secondary tutorial.
- I found no official statement from Alteryx about Featuretools' maintenance status; "stale" is inferred from the 14 May 2024 last release on PyPI and the local pandas 3 failure. Whether a compatible release is planned is unknown.
- No authoritative benchmark comparing entropy/diversity features' predictive value was found; their usefulness is argued from first principles only.

## 3. Point-in-time correctness (cutoffs, observation/label windows and gaps, LATERAL as-of joins, many cutoffs per entity, leakage; how feature stores implement it)

### Takeaway
Every training row is a question asked **at a moment**: "standing at cutoff *t*, knowing only what had arrived by *t*, what will happen in the label window?". Build a **spine** of (entity, cutoff) pairs, compute features only from rows whose *known-at* timestamp is `< cutoff` (observation window), compute labels only from `[cutoff + gap, cutoff + gap + horizon)`, and join the two on (entity, cutoff). In PostgreSQL this is a `LATERAL` subquery or an equivalent range join + `GROUP BY` (identical results; similar speed when there is a covering index); at scale, pre-aggregate per entity-day ("tiles") and slide windows over a dense calendar. Feature stores (Feast, Hopsworks, Databricks, Chronon) automate exactly this "as-of left join".

### Cited Findings

**Feature stores**
- Feast: for each entity row, retrieval returns the latest feature values with a timestamp **at or before** the entity row's `event_timestamp`; the entity dataframe's `event_timestamp` is the inclusive upper bound — [Feast docs: feature retrieval](https://docs.feast.dev/getting-started/concepts/feature-retrieval); [Feast docs: point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
- Feast scans backwards from each entity timestamp up to the feature view's TTL, and the TTL is relative to each entity-row timestamp, not to query time — [Feast docs: point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
- By default Feast constrains only the event timestamp; `filter_by_created_timestamp=True` additionally restricts to values that had been *created* (were available) by the entity row's timestamp — [Feast docs: feature retrieval](https://docs.feast.dev/getting-started/concepts/feature-retrieval)
- Feast's older file offline store implemented the join with pandas `merge_asof(..., tolerance=feature_view.ttl)` — [Feast v0.16.0 source, file offline store](https://feast.readthedocs.io/en/v0.16.0/_modules/feast/infra/offline_stores/file.html)
- Secondary: a null in a Feast PIT join usually means no eligible source row existed for that entity/feature view/timestamp (e.g. outside TTL) — [OneUptime blog, Aug 2026 (secondary)](https://oneuptime.com/blog/post/2026-08-15-feast-point-in-time-join-nulls/view)
- Feast's latest release is 0.68.0 (10 November 2026; Python ≥3.11) — [PyPI: feast](https://pypi.org/project/feast/)
- Featuretools: `cutoff_time` is the last point in time a row's data can be used; data after it is filtered out before feature calculation; a dataframe of (instance id, cutoff time) gives each training row its own cutoff — [Featuretools handling-time guide](https://featuretools.alteryx.com/en/woodwork-integration/getting_started/handling_time.html). `training_window` limits how far before the cutoff data may be used (None = all prior data); `include_cutoff_time` defaults to True (rows stamped exactly at the cutoff are included) and can be set False — [Featuretools dfs API (v1.0.0)](https://featuretools.alteryx.com/en/v1.0.0/generated/featuretools.dfs.html); [Featuretools handling time v1.7.0](https://featuretools.alteryx.com/en/v1.7.0/getting_started/handling_time.html)
- Hopsworks describes a point-in-time join as an **ASOF LEFT JOIN**: start from the label table's timestamps and fetch, for each, the latest feature values from every joined feature group — [Hopsworks dictionary: point-in-time correct joins](https://hopsworks.ai/dictionary/point-in-time-correct-joins); [Hopsworks blog](https://www.hopsworks.ai/post/the-feature-store-makes-your-data-warehouse-easy-to-use-for-ai); Hopsworks also wrote about a Spark operator for PIT joins (2022) — [Hopsworks: a Spark join operator for PIT joins](https://www.hopsworks.ai/post/a-spark-join-operator-for-point-in-time-correct-joins)
- Databricks feature engineering performs point-in-time lookups matched on primary key and timestamp key (an AS OF join) — [Databricks docs: point-in-time feature joins](https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series)
- LinkedIn's Feathr paper calls the PIT (ASOF) join the most crucial operation for feature stores — [Camacho-Rodríguez et al., PVLDB vol. 16](https://www.vldb.org/pvldb/vol16/p4230-camacho-rodriguez.pdf)
- Chronon (Airbnb; successor of the "Zipline" platform) was open-sourced in April 2024 with Stripe as co-maintainer; a Join's left-side source supplies the timestamps and backfills compute each feature as of those times ("point-in-time accuracy"), with backfill algorithms built for skewed data; specifying a `mutationTable` (change-data capture in the warehouse) enables backfills at historical points with millisecond precision; offline computation runs Spark jobs — [Airbnb Tech Blog: Chronon is now open source](https://medium.com/airbnb-engineering/chronon-airbnbs-ml-feature-platform-is-now-open-source-d9c4dba859e8); [github.com/airbnb/chronon](https://github.com/airbnb/chronon); [InfoQ, Apr 2024](https://www.infoq.com/news/2024/04/airbnb-chronon-open-sourced/); [Airbnb: Chronon — a declarative feature engineering framework](https://medium.com/airbnb-engineering/chronon-a-declarative-feature-engineering-framework-b7b8ce796e04); [Zipline talk slides (Databricks, 2022)](https://microsites.databricks.com/sites/default/files/2022-07/Introducing-Zipline_An-Open-Source-Feature-Engineering-Platform.pdf)
- In 2026 Airbnb extended Chronon with Push Mode and Near Real Time model transforms for sequence-based recommendation embeddings — [InfoQ, Oct 2026](https://infoq.com/news/2026/10/airbnb-chronon-recommendation)
- Tecton: only a secondary comparison claims `get_offline_features` performs PIT joins similarly to Feast; not verified against Tecton documentation — [DEV Community comparison (secondary, unverified)](https://dev.to/gowthampotureddi/feature-stores-compared-feast-vs-tecton-vs-hopsworks-for-production-ml-4ep0)
- Uber's Michelangelo feature store is called **Palette**; Uber's January 2024 post states the goal of guaranteeing that training data matches scoring data but the retrieved material did not describe its PIT-join mechanics — [Uber blog: Palette meta store journey](https://www.uber.com/en-US/blog/palette-meta-store-journey/)

**PostgreSQL temporal features**
- PostgreSQL 18 added temporal constraints: `PRIMARY KEY`/`UNIQUE ... WITHOUT OVERLAPS` over a range column and `FOREIGN KEY ... PERIOD` (range containment), implemented with range types and GiST indexes — [PostgreSQL 18 release announcement](https://postgresql.org/about/news/postgresql-18-released-3142/); [Neon PG18 guide](https://neon.com/postgresql/postgresql-18/temporal-constraints); [Aiven blog](https://aiven.io/blog/exploring-how-postgresql-18-conquered-time-with-temporal-constraints)

**Local tests ([LT], PostgreSQL 16.15)**
- Monthly cutoffs 1 Jan 2024 → 1 Sep 2025 (21 cutoffs), keeping only customers signed up before each cutoff, produced a 40,427-row spine — [LT]
- Labels with a 7-day gap and 90-day horizon: overall churn rate 0.460, mean future 90-day spend 213.45; the churn base rate was 0.283 across the 2024 cutoffs but 0.680 across the 2025 cutoffs (a synthetic-data artefact: each customer's orders span only 600 days after signup) — illustrating that base rates drift across cutoffs — [LT]
- `LATERAL` aggregation and range-join + `GROUP BY` produced **0 mismatches** across 40,427 (customer, cutoff) rows — [LT]
- With an `(customer_id, ordered_at)` index, the `LATERAL` version ran as a nested loop of 40,427 index-only scans in ≈90 ms; the range join ran as a parallel hash join + hash aggregate in ≈79 ms (same row counts; timings are indicative only on data this small) — [LT, `EXPLAIN ANALYZE`]
- Adding an "as-of latest payment method" `LATERAL ... ORDER BY paid_at DESC LIMIT 1` that had to go payments→orders with no customer-level index on payments took ≈0.9 s on its own, roughly ten times the aggregate builds — [LT]
- Daily per-customer tiles + a dense calendar + `ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING` reproduced the `LATERAL` 30-day order counts with **0 mismatches over 35,748** comparisons (cutoffs from 1 Apr 2024, after the window warm-up) — [LT]
- A `tstzrange` validity column queried with `valid @> cutoff_at` (GiST index) returned the correct historical tier ("bronze" at 1 Sep 2024, "gold" at 1 Oct 2024) — [LT]

### Inferences

**The timeline (intuition).**
```text
 ... observation window (features) ...|-- gap --|======= label window (target) =======|
 [cutoff - 365d ................ cutoff)  [cutoff, +7d)  [cutoff + 7d, cutoff + 97d)
                                  ^ "now" for the model
```
- **Cutoff (snapshot / as-of time)**: the moment you pretend to be standing at. Everything the model sees must have been *knowable* then.
- **Observation window**: how far back features look (e.g. 30/90/365 days). Bounded windows make features comparable across cutoffs and keep compute bounded.
- **Gap**: a buffer that mimics production latency (data lands late; a retention offer takes days to send) and removes boundary events whose timestamps are fuzzy. Without it, the model learns from information it will not have in time to act on.
- **Label window (horizon)**: the future period the target summarises (churn = no order; regression = spend; forecasting = next h days). It must be **fully observed**: only use cutoffs ≤ last data date − gap − horizon, or labels are right-censored (falsely "churned").

**Why many cutoffs per entity?** One snapshot gives one example per customer and teaches the model only one season and one stage of each customer's life. Monthly cutoffs multiply training data, expose the model to seasonality and different tenures, and directly simulate scoring every month. The costs: rows from the same customer are correlated, and label windows of adjacent cutoffs overlap. So validate **out-of-time** (train on early cutoffs, validate on later ones), leave an embargo of at least the label horizon between the last training cutoff and the first validation cutoff, and consider grouping by customer when tuning. Reporting metrics per cutoff exposes base-rate drift like the 0.28 → 0.68 shift observed locally.

**Leakage checklist (where point-in-time correctness actually breaks)**
1. **Boundary inclusivity.** Feast includes values *at* the entity timestamp and Featuretools includes the cutoff instant by default; the SQL here uses strict `< cutoff`. Pick one rule and apply it everywhere; strict `<` is safer when timestamps are truncated to dates.
2. **Event time vs known-at time.** A payment for an order placed before the cutoff may be captured after it; filter each table on the timestamp at which the fact became available (`paid_at`, ingestion or `created_at`), which is what Feast's `filter_by_created_timestamp` and Chronon's `mutationTable` exist to model.
3. **Mutable columns.** `orders.status = 'returned'` is overwritten later; at the cutoff the order may still have been "delivered". Using the current value leaks the future. Use a status-history table, SCD-2 rows or `tstzrange` validity periods (PostgreSQL 18 can enforce non-overlap with `WITHOUT OVERLAPS`), or drop the column.
4. **Population statistics.** Ranks, quantile bins, scalers, target encodings must be fitted per cutoff or on training folds only.
5. **Entity existence and survivorship.** Exclude entities not yet created at the cutoff (`signup_at < cutoff`); beware source tables that physically delete churned customers (the spine would then be missing exactly the positives).
6. **Label leakage via features built from the label window**: any feature whose window ends after the cutoff, any `lead()`, any whole-partition frame.

**LATERAL vs range join vs tiles: when to use which**
- `LATERAL` is the most literal "for each spine row, run this query as of that row's cutoff" and the natural home for **as-of latest row** lookups (`ORDER BY ts DESC LIMIT 1`), which a `GROUP BY` cannot express cleanly. It needs a composite index `(entity_id, ts)` on the event table to avoid a scan per spine row; denormalise `customer_id` onto child tables (or index the join path) for as-of lookups.
- Range join + `GROUP BY` lets the planner use hash joins and parallelism; good for many aggregates over the same window.
- **Daily tiles** (entity × day partial aggregates, then sliding sums over a dense calendar) turn the cost from O(spine × events) into roughly O(entities × days) and give features for *every* day for free — the same idea feature platforms use when they pre-aggregate. Only additive aggregates (count, sum, sum of squares → mean/variance) tile cleanly; distinct counts, medians and "latest value" do not.
- PostgreSQL 16 has no `ASOF JOIN` syntax (`... ASOF JOIN ...` is a syntax error locally [LT]); `LATERAL ... ORDER BY ts DESC LIMIT 1` is the PostgreSQL idiom for an as-of lookup. Not checked against PG19 docs.

#### Minimal working SQL: spine, labels, features, training set (tested)
```sql
SET search_path = fe;
-- 1. Spine: one row per (entity, cutoff); entity must exist at the cutoff;
--    last cutoff leaves room for gap (7d) + label window (90d) before the data ends (1 Jan 2026)
DROP TABLE IF EXISTS spine;
CREATE TABLE spine AS
SELECT c.customer_id, d AS cutoff_at
FROM customers c
CROSS JOIN generate_series(timestamptz '2024-01-01 00:00+00', timestamptz '2025-09-01 00:00+00', interval '1 month') d
WHERE c.signup_at < d;
ALTER TABLE spine ADD PRIMARY KEY (customer_id, cutoff_at);

-- 2. Labels from [cutoff + gap, cutoff + gap + horizon): classification and regression targets
DROP TABLE IF EXISTS labels;
CREATE TABLE labels AS
SELECT s.customer_id, s.cutoff_at,
       (l.n_future_orders = 0)::int AS churned_90d,
       l.future_spend_90d
FROM spine s
CROSS JOIN LATERAL (
  SELECT count(*) AS n_future_orders, coalesce(sum(p.amount), 0) AS future_spend_90d
  FROM orders o JOIN payments p USING (order_id)
  WHERE o.customer_id = s.customer_id
    AND o.ordered_at >= s.cutoff_at + interval '7 days'
    AND o.ordered_at <  s.cutoff_at + interval '7 days' + interval '90 days'
) l;

-- 3a. Features via LATERAL (aggregate as of each cutoff) + as-of latest row
DROP TABLE IF EXISTS feat_lateral;
CREATE TABLE feat_lateral AS
SELECT s.customer_id, s.cutoff_at, f.*, lp.last_payment_method
FROM spine s
CROSS JOIN LATERAL (            -- an aggregate without GROUP BY always returns exactly one row
  SELECT count(*)                                                                 AS n_orders_365d,
         count(*) FILTER (WHERE o.ordered_at >= s.cutoff_at - interval '30 days') AS n_orders_30d,
         count(*) FILTER (WHERE o.ordered_at >= s.cutoff_at - interval '90 days') AS n_orders_90d,
         extract(epoch FROM s.cutoff_at - max(o.ordered_at)) / 86400              AS days_since_last
  FROM orders o
  WHERE o.customer_id = s.customer_id
    AND o.ordered_at <  s.cutoff_at                       -- strictly before the cutoff
    AND o.ordered_at >= s.cutoff_at - interval '365 days' -- bounded observation window
) f
LEFT JOIN LATERAL (             -- may return zero rows, hence LEFT JOIN ... ON true
  SELECT p.method AS last_payment_method
  FROM orders o JOIN payments p USING (order_id)
  WHERE o.customer_id = s.customer_id AND p.paid_at < s.cutoff_at   -- known-at time, not order time
  ORDER BY p.paid_at DESC
  LIMIT 1
) lp ON true;

-- 3b. Same aggregates via range join + GROUP BY
DROP TABLE IF EXISTS feat_join;
CREATE TABLE feat_join AS
SELECT s.customer_id, s.cutoff_at,
       count(o.order_id)                                                                 AS n_orders_365d,
       count(o.order_id) FILTER (WHERE o.ordered_at >= s.cutoff_at - interval '30 days') AS n_orders_30d,
       count(o.order_id) FILTER (WHERE o.ordered_at >= s.cutoff_at - interval '90 days') AS n_orders_90d,
       extract(epoch FROM s.cutoff_at - max(o.ordered_at)) / 86400                      AS days_since_last
FROM spine s
LEFT JOIN orders o
  ON  o.customer_id = s.customer_id
  AND o.ordered_at <  s.cutoff_at
  AND o.ordered_at >= s.cutoff_at - interval '365 days'
GROUP BY s.customer_id, s.cutoff_at;

-- sanity check: both methods must agree (returned 0)
SELECT count(*) AS mismatches
FROM feat_join j JOIN feat_lateral l USING (customer_id, cutoff_at)
WHERE (j.n_orders_365d, j.n_orders_30d, j.n_orders_90d) IS DISTINCT FROM (l.n_orders_365d, l.n_orders_30d, l.n_orders_90d)
   OR j.days_since_last IS DISTINCT FROM l.days_since_last;

-- 4. Training set = features JOIN labels on (entity, cutoff); also a per-cutoff rank (cross-sectional, leak-free)
SELECT f.*, l.churned_90d, l.future_spend_90d,
       percent_rank() OVER (PARTITION BY f.cutoff_at ORDER BY f.n_orders_365d) AS n_orders_365d_pct_at_cutoff
FROM feat_lateral f JOIN labels l USING (customer_id, cutoff_at)
ORDER BY f.cutoff_at, f.customer_id
LIMIT 5;
```

#### Minimal working SQL: daily tiles + dense calendar (tested)
```sql
SET search_path = fe;
DROP TABLE IF EXISTS cust_day;
CREATE TABLE cust_day AS              -- additive partial aggregates per entity per UTC day
SELECT o.customer_id, (o.ordered_at AT TIME ZONE 'UTC')::date AS d, count(*) AS n_orders, sum(p.amount) AS spend
FROM orders o JOIN payments p USING (order_id)
GROUP BY 1, 2;

DROP TABLE IF EXISTS daily_features;
CREATE TABLE daily_features AS        -- row for as_of_date uses only days < as_of_date
SELECT customer_id, d AS as_of_date,
       coalesce(sum(n_orders) OVER w30, 0) AS n_orders_30d,
       coalesce(sum(spend)    OVER w30, 0) AS spend_30d,
       coalesce(sum(spend)    OVER w90, 0) AS spend_90d
FROM (
  SELECT c.customer_id, g::date AS d, cd.n_orders, cd.spend
  FROM customers c
  CROSS JOIN generate_series(date '2024-01-01', date '2025-09-01', interval '1 day') g
  LEFT JOIN cust_day cd ON cd.customer_id = c.customer_id AND cd.d = g::date
) dense
WINDOW w30 AS (PARTITION BY customer_id ORDER BY d ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING),
       w90 AS (PARTITION BY customer_id ORDER BY d ROWS BETWEEN 90 PRECEDING AND 1 PRECEDING);

-- agrees with the LATERAL features once the 30-day warm-up has passed (returned 0 mismatches)
SELECT count(*) AS compared, count(*) FILTER (WHERE df.n_orders_30d <> fl.n_orders_30d) AS mismatches_30d
FROM feat_lateral fl
JOIN daily_features df ON df.customer_id = fl.customer_id
                      AND df.as_of_date = (fl.cutoff_at AT TIME ZONE 'UTC')::date
WHERE fl.cutoff_at >= timestamptz '2024-04-01 00:00+00';
```

#### Minimal working SQL: as-of join to a slowly changing attribute (tested on 16; PG18 can enforce non-overlap)
```sql
SET search_path = fe;
DROP TABLE IF EXISTS customer_tier_history;
CREATE TABLE customer_tier_history (customer_id int, tier text, valid tstzrange);
-- On PostgreSQL 18+: add  PRIMARY KEY (customer_id, valid WITHOUT OVERLAPS)  (needs btree_gist for the int column)
INSERT INTO customer_tier_history VALUES
 (7, 'bronze', tstzrange('2024-01-01', '2024-09-15')),
 (7, 'gold',   tstzrange('2024-09-15', NULL));
CREATE INDEX ON customer_tier_history USING gist (valid);
SELECT s.cutoff_at::date, h.tier
FROM spine s
LEFT JOIN customer_tier_history h ON h.customer_id = s.customer_id AND h.valid @> s.cutoff_at
WHERE s.customer_id = 7 AND s.cutoff_at IN ('2024-09-01', '2024-10-01')
ORDER BY 1;
```

#### Python side (inference; not executed here)
```python
# Pull the training set and split out-of-time with an embargo >= label horizon (97 days here).
import pandas as pd, sqlalchemy as sa
eng = sa.create_engine("postgresql+psycopg://user@host/db")          # psycopg 3 driver
df = pd.read_sql("SELECT f.*, l.churned_90d FROM fe.feat_lateral f JOIN fe.labels l USING (customer_id, cutoff_at)", eng)
train = df[df.cutoff_at <  "2025-01-01"]
valid = df[df.cutoff_at >= "2025-04-01"]   # last train cutoff 2024-12-01 + 7d gap + 90d label ends 2025-03-08,
                                           # so the next monthly cutoff (2025-04-01) is the first leak-free validation cutoff
```

### Gaps
- Feast and Featuretools pages could not be opened in full (network policy); their semantics above come from search extracts of the official pages. Feast behaviour may differ by offline store (the docs warn of this); I did not verify the PostgreSQL offline store's SQL specifically.
- Tecton's official PIT documentation was not retrieved; only an unverified secondary claim is available.
- Uber Michelangelo/Palette: no primary description of its point-in-time join mechanics was found.
- I did not verify whether PostgreSQL 19 added an `ASOF JOIN` syntax; the PG19 release headlines retrieved do not mention one.
- The `WITHOUT OVERLAPS` line in the SCD snippet is from PG18 release material and was not executed (local server is 16); the `btree_gist` requirement for scalar key columns is my inference, not verified from docs.

## 4. Building a reproducible feature table (CTE pipelines, materialised views, dbt models, indexes, incremental refresh)

### Takeaway
Treat the feature set as a **versioned, deterministic function of (source data, spine)**: write it as a readable CTE pipeline, persist it as a table or materialised view keyed by `(entity_id, cutoff_at)` with a unique index, refresh it either fully (`REFRESH MATERIALIZED VIEW CONCURRENTLY`) or incrementally (dbt `delete+insert`/`merge`/`microbatch` on new cutoffs, or the `pg_ivm` extension for immediate maintenance), and test it (row counts, uniqueness, LATERAL-vs-join agreement, no feature timestamps ≥ cutoff).

### Cited Findings
- dbt-postgres supports the incremental strategies `append` (default without `unique_key`), `merge`, `delete+insert` (default with `unique_key`) and `microbatch` — [dbt docs: Postgres configurations](https://docs.getdbt.com/reference/resource-configs/postgres-configs); [dbt docs: incremental strategy](https://docs.getdbt.com/docs/build/incremental-strategy)
- dbt's `merge` strategy is available in dbt-postgres from dbt v1.6; it does not depend on PostgreSQL's native `MERGE` command (which arrived in PostgreSQL 15) — [dbt docs: incremental strategy](https://docs.getdbt.com/docs/build/incremental-strategy); an older forum thread claiming Postgres only had `delete+insert`/`append` predates 1.6 — [dbt Discourse](https://discourse.getdbt.com/t/incremental-merge-on-postgres/6303)
- `microbatch` (dbt Core ≥1.9) is intended for large time-series data; dbt generates per-batch `WHERE` predicates from `event_time`, `batch_size`, `begin` and `lookback`, so no `is_incremental()` block is needed; on dbt-postgres it runs via merge and requires `unique_key` — [dbt docs: microbatch](https://docs.getdbt.com/docs/build/incremental-microbatch)
- Upstream models without `event_time` cannot be filtered per batch and are fully scanned on every batch — [dbt docs: microbatch](https://docs.getdbt.com/docs/build/incremental-microbatch); [dbt docs: event_time](https://docs.getdbt.com/reference/resource-configs/event-time)
- `lookback` (default 1) reprocesses that many batches before the bookmark to catch late-arriving records; it reduces but cannot eliminate duplicates from very late updates — [dbt docs: lookback](https://docs.getdbt.com/reference/resource-configs/lookback); `dbt run --full-refresh` alone does not reload a microbatch model unless `--event-time-start` and `--event-time-end` are also given — [dbt docs: microbatch](https://docs.getdbt.com/docs/build/incremental-microbatch); a community thread reports duplicates despite `unique_key` + `lookback` — [dbt Discourse (community)](https://discourse.getdbt.com/t/dbt-microbatch-strategy-generating-duplicates/20032)
- The classic pattern filters inside `{% if is_incremental() %}` on e.g. `event_ts > max(event_ts) - interval '1 hour'` to absorb late data — [dbt docs: incremental patterns for near real-time data](https://docs.getdbt.com/best-practices/how-we-handle-real-time-data/2-incremental-patterns)
- Latest versions on PyPI as of 3 Dec 2026: dbt-core 1.12.8 (2 Dec 2026), dbt-postgres 1.11.0 (16 Jul 2026) — [PyPI: dbt-core](https://pypi.org/project/dbt-core/); [PyPI: dbt-postgres](https://pypi.org/project/dbt-postgres/)
- `pg_ivm` provides incrementally maintainable materialised views (IMMVs, created with `create_immv(name, query)`) that are updated immediately when base tables change; the README lists PostgreSQL 13–18 support and recommends adding it to `shared_preload_libraries` or `session_preload_libraries`; `refresh_immv()` does a full refresh — [sraoss/pg_ivm README](https://github.com/sraoss/pg_ivm); pg_ivm 1.17 was announced 26 Oct 2026 — [PostgreSQL news: pg_ivm 1.17](https://www.postgresql.org/about/news/pg_ivm-117-released-3420/)
- PostgreSQL 19 adds `GROUP BY ALL` (group by every non-aggregate output column) — [PostgreSQL news: PostgreSQL 19 released](https://postgresql.org/about/news/postgresql-19-released-3449)
- `REFRESH MATERIALIZED VIEW CONCURRENTLY` succeeded on a feature MV after creating a unique index on `(customer_id, cutoff_at)` — [LT]
- A CTE referenced once is inlined by the planner (plan: `Index Scan using orders_pkey`), while `WITH x AS MATERIALIZED (...)` forces a separate `CTE Scan` over a full `Seq Scan` — [LT, `EXPLAIN`]

### Inferences
- **CTE pipeline = readable DAG.** One CTE per grain transition (payments→order, items→order, orders→customer, customer→(customer, cutoff)). Since single-reference CTEs are inlined, readability costs no performance; add `MATERIALIZED` only to stop the planner pushing a filter into an expensive CTE or to compute something once that is referenced several times.
- **Materialised view vs table.** An MV stores the query and its result; `REFRESH ... CONCURRENTLY` lets readers continue during refresh but recomputes everything and needs a unique index. That is ideal for a learner's daily/weekly snapshot. For growing multi-cutoff training sets, an append-only table partitioned (or at least keyed) by `cutoff_at` is better: new cutoffs are inserted, old cutoffs never change (they are history), which is exactly dbt `delete+insert` keyed on `cutoff_at` or `microbatch` with `event_time = cutoff_at`.
- **Reproducibility rules.** (1) Parameterise the cutoff list instead of using `now()`. (2) Give every row a deterministic tiebreak (`ORDER BY ts, id`). (3) Version the feature SQL in git; store a `feature_version` column. (4) `setseed` only matters for sampled spines. (5) Test: uniqueness of `(entity, cutoff)`; row count = spine count; `max(source_ts) < cutoff` per row; LATERAL-vs-join agreement; distributions per cutoff.
- **Indexes.** Composite B-tree `(entity_id, event_ts)` on every event table that is filtered "this entity, before this time" (it made the LATERAL plan an index-only scan locally); GiST on `tstzrange` validity columns; unique index on the feature table key. Include frequently aggregated columns (`INCLUDE (amount)`) if index-only scans matter.
- **Incremental caveats.** Late-arriving data changes *historic* features (a payment captured late belongs to an old cutoff only if its known-at time is before that cutoff — by definition it is not, so strict known-at filtering makes historic cutoffs immutable; this is a strong argument for filtering on availability time). pg_ivm supports a restricted SQL subset (not verified in detail here) and immediate maintenance adds write overhead on base tables.

#### Minimal working SQL: materialised feature table with concurrent refresh (tested)
```sql
SET search_path = fe;
DROP MATERIALIZED VIEW IF EXISTS mv_customer_features;
CREATE MATERIALIZED VIEW mv_customer_features AS
SELECT s.customer_id, s.cutoff_at,
       count(o.order_id) AS n_orders_365d,
       max(o.ordered_at) AS last_order_at,
       'v1'::text        AS feature_version
FROM spine s
LEFT JOIN orders o ON o.customer_id = s.customer_id
                  AND o.ordered_at <  s.cutoff_at
                  AND o.ordered_at >= s.cutoff_at - interval '365 days'
GROUP BY s.customer_id, s.cutoff_at
WITH DATA;
CREATE UNIQUE INDEX ON mv_customer_features (customer_id, cutoff_at);   -- required for CONCURRENTLY
REFRESH MATERIALIZED VIEW CONCURRENTLY mv_customer_features;
-- leakage test: no feature may be timestamped at/after its cutoff (returns 0)
SELECT count(*) AS leaky_rows FROM mv_customer_features WHERE last_order_at >= cutoff_at;
```

#### dbt model sketch (not executed; config keys per dbt docs cited above)
```jinja
-- models/features/customer_features_monthly.sql
{{ config(
    materialized = 'incremental',
    incremental_strategy = 'delete+insert',
    unique_key = ['customer_id', 'cutoff_at']
) }}
with spine as (
    select customer_id, cutoff_at from {{ ref('spine_monthly') }}
    {% if is_incremental() %}
      where cutoff_at > (select max(cutoff_at) from {{ this }})   -- only new cutoffs; old ones are immutable history
    {% endif %}
)
select s.customer_id, s.cutoff_at,
       count(o.order_id) as n_orders_365d,
       max(o.ordered_at) as last_order_at
from spine s
left join {{ ref('stg_orders') }} o
  on o.customer_id = s.customer_id
 and o.ordered_at <  s.cutoff_at
 and o.ordered_at >= s.cutoff_at - interval '365 days'
group by 1, 2
```

### Gaps
- I did not test dbt or pg_ivm locally (no network access to their docs pages beyond search extracts; no dbt project here). pg_ivm's supported-query restrictions and PostgreSQL 19 support were not confirmed (README extract lists 13–18).
- `REFRESH MATERIALIZED VIEW CONCURRENTLY`'s exact locking behaviour was not quoted from the manual (blocked); only its successful execution and the unique-index requirement in practice were verified.

## 5. Date/time decomposition (cyclical sin/cos, holidays, time zones and timestamptz, elapsed time)

### Takeaway
Decompose timestamps **in the entity's local time zone** (`ts AT TIME ZONE 'Europe/London'`), not UTC: hour, ISO day of week, weekend, day of year and month change with the zone and with daylight saving. Encode cyclical fields as a (sin, cos) pair for linear/distance/neural models (trees can use raw integers), join a holiday calendar table generated in Python, and express durations as elapsed days via `extract(epoch FROM a - b) / 86400`.

### Cited Findings
- In PostgreSQL 16, `extract(... FROM timestamptz)` returns `numeric` (`pg_typeof` → `numeric`) — [LT]
- With the session in UTC: 30 Mar 2025 01:30 UTC is 02:30 London wall-clock (the BST change), so local hour = 2 while 00:30 UTC maps to local hour 0; 1 Jul 2025 23:30 UTC is 2 Jul 00:30 in London, so ISO day-of-week is **3 (Wednesday) locally but Tuesday in UTC** — [LT]
- Three-argument `date_trunc('day', ts, 'Europe/London')` returns the start of the *local* day as a timestamptz (2025-07-01 23:00+00 for the 1 Jul 23:30 UTC example) — [LT]
- Hour encoding check: hour 0 → (sin 0.000, cos 1.000); hour 2 → (0.500, 0.866) — [LT]
- A holiday calendar table joined by date gives `is_holiday` and `days_to_next_holiday` (e.g. 22 Dec 2025 → 3 days to Christmas; 27 Dec → 5 days to 1 Jan) — [LT]
- The Python `holidays` package (latest 0.110, released 1 Dec 2026, Python ≥3.11) can generate country/subdivision holiday calendars to load into such a table; Featuretools also depends on it (`holidays>=0.17`) — [PyPI: holidays](https://pypi.org/project/holidays/); [PyPI: featuretools](https://pypi.org/project/featuretools/)

### Inferences
- **Why sin/cos.** Hour 23 and hour 0 are one hour apart, but as integers they are 23 apart; a linear model or a k-NN distance treats them as opposites. Mapping hour h to the point (sin 2πh/24, cos 2πh/24) on a circle makes distances respect the wrap-around. You need **both** coordinates: sine alone maps two different hours to the same value (e.g. hours 3 and 9 both give 0.707). Use period 24 for hour, 7 for ISO weekday (after subtracting 1), 12 for month, 365.25 for day of year. Trees split on thresholds and gain little from sin/cos; for them raw integers or one-hot are fine.
- **Why time zones matter.** `timestamptz` stores an absolute instant (displayed in the session's zone); behaviour is driven by local wall-clock time. A shopper ordering at 23:30 London time on a Tuesday in winter is at 23:30 UTC, but in summer the same instant is 00:30 Wednesday locally. Store a zone per customer (or per order location) and decompose via `AT TIME ZONE customer_tz`. DST produces 23- and 25-hour days, so "day" aggregates computed by casting UTC timestamps to `date` will be misaligned for local-day features.
- **Holidays.** Join a `(country, holiday_date)` table; useful features are is_holiday, days_to_next / days_since_last holiday, and "holiday week" flags. In forecasting, holiday flags on the *target* day are known in advance (future-known covariates), so they are leak-free even beyond the horizon — unlike lagged sales.
- **Elapsed time.** `age()` returns a calendar interval (months/days) that is awkward for models; `extract(epoch FROM a - b)/86400` gives continuous days. Elapsed features (tenure, days since last order, days since signup at first order) are usually stronger than absolute dates, which do not generalise to future periods: a raw "year" or "date" feature lets the model memorise a period it will never see again.
- **Leakage.** Calendar features of the *cutoff* or of past events are safe; features such as "number of days until the customer's next order" are labels, not features.

#### Minimal working SQL: local-time decomposition, cyclical encoding, holidays (tested)
```sql
SET search_path = fe;
SELECT ts,
       ts AT TIME ZONE 'Europe/London'                                                AS london_wall_clock,
       extract(isodow FROM ts AT TIME ZONE 'Europe/London')                           AS iso_dow,
       extract(hour   FROM ts AT TIME ZONE 'Europe/London')                           AS local_hour,
       round(sin(2*pi()*extract(hour FROM ts AT TIME ZONE 'Europe/London')/24)::numeric, 3) AS hour_sin,
       round(cos(2*pi()*extract(hour FROM ts AT TIME ZONE 'Europe/London')/24)::numeric, 3) AS hour_cos,
       round(sin(2*pi()*(extract(isodow FROM ts AT TIME ZONE 'Europe/London') - 1)/7)::numeric, 3) AS dow_sin,
       round(cos(2*pi()*(extract(isodow FROM ts AT TIME ZONE 'Europe/London') - 1)/7)::numeric, 3) AS dow_cos,
       round(sin(2*pi()*(extract(doy FROM ts AT TIME ZONE 'Europe/London') - 1)/365.25)::numeric, 3) AS doy_sin,
       date_trunc('day', ts, 'Europe/London')                                         AS local_day_start,
       (extract(isodow FROM ts AT TIME ZONE 'Europe/London') >= 6)::int               AS is_weekend
FROM (VALUES (timestamptz '2025-03-30 00:30+00'), (timestamptz '2025-03-30 01:30+00'),
             (timestamptz '2025-07-01 23:30+00')) t(ts);

DROP TABLE IF EXISTS holidays;
CREATE TABLE holidays (country text, holiday_date date, name text, PRIMARY KEY (country, holiday_date));
INSERT INTO holidays VALUES ('GB','2025-12-25','Christmas Day'), ('GB','2025-12-26','Boxing Day'),
                            ('GB','2026-01-01','New Year''s Day');   -- in practice: load from Python `holidays`
SELECT d::date,
       EXISTS (SELECT 1 FROM holidays h WHERE h.country = 'GB' AND h.holiday_date = d::date)::int AS is_holiday,
       (SELECT min(h.holiday_date) FROM holidays h
         WHERE h.country = 'GB' AND h.holiday_date >= d::date) - d::date                          AS days_to_next_holiday
FROM generate_series(date '2025-12-22', date '2025-12-27', interval '1 day') d;
```

### Gaps
- The PostgreSQL version that introduced three-argument `date_trunc` and the change of `extract` to return `numeric` were not verified from the manual (blocked); both behaviours were verified on 16.15.
- No empirical source comparing sin/cos vs one-hot vs raw encodings for tree models was retrieved; the guidance is first-principles reasoning.

## 6. Quick-win text and geo features doable in SQL

### Takeaway
Before reaching for NLP or GIS libraries, PostgreSQL can produce strong, cheap features: text length, token counts, punctuation counts, keyword/regex flags and "has text at all" indicators; and great-circle distances via a haversine expression or the bundled `earthdistance` extension (PostGIS for anything beyond point-to-point distance). Missingness of free text is often as predictive as its content.

### Cited Findings
- On the toy reviews, `char_length`, `cardinality(regexp_split_to_array(btrim(t), '\s+'))`, a word-boundary regex flag `t ~* '\m(refund|terrible|late|damaged)\M'`, and `char_length(t) - char_length(replace(t, '!', ''))` gave, e.g., "terrible service, want refund" → 29 chars, 4 tokens, negative-keyword 1, 0 exclamations; "love it! will buy again" → 23, 5, 0, 1; NULL review → all NULL plus `no_review` = 1 — [LT]
- London → Paris great-circle distance: haversine with mean Earth radius 6,371.0088 km = **343.6 km**; `earthdistance`'s `earth_distance(ll_to_earth(...), ll_to_earth(...))` = **343.9 km**; the `point <@> point` operator (statute miles, × 1.609344) = **343.6 km**. Note that `point(lon, lat)` takes longitude first — [LT]
- `earthdistance`'s `earth()` function returned 6,378,168 (metres) on the test server — [LT]
- The `cube` and `earthdistance` extensions ship with the standard PostgreSQL 16 contrib packages (installed with `CREATE EXTENSION`); PostGIS was not available on the test server — [LT]

### Inferences
- **Why length/token counts work.** Effort and emotion leak into form: long reviews, exclamation marks and all-caps correlate with extreme satisfaction or complaints. Token counts normalise for verbosity when combined with keyword counts (keyword rate = hits ÷ tokens).
- **Keyword flags** encode domain knowledge cheaply ("refund", "cancel", "broken"). Use `\m ... \M` word boundaries so "late" does not match "chocolate"; use `~*` for case-insensitivity. Aggregate per entity at the cutoff: share of reviews with negative keywords, days since last negative review. Beware **leakage via text written after the outcome** — e.g. a complaint mentioning "refund" may be written because the order was already returned (the label). Filter by the text's own creation time, not the order time.
- **Missingness flags.** Whether a customer bothers to write a review is a behavioural signal; keep `review_text IS NULL` as its own feature rather than imputing an empty string.
- **Geo.** Distance between customer home and delivery point, or customer and nearest store/warehouse, captures convenience, delivery cost and fraud risk (shipping far from billing). Haversine assumes a sphere (error up to roughly 0.5% versus the ellipsoid — inference from spherical vs ellipsoidal geometry, not measured here), which is irrelevant for features. The 0.3 km gap between methods is explained by the radius: `earth()` returned 6,378,168 m (close to the equatorial radius) versus the 6,371,008.8 m mean radius used in the haversine expression; 343.6 × 6378.168/6371.009 ≈ 344.0 km. Choose one method and use it consistently. PostGIS (`geography` type, `ST_Distance`, `ST_DWithin`, spatial indexes) is the next step for "number of stores within 5 km" style counts; for k-nearest-neighbour lookups at scale it is far faster than computing haversine over a cross join.
- **When these fail.** Regex keyword lists are brittle and language-specific; token counts on languages without spaces are meaningless; distance features computed from *current* addresses leak if customers move (use the address valid at the cutoff — the SCD pattern from section 3).

#### Minimal working SQL: text quick wins (tested)
```sql
SET search_path = fe;
SELECT review_text,
       char_length(review_text)                                                 AS n_chars,
       cardinality(regexp_split_to_array(btrim(review_text), '\s+'))            AS n_tokens,
       (review_text ~* '\m(refund|terrible|late|damaged)\M')::int               AS neg_keyword,
       char_length(review_text) - char_length(replace(review_text, '!', ''))    AS n_exclaim,
       (review_text IS NULL)::int                                               AS no_review
FROM (SELECT DISTINCT review_text FROM orders) r
ORDER BY 1 NULLS FIRST;
```

#### Minimal working SQL: distances (tested; PostGIS line not executed)
```sql
CREATE EXTENSION IF NOT EXISTS cube;
CREATE EXTENSION IF NOT EXISTS earthdistance;
WITH pts AS (SELECT 51.5074::float8 AS lat1, -0.1278::float8 AS lon1,      -- London
                    48.8566::float8 AS lat2,  2.3522::float8 AS lon2)      -- Paris
SELECT round((2 * 6371.0088 * asin(sqrt(
          power(sin(radians(lat2 - lat1) / 2), 2) +
          cos(radians(lat1)) * cos(radians(lat2)) * power(sin(radians(lon2 - lon1) / 2), 2))))::numeric, 1) AS haversine_km,
       round((earth_distance(ll_to_earth(lat1, lon1), ll_to_earth(lat2, lon2)) / 1000)::numeric, 1)         AS earthdistance_km,
       round(((point(lon1, lat1) <@> point(lon2, lat2)) * 1.609344)::numeric, 1)                           AS point_operator_km,
       round(earth()::numeric, 0)                                                                          AS earthdistance_radius_m
FROM pts;
-- PostGIS equivalent (not executed; PostGIS not installed on the test server):
--   SELECT ST_Distance(ST_MakePoint(lon1, lat1)::geography, ST_MakePoint(lon2, lat2)::geography) / 1000 FROM pts;
```

#### Minimal working SQL: entity-level text/geo aggregates at a cutoff (tested)
```sql
SET search_path = fe;
WITH params AS (SELECT timestamptz '2025-06-01 00:00+00' AS cutoff)
SELECT o.customer_id,
       avg((o.review_text IS NOT NULL)::int)                                         AS review_rate,
       avg((o.review_text ~* '\m(refund|terrible|late|damaged)\M')::int)             AS neg_review_share,   -- NULL reviews ignored by avg
       round(avg(2 * 6371.0088 * asin(sqrt(
             power(sin(radians(o.ship_lat - c.lat) / 2), 2) +
             cos(radians(c.lat)) * cos(radians(o.ship_lat)) *
             power(sin(radians(o.ship_lon - c.lon) / 2), 2))))::numeric, 1)          AS mean_ship_distance_km
FROM orders o JOIN customers c USING (customer_id) CROSS JOIN params p
WHERE o.ordered_at < p.cutoff          -- NB: in real data use the review's own created-at time
GROUP BY o.customer_id
ORDER BY o.customer_id LIMIT 5;
```

### Gaps
- PostGIS functions were not executed (not installed); the PostGIS line is untested and no PostGIS documentation was retrieved in this session.
- `earthdistance`'s default radius was measured locally (`earth()` = 6,378,168 m) but the documentation describing it, and whether it can be overridden, was not retrieved.
- No source was retrieved quantifying how much text-length or keyword features add to tabular models; the value is argued from first principles.
