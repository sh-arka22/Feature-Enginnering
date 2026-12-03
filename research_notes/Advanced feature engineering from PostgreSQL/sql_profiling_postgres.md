# SQL-first dataset understanding and profiling in PostgreSQL (15–19), and moving data into Python

> Research notes, 3 December 2026. British English.
>
> **How these notes were produced.** `www.postgresql.org`, `docs.pola.rs` and other documentation hosts could not be fetched from this session (DNS blocked by the session's network allow-list), so the web evidence comes from search-engine summaries of those pages, linked inline. To make up for that, **every SQL snippet below was run** against a throwaway PostgreSQL **16.15** cluster loaded with a synthetic e-commerce dataset (customers 20k, orders 200k, events 300k, churn labels 75k, plus a 2M-row table for transfer benchmarks). Python transfer paths were run with the latest PyPI releases as of 3 Dec 2026. Results from these local runs are labelled **[local test]**. They are not web sources, and they come from one machine (4 vCPU, localhost, one run per method), so read them as indications of order of magnitude, not as benchmarks.
>
> **Version currency flag.** PostgreSQL **19 was released on 19 November 2026** ([PostgreSQL news](https://postgresql.org/about/news/postgresql-19-released-3449); [Phoronix](https://phoronix.com/news/PostgreSQL-19-Released)). The brief targets 15–18. Everything below runs on 15–19 unless a minimum version is stated. Search snippets of postgresql.org still showed "Current (18)" banners, which are probably stale caches. PostgreSQL 14 reaches end of life in November 2026 under the project's five-year policy (general knowledge, not re-verified here).

---

## 1. Inventorying schemas, tables, columns, row counts, sizes and planner statistics (pg_catalog, information_schema, pg_class.reltuples, pg_stats)

### Takeaway
Start with the catalogue, not the data. `pg_class.reltuples` and `pg_total_relation_size()` give sizes and approximate row counts for free. `pg_stats` gives per-column null fraction, cardinality, top values, histograms and physical-order correlation, also for free. All of these are **estimates from the last ANALYZE sample**, so check freshness (`pg_stat_user_tables.last_analyze`, `n_mod_since_analyze`) before trusting them, and confirm anything that matters with an exact query.

### Cited Findings
- `pg_stats.null_frac` is "the fraction of column entries that are null" — [PostgreSQL 19 docs, pg_stats](https://www.postgresql.org/docs/19/view-pg-stats.html).
- `n_distinct`: if greater than zero, it is the estimated number of distinct values. If less than zero, it is **the negative of the number of distinct values divided by the number of rows**. It is null when the type has no `<` operator or when `most_common_vals` covers the whole population — [PostgreSQL 18 docs, pg_stats](https://www.postgresql.org/docs/18/view-pg-stats.html).
- The negative form is used when the number of distinct values is expected to **grow with the number of rows**. A unique column has `n_distinct = -1` — [Apache HAWQ pg_stats docs (a PostgreSQL derivative, useful for intuition, not authoritative)](https://hawq.apache.org/docs/userguide/2.1.0.0-incubating/reference/catalog/pg_stats.html).
- `correlation` ranges from −1 to +1 and measures how well the physical row order matches the logical sort order of the column. Values near ±1 make index range scans cheaper. It is null when the type has no `<` operator — [PostgreSQL 18 docs, pg_stats](https://www.postgresql.org/docs/18/view-pg-stats.html).
- `pg_class.reltuples` is **−1 when a table has never been vacuumed or analysed** (row count unknown). `reltuples` and `relpages` are not updated on the fly, so they are usually somewhat out of date — [PostgreSQL docs, pg_class](https://postgresql.org/docs/current/catalog-pg-class.html).
- The −1 convention was introduced in **PostgreSQL 14**. Before that, 0 was ambiguous between "never analysed" and "analysed and empty" — [pgsql-committers: "Redefine pg_class.reltuples to be -1 before the first VACUUM or ANALYZE"](https://postgresql.org/message-id/E1kCQ5k-0006BR-56%40gemulon.postgresql.org).
- **PostgreSQL 18: `pg_upgrade` now keeps optimizer statistics.** Before 18, statistics were lost on a major upgrade until ANALYZE ran again. You can opt out with `--no-statistics` — [PostgreSQL 18 release notes](https://www.postgresql.org/docs/current/release-18.html); [PostgreSQL 18 announcement](https://postgresql.org/about/news/postgresql-18-released-3142/); [Postgres Pro on Habr](https://habr.com/en/companies/postgrespro/articles/950356/).
- [local test] `pg_stats.n_distinct` for `orders.customer_id` was **18,120**, while the exact `count(DISTINCT)` was **19,993**: about a 9% underestimate on a skewed foreign key. Unique columns showed `n_distinct = -1` as expected. `customers.customer_id` (inserted in order) showed `correlation = 1.000`. Columns filled at random showed values near 0.

### Inferences
- **Why the statistics are cheap.** ANALYZE reads a random sample and stores summaries, so reading `pg_stats` costs nothing at query time. The trade-off is that they are approximate. I recall that ANALYZE samples about `300 × default_statistics_target` rows (30,000 by default), but this was not re-verified here. Rare categories and long tails are therefore under-represented, and `n_distinct` tends to be underestimated for skewed columns, as the local test showed.
- **When it fails.** Tables loaded in bulk and never analysed show `reltuples = -1` and have no `pg_stats` rows. Tables changed heavily since the last ANALYZE have stale statistics. Ask the owner to run `ANALYZE schema.table`, or ask for permission to run it yourself. ANALYZE writes catalogue statistics, so it is not strictly "read-only".
- **Feature-engineering reading of pg_stats.**
  - `null_frac` > 0 → you need an imputation strategy and possibly a missing-indicator feature.
  - `n_distinct = -1` (or close to −1) → an identifier, not a feature. Do not one-hot encode it.
  - Small positive `n_distinct` → a low-cardinality categorical.
  - `most_common_freqs[1]` very high → near-constant column, a candidate to drop.
  - `correlation` near ±1 on a timestamp → the table is stored roughly in time order. This matters for TABLESAMPLE SYSTEM bias (see section 5).
- **Leakage caveat.** `pg_stats` describes the *whole* table, future rows included. That is fine for understanding the data. Any statistic you later use **as a feature or for preprocessing** (means for imputation, category frequencies, target rates) must be recomputed on the training window only.

#### Tested snippet — table inventory with freshness (PG ≥ 10; `reltuples = -1` semantics PG ≥ 14)
```sql
SELECT n.nspname AS schema, c.relname AS table_name,
       c.reltuples::bigint AS est_rows,                  -- -1 = never analysed (PG14+)
       pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size,  -- heap+indexes+TOAST
       pg_size_pretty(pg_relation_size(c.oid))       AS heap_size,
       s.last_analyze, s.last_autoanalyze, s.n_live_tup, s.n_mod_since_analyze
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
LEFT JOIN pg_stat_user_tables s ON s.relid = c.oid
WHERE c.relkind IN ('r','p')                              -- ordinary + partitioned tables
  AND n.nspname NOT IN ('pg_catalog','information_schema')
  AND n.nspname NOT LIKE 'pg_toast%'
ORDER BY pg_total_relation_size(c.oid) DESC;
```

#### Tested snippet — column inventory (portable SQL standard)
```sql
SELECT table_schema, table_name, ordinal_position, column_name, data_type, is_nullable, column_default
FROM information_schema.columns
WHERE table_schema = 'shop'
ORDER BY table_name, ordinal_position;
```

#### Tested snippet — read pg_stats as a free first-pass profile
```sql
SELECT s.tablename, s.attname, s.null_frac, s.n_distinct,
       CASE WHEN s.n_distinct < 0 THEN round((-s.n_distinct * c.reltuples)::numeric)
            ELSE s.n_distinct END                         AS est_distinct,
       s.avg_width, round(s.correlation::numeric, 3)      AS correlation,
       (s.most_common_vals::text::text[])[1:3]            AS top3_vals,   -- anyarray -> text[]
       s.most_common_freqs[1:3]                           AS top3_freqs
FROM pg_stats s
JOIN pg_namespace n ON n.nspname = s.schemaname
JOIN pg_class c ON c.relname = s.tablename AND c.relnamespace = n.oid
WHERE s.schemaname = 'shop'
ORDER BY s.tablename, s.attname;
```

### Gaps
- I could not fetch the official pg_stats page to quote its exact wording on access rules. My understanding is that `pg_stats` shows rows only for columns the current user can read (the underlying `pg_statistic` is superuser-only), but this was not re-verified here.
- I did not verify the ANALYZE sample-size formula (`300 × default_statistics_target`) from a source in this session.
- I found no source listing PostgreSQL 19-specific changes to `pg_stats`.

---

## 2. Per-column profiling SQL (nulls, distincts, percentiles, mode, moments, histograms, top-k, strings, dates, duplicates) and generating it for every column

### Takeaway
One aggregate pass per table answers most profiling questions. Use `count(*) - count(col)` for nulls, `count(DISTINCT)`, `min`/`max`, `percentile_cont`/`percentile_disc` and `mode() WITHIN GROUP`, `stddev`, and moment-based skewness and kurtosis. Then use `width_bucket` for histograms, `GROUP BY … ORDER BY count DESC` for top-k, regex and `btrim` checks for strings, and `generate_series` anti-joins for date gaps. To run this over every column, generate it from `pg_attribute` with `format('%I')` inside a PL/pgSQL function, which quotes identifiers safely.

### Cited Findings
- `percentile_disc` returns a value that **actually exists** in the input set, the one closest to the requested percentile. `percentile_cont` **interpolates** between values, so it may return a value not present in the data. Both are ordered-set aggregates written with `WITHIN GROUP (ORDER BY …)` — [TigerData/Timescale guide](https://www.tigerdata.com/learn/understanding-percentile_cont-and-percentile_disc); [YugabyteDB YSQL docs (PostgreSQL-compatible)](https://docs.yugabyte.com/stable/api/ysql/exprs/aggregate_functions/function-syntax-semantics/mode-percentile-disc-percentile-cont/).
- `mode()` returns the most frequent value. It is a PostgreSQL extension and not in the SQL standard. It was added alongside ordered-set aggregate support — [PostgreSQL commit adding ordered-set aggregates (mirror)](https://gitlab.db.in.tum.de/JakobHuber/postgres-lambda-diff/-/commit/8d65da1f01c6a4c84fe9c59aeb6b7e3adf870145). Hologres documents ties as resolved by "first" value, but Hologres is only PostgreSQL-compatible, so do not rely on tie-breaking — [Alibaba Hologres docs](https://www.alibabacloud.com/help/en/hologres/developer-reference/ordered-set-aggregate-functions).
- **PostgreSQL 16 added `any_value()`** (SQL:2023). It returns an arbitrary non-null value per group, which is handy for carrying a descriptive column through `GROUP BY` — [EDB: Guide to ANY_VALUE() in PostgreSQL 16](https://www.enterprisedb.com/blog/guide-any-value-functionality-postgresql-16); [commitfest 4038](https://commitfest.postgresql.org/41/4038). Its result order is **not guaranteed**, even with `ORDER BY` inside the call — [Tom Lane, pgsql-general, June 2024](https://postgresql.org/message-id/1337453.1719335325%40sss.pgh.pa.us).
- [local test] For a right-skewed `amount` column (generated as exp(U(1,5))), one pass returned mean 36.52, sd 37.80, p1/p25/p50/p75/p99 = 2.83/7.45/20.25/54.73/142.52, **skewness 1.267** and **excess kurtosis 0.564**. A 10-bucket `width_bucket` histogram showed 46% of rows in the first bucket.
- [local test] The string check found 1,016 e-mails with leading or trailing whitespace and upper case. A naive `min(email)` returned `'  user10010@Example.com '`, which shows how whitespace distorts ordering. The `generate_series` gap query found the one deliberately deleted day (2023-06-15). The duplicate query found the 500 injected duplicate rows.
- [local test] The PL/pgSQL `profile_table(regclass)` function below returned rows, nulls, null %, distinct count, min and max for every column of a table in one call. It skips min, max and distinct for types without a default btree operator class.

### Inferences
- **Why moments in SQL.** PostgreSQL has `avg`, `stddev_pop`/`stddev_samp` and `var_*`, but, as far as I know, no built-in skewness or kurtosis aggregate (not verified against the function list this session). Standardise once with a CTE, then average z³ and z⁴. Population skewness g1 = mean(z³). A sample-adjusted version is G1 = g1·√(n(n−1))/(n−2). Excess kurtosis = mean(z⁴) − 3. These are standard definitions.
  - Intuition: skewness says which tail is longer. Above 1, consider a log or Box-Cox transform for linear models. Kurtosis says how heavy the tails are, so high values point to outliers. Prefer robust scaling or winsorising.
- **`percentile_cont` vs `percentile_disc`.** Use `percentile_disc` when the output must be a real value: an integer count, or a date you will join on. Use `percentile_cont` for continuous summaries.
- **Cost.** Both percentile functions and `count(DISTINCT)` **sort the whole group in memory or spill it to disc**, which is expensive on 100M+ row tables. Run them on a `TABLESAMPLE` (section 5) or on a materialised subset first.
- **`width_bucket` intuition.** Equal-width bins show shape, but they hide the tail when data is skewed: almost everything lands in bucket 1. For skewed data, bin on `ln(x)` or use quantile edges from `percentile_cont(ARRAY[...])`. `width_bucket(x, lo, hi, n)` returns 0 or n+1 for values outside the range, which is why the snippet uses `hi + ε`.
- **String checks that matter for features.** Leading or trailing whitespace and case variants inflate cardinality. Empty strings `''` versus `NULL` need one canonical "missing". Regex checks find malformed values. Compare `count(DISTINCT raw)` against `count(DISTINCT lower(btrim(raw)))` to measure how much normalisation will collapse.
- **Leakage and when it fails.** Profiling the full table is fine for *understanding*. Never take preprocessing constants (medians, bin edges, top-k lists for "other" bucketing) from rows outside the training window. Store them and re-apply them.

#### Tested snippet — one-pass numeric profile with skewness and kurtosis (ordered-set aggregates PG ≥ 9.4; `FILTER` PG ≥ 9.4)
```sql
WITH m AS (
  SELECT count(*) AS n_rows, count(amount) AS n,
         avg(amount)::float8 AS mu, stddev_pop(amount)::float8 AS sd
  FROM shop.orders
)
SELECT m.n_rows, m.n, m.n_rows - m.n AS n_null,
       round(m.mu::numeric, 2) AS mean, round(m.sd::numeric, 2) AS sd,
       min(o.amount), max(o.amount),
       percentile_cont(ARRAY[0.01,0.25,0.5,0.75,0.99]) WITHIN GROUP (ORDER BY o.amount) AS pcts,
       mode() WITHIN GROUP (ORDER BY o.amount) AS mode_val,
       round(avg(power((o.amount - m.mu) / m.sd, 3))::numeric, 3)     AS skewness,        -- g1
       round((avg(power((o.amount - m.mu) / m.sd, 4)) - 3)::numeric, 3) AS excess_kurtosis -- g2
FROM shop.orders o CROSS JOIN m
GROUP BY m.n_rows, m.n, m.mu, m.sd;
```

#### Tested snippet — equal-width histogram with an ASCII bar
```sql
WITH b AS (SELECT min(amount) lo, max(amount) hi FROM shop.orders)
SELECT width_bucket(amount, b.lo, b.hi + 0.01, 10) AS bucket,
       min(amount) AS from_val, max(amount) AS to_val, count(*) AS n,
       repeat('#', (100.0 * count(*) / sum(count(*)) OVER ())::int) AS bar
FROM shop.orders, b
GROUP BY 1 ORDER BY 1;
```

#### Tested snippet — top-k with NULL shown explicitly
```sql
SELECT coalesce(country, '<NULL>') AS country, count(*) AS n,
       round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
FROM shop.customers GROUP BY 1 ORDER BY n DESC LIMIT 20;
```

#### Tested snippet — string hygiene
```sql
SELECT count(*) FILTER (WHERE email <> btrim(email))  AS has_edge_whitespace,
       count(*) FILTER (WHERE email <> lower(email))  AS has_upper_case,
       count(*) FILTER (WHERE email !~ '^\s*[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}\s*$') AS bad_pattern,
       count(*) FILTER (WHERE email = '')             AS empty_string,
       min(length(email)) AS min_len, max(length(email)) AS max_len,
       count(DISTINCT email)               AS distinct_raw,
       count(DISTINCT lower(btrim(email))) AS distinct_normalised
FROM shop.customers;
```

#### Tested snippet — missing days in a time series (generate_series anti-join)
```sql
WITH days AS (
  SELECT generate_series(min(order_ts)::date, max(order_ts)::date, interval '1 day')::date AS d
  FROM shop.orders
), daily AS (
  SELECT order_ts::date AS d, count(*) AS n FROM shop.orders GROUP BY 1
)
SELECT days.d AS missing_day
FROM days LEFT JOIN daily USING (d)
WHERE daily.n IS NULL
ORDER BY 1;
```
Caveat: `order_ts::date` on a `timestamptz` uses the **session TimeZone**. Set `SET TIME ZONE 'UTC'` (or the business time zone) explicitly, or days will shift. [local test] showed the same `timestamptz` printed as `+00` in UTC and `+01` in Europe/London.

#### Tested snippet — exact duplicates ignoring the surrogate key
```sql
SELECT count(*) AS total_rows,
       count(*) - count(DISTINCT (customer_id, event_ts, event_type)) AS duplicate_rows
FROM shop.events;
-- and to inspect them:
SELECT customer_id, event_ts, event_type, count(*) AS copies
FROM shop.events GROUP BY 1,2,3 HAVING count(*) > 1 ORDER BY copies DESC LIMIT 20;
```

#### Tested snippet — dynamic per-column profiler (PL/pgSQL + `format('%I')`, PG ≥ 9.5 for `regclass` input convenience)
```sql
CREATE OR REPLACE FUNCTION public.profile_table(p_table regclass)
RETURNS TABLE (column_name text, data_type text, n_rows bigint, n_null bigint,
               null_pct numeric, n_distinct bigint, min_val text, max_val text)
LANGUAGE plpgsql STABLE AS $$
DECLARE col record;
BEGIN
  FOR col IN
    SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS typ,
           EXISTS (SELECT 1 FROM pg_opclass oc JOIN pg_am am ON am.oid = oc.opcmethod
                   WHERE am.amname = 'btree' AND oc.opcintype = a.atttypid AND oc.opcdefault) AS orderable
    FROM pg_attribute a
    WHERE a.attrelid = p_table AND a.attnum > 0 AND NOT a.attisdropped
    ORDER BY a.attnum
  LOOP
    RETURN QUERY EXECUTE format(
      'SELECT %1$L::text, %2$L::text, count(*), count(*) - count(%1$I),
              round(100.0 * (count(*) - count(%1$I)) / greatest(count(*), 1), 2),
              %3$s, %4$s, %5$s
       FROM %6$s',
      col.attname, col.typ,
      CASE WHEN col.orderable THEN format('count(DISTINCT %I)', col.attname) ELSE 'NULL::bigint' END,
      CASE WHEN col.orderable THEN format('min(%I)::text', col.attname)      ELSE 'NULL::text'   END,
      CASE WHEN col.orderable THEN format('max(%I)::text', col.attname)      ELSE 'NULL::text'   END,
      p_table);
  END LOOP;
END $$;

SELECT * FROM public.profile_table('shop.customers');
```
Notes:
- `%I` quotes identifiers, `%L` quotes literals, and `%s` inserts trusted SQL fragments. A `regclass` argument prints schema-qualified and quoted, which prevents SQL injection through table names.
- This makes one full scan per column. On wide or large tables, (a) combine columns into a single SELECT, (b) point it at a sampled copy (`CREATE TEMP TABLE s AS SELECT * FROM t TABLESAMPLE SYSTEM (1)`), or (c) generate the SQL in Python and run it there.
- **Creating a function needs `CREATE` privilege on a schema.** On a read-only role, generate the SQL text instead (psql `\gexec`, or Python string building with `psycopg.sql.Identifier`).

### Gaps
- I could not fetch the official aggregate-functions page to confirm the minimum versions for ordered-set aggregates and `FILTER` (9.4 from general knowledge) or to confirm that no skewness or kurtosis aggregate exists.
- I found no authoritative PostgreSQL statement on how `mode()` breaks ties.

---

## 3. Relationship discovery: declared foreign keys, inferring undeclared join keys, join cardinality, orphans and table grain

### Takeaway
Read declared foreign keys from `pg_constraint`, unnesting `conkey`/`confkey` so multi-column keys work. Treat the result as incomplete, because many production schemas leave keys undeclared. Then *propose* candidate joins by name and type and *verify* them with data: orphan rate, maximum rows per key on each side (1:1, 1:N or N:M), and a grain test (`count(*) = count(DISTINCT key-tuple)`). The grain test is the most important habit in feature engineering. Joining at the wrong grain silently duplicates rows. In the local test, a naive join turned 75k label rows into 749k.

### Cited Findings
- [local test] The `pg_constraint` query below returned both declared FKs (`orders.customer_id → customers`, `churn_labels.customer_id → customers`). The name-and-type heuristic found the **undeclared** `events.customer_id → customers.customer_id` link. The verification query measured **7,288 orphan rows (2.43%)** in `events`.
- [local test] The cardinality check showed max 1 row per key in `customers` and max 268 (mean 9.99) in `orders`, so the relationship is 1:N. Joining `churn_labels` (grain: customer × month, 75,379 rows) to `orders` produced **748,858 rows**, a ~10× fan-out.
- I found no web source in this session that specifically documents FK discovery or join-key inference techniques. The catalogue columns used (`conrelid`, `confrelid`, `conkey`, `confkey`, `contype`) are standard `pg_constraint` columns, but I could not re-check them against the docs here.

### Inferences
- **Why the grain matters.** Every feature table must have exactly one row per *prediction unit*: customer, customer-month, order, and so on. Aggregating a 1:N child (orders) up to the parent grain *before* joining (`GROUP BY customer_id`) keeps the grain. Joining first and aggregating later double-counts whenever two children are joined at once (the N:M explosion).
- **Inferring undeclared keys.**
  1. Look for name matches against single-column PK or UNIQUE columns (`*_id`, `*_code`), with the same type.
  2. Check containment: the share of non-null child values found in the parent should be close to 100%.
  3. Check that the parent side is unique.
  4. Compare value ranges and `pg_stats.n_distinct`.
  Name heuristics fail on generic names (`id`, `code`, `type`) and on keys that are type-cast (`text` versus `int`). Containment fails when the parent table is a filtered extract.
- **Orphans.** Orphans are information. They may be deleted customers, late-arriving dimensions or test data. Choosing `INNER JOIN` versus `LEFT JOIN` changes the training population, so decide deliberately and keep an "unmatched" flag.
- **Time-validity leakage.** When joining slowly changing dimensions or snapshot tables, join on `valid_from <= cutoff < valid_to`, not on the latest row. Otherwise you leak future attributes into past training examples.

#### Tested snippet — declared foreign keys including composite keys (`unnest(a,b) WITH ORDINALITY` PG ≥ 9.4; `regnamespace` PG ≥ 9.5)
```sql
SELECT con.conname,
       con.conrelid::regclass  AS child_table,
       array_agg(ca.attname ORDER BY k.ord) AS child_cols,
       con.confrelid::regclass AS parent_table,
       array_agg(pa.attname ORDER BY k.ord) AS parent_cols
FROM pg_constraint con
CROSS JOIN LATERAL unnest(con.conkey, con.confkey) WITH ORDINALITY AS k(child_att, parent_att, ord)
JOIN pg_attribute ca ON ca.attrelid = con.conrelid  AND ca.attnum = k.child_att
JOIN pg_attribute pa ON pa.attrelid = con.confrelid AND pa.attnum = k.parent_att
WHERE con.contype = 'f' AND con.connamespace = 'shop'::regnamespace
GROUP BY con.oid, con.conname, con.conrelid, con.confrelid
ORDER BY con.conrelid::regclass::text;
```

#### Tested snippet — candidate undeclared join keys (same name and type as a single-column PK or UNIQUE key, no FK declared)
```sql
WITH cols AS (
  SELECT c.oid AS relid, c.relname, a.attname, a.atttypid
  FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
  WHERE c.relnamespace = 'shop'::regnamespace AND c.relkind = 'r'
    AND a.attnum > 0 AND NOT a.attisdropped
), pk AS (
  SELECT con.conrelid AS relid, a.attname
  FROM pg_constraint con
  JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = ANY (con.conkey)
  WHERE con.contype IN ('p','u') AND array_length(con.conkey, 1) = 1
)
SELECT child.relname AS child_table, child.attname AS child_col,
       parent.relname AS parent_table, parent.attname AS parent_key
FROM cols child
JOIN pk ON pk.attname = child.attname
JOIN cols parent ON parent.relid = pk.relid AND parent.attname = pk.attname
WHERE child.relid <> parent.relid
  AND child.atttypid = parent.atttypid
  AND NOT EXISTS (SELECT 1 FROM pg_constraint f
                  WHERE f.contype = 'f' AND f.conrelid = child.relid AND f.confrelid = parent.relid);
```

#### Tested snippet — verify a candidate key: orphan rate
```sql
SELECT count(*) AS child_rows,
       count(*) FILTER (WHERE e.customer_id IS NULL) AS null_keys,
       count(*) FILTER (WHERE e.customer_id IS NOT NULL AND c.customer_id IS NULL) AS orphan_rows,
       round(100.0 * count(*) FILTER (WHERE e.customer_id IS NOT NULL AND c.customer_id IS NULL)
             / count(*), 2) AS orphan_pct
FROM shop.events e
LEFT JOIN shop.customers c ON c.customer_id = e.customer_id;
```

#### Tested snippet — join cardinality and grain
```sql
-- rows per key on each side: max=1 both -> 1:1; 1 vs >1 -> 1:N; >1 both -> N:M (fan-out)
SELECT 'customers' AS side, max(n) AS max_rows_per_key, avg(n)::numeric(10,2) AS avg_rows_per_key
FROM (SELECT customer_id, count(*) n FROM shop.customers GROUP BY 1) a
UNION ALL
SELECT 'orders', max(n), avg(n)::numeric(10,2)
FROM (SELECT customer_id, count(*) n FROM shop.orders GROUP BY 1) b;

-- grain test for the label table
SELECT count(*) AS n_rows,
       count(DISTINCT (customer_id, snapshot_month)) AS n_distinct_grain,
       count(*) = count(DISTINCT (customer_id, snapshot_month)) AS grain_holds
FROM shop.churn_labels;
```

### Gaps
- No authoritative published method for automated join-key inference was found in this session. Academic "foreign-key discovery" work exists but was not researched. The heuristics above are practitioner inference, tested only on synthetic data.

---

## 4. Investigating a target variable in SQL (class balance, rate by segment, drift over time, candidate targets for classification, regression and time series)

### Takeaway
Before building any feature, use SQL to establish:
- the target's base rate (class balance),
- how it varies by segment, with confidence intervals so small segments do not mislead,
- how it moves over time (drift),
- for regression and time-series targets: how many zeros, how skewed, and whether the calendar has gaps.

Define every target relative to an explicit **cutoff time**, so features use only data before the cutoff and labels only data after it.

### Cited Findings
- [local test] Class balance was 13.16% positive (9,917 of 75,379). Churn by segment with 95% Wilson intervals: consumer 16.76% [16.42, 17.12], smb 10.05% [9.62, 10.50], enterprise 5.84% [5.46, 6.24]. Month-by-month churn rose from 12.04% (Jan 2024) to 14.09% (May 2024), drift that was built into the synthetic data and recovered by the query.
- [local test] A regression target, next-30-day spend after a 2024-06-01 cutoff, had a mean of 15.25, a **median of 0** and a **66.5% share of zeros**. That is a zero-inflated target, so plain MSE regression is a poor fit (see Inferences). The time-series query turned an order table with a missing day into a regular daily series with an explicit 0 on 2023-06-15.
- I did not find a web source in this session dedicated to target analysis in SQL. The statistics here (Wilson score interval, base rate, drift as change in rate) are standard, and the SQL is my own, tested locally.

### Inferences
- **Why intervals.** A segment with 30 rows and a 40% churn rate is noise. The Wilson interval shrinks small samples towards the middle and stays inside [0, 1], unlike the normal approximation. The same idea gives *smoothed target encoding*: blend the segment rate with the global rate in proportion to n.
- **Drift.** A rising base rate means your test period will have a different prior. Use time-based splits, calibrate probabilities on the most recent period, and track the rate per month as a monitoring metric.
- **Choosing the problem type from SQL.**
  - Binary or multi-class: a label column, or an event within a horizon (e.g., "no order in the next 60 days").
  - Regression: a future amount after a cutoff. Check the zero share and skew. A high zero share points to a two-part (hurdle) model or Tweedie loss. Heavy skew points to a log target.
  - Time series: aggregate to a regular grid with `generate_series` and zero-fill, but *only* where a missing period truly means zero. A missing period could also mean the system was down; check that.
- **Leakage traps visible in SQL.**
  - Label columns updated after the fact (`status = 'churned'` overwritten in place).
  - Features computed with `max(order_ts)` over all time.
  - Aggregates over the whole table used to build segment target rates.
  Always filter with `< cutoff` for features and `>= cutoff AND < cutoff + horizon` for labels.

#### Tested snippet — class balance
```sql
SELECT churned, count(*) AS n, round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
FROM shop.churn_labels GROUP BY churned ORDER BY churned;
```

#### Tested snippet — target rate by segment with 95% Wilson interval
```sql
SELECT c.segment, count(*) AS n,
       round(avg(l.churned::int), 4) AS rate,
       round(((avg(l.churned::int) + 1.96^2/(2*count(*))
              - 1.96*sqrt(avg(l.churned::int)*(1-avg(l.churned::int))/count(*) + 1.96^2/(4*count(*)^2)))
              / (1 + 1.96^2/count(*)))::numeric, 4) AS wilson_lo,
       round(((avg(l.churned::int) + 1.96^2/(2*count(*))
              + 1.96*sqrt(avg(l.churned::int)*(1-avg(l.churned::int))/count(*) + 1.96^2/(4*count(*)^2)))
              / (1 + 1.96^2/count(*)))::numeric, 4) AS wilson_hi
FROM shop.churn_labels l JOIN shop.customers c USING (customer_id)
GROUP BY c.segment ORDER BY rate DESC;
```

#### Tested snippet — target drift by month
```sql
SELECT snapshot_month, count(*) AS n, round(avg(churned::int), 4) AS rate,
       round(avg(churned::int) - lag(avg(churned::int)) OVER (ORDER BY snapshot_month), 4) AS delta_vs_prev
FROM shop.churn_labels GROUP BY snapshot_month ORDER BY snapshot_month;
```

#### Tested snippet — leakage-safe regression target at a cutoff
```sql
WITH cutoff AS (SELECT timestamptz '2024-06-01' AS t0)
SELECT count(*) AS customers, round(avg(future_spend), 2) AS mean_spend,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY future_spend) AS median_spend,
       round(avg((future_spend = 0)::int), 3) AS share_zero
FROM (
  SELECT c.customer_id,
         coalesce(sum(o.amount) FILTER (WHERE o.order_ts >= t0 AND o.order_ts < t0 + interval '30 days'), 0) AS future_spend
  FROM shop.customers c CROSS JOIN cutoff
  LEFT JOIN shop.orders o ON o.customer_id = c.customer_id
  WHERE c.signup_date < t0                     -- population known at the cutoff
  GROUP BY c.customer_id
) s;
```

#### Tested snippet — regular daily series with zero-filled gaps (time-series target)
```sql
SELECT d::date AS day, coalesce(sum(o.amount), 0) AS revenue
FROM generate_series(date '2023-06-01', date '2023-06-30', interval '1 day') d
LEFT JOIN shop.orders o ON o.order_ts >= d AND o.order_ts < d + interval '1 day'
GROUP BY d ORDER BY d;
```

### Gaps
- No web sources were gathered on target-definition practice. Those may come from the adjacent leakage and validation research streams.

---

## 5. Sampling: TABLESAMPLE SYSTEM vs BERNOULLI with REPEATABLE, the cost of ORDER BY random(), and stratified sampling with window functions

### Takeaway
- **`TABLESAMPLE SYSTEM (p)`** picks whole pages. It is extremely cheap, but rows come in clusters, so it is biased whenever the physical order correlates with anything (time, load batch).
- **`TABLESAMPLE BERNOULLI (p)`** decides row by row. It is statistically sound, but it still reads every page.
- **`ORDER BY random() LIMIT n`** reads and sorts the whole table.
- **`REPEATABLE (seed)`** makes TABLESAMPLE reproducible only while the table is unchanged.
- For ML, prefer **deterministic hash-based sampling at the entity level**. It is reproducible across runs and keeps all of an entity's rows together. Use `row_number() OVER (PARTITION BY stratum …)` for stratified samples.

### Cited Findings
- SYSTEM chooses **whole pages** with the given probability. BERNOULLI decides **row by row** — [PostgreSQL wiki: TABLESAMPLE Implementation](https://wiki.postgresql.org/wiki/TABLESAMPLE_Implementation). TABLESAMPLE arrived in PostgreSQL **9.5** — [EDB/2ndQuadrant: Tablesample in PostgreSQL 9.5](https://www.enterprisedb.com/blog/tablesample-postgresql-95).
- `REPEATABLE(seed)` gives identical samples only when the parameters and seed match **and the table has not changed**. Repeatability can break when the distribution of tuples across pages changes — [PostgreSQL docs: tablesample method](https://www.postgresql.org/docs/19/tablesample-method.html); [EDB: Tablesample and other methods for getting random tuples](https://www.enterprisedb.com/blog/tablesample-and-other-methods-getting-random-tuples).
- A pgsql-hackers thread argued that TABLESAMPLE results can differ even with REPEATABLE, for example when the planner's join strategy changes — [Tom Lane, pgsql-hackers 2015](https://www.postgresql.org/message-id/9871.1436716927@sss.pgh.pa.us). This is a 2015 discussion, so the behaviour may have been refined since.
- The contrib extension `tsm_system_rows` adds `TABLESAMPLE SYSTEM_ROWS(n)`, a sample bounded by row count — [PostgreSQL docs: tsm_system_rows](https://www.postgresql.org/docs/19/tsm-system-rows.html). It is fast but not truly random: the first row is random and the following rows are sequential, so do not use it for statistically accurate sampling — [Cybrosys comparison of tsm_system_rows / tsm_system_time](https://www.cybrosys.com/research-and-development/postgres/a-complete-comparison-of-tsmsystemrows-and-tsmsystemtime-in-postgresql). A suggested compromise is to take a `system_rows` sample first, then apply `ORDER BY random()` to that small set — [pgsql mailing list thread (attributed via search summary; I did not verify which message contains it)](https://www.postgresql.org/message-id/CAHeEsBfP2DL2B%2BVwDZSoxMjz7KPTD2oFg0RDE-SRJ%2BgRn4wzXA%40mail.gmail.com). Further practitioner write-ups: [Magnus Hagander: getting random rows faster](https://blog.hagander.net/getting-random-rows-faster-very-much-faster-249/); [Render: random samples of big tables](https://render.com/blog/postgresql-random-samples-big-tables).
- [local test, 300,500-row `events` table, 2,210 pages, all cached]:

  | Method | Pages read (shared hits) | Rows returned | Execution time |
  |---|---|---|---|
  | `ORDER BY random() LIMIT 3000` | 2,210 (Seq Scan of all 300,500 rows + top-N heapsort) | 3,000 | 70.9 ms |
  | `TABLESAMPLE BERNOULLI (1) REPEATABLE (42)` | 2,210 (every page) | 2,905 | 3.8 ms |
  | `TABLESAMPLE SYSTEM (1) REPEATABLE (42)` | **19** | 2,584 | **0.18 ms** |

  Running SYSTEM again with the same seed returned the same 2,584 rows. Neither method returns exactly 1%: the row count is itself random.
- [local test] The stratified query returned exactly 500 rows per class. The hash-based 10% entity sample returned 1,410 customers (≈10% of the 14,666 labelled customers) with all 7,321 of their rows.

### Inferences
- **Why SYSTEM is biased.** Rows on the same page were usually inserted together: same day, same batch, same tenant. Sampling 1% of pages is like surveying 1% of streets rather than 1% of people, so values are clustered. If `pg_stats.correlation` for a timestamp is near ±1, SYSTEM samples are clumps of contiguous time. Use SYSTEM only for quick looks (shapes, types, rough nulls). Use BERNOULLI or hash sampling for anything you will estimate from or train on.
- **Why `ORDER BY random()` is slow.** It must generate a random number for *every* row and sort (or top-N heapsort) them all. Cost grows with table size, whatever the LIMIT. The EXPLAIN output shows this.
- **Why hash sampling is best for ML.** `md5(entity_id)` assigns each entity a fixed pseudo-random bucket. That gives four benefits:
  1. Reproducible forever, even after the table changes.
  2. Entity-level, so the same customer never lands in both train and test, which avoids group leakage in panel data.
  3. Composable: buckets 0–9 can be the sample and buckets 90–99 a holdout.
  4. Indexable through an expression index if needed.
- **Stratification.** `row_number() OVER (PARTITION BY label ORDER BY md5(id))` gives a fixed n per class (useful for rare positives). Sampling a fixed fraction per stratum keeps the population proportions. If you down-sample negatives for training, remember to re-weight or recalibrate the predicted probabilities.
- **Time series.** Do not randomly sample rows of a series: it destroys autocorrelation and lag features. Sample whole series (entities) or contiguous windows instead.

#### Tested snippets (TABLESAMPLE PG ≥ 9.5)
```sql
-- quick look (cheap, clustered):
SELECT * FROM shop.events TABLESAMPLE SYSTEM (1) REPEATABLE (42);
-- statistically sound row sample (reads all pages):
SELECT * FROM shop.events TABLESAMPLE BERNOULLI (1) REPEATABLE (42);

-- compare costs yourself
EXPLAIN (ANALYZE, BUFFERS) SELECT * FROM shop.events ORDER BY random() LIMIT 3000;

-- stratified: fixed 500 per class, deterministic
SELECT * FROM (
  SELECT l.*, row_number() OVER (PARTITION BY churned
                                 ORDER BY md5(customer_id::text || snapshot_month::text)) AS rn
  FROM shop.churn_labels l
) s WHERE rn <= 500;

-- deterministic entity-level 10% sample (all rows of a sampled customer stay together)
SELECT *
FROM shop.churn_labels
WHERE ('x' || substr(md5(customer_id::text), 1, 8))::bit(32)::bigint % 100 < 10;
```
The `('x'||hex)::bit(32)::bigint` idiom turns the first 32 bits of the MD5 into a non-negative integer using only documented functions. The internal `hashtext()` also works, but it is undocumented and could change between versions.

### Gaps
- I could not fetch the SELECT reference page to quote the exact official wording on TABLESAMPLE. The findings rely on the wiki, the tablesample-method page summary and EDB.
- No source gave timings on a cold cache or on disc. The local test was fully cached, and SYSTEM's advantage would be larger on cold storage.

---

## 6. Safety and performance on someone's live database (read-only role, default_transaction_read_only, statement_timeout, EXPLAIN ANALYZE, avoiding full scans, materialised views and feature tables, indexes)

### Takeaway
Ask for (or create) a dedicated login role that:
- holds `pg_read_all_data` (PG ≥ 14) or explicit `SELECT` grants,
- has `default_transaction_read_only = on`, `statement_timeout`, `idle_in_transaction_session_timeout` and `lock_timeout` set at role level,
- ideally connects to a **read replica**.

Check heavy queries with `EXPLAIN` before running them. Push repeated heavy aggregations into a materialised view or feature table, created in a schema you own rather than in production.

### Cited Findings
- `pg_read_all_data` lets a role read all data (tables, views, sequences, large objects) as if it had SELECT on them and USAGE on all schemas. It **does not bypass row-level security** — [PostgreSQL docs: predefined roles](https://www.postgresql.org/docs/16/predefined-roles.html). It was added in **PostgreSQL 14** — [Crunchy Data: Creating a read-only Postgres user](https://www.crunchydata.com/blog/creating-a-read-only-postgres-user).
- `pg_read_all_data` is cluster-wide, with no per-database scope. If access must be limited to one database, grant `SELECT` per schema instead — [Laurenz Albe (Cybertec), pgsql-admin thread](https://www.postgresql.org/message-id/8536f893e79693bd0a23d4cea7dbe0b6366378df.camel%40cybertec.at). This is one expert's mailing-list explanation, not official docs.
- `default_transaction_read_only` sets the read-only status of each new transaction (default off). It can be set per role, for example with `ALTER USER … SET default_transaction_read_only = on`. It is a **convenience guard, not a security boundary**, because the user can override it per transaction. Real protection comes from not granting write privileges — [PostgreSQL docs: client connection defaults](https://www.postgresql.org/docs/17/runtime-config-client.html); [Azure Database for PostgreSQL parameter reference](https://learn.microsoft.com/en-us/azure/postgresql/flexible-server/server-parameters-table-client-connection-defaults-statement-behavior).
- `statement_timeout` (0 = off) and `transaction_timeout` (maximum duration of any transaction in a session, 0 = off) are dynamic parameters that can be set per role — [Azure parameter reference](https://learn.microsoft.com/en-us/azure/postgresql/flexible-server/server-parameters-table-client-connection-defaults-statement-behavior). `transaction_timeout` is new in PostgreSQL 17 (general knowledge; see Gaps).
- **PostgreSQL 18: `EXPLAIN ANALYZE` now includes buffer counts by default.** On ≤ 17 you must write `EXPLAIN (ANALYZE, BUFFERS)` — [PostgreSQL 18 announcement](https://postgresql.org/about/news/postgresql-18-released-3142/); [Microsoft Tech Community: PostgreSQL 18 EXPLAIN improvements](https://techcommunity.microsoft.com/blog/adforpostgresql/postgresql-18-explain-improvements/4570298).
- PostgreSQL 19 (19 Nov 2026) headline features include the `pg_plan_advice` extension for plan stability, a native `REPACK` command and parallel autovacuum — [PostgreSQL 19 announcement](https://postgresql.org/about/news/postgresql-19-released-3449); [AlternativeTo](https://alternativeto.net/news/2026/11/postgresql-19-released-with-overhauled-table-maintenance-and-faster-workloads/). One report says PG19 **disables JIT by default**. That matters for long analytic queries, where JIT compilation could add seconds on ≤ 18. This is single-source, so verify it in the release notes — [PostgreSQL 19 search summary of secondary reports, e.g. LetsDataScience](https://letsdatascience.com/news/postgresql-19-released-with-repack-and-standby-read-your-wri-c8a43e18).
- [local test] A role created as below showed `default_transaction_read_only = on` and `statement_timeout = 1min` on login. `INSERT` failed with `ERROR: cannot execute INSERT in a read-only transaction`. `SELECT count(*)` worked. `SET statement_timeout='100ms'; SELECT pg_sleep(1)` was cancelled with `canceling statement due to statement timeout`.

### Inferences
- **Why each guard.**
  - `statement_timeout`: stops a runaway `count(DISTINCT)` or cross join from holding resources.
  - `idle_in_transaction_session_timeout`: a notebook left open inside a transaction blocks VACUUM and holds locks; this closes it.
  - `lock_timeout`: your query gives up rather than queueing behind, and then blocking, production DDL.
  - `transaction_timeout` (PG ≥ 17): caps long notebook transactions.
- **Replica caveat.** On a hot standby, long queries can be cancelled by replication conflicts ("canceling statement due to conflict with recovery"). Keep queries short, or ask the DBA about `hot_standby_feedback` / `max_standby_streaming_delay`.
- **Avoiding full scans.** Workflow:
  1. Run `EXPLAIN` (no ANALYZE) first; it costs nothing to run.
  2. Filter on indexed columns (often the timestamp or the key), check with `pg_indexes`.
  3. Use `TABLESAMPLE` for exploration.
  4. Run `EXPLAIN (ANALYZE, BUFFERS)` only on bounded queries. **ANALYZE really executes the query.**
  The local `EXPLAIN` output (section 5) shows how to read it: Seq Scan plus Sort over every row is the warning sign.
- **Feature tables.** Compute features once per cutoff into a table or materialised view keyed by the prediction grain (e.g., `customer_id, cutoff_date`). Index the key, refresh on a schedule (`REFRESH MATERIALIZED VIEW CONCURRENTLY` needs a unique index), and pull it into Python in one go. This needs write access to a sandbox schema or a separate analytics database, not production.

#### Tested snippet — read-only analyst role (run by an admin; `pg_read_all_data` PG ≥ 14)
```sql
CREATE ROLE fe_analyst LOGIN PASSWORD '...';               -- or use your auth method
GRANT pg_read_all_data TO fe_analyst;                       -- PG14+; else GRANT SELECT per schema
ALTER ROLE fe_analyst SET default_transaction_read_only = on;
ALTER ROLE fe_analyst SET statement_timeout = '60s';
ALTER ROLE fe_analyst SET idle_in_transaction_session_timeout = '5min';
ALTER ROLE fe_analyst SET lock_timeout = '2s';
-- PG17+: ALTER ROLE fe_analyst SET transaction_timeout = '15min';
SELECT rolname, rolconfig FROM pg_roles WHERE rolname = 'fe_analyst';
```
On PG ≤ 13, replace `pg_read_all_data` with `GRANT USAGE ON SCHEMA s TO r; GRANT SELECT ON ALL TABLES IN SCHEMA s TO r; ALTER DEFAULT PRIVILEGES IN SCHEMA s GRANT SELECT ON TABLES TO r;`.

### Gaps
- I could not fetch the official runtime-config page to confirm the version in which `transaction_timeout` arrived (believed to be 17).
- I could not verify the PG19 JIT-default change from the official release notes; only one secondary report was found. SQL/PGQ graph queries in PG19 are also conflicting: earlier beta coverage featured them, while later reports say they were reverted before release.

---

## 7. Getting data into Python: SQLAlchemy 2.x + psycopg 3, pandas.read_sql (chunksize), server-side cursors, COPY TO STDOUT, ConnectorX, Polars read_database_uri, ADBC, DuckDB postgres extension, and credentials in .env

### Takeaway
In December 2026, for **bulk extracts into a DataFrame**, use an **Arrow-native** reader. Two good choices:
- **ADBC** (`adbc-driver-postgresql`), the Apache-governed standard, which uses COPY internally;
- **ConnectorX**, the fastest option, with parallel partitioned reads.

Either can be called through Polars `read_database_uri(engine=…)` or pandas `read_sql(adbc_conn, dtype_backend="pyarrow")`. They were 4–10× faster than pandas + SQLAlchemy and used several times less memory in the local test.

Keep **SQLAlchemy 2.x + psycopg 3** for small and parameterised queries and for anything needing an ORM or engine. For data bigger than memory, use psycopg **server-side cursors** or `COPY … TO STDOUT` streaming, or SQLAlchemy `stream_results=True` with pandas `chunksize`.

Watch for type traps: ADBC returns `numeric` as an opaque string unless you cast it to `float8`, and ConnectorX returns `timestamptz` as naive UTC. Keep the connection URL in a git-ignored `.env` loaded with python-dotenv.

### Cited Findings
**Versions (latest on PyPI as resolved by `pip install` on 3 Dec 2026):** [psycopg 3.3.9](https://pypi.org/project/psycopg/), [SQLAlchemy 2.1.9](https://pypi.org/project/SQLAlchemy/), [pandas 3.1.2](https://pypi.org/project/pandas/), [pyarrow 26.0.1](https://pypi.org/project/pyarrow/), [polars 2.2.0](https://pypi.org/project/polars/), [connectorx 0.4.6](https://pypi.org/project/connectorx/), [adbc-driver-postgresql 1.13.0](https://pypi.org/project/adbc-driver-postgresql/), [duckdb 2.0.1](https://pypi.org/project/duckdb/), [python-dotenv 1.2.4](https://pypi.org/project/python-dotenv/). Note that **SQLAlchemy 2.1, Polars 2.x, pandas 3.x and DuckDB 2.0 are all new major or minor lines since most tutorials were written.**

- **pandas 3.0** made Copy-on-Write and a dedicated string dtype the defaults, and recommends upgrading via 2.3 first — [pandas 3.0 release blog](https://pandas.pydata.org/community/blog/pandas-3.0.html). `read_sql` accepts `dtype_backend` (`numpy_nullable` or `pyarrow`, added in 2.0) — [pandas read_sql docs](https://pandas.pydata.org/docs/reference/api/pandas.read_sql.html). pandas has accepted **ADBC connections since 2.2** — [ADBC integrations page](https://arrow.apache.org/adbc/24/integrations.html). pandas 3.0.4 fixed identifier quoting when using an ADBC engine — [pandas 3.0.4 what's new](https://pandas.pydata.org/docs/whatsnew/v3.0.4.html).
- **pandas `chunksize` does not by itself make the driver stream.** You must set `stream_results=True` (server-side cursor) on the SQLAlchemy connection. Blog sources note that pandas does not set this automatically — [Itamar Turner-Trauring via PyCoder's: Loading SQL data into Pandas without running out of memory](https://pycoders.com/link/6088/web); [aetperf: Reading a SQL table by chunks with Pandas](https://aetperf.github.io/2022/05/16/Reading-a-SQL-table-by-chunks-with-Pandas.html); [pandas issue on server-side cursors](https://www.github.com/pandas-dev/pandas/issues/35689). SQLAlchemy documents `conn.execution_options(stream_results=True)` and `max_row_buffer`, and its PostgreSQL dialect page has a "Server Side Cursors" section covering the psycopg dialect — [SQLAlchemy 2.0 PostgreSQL dialect](https://docs.sqlalchemy.org/en/20/dialects/postgresql.html); [SQLAlchemy 2.1 Connections](https://docs.sqlalchemy.org/en/21/core/connections.html).
- **psycopg 3:** a *named* cursor (`conn.cursor(name=...)`) is server-side. `cursor.copy("COPY … TO STDOUT")` streams rows through the COPY protocol and can parse them with `read_row()` or `rows()`. Use `set_types([...])` to get typed values rather than strings. Row-by-row reading needs the default text or binary format, not CSV options — [psycopg 3 COPY docs](https://psycopg.org/psycopg3/docs/basic/copy.html); [psycopg 3 cursor classes](https://psycopg.org/psycopg3/docs/api/cursors.html); [Crunchy-hosted psycopg 3.1 docs](https://access.crunchydata.com/documentation/psycopg3/3.1.9/basic/copy.html).
- **ConnectorX** supports three PostgreSQL protocols. `binary` (COPY binary) is the **default and recommended**. `csv` (COPY CSV) suits slow networks. `cursor` is the slowest and meant only for sources without COPY, such as Redshift — [ConnectorX PostgreSQL docs](https://sfu-db.github.io/connector-x/databases/postgres.html). It splits a query by evenly dividing a numeric `partition_on` column into `partition_num` ranges and reads them in parallel — [ConnectorX GitHub](https://github.com/sfu-db/connector-x); design and benchmarks in [Wang et al., VLDB 2022](https://www.vldb.org/pvldb/vol15/p2994-wang.pdf).
- **Polars `read_database_uri`** takes `engine` (`connectorx` or `adbc`). `partition_on`, `partition_range` and `partition_num` apply to ConnectorX. ADBC needs `pyarrow` plus `adbc-driver-postgresql` — [Polars API docs](https://docs.pola.rs/api/python/stable/reference/api/polars.read_database_uri.html); [Polars user guide: databases](https://docs.pola.rs/user-guide/io/database). [local test] In Polars 2.2.0 the signature shows `engine: DbReadEngine | None = None`, so the default is resolved at runtime. Pass `engine=` explicitly.
- **ADBC PostgreSQL driver** "executes queries with COPY for best performance" — [ADBC PostgreSQL driver docs](https://arrow.apache.org/adbc/24/driver/postgresql.html); background in [Introducing ADBC (Apache Arrow blog)](https://arrow.apache.org/blog/2023/01/05/introducing-arrow-adbc/). Calling DB-API `fetchall()` on an ADBC cursor falls back to slow Arrow→tuple conversion. Use `fetch_arrow_table()` or `fetch_df()` instead — [single unofficial benchmark, Medium](https://medium.com/@mojtaba.banaie/ba996e064cdc).
- **DuckDB postgres extension:** attach with `ATTACH '…' AS pg (TYPE postgres, READ_ONLY)`. The old `postgres_attach()` function is deprecated and was removed in DuckDB 2.0. Reads use PostgreSQL **binary COPY**; in 1.4 this was the `pg_use_binary_copy` setting, while 2.0 has a query-mode setting with `COPY_BINARY` among its options and `AUTO` as the default. Large tables are split into ctid ranges and scanned in parallel — [DuckDB 2.0 postgres extension docs](https://duckdb.org/docs/2.0/core_extensions/postgres/overview.html); [DuckDB 1.4 docs](https://duckdb.org/docs/1.4/core_extensions/postgres.html); [DuckDB blog: Querying Postgres tables directly](https://duckdb.org/2022/09/30/postgres-scanner.html).
- **[local test] Transfer benchmark.** `SELECT *` from a 2,000,000-row, 8-column table (209 MB on disc). Localhost, PG 16.15, 4 vCPU, each method in a fresh process, one run each. Peak RSS is for the whole Python process.

  | Method | Seconds | Peak RSS (MB) |
  |---|---|---|
  | pandas `read_sql` via SQLAlchemy 2.1 + psycopg 3 (full load) | 13.99 | **2,268** |
  | pandas `read_sql(chunksize=100k)` **without** `stream_results` | 10.84 | 826 |
  | pandas `read_sql(chunksize=100k)` **with** `stream_results=True` | 12.41 | 362 |
  | psycopg 3 named (server-side) cursor, `fetchmany(50k)` (tuples only) | 5.87 | 111 |
  | psycopg 3 `COPY … TO STDOUT (FORMAT BINARY)` + `set_types`, row iteration | 7.74 | **35** |
  | pandas `read_sql(adbc_conn, dtype_backend="pyarrow")` | 3.18 | 379 |
  | ADBC `cursor.fetch_arrow_table()` | 2.77 | 360 |
  | Polars `read_database_uri(engine="adbc")` | 2.61 | 461 |
  | Polars `read_database_uri(engine="connectorx")` | 2.52 | 556 |
  | ConnectorX → pandas | 3.13 | 564 |
  | ConnectorX → Arrow, `partition_on="id", partition_num=4` | **1.33** | 302 |
  | DuckDB postgres extension | not run: extension download from `extensions.duckdb.org` blocked by the sandbox network | — |

- **[local test] Returned types for the same query:**
  - pandas + SQLAlchemy + psycopg: `numeric` → `float64` (because `coerce_float=True`), `timestamptz` → `datetime64[us, UTC]`, `text` → pandas 3 `str` dtype.
  - ConnectorX → pandas: `timestamptz` → **naive** `datetime64[us]` (values are UTC), `text` → `object`, `int` → nullable `Int64`.
  - ADBC (pandas pyarrow backend and Polars): `numeric` → **`arrow.opaque` string extension type** (also for `numeric(10,2)`), `timestamptz` → `timestamp[us, tz=UTC]`. Casting in SQL (`value_num::float8`) produced `Float64`.

### Inferences
- **Why Arrow and COPY readers win.** The classic path goes PostgreSQL text protocol → psycopg builds one Python object per cell → SQLAlchemy Row → pandas converts columns. That is millions of Python objects. That is why the full load peaked at about 11× the on-disc size. COPY binary and ADBC or ConnectorX decode straight into columnar Arrow buffers in C++/Rust with no per-cell Python objects. ConnectorX adds parallel range scans on top.
- **2026 recommendation (for this learner).**
  1. **Default bulk path:** `polars.read_database_uri(query, uri, engine="adbc")`, or for pandas, `pd.read_sql(query, adbc_conn, dtype_backend="pyarrow")`. ADBC is an Apache Arrow standard with official drivers, and it also does fast bulk *writes* (`adbc_ingest`) if you ever push feature tables back. **Cast `numeric` to `float8` (or `bigint`) in the SQL.**
  2. **Very large tables or wanting maximum speed:** ConnectorX with `partition_on=<indexed integer key>`. Set the session time zone or convert timestamps explicitly, because ConnectorX drops the time-zone label.
  3. **Exploration, parameterised queries, small results:** SQLAlchemy 2.x engine with `postgresql+psycopg://` and `pd.read_sql(text(...), conn, params=...)`. Bind parameters; never put values into SQL with f-strings.
  4. **Bigger than memory:** stream with `stream_results=True` + `chunksize`, a psycopg named cursor, or COPY. Write each chunk to Parquet and process it lazily (Polars `scan_parquet`, or DuckDB). Or push the aggregation down into SQL so less data moves.
  5. **DuckDB postgres extension:** worth it when you want to join PostgreSQL tables with local Parquet files, or run heavy analytical SQL without loading the production server. Untested here because the sandbox blocked the extension download.
  6. **Snapshot every extract to Parquet** with the cutoff date in the file name, so experiments are reproducible even as the live database changes.
- **Credentials.** Put `DATABASE_URL=postgresql://user:pass@host:5432/db` in `.env`, add `.env` to `.gitignore` *before the first commit*, and commit a `.env.example` with placeholder values. `load_dotenv()` reads the file into `os.environ`, so code stays free of secrets. Prefer `~/.pgpass` or a secrets manager for shared or production use. This is standard practice; it worked in the local test, but I gathered no web source for it in this session.

#### Tested snippet — connection set-up and the main read paths
```python
# pip install "psycopg[binary]" sqlalchemy pandas pyarrow polars connectorx adbc-driver-postgresql python-dotenv
import os
from dotenv import load_dotenv
load_dotenv()                                        # reads .env (git-ignored)
URL = os.environ["DATABASE_URL"]                     # postgresql://user:pass@host:5432/db
SA_URL = URL.replace("postgresql://", "postgresql+psycopg://", 1)   # psycopg 3 dialect

# (1) small / parameterised: SQLAlchemy 2.x + psycopg 3
import pandas as pd
from sqlalchemy import create_engine, text
engine = create_engine(SA_URL)
with engine.connect() as conn:
    df = pd.read_sql(text("SELECT * FROM shop.orders WHERE order_ts >= :t0"), conn,
                     params={"t0": "2024-01-01"})

# (2) bulk, Arrow-native: Polars + ADBC (cast numeric!)
import polars as pl
q = "SELECT id, customer_id, event_ts, value_num::float8 AS value_num FROM shop.big_events"
pl_df = pl.read_database_uri(q, URL, engine="adbc")

# (2b) pandas + ADBC with Arrow dtypes
import adbc_driver_postgresql.dbapi as pg
with pg.connect(URL) as aconn:
    pd_df = pd.read_sql(q, aconn, dtype_backend="pyarrow")

# (3) fastest bulk: ConnectorX partitioned on an integer key
import connectorx as cx
tbl = cx.read_sql(URL, q, return_type="arrow", partition_on="id", partition_num=4)

# (4) larger than memory: stream chunks with a server-side cursor
with engine.connect().execution_options(stream_results=True, max_row_buffer=100_000) as conn:
    for i, chunk in enumerate(pd.read_sql(text(q), conn, chunksize=100_000)):
        chunk.to_parquet(f"extract/part-{i:05d}.parquet")

# (4b) psycopg 3 server-side (named) cursor
import psycopg
with psycopg.connect(URL) as conn, conn.cursor(name="fe_stream") as cur:
    cur.itersize = 50_000
    cur.execute(q)
    while rows := cur.fetchmany(50_000):
        ...  # process batch

# (4c) psycopg 3 COPY streaming, typed
with psycopg.connect(URL) as conn, conn.cursor() as cur:
    with cur.copy("COPY (SELECT id, value_num FROM shop.big_events) TO STDOUT (FORMAT BINARY)") as cp:
        cp.set_types(["int4", "numeric"])
        for row in cp.rows():
            ...
```

```sql
-- (5) DuckDB (from Python: duckdb.connect().execute(...)); untested here, syntax per DuckDB 2.0 docs
INSTALL postgres; LOAD postgres;
ATTACH 'postgresql://user:pass@host:5432/db' AS pg (TYPE postgres, READ_ONLY);
SELECT customer_id, count(*) FROM pg.shop.orders GROUP BY 1;
```

```
# .gitignore
.env
```

### Gaps
- DuckDB's postgres extension could not be benchmarked: `extensions.duckdb.org` was blocked. Its 2.0 query-mode setting names were taken from a search summary and need verifying against the 2.0 docs.
- The benchmark was run on localhost, so network-bound behaviour is not captured. Over a real network, COPY CSV (ConnectorX `protocol="csv"`) or compression might change the ranking. Results come from a single run.
- I found no official statement on the default `engine` of `polars.read_database_uri` in Polars 2.x. Older docs said ConnectorX was the default.
- I could not confirm from a primary source whether ConnectorX's naive-UTC `timestamptz` handling is documented behaviour or a configurable option.

---

## 8. Profiling tools: ydata-profiling, sweetviz, skimpy, Great Expectations / dbt tests, and when SQL-only profiling is preferable

### Takeaway
Python profilers (ydata-profiling, sweetviz, skimpy) produce rich HTML or console summaries, but they need the data **in a pandas DataFrame in memory**. Point them at a *sample* or a feature table, never at a raw multi-GB production table. Great Expectations (GX Core 1.x) and dbt tests turn profiling findings into **repeatable assertions** (not null, unique, accepted values, ranges) that run against PostgreSQL itself. Prefer SQL-only profiling when:
- the data is large;
- the database is live;
- you need the exact same checks to run in production;
- you only have read access and cannot export.

### Cited Findings
- ydata-profiling generates a profile report from a **pandas DataFrame** — [PyPI: ydata-profiling](https://pypi.org/project/ydata-profiling); tutorial at [Real Python](https://realpython.com/ydata-profiling-eda/). The latest release found was **4.18.2 (January 2026)** — [GitHub releases](https://github.com/Data-Centric-AI-Community/ydata-profiling/releases). A community README says the project is being renamed **`fg-data-profiling`**, with import path `data_profiling` — [fg-data-profiling README](https://raw.githubusercontent.com/Data-Centric-AI-Community/fg-data-profiling/develop/README.md). The naming situation is unclear, so check PyPI before installing. Snyk flagged a vulnerability in the latest version — [Snyk advisor](https://snyk.io/advisor/python/ydata-profiling); details not verified.
- Sweetviz **2.3.3** shows an April 2026 update, and its README says development is ongoing — [libraries.io: sweetviz](https://libraries.io/pypi/sweetviz); [Sweetviz README](https://raw.githubusercontent.com/fbdesignpro/sweetviz/master/README.md).
- **GX Core 1.0** shipped in August 2024, when "Great Expectations OSS" became GX Core under Apache 2.0 — [GX discourse: GX 1.0 is here](https://discourse.greatexpectations.io/t/gx-1-0-is-here/1857). The changelog lists version **1.25.0** — [GX Core changelog](https://docs.greatexpectations.io/docs/core/changelog). In **May 2026, Fivetran announced it will steward the GX open-source project**, which continues as open source — [Business Wire, 13 May 2026](https://www.businesswire.com/news/home/20260513083026/en/).

### Inferences
- **When to use which.**
  - SQL (sections 1–5): the first pass on any unfamiliar database, because it is cheap, in-place and scales.
  - ydata-profiling / sweetviz: on a `TABLESAMPLE BERNOULLI` or hash sample, or on the finished feature table, to see distributions, correlations and interactions visually. Sweetviz's train-versus-test comparison mode is useful for spotting drift between time-based splits; this is from general knowledge, not verified this session.
  - skimpy: a quick console `describe()` replacement inside notebooks.
  - GX Core / dbt tests: once you know what "good" looks like, encode it (unique grain, non-null keys, accepted category values, value ranges, freshness) so that upstream changes break loudly instead of silently corrupting features.
- **Why SQL-only can be preferable.** Python profilers compute everything (pairwise correlations, interactions), which is O(columns²) and memory-bound. On wide tables, ydata-profiling's minimal mode or a column subset is necessary. SQL profiling moves only the *results* (a few KB) across the network rather than the raw data.

### Gaps
- I could not confirm skimpy's 2026 maintenance status or latest version.
- I did not research dbt's current testing features (`data_tests`, unit tests) or dbt-postgres versions in this session.
- I could not confirm whether ydata-profiling's PyPI name has actually changed or only the GitHub organisation and README.
