-- =====================================================================
-- 07_generate_temporal_coverage.sql  ·  how much history, and is it continuous?
-- =====================================================================
-- INTUITION: time is the axis along which leakage happens and along which
-- forecasting is possible. For every date/timestamp column we ask:
--   * span        first and last day: how much history exists?
--   * coverage    days with data / days in the span: is the series continuous?
--   * longest gap the biggest hole, which can break lag and rolling features
--                 (a 7-day lag across a 10-day outage compares nothing with nothing)
--   * edges       rows in the first/last 30 days vs the median 30 days: a thin
--                 tail usually means partial extraction, not a real decline.
-- A table qualifies as a time-series source when it has a timestamp with long
-- span, high coverage and enough rows per day to aggregate.
--
-- 'infinity' / '-infinity' are legal date and timestamp values (often used as
-- "valid until further notice" in history tables). They have no calendar day,
-- so they are counted in n_infinite and kept out of every other number.
-- "A day" follows the session TimeZone for timestamptz columns (see 00).
--
-- BIG TABLES (estimated above fe.sample_rows, see 00) are read as a block
-- sample, and the note column says what that means for each number:
--   * with a btree index that starts with the column, the distinct days are
--     still found EXACTLY by a "loose index scan": one index probe per day
--     ("the first value on or after the day after the last one found"), so
--     span, coverage and gaps are exact; row counts are scaled from the sample;
--   * without such an index, a block sample cannot prove that a day is empty,
--     so coverage and gaps are left NULL, the span is approximate and row
--     counts are scaled from the sample.
-- A never-analysed table that another session holds locked while you generate
-- is not measured (see 01) and counts as small.
-- Plain tables are read with ONLY (inheritance children are listed on their
-- own); a partitioned table is read once, as a whole. Columns you may not
-- SELECT are skipped. Run the output with \gexec.
-- ---------------------------------------------------------------------

WITH RECURSIVE scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
    -- A schema you may not USE makes every scan inside it fail, so it is left out here
    -- (file 00 names it in schemas_not_usable). The exact-name match keeps "Sales" and sales apart.
    WHERE EXISTS (SELECT 1 FROM pg_namespace ns WHERE ns.nspname = trim(s) AND has_schema_privilege(ns.oid, 'USAGE'))
),
tbl AS (      -- tables in scope; a partition is not a table of its own, it belongs to its parent
    SELECT c.oid, n.nspname AS table_schema, c.relname AS table_name, c.relkind
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE c.relkind IN ('r', 'p') AND NOT c.relispartition
      AND n.nspname IN (SELECT schema_name FROM scope)
),
part (root, relid) AS (   -- every partition below each partitioned parent; pg_inherits takes no locks
    SELECT oid, oid FROM tbl WHERE relkind = 'p'
    UNION ALL
    SELECT p.root, i.inhrelid FROM part p JOIN pg_inherits i ON i.inhparent = p.relid
),
locked AS (   -- tables another session holds, or queues for, in ACCESS EXCLUSIVE mode (see 01)
    SELECT k.relation AS relid FROM pg_locks k
    WHERE k.locktype = 'relation' AND k.mode = 'AccessExclusiveLock'
      AND k.database = (SELECT oid FROM pg_database WHERE datname = current_database())
),
est AS (      -- never -1: reltuples, a size-based guess if never analysed, or the sum over partitions
    SELECT t.oid, t.table_schema, t.table_name, t.relkind,
           coalesce(sum(CASE WHEN l.reltuples >= 0 AND l.relpages > 0 THEN l.reltuples
                             WHEN l.oid IN (SELECT relid FROM locked) THEN NULL   -- do not wait for it: unknown
                             ELSE pg_relation_size(l.oid) / (28 + (SELECT coalesce(sum(CASE WHEN a.attlen > 0 THEN a.attlen ELSE 32 END), 0)
                                                                    FROM pg_attribute a
                                                                    WHERE a.attrelid = l.oid AND a.attnum > 0 AND NOT a.attisdropped))
                        END) FILTER (WHERE l.relkind <> 'p'), 0)::numeric AS est_rows
    FROM tbl t
    JOIN (SELECT oid AS root, oid AS relid FROM tbl UNION ALL SELECT root, relid FROM part WHERE relid <> root) f ON f.root = t.oid
    JOIN pg_class l ON l.oid = f.relid
    GROUP BY t.oid, t.table_schema, t.table_name, t.relkind
),
src AS (
    SELECT e.*, e.est_rows > lim.cut AS sampled,
           least(greatest(round(100 * lim.n / nullif(e.est_rows, 0), 4), 0.0001), 100) AS pct,
           format('%s%I.%I AS t', CASE WHEN e.relkind = 'r' THEN 'ONLY ' ELSE '' END, e.table_schema, e.table_name) AS from_full
    FROM est e
    CROSS JOIN (SELECT coalesce(nullif(current_setting('fe.sample_threshold', true), '')::numeric, 1000000) AS cut,
                       coalesce(nullif(current_setting('fe.sample_rows', true), '')::numeric, 200000) AS n) lim
),
cols AS (
    SELECT s.*, a.attname AS column_name, a.attnum,
           s.from_full || format(' TABLESAMPLE SYSTEM (%s) REPEATABLE (42)', s.pct) AS from_sample,
           round(100 / s.pct, 4) AS scale,
           EXISTS (SELECT 1 FROM pg_index i
                   JOIN pg_class ic ON ic.oid = i.indexrelid
                   JOIN pg_am am    ON am.oid = ic.relam
                   WHERE i.indrelid = s.oid AND i.indkey[0] = a.attnum AND am.amname = 'btree'
                     AND i.indisvalid AND i.indpred IS NULL) AS indexed
    FROM src s
    JOIN pg_attribute a ON a.attrelid = s.oid AND a.attnum > 0 AND NOT a.attisdropped
    JOIN pg_type ty     ON ty.oid = a.atttypid
    JOIN pg_type bt     ON bt.oid = CASE WHEN ty.typtype = 'd' THEN ty.typbasetype ELSE ty.oid END
    WHERE bt.typname IN ('date', 'timestamp', 'timestamptz')
      AND has_column_privilege(s.oid, a.attnum, 'SELECT')
)
SELECT CASE
  -- (a) not sampled: everything exact, from one scan
  WHEN NOT sampled THEN format(
    'WITH d AS (SELECT CASE WHEN isfinite(t.%1$I) THEN t.%1$I::date END AS day, count(*) AS n '
               'FROM %2$s WHERE t.%1$I IS NOT NULL GROUP BY 1), '
    'g AS (SELECT day, n, day - lag(day) OVER (ORDER BY day) AS gap FROM d WHERE day IS NOT NULL), '
    'b AS (SELECT min(day) AS first_day, max(day) AS last_day FROM g) '
    'SELECT %3$L AS table_name, %1$L AS column_name, false AS sampled, b.first_day, b.last_day, '
    '(b.last_day - b.first_day + 1) AS span_days, count(*) AS days_with_data, '
    'round(count(*)::numeric / nullif(b.last_day - b.first_day + 1, 0), 3) AS coverage_ratio, '
    'coalesce(max(g.gap) - 1, 0) AS longest_gap_days, sum(g.n) AS rows_with_date, '
    'round(avg(g.n), 1) AS avg_rows_per_active_day, '
    'sum(g.n) FILTER (WHERE g.day < b.first_day + 30) AS rows_first_30d, '
    'sum(g.n) FILTER (WHERE g.day > b.last_day - 30) AS rows_last_30d, '
    '(SELECT coalesce(sum(n), 0) FROM d WHERE day IS NULL) AS n_infinite, '
    '''exact'' AS note '
    'FROM g CROSS JOIN b GROUP BY b.first_day, b.last_day',
    column_name, from_full, table_schema || '.' || table_name)
  -- (b) sampled, but an index finds every distinct day exactly
  WHEN indexed THEN format(
    'WITH RECURSIVE days AS ('
        '(SELECT t.%1$I::date AS day FROM %2$s WHERE isfinite(t.%1$I) ORDER BY t.%1$I LIMIT 1) '
        'UNION ALL '
        'SELECT (SELECT t.%1$I::date FROM %2$s WHERE t.%1$I >= days.day + 1 AND isfinite(t.%1$I) ORDER BY t.%1$I LIMIT 1) '
        'FROM days WHERE days.day IS NOT NULL), '
    'g AS (SELECT day, day - lag(day) OVER (ORDER BY day) AS gap FROM days WHERE day IS NOT NULL), '
    'b AS (SELECT min(day) AS first_day, max(day) AS last_day, count(*) AS n_days, '
              'coalesce(max(gap) - 1, 0) AS longest_gap FROM g), '
    's AS (SELECT count(*) FILTER (WHERE isfinite(t.%1$I)) AS n_finite, '
              'count(*) FILTER (WHERE NOT isfinite(t.%1$I)) AS n_inf, '
              'count(*) FILTER (WHERE isfinite(t.%1$I) AND t.%1$I::date < b.first_day + 30) AS n_first, '
              'count(*) FILTER (WHERE isfinite(t.%1$I) AND t.%1$I::date > b.last_day - 30) AS n_last '
           'FROM %3$s CROSS JOIN b WHERE t.%1$I IS NOT NULL) '
    'SELECT %4$L AS table_name, %1$L AS column_name, true AS sampled, b.first_day, b.last_day, '
    '(b.last_day - b.first_day + 1) AS span_days, b.n_days AS days_with_data, '
    'round(b.n_days::numeric / nullif(b.last_day - b.first_day + 1, 0), 3) AS coverage_ratio, '
    'b.longest_gap AS longest_gap_days, round(s.n_finite * %5$s) AS rows_with_date, '
    'round(s.n_finite * %5$s / nullif(b.n_days, 0), 1) AS avg_rows_per_active_day, '
    'round(s.n_first * %5$s) AS rows_first_30d, round(s.n_last * %5$s) AS rows_last_30d, '
    'round(s.n_inf * %5$s) AS n_infinite, '
    '''days exact (loose index scan); row counts estimated from a block sample'' AS note '
    'FROM b CROSS JOIN s',
    column_name, from_full, from_sample, table_schema || '.' || table_name, scale)
  -- (c) sampled, no index: a block sample cannot prove a day is empty
  ELSE format(
    'WITH d AS (SELECT CASE WHEN isfinite(t.%1$I) THEN t.%1$I::date END AS day, count(*) AS n '
               'FROM %2$s WHERE t.%1$I IS NOT NULL GROUP BY 1), '
    'g AS (SELECT day, n FROM d WHERE day IS NOT NULL), '
    'b AS (SELECT min(day) AS first_day, max(day) AS last_day FROM g) '
    'SELECT %3$L AS table_name, %1$L AS column_name, true AS sampled, b.first_day, b.last_day, '
    '(b.last_day - b.first_day + 1) AS span_days, NULL::bigint AS days_with_data, '
    'NULL::numeric AS coverage_ratio, NULL::integer AS longest_gap_days, '
    'round(sum(g.n) * %4$s) AS rows_with_date, NULL::numeric AS avg_rows_per_active_day, '
    'round(sum(g.n) FILTER (WHERE g.day < b.first_day + 30) * %4$s) AS rows_first_30d, '
    'round(sum(g.n) FILTER (WHERE g.day > b.last_day - 30) * %4$s) AS rows_last_30d, '
    'round((SELECT coalesce(sum(n), 0) FROM d WHERE day IS NULL) * %4$s) AS n_infinite, '
    '''block sample, no index on this column: span approximate, rows estimated, coverage and gaps not measurable'' AS note '
    'FROM g CROSS JOIN b GROUP BY b.first_day, b.last_day',
    column_name, from_sample, table_schema || '.' || table_name, scale)
  END AS sql
FROM cols
ORDER BY table_schema, table_name, attnum;
