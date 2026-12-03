-- =====================================================================
-- 07_generate_temporal_coverage.sql  ·  how much history, and is it continuous?
-- =====================================================================
-- INTUITION: time is the axis along which leakage happens and along which
-- forecasting is possible. For every date/timestamp column we ask:
--   * span        first and last day: how much history exists?
--   * coverage    days with data / days in the span: is the series continuous?
--   * longest gap the biggest hole, which can break lag and rolling features
--                 (a 7-day lag across a 10-day outage compares nothing with nothing)
--   * edges       rows in the first/last 30 days, read against 30 x the median
--                 rows per active day: a thin tail usually means partial
--                 extraction, not a real decline.
-- A table qualifies as a time-series source when it has a timestamp with long
-- span, high coverage and enough rows per day to aggregate.
-- Run the output with \gexec.
-- ---------------------------------------------------------------------

WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
)
SELECT format(
    'WITH d AS (SELECT %1$I::date AS day, count(*) AS n FROM %2$I.%3$I WHERE %1$I IS NOT NULL GROUP BY 1), '
    'g AS (SELECT day, n, day - lag(day) OVER (ORDER BY day) AS gap FROM d), '
    'b AS (SELECT min(day) AS first_day, max(day) AS last_day FROM d) '
    'SELECT %4$L AS table_name, %1$L AS column_name, b.first_day, b.last_day, '
    '(b.last_day - b.first_day + 1) AS span_days, count(*) AS days_with_data, '
    'round(count(*)::numeric / nullif(b.last_day - b.first_day + 1, 0), 3) AS coverage_ratio, '
    'coalesce(max(g.gap) - 1, 0) AS longest_gap_days, sum(g.n) AS rows_with_date, '
    'round(avg(g.n), 1) AS avg_rows_per_active_day, '
    'percentile_cont(0.5) WITHIN GROUP (ORDER BY g.n) AS median_rows_per_active_day, '
    'sum(g.n) FILTER (WHERE g.day < b.first_day + 30) AS rows_first_30d, '
    'sum(g.n) FILTER (WHERE g.day > b.last_day - 30) AS rows_last_30d '
    'FROM g CROSS JOIN b GROUP BY b.first_day, b.last_day',
    c.column_name, c.table_schema, c.table_name, c.table_schema || '.' || c.table_name) AS sql
FROM information_schema.columns c
JOIN information_schema.tables t
  ON t.table_schema = c.table_schema AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE'
WHERE c.table_schema IN (SELECT schema_name FROM scope)
  AND c.data_type IN ('date', 'timestamp without time zone', 'timestamp with time zone')
ORDER BY c.table_schema, c.table_name, c.ordinal_position;
