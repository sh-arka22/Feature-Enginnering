-- =====================================================================
-- 01_inventory.sql  ·  breadth first: what exists, and how big is it?
-- =====================================================================
-- INTUITION: before studying any single column you need the map of the whole
-- territory: which tables exist, which are large (where performance care is
-- needed), which are tiny lookup tables, and whether the planner statistics
-- are fresh enough to trust (files 02 and 08 lean on them).
--
-- READ THE RESULT:
--   approx_rows      planner estimate from pg_class.reltuples (free to read).
--                    -1 means the table has never been ANALYZEd (PostgreSQL 14+).
--   total_size       table + indexes + TOAST (large text/json values).
--   last_*analyze    if NULL or old, pg_stats-based numbers may be stale.
-- ---------------------------------------------------------------------

WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
)
SELECT n.nspname                                   AS schema_name,
       c.relname                                   AS table_name,
       CASE c.relkind WHEN 'r' THEN 'table'       WHEN 'p' THEN 'partitioned table'
                      WHEN 'v' THEN 'view'        WHEN 'm' THEN 'materialised view'
                      WHEN 'f' THEN 'foreign table' END AS kind,
       c.reltuples::bigint                         AS approx_rows,
       pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size,
       (SELECT count(*) FROM pg_attribute a
         WHERE a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped) AS n_columns,
       greatest(st.last_analyze, st.last_autoanalyze)::date AS last_analyzed,
       obj_description(c.oid, 'pg_class')          AS table_comment
FROM pg_class c
JOIN pg_namespace n          ON n.oid = c.relnamespace
LEFT JOIN pg_stat_all_tables st ON st.relid = c.oid
WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f')
  AND n.nspname IN (SELECT schema_name FROM scope)
ORDER BY pg_total_relation_size(c.oid) DESC, table_name;


-- ---------------------------------------------------------------------
-- Exact row counts in ONE statement, using a little-known trick:
-- query_to_xml() executes a dynamically built query for every row, so plain
-- SQL can run "SELECT count(*) FROM <each table>" without a function.
-- CAUTION: count(*) scans every table in full. Fine for small/medium databases;
-- on very large ones rely on approx_rows above (the 60 s timeout protects you).
-- ---------------------------------------------------------------------
WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
)
SELECT t.table_schema AS schema_name,
       t.table_name,
       (xpath('/row/n/text()',
              query_to_xml(format('SELECT count(*) AS n FROM %I.%I', t.table_schema, t.table_name),
                           false, true, '')))[1]::text::bigint AS exact_rows
FROM information_schema.tables t
WHERE t.table_type = 'BASE TABLE'
  AND t.table_schema IN (SELECT schema_name FROM scope)
ORDER BY exact_rows DESC;
