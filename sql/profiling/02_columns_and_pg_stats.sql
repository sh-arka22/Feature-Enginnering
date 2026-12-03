-- =====================================================================
-- 02_columns_and_pg_stats.sql  ·  every column, profiled for (almost) free
-- =====================================================================
-- INTUITION: PostgreSQL already profiles your data. Whenever ANALYZE runs it
-- samples each table (about 30,000 rows by default) and stores per-column
-- statistics in pg_stats so the query planner can estimate costs. Reading that
-- view gives a first profile of every column without scanning a single table.
--
-- READ THE RESULT:
--   null_frac          share of NULLs (0.25 = a quarter missing).
--   est_distinct       estimated distinct values. pg_stats stores n_distinct
--                      either as a count (> 0) or, when it scales with table
--                      size, as a NEGATIVE fraction of rows (-1 = every row
--                      unique, i.e. a key candidate). We convert both to a count.
--   top5_values/freqs  most common values and their shares: an instant view of
--                      class balance for categorical columns.
--   order_correlation  +1/-1 means rows are physically stored in this column's
--                      order (typical for ids and timestamps of append-only tables).
--   can_select         FALSE for a column you may write but not read (e.g. an
--                      INSERT-only audit table): listed so you know it exists,
--                      but pg_stats hides its statistics and files 05-07 skip it.
--                      Columns you hold no right on at all are not listed.
-- CAVEATS: estimates come from a sample and are only as fresh as the last
-- ANALYZE (see 01_inventory).
-- ---------------------------------------------------------------------

WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
)
SELECT col.table_schema                              AS schema_name,
       col.table_name,
       col.ordinal_position                          AS pos,
       col.column_name,
       col.data_type,
       col.is_nullable,
       has_column_privilege(cls.oid, col.column_name, 'SELECT') AS can_select,
       round(st.null_frac::numeric, 4)               AS null_frac,
       (CASE WHEN st.n_distinct < 0 THEN -st.n_distinct * greatest(cls.reltuples, 0)
             ELSE st.n_distinct END)::bigint         AS est_distinct,
       round(st.correlation::numeric, 3)             AS order_correlation,
       st.avg_width                                  AS avg_bytes,
       (st.most_common_vals::text::text[])[1:5]      AS top5_values,
       (st.most_common_freqs)[1:5]                   AS top5_freqs
FROM information_schema.columns col
JOIN pg_namespace nsp ON nsp.nspname = col.table_schema
JOIN pg_class cls     ON cls.relnamespace = nsp.oid AND cls.relname = col.table_name
LEFT JOIN pg_stats st ON st.schemaname = col.table_schema
                     AND st.tablename  = col.table_name
                     AND st.attname    = col.column_name
                     AND st.inherited  = (cls.relkind = 'p')  -- partitioned parents keep inherited stats
WHERE col.table_schema IN (SELECT schema_name FROM scope)
ORDER BY col.table_schema, col.table_name, col.ordinal_position;
