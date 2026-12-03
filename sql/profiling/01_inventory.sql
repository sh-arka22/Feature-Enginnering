-- =====================================================================
-- 01_inventory.sql  ·  breadth first: what exists, and how big is it?
-- =====================================================================
-- INTUITION: before studying any single column you need the map of the whole
-- territory: which tables exist, which are large (where performance care is
-- needed), which are tiny lookup tables, and whether the planner statistics
-- are fresh enough to trust (files 02 and 08 lean on them).
--
-- READ THE RESULT:
--   readable         FALSE when you hold no SELECT right on any column: the
--                    table is listed so you know it exists, but nothing scans it.
--   approx_rows      a row estimate that never shows -1. Usually pg_class.reltuples
--                    (free to read, refreshed by ANALYZE). A table that has never
--                    been ANALYZEd has reltuples = -1 (0 before PostgreSQL 14), so
--                    we guess instead: bytes on disk / bytes per row, where the row
--                    width is guessed from the column types, as the planner does.
--                    A partitioned parent stores nothing itself (autovacuum never
--                    analyses it), so its estimate is the sum over its partitions.
--   estimate_source  which of those routes produced approx_rows.
--   approx_size      table + indexes + TOAST (large text/json values), read from
--                    page counts in the catalogue, which needs no lock at all.
--                    A table with no page count yet (never vacuumed or analysed,
--                    or empty when it was last analysed) is measured on disk
--                    instead, and that needs a brief share lock on it.
-- LOCKED TABLES: if another session holds such a table in ACCESS EXCLUSIVE mode
-- (a TRUNCATE or ALTER TABLE inside an open transaction, say), asking for its
-- size would wait lock_timeout and then CANCEL THIS WHOLE QUERY, losing every
-- row, not just that one. So we read pg_locks first (that takes no lock) and
-- leave such a table unmeasured: estimate_source says 'locked by another
-- session: size unknown' and approx_rows/approx_size stay empty. Run 01 again
-- later. Files 03 and 05-08 use the same estimate and the same guard.
--   last_*analyze    if NULL or old, pg_stats-based numbers may be stale.
-- Partitions are folded into their parent: one row per logical table.
-- ---------------------------------------------------------------------

WITH RECURSIVE scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
rel AS (      -- every table-like object in scope, partitions excluded (they belong to their parent)
    SELECT c.oid, n.nspname AS schema_name, c.relname AS table_name, c.relkind
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f') AND NOT c.relispartition
      AND n.nspname IN (SELECT schema_name FROM scope)
),
part (root, relid) AS (   -- every partition below each partitioned parent; pg_inherits takes no locks
    SELECT oid, oid FROM rel WHERE relkind = 'p'
    UNION ALL
    SELECT p.root, i.inhrelid FROM part p JOIN pg_inherits i ON i.inhparent = p.relid
),
store AS (    -- the relations that physically hold the rows of each object
    SELECT oid AS root, oid AS relid FROM rel WHERE relkind IN ('r', 'm')
    UNION ALL
    SELECT root, relid FROM part
),
locked AS (   -- tables another session holds in ACCESS EXCLUSIVE mode, or is queuing for:
              -- a queued request blocks newcomers too, so both count (see LOCKED TABLES above)
    SELECT k.relation AS relid FROM pg_locks k
    WHERE k.locktype = 'relation' AND k.mode = 'AccessExclusiveLock'
      AND k.database = (SELECT oid FROM pg_database WHERE datname = current_database())
),
est AS (
    SELECT s.root,
           count(*) FILTER (WHERE l.relkind <> 'p' AND l.oid <> s.root) AS n_partitions,
           bool_or(l.reltuples < 0) FILTER (WHERE l.relkind <> 'p') AS never_analysed,
           bool_or(NOT (l.reltuples >= 0 AND l.relpages > 0)) FILTER (WHERE l.relkind <> 'p') AS size_based,
           count(*) FILTER (WHERE l.relkind <> 'p' AND NOT (l.reltuples >= 0 AND l.relpages > 0)
                              AND l.oid IN (SELECT relid FROM locked)) AS n_locked,
           sum(CASE WHEN l.reltuples >= 0 AND l.relpages > 0 THEN l.reltuples
                    WHEN l.oid IN (SELECT relid FROM locked) THEN NULL   -- do not wait for it: unknown
                    -- never analysed: bytes on disk / (28-byte row header + guessed column widths)
                    ELSE pg_relation_size(l.oid) / (28 + (SELECT coalesce(sum(CASE WHEN a.attlen > 0 THEN a.attlen ELSE 32 END), 0)
                                                           FROM pg_attribute a
                                                           WHERE a.attrelid = l.oid AND a.attnum > 0 AND NOT a.attisdropped))
               END) FILTER (WHERE l.relkind <> 'p') AS est_rows,
           sum(CASE WHEN l.relpages > 0
                    THEN current_setting('block_size')::bigint
                         * (l.relpages
                            + coalesce((SELECT t.relpages FROM pg_class t WHERE t.oid = l.reltoastrelid), 0)
                            + coalesce((SELECT sum(ix.relpages) FROM pg_index i JOIN pg_class ix ON ix.oid = i.indexrelid
                                        WHERE i.indrelid = l.oid), 0))
                    WHEN l.oid IN (SELECT relid FROM locked) THEN NULL
                    ELSE pg_total_relation_size(l.oid)   -- page counts unknown until the first VACUUM/ANALYZE
               END) FILTER (WHERE l.relkind <> 'p') AS approx_bytes
    FROM store s
    JOIN pg_class l ON l.oid = s.relid
    GROUP BY s.root
)
SELECT r.schema_name,
       r.table_name,
       CASE r.relkind WHEN 'r' THEN 'table'       WHEN 'p' THEN 'partitioned table'
                      WHEN 'v' THEN 'view'        WHEN 'm' THEN 'materialised view'
                      WHEN 'f' THEN 'foreign table' END AS kind,
       has_any_column_privilege(r.oid, 'SELECT')
         AND has_schema_privilege(r.schema_name, 'USAGE') AS readable,   -- USAGE on the schema is needed too
       e.est_rows::bigint                          AS approx_rows,
       CASE WHEN r.relkind = 'p' AND e.n_locked > 0
                 THEN format('sum over %s partition(s); %s locked by another session, not counted', e.n_partitions, e.n_locked)
            WHEN r.relkind = 'p' THEN format('sum over %s partition(s)', e.n_partitions)
            WHEN e.n_locked > 0 THEN 'locked by another session: size unknown'
            WHEN e.never_analysed THEN 'size-based guess: never analysed'
            WHEN e.size_based THEN 'size-based guess: empty, or never analysed'
            WHEN r.relkind IN ('r', 'm') THEN 'pg_class.reltuples' END AS estimate_source,
       pg_size_pretty(e.approx_bytes)              AS approx_size,
       (SELECT count(*) FROM pg_attribute a
         WHERE a.attrelid = r.oid AND a.attnum > 0 AND NOT a.attisdropped) AS n_columns,
       greatest(st.last_analyze, st.last_autoanalyze)::date AS last_analyzed,
       obj_description(r.oid, 'pg_class')          AS table_comment
FROM rel r
LEFT JOIN est e                 ON e.root = r.oid
LEFT JOIN pg_stat_all_tables st ON st.relid = r.oid
ORDER BY e.approx_bytes DESC NULLS LAST, r.table_name;


-- ---------------------------------------------------------------------
-- Exact row counts in ONE statement, using a little-known trick:
-- query_to_xml() executes a dynamically built query for every row, so plain
-- SQL can run "SELECT count(*) FROM <each table>" without a function.
-- GUARDS: tables you cannot read are listed but not counted (one "permission
-- denied" would otherwise abort the whole statement); tables estimated above
-- 5,000,000 rows are skipped, because count(*) scans every row and the 60 s
-- timeout would cancel the statement and lose every count; a table that another
-- session holds in ACCESS EXCLUSIVE mode is skipped for the same reason (its
-- count would wait lock_timeout, then cancel them all). Plain tables are
-- counted with ONLY, so rows of inheritance children are not counted twice.
-- ---------------------------------------------------------------------
WITH RECURSIVE scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
tbl AS (      -- tables in scope; a partition is not a table of its own, it belongs to its parent
    SELECT c.oid, n.nspname AS schema_name, c.relname AS table_name, c.relkind
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE c.relkind IN ('r', 'p') AND NOT c.relispartition
      AND n.nspname IN (SELECT schema_name FROM scope)
),
part (root, relid) AS (
    SELECT oid, oid FROM tbl WHERE relkind = 'p'
    UNION ALL
    SELECT p.root, i.inhrelid FROM part p JOIN pg_inherits i ON i.inhparent = p.relid
),
locked AS (   -- as in the first query
    SELECT k.relation AS relid FROM pg_locks k
    WHERE k.locktype = 'relation' AND k.mode = 'AccessExclusiveLock'
      AND k.database = (SELECT oid FROM pg_database WHERE datname = current_database())
),
est AS (      -- the same never -1 row estimate as the first query
    SELECT t.oid, t.schema_name, t.table_name, t.relkind,
           has_any_column_privilege(t.oid, 'SELECT')
             AND has_schema_privilege(t.schema_name, 'USAGE') AS readable,
           bool_or(l.oid IN (SELECT relid FROM locked)) AS locked,   -- the table or any of its partitions
           coalesce(sum(CASE WHEN l.reltuples >= 0 AND l.relpages > 0 THEN l.reltuples
                             WHEN l.oid IN (SELECT relid FROM locked) THEN NULL   -- do not wait for it: unknown
                             ELSE pg_relation_size(l.oid) / (28 + (SELECT coalesce(sum(CASE WHEN a.attlen > 0 THEN a.attlen ELSE 32 END), 0)
                                                                    FROM pg_attribute a
                                                                    WHERE a.attrelid = l.oid AND a.attnum > 0 AND NOT a.attisdropped))
                        END) FILTER (WHERE l.relkind <> 'p'), 0) AS est_rows
    FROM tbl t
    JOIN (SELECT oid AS root, oid AS relid FROM tbl UNION ALL SELECT root, relid FROM part WHERE relid <> root) f ON f.root = t.oid
    JOIN pg_class l ON l.oid = f.relid
    GROUP BY t.oid, t.schema_name, t.table_name, t.relkind
)
SELECT schema_name,
       table_name,
       CASE WHEN readable AND NOT locked AND est_rows <= 5000000 THEN
            (xpath('/row/n/text()',
                   query_to_xml(format('SELECT count(*) AS n FROM %s%I.%I',
                                       CASE WHEN relkind = 'r' THEN 'ONLY ' ELSE '' END, schema_name, table_name),
                                false, true, '')))[1]::text::bigint
       END AS exact_rows,
       CASE WHEN NOT readable THEN 'not counted: no SELECT privilege'
            WHEN locked THEN 'not counted: locked by another session (ACCESS EXCLUSIVE); try again later'
            WHEN est_rows > 5000000 THEN format('not counted: about %s rows; use the per-table statements below', est_rows::bigint)
       END AS note
FROM est
ORDER BY exact_rows DESC NULLS LAST, schema_name, table_name;


-- ---------------------------------------------------------------------
-- Large databases: one count statement PER TABLE, so a timeout loses only that
-- table. In psql replace the final ';' with \gexec to run them all; in pgAdmin
-- or DBeaver copy the statements you want into a new editor tab.
-- ---------------------------------------------------------------------
WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
)
SELECT format('SELECT %L AS table_name, count(*) AS exact_rows FROM %s%I.%I',
              n.nspname || '.' || c.relname, CASE WHEN c.relkind = 'r' THEN 'ONLY ' ELSE '' END,
              n.nspname, c.relname) AS sql
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE c.relkind IN ('r', 'p') AND NOT c.relispartition
  AND n.nspname IN (SELECT schema_name FROM scope)
  AND has_any_column_privilege(c.oid, 'SELECT')
  AND has_schema_privilege(n.oid, 'USAGE')        -- else the count fails with 'permission denied for schema'
ORDER BY n.nspname, c.relname;
