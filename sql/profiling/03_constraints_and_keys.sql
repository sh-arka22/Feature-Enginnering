-- =====================================================================
-- 03_constraints_and_keys.sql  ·  the declared skeleton of the database
-- =====================================================================
-- INTUITION: a table's GRAIN is "what one row means" (one order? one order
-- line? one customer per day?). The primary key states the grain; foreign keys
-- state how tables hang together. Feature engineering is mostly the art of
-- moving information across grains without duplicating or leaking it, so you
-- must know the grain of every table before joining anything.
--
-- READ THE RESULT:
--   Query 1  every PRIMARY KEY, UNIQUE and FOREIGN KEY constraint with its columns.
--   Query 2  tables with NO primary key: their grain is undeclared, so check for
--            duplicate rows before trusting any join to them.
-- CAVEAT: many real databases never declare foreign keys. Absence of an FK does
-- not mean absence of a relationship; 04_candidate_join_keys hunts for those.
-- PARTITIONS: PostgreSQL copies each constraint of a partitioned table onto
-- every partition (and an FK that points AT a partitioned table gets one extra
-- row per partition). Those copies have conparentid <> 0; we keep only the
-- constraints someone actually declared, and treat the partitioned parent as
-- the table.
-- ---------------------------------------------------------------------

WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
)
SELECT n.nspname                                     AS schema_name,
       cl.relname                                    AS table_name,
       CASE con.contype WHEN 'p' THEN 'PRIMARY KEY' WHEN 'u' THEN 'UNIQUE'
                        WHEN 'f' THEN 'FOREIGN KEY' END AS kind,
       con.conname                                   AS constraint_name,
       (SELECT string_agg(a.attname, ', ' ORDER BY k.ord)
          FROM unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord)
          JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum) AS columns,
       CASE WHEN con.contype = 'f' THEN fn.nspname || '.' || fcl.relname END AS references_table,
       (SELECT string_agg(a.attname, ', ' ORDER BY k.ord)
          FROM unnest(con.confkey) WITH ORDINALITY AS k(attnum, ord)
          JOIN pg_attribute a ON a.attrelid = con.confrelid AND a.attnum = k.attnum) AS references_columns
FROM pg_constraint con
JOIN pg_class cl      ON cl.oid = con.conrelid
JOIN pg_namespace n   ON n.oid = cl.relnamespace
LEFT JOIN pg_class fcl    ON fcl.oid = con.confrelid
LEFT JOIN pg_namespace fn ON fn.oid = fcl.relnamespace
WHERE con.contype IN ('p', 'u', 'f')
  AND con.conparentid = 0           -- skip the per-partition copies
  AND NOT cl.relispartition         -- a partition belongs to its parent table
  AND n.nspname IN (SELECT schema_name FROM scope)
ORDER BY schema_name, table_name, con.contype DESC, constraint_name;


-- Tables whose grain is undeclared (no primary key), biggest first.
-- approx_rows is the never -1 estimate explained in 01_inventory.sql (0 for a
-- never-analysed table that another session holds locked: it is not measured).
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
est AS (
    SELECT t.oid, t.schema_name, t.table_name,
           coalesce(sum(CASE WHEN l.reltuples >= 0 AND l.relpages > 0 THEN l.reltuples
                             WHEN l.oid IN (SELECT relid FROM locked) THEN NULL   -- do not wait for it: unknown
                             ELSE pg_relation_size(l.oid) / (28 + (SELECT coalesce(sum(CASE WHEN a.attlen > 0 THEN a.attlen ELSE 32 END), 0)
                                                                    FROM pg_attribute a
                                                                    WHERE a.attrelid = l.oid AND a.attnum > 0 AND NOT a.attisdropped))
                        END) FILTER (WHERE l.relkind <> 'p'), 0) AS est_rows
    FROM tbl t
    JOIN (SELECT oid AS root, oid AS relid FROM tbl UNION ALL SELECT root, relid FROM part WHERE relid <> root) f ON f.root = t.oid
    JOIN pg_class l ON l.oid = f.relid
    GROUP BY t.oid, t.schema_name, t.table_name
)
SELECT schema_name, table_name, est_rows::bigint AS approx_rows
FROM est
WHERE NOT EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conrelid = est.oid AND k.contype = 'p')
ORDER BY approx_rows DESC, schema_name, table_name;
