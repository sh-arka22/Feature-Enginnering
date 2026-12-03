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
  AND n.nspname IN (SELECT schema_name FROM scope)
ORDER BY schema_name, table_name, con.contype DESC, constraint_name;


-- Tables whose grain is undeclared (no primary key).
WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
)
SELECT n.nspname AS schema_name, c.relname AS table_name, c.reltuples::bigint AS approx_rows
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE c.relkind IN ('r', 'p')
  AND n.nspname IN (SELECT schema_name FROM scope)
  AND NOT EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conrelid = c.oid AND k.contype = 'p')
ORDER BY approx_rows DESC;
