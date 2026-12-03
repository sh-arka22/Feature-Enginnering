-- =====================================================================
-- 04_candidate_join_keys.sql  ·  relationships nobody declared
-- =====================================================================
-- INTUITION: designers often skip FOREIGN KEY constraints, yet the
-- relationships still exist in the data. Two cheap clues reveal them:
--   (a) identical column names in different tables (orders.customer_id and
--       customers.customer_id), and
--   (b) names that match once a table prefix is stripped
--       (customer_zip_code_prefix vs geolocation_zip_code_prefix).
-- A candidate becomes a *confirmed* relationship only after a data check:
-- run 06_generate_relationship_checks.sql to count orphans and cardinality.
--
-- READ THE RESULT:
--   right_is_unique   TRUE when the right-hand column alone is a PK/UNIQUE key,
--                     i.e. the join is many-to-one (safe: no row duplication).
--                     FALSE means a many-to-many join that can explode row counts.
--   already_declared  TRUE when an FK already covers the pair.
-- ---------------------------------------------------------------------

WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
cols AS (
    SELECT c.table_schema, c.table_name, c.column_name, c.data_type,
           regexp_replace(c.column_name, '^[a-z0-9]+_', '') AS stripped_name
    FROM information_schema.columns c
    JOIN information_schema.tables t
      ON t.table_schema = c.table_schema AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE'
    WHERE c.table_schema IN (SELECT schema_name FROM scope)
),
single_col_unique AS (   -- columns that are, on their own, a PRIMARY KEY or UNIQUE key
    SELECT n.nspname AS table_schema, cl.relname AS table_name, a.attname AS column_name
    FROM pg_constraint con
    JOIN pg_class cl    ON cl.oid = con.conrelid
    JOIN pg_namespace n ON n.oid = cl.relnamespace
    JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = con.conkey[1]
    WHERE con.contype IN ('p', 'u') AND cardinality(con.conkey) = 1
),
declared_fk AS (
    SELECT n.nspname AS table_schema, cl.relname AS table_name, a.attname AS column_name,
           fn.nspname AS ref_schema, fcl.relname AS ref_table, fa.attname AS ref_column
    FROM pg_constraint con
    JOIN pg_class cl     ON cl.oid = con.conrelid
    JOIN pg_namespace n  ON n.oid = cl.relnamespace
    JOIN pg_class fcl    ON fcl.oid = con.confrelid
    JOIN pg_namespace fn ON fn.oid = fcl.relnamespace
    JOIN pg_attribute a  ON a.attrelid = con.conrelid  AND a.attnum = con.conkey[1]
    JOIN pg_attribute fa ON fa.attrelid = con.confrelid AND fa.attnum = con.confkey[1]
    WHERE con.contype = 'f' AND cardinality(con.conkey) = 1
)
SELECT l.table_schema || '.' || l.table_name AS left_table,
       l.column_name                          AS left_column,
       r.table_schema || '.' || r.table_name AS right_table,
       r.column_name                          AS right_column,
       CASE WHEN l.column_name = r.column_name THEN 'same name' ELSE 'same name after prefix' END AS match_rule,
       (u.column_name IS NOT NULL)            AS right_is_unique,
       EXISTS (SELECT 1 FROM declared_fk f
               WHERE (f.table_schema, f.table_name, f.column_name, f.ref_schema, f.ref_table, f.ref_column)
                   = (l.table_schema, l.table_name, l.column_name, r.table_schema, r.table_name, r.column_name)
              ) AS already_declared
FROM cols l
JOIN cols r
  ON (l.table_schema, l.table_name) <> (r.table_schema, r.table_name)
 AND l.data_type = r.data_type
 AND (l.column_name = r.column_name
      OR (length(l.stripped_name) >= 8 AND l.stripped_name = r.stripped_name))
LEFT JOIN single_col_unique u
  ON (u.table_schema, u.table_name, u.column_name) = (r.table_schema, r.table_name, r.column_name)
LEFT JOIN single_col_unique lu
  ON (lu.table_schema, lu.table_name, lu.column_name) = (l.table_schema, l.table_name, l.column_name)
-- Show each pair once: either many-to-one (right side unique, left side not),
-- or, for many-to-many look-alikes, only in alphabetical order.
WHERE (u.column_name IS NOT NULL AND lu.column_name IS NULL)
   OR (u.column_name IS NULL AND lu.column_name IS NULL AND (l.table_name, l.column_name) < (r.table_name, r.column_name))
ORDER BY already_declared, right_is_unique DESC, left_table, left_column;
