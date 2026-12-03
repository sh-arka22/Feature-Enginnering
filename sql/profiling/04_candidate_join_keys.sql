-- =====================================================================
-- 04_candidate_join_keys.sql  ·  relationships nobody declared
-- =====================================================================
-- INTUITION: designers often skip FOREIGN KEY constraints, yet the
-- relationships still exist in the data. Three cheap clues reveal them:
--   (a) identical column names in different tables (orders.customer_id and
--       customers.customer_id),
--   (b) names that match once a table prefix is stripped
--       (customer_zip_code_prefix vs geolocation_zip_code_prefix), and
--   (c) the ORM convention <entity>_id -> <entity>.id (orders.customer_id ->
--       customers.id), common in Rails and Django databases.
-- A candidate becomes a *confirmed* relationship only after a data check:
-- run 06_generate_relationship_checks.sql to count orphans and cardinality.
--
-- WHAT IS LEFT OUT ON PURPOSE (it would only be noise):
--   * a bare column called "id" matched by name: every table has its own id,
--     and orders.id has nothing to do with customers.id;
--   * a generic name that does not look like a key (status, name, email, ...)
--     and is carried by more than 12 tables (also after a prefix is stripped):
--     if one lookup table happens to have it UNIQUE, every other table would
--     "match" it. Query 3 lists these names, so you can still check one by
--     hand if it really is a key;
--   * dates, timestamps, booleans, floats, json/xml/geometric types and arrays:
--     equal values there are coincidences, not keys;
--   * partitions: they belong to their partitioned parent, which stands for
--     the whole table (and the per-partition copies of constraints are skipped).
--
-- READ THE RESULT:
--   Query 1  many-to-one candidates: the right-hand column alone is a PRIMARY KEY,
--            a UNIQUE constraint or a unique index, so joining to it cannot
--            duplicate left-hand rows. already_declared = an FK covers the pair.
--   Query 2  key-like names (…_id, …_key, …_code, zip, …) found in several tables
--            but unique in NONE of them. A join on such a column is many-to-many
--            and multiplies rows: aggregate one side to one row per key first.
--            One row per name, however many tables share it.
--   Query 3  generic names left unpaired on purpose (see above), with the tables
--            where the name is unique, if any.
-- ---------------------------------------------------------------------

WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
cols AS (      -- joinable columns of the tables in scope (partitions folded into their parent)
    SELECT c.table_schema, c.table_name, c.column_name, c.data_type, c.udt_name,
           regexp_replace(c.column_name, '^[a-z0-9]+_', '') AS stripped_name
    FROM information_schema.columns c
    JOIN pg_namespace n ON n.nspname = c.table_schema
    JOIN pg_class cl    ON cl.relnamespace = n.oid AND cl.relname = c.table_name
    WHERE cl.relkind IN ('r', 'p') AND NOT cl.relispartition
      AND c.table_schema IN (SELECT schema_name FROM scope)
      AND c.data_type NOT IN ('date', 'timestamp without time zone', 'timestamp with time zone', 'boolean',
                              'real', 'double precision', 'json', 'xml', 'point', 'line', 'lseg', 'box',
                              'path', 'polygon', 'circle', 'ARRAY')
),
generic AS (   -- names that do not look like keys yet sit in more than 12 tables: never paired by name
    SELECT 'full' AS form, column_name AS name FROM cols
    WHERE column_name !~* '(_id|_key|_uuid|_code|_hash)$|zip|postcode'
    GROUP BY column_name HAVING count(*) > 12                 -- a table has each column name once
    UNION ALL
    SELECT 'stripped', stripped_name FROM cols
    WHERE length(stripped_name) >= 8 AND stripped_name !~* '(_id|_key|_uuid|_code|_hash)$|zip|postcode'
    GROUP BY stripped_name HAVING count(DISTINCT (table_schema, table_name)) > 12
),
single_col_unique AS (   -- columns that are unique on their own: PK, UNIQUE constraint or plain unique index
    SELECT n.nspname AS table_schema, cl.relname AS table_name, a.attname AS column_name
    FROM pg_index i
    JOIN pg_class cl    ON cl.oid = i.indrelid
    JOIN pg_namespace n ON n.oid = cl.relnamespace
    JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
    WHERE i.indisunique AND i.indisvalid AND i.indnkeyatts = 1
      AND i.indpred IS NULL AND i.indexprs IS NULL   -- not partial, not on an expression
      AND NOT cl.relispartition
),
declared_fk AS (         -- every column pair of every declared FK, composite keys included
    SELECT n.nspname AS table_schema, cl.relname AS table_name, a.attname AS column_name,
           fn.nspname AS ref_schema, fcl.relname AS ref_table, fa.attname AS ref_column
    FROM pg_constraint con
    CROSS JOIN LATERAL unnest(con.conkey, con.confkey) AS k(att, fatt)
    JOIN pg_class cl     ON cl.oid = con.conrelid
    JOIN pg_namespace n  ON n.oid = cl.relnamespace
    JOIN pg_class fcl    ON fcl.oid = con.confrelid
    JOIN pg_namespace fn ON fn.oid = fcl.relnamespace
    JOIN pg_attribute a  ON a.attrelid = con.conrelid  AND a.attnum = k.att
    JOIN pg_attribute fa ON fa.attrelid = con.confrelid AND fa.attnum = k.fatt
    WHERE con.contype = 'f'
      AND con.conparentid = 0       -- skip the copies PostgreSQL makes for each partition
      AND NOT cl.relispartition
)
SELECT l.table_schema || '.' || l.table_name AS left_table,
       l.column_name                          AS left_column,
       r.table_schema || '.' || r.table_name AS right_table,
       r.column_name                          AS right_column,
       CASE WHEN l.column_name = r.column_name THEN 'same name'
            WHEN r.column_name = 'id'          THEN '<entity>_id -> <entity>.id'
            ELSE 'same name after prefix' END AS match_rule,
       EXISTS (SELECT 1 FROM declared_fk f
               WHERE (f.table_schema, f.table_name, f.column_name, f.ref_schema, f.ref_table, f.ref_column)
                   = (l.table_schema, l.table_name, l.column_name, r.table_schema, r.table_name, r.column_name)
              ) AS already_declared
FROM cols l
JOIN cols r
  ON (l.table_schema, l.table_name) <> (r.table_schema, r.table_name)
 AND (l.data_type, l.udt_name) = (r.data_type, r.udt_name)
 AND (   (l.column_name = r.column_name AND l.column_name <> 'id'
          AND l.column_name NOT IN (SELECT name FROM generic WHERE form = 'full'))
      OR (length(l.stripped_name) >= 8 AND l.stripped_name = r.stripped_name
          AND l.stripped_name NOT IN (SELECT name FROM generic WHERE form = 'stripped'))
      OR (r.column_name = 'id' AND l.column_name ~ '_id$' AND l.table_schema = r.table_schema
          AND r.table_name IN (left(l.column_name, -3), left(l.column_name, -3) || 's',
                               left(l.column_name, -3) || 'es',
                               regexp_replace(left(l.column_name, -3), 'y$', 'ies'))))
JOIN single_col_unique u
  ON (u.table_schema, u.table_name, u.column_name) = (r.table_schema, r.table_name, r.column_name)
-- the left side must NOT be unique itself (key-to-key twins are 1:1 copies, not a lookup)
WHERE NOT EXISTS (SELECT 1 FROM single_col_unique lu
                  WHERE (lu.table_schema, lu.table_name, lu.column_name) = (l.table_schema, l.table_name, l.column_name))
ORDER BY already_declared, left_table, left_column, right_table;


-- Many-to-many look-alikes: one row per key-like name that is unique nowhere.
WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
cols AS (
    SELECT c.table_schema, c.table_name, c.column_name, c.data_type, c.udt_name,
           regexp_replace(c.column_name, '^[a-z0-9]+_', '') AS stripped_name
    FROM information_schema.columns c
    JOIN pg_namespace n ON n.nspname = c.table_schema
    JOIN pg_class cl    ON cl.relnamespace = n.oid AND cl.relname = c.table_name
    WHERE cl.relkind IN ('r', 'p') AND NOT cl.relispartition
      AND c.table_schema IN (SELECT schema_name FROM scope)
      AND c.column_name <> 'id'
      AND c.column_name ~* '(_id|_key|_uuid|_code|_hash)$|zip|postcode'   -- key-like names only
      AND c.data_type NOT IN ('date', 'timestamp without time zone', 'timestamp with time zone', 'boolean',
                              'real', 'double precision', 'json', 'xml', 'ARRAY')
),
single_col_unique AS (
    SELECT n.nspname AS table_schema, cl.relname AS table_name, a.attname AS column_name
    FROM pg_index i
    JOIN pg_class cl    ON cl.oid = i.indrelid
    JOIN pg_namespace n ON n.oid = cl.relnamespace
    JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
    WHERE i.indisunique AND i.indisvalid AND i.indnkeyatts = 1
      AND i.indpred IS NULL AND i.indexprs IS NULL
      AND NOT cl.relispartition
),
composite_fk_cols AS (   -- columns of declared multi-column FKs: 06 measures those keys as a whole
    SELECT con.conrelid AS relid, k.att AS attnum
    FROM pg_constraint con CROSS JOIN LATERAL unnest(con.conkey) AS k(att)
    WHERE con.contype = 'f' AND con.conparentid = 0 AND cardinality(con.conkey) > 1
    UNION
    SELECT con.confrelid, k.att
    FROM pg_constraint con CROSS JOIN LATERAL unnest(con.confkey) AS k(att)
    WHERE con.contype = 'f' AND con.conparentid = 0 AND cardinality(con.confkey) > 1
),
named AS (
    SELECT c.*,
           CASE WHEN length(c.stripped_name) >= 8 THEN c.stripped_name ELSE c.column_name END AS key_name,
           EXISTS (SELECT 1 FROM single_col_unique u
                   WHERE (u.table_schema, u.table_name, u.column_name) = (c.table_schema, c.table_name, c.column_name)) AS is_unique
    FROM cols c
    WHERE NOT EXISTS (SELECT 1 FROM composite_fk_cols f
                      JOIN pg_class fc ON fc.oid = f.relid
                      JOIN pg_namespace fn ON fn.oid = fc.relnamespace
                      JOIN pg_attribute fa ON fa.attrelid = f.relid AND fa.attnum = f.attnum
                      WHERE (fn.nspname, fc.relname, fa.attname) = (c.table_schema, c.table_name, c.column_name))
)
SELECT key_name,
       data_type,
       count(DISTINCT (table_schema, table_name)) AS n_tables,
       array_to_string((array_agg(table_schema || '.' || table_name || '.' || column_name
                                  ORDER BY table_schema, table_name, column_name))[1:20], ', ')
         || CASE WHEN count(*) > 20 THEN format(' ... and %s more', count(*) - 20) ELSE '' END AS appears_in,
       'unique in none of these tables: a join on it is many-to-many, aggregate one side first' AS verdict
FROM named
GROUP BY key_name, data_type, udt_name
HAVING count(DISTINCT (table_schema, table_name)) >= 2
   AND NOT bool_or(is_unique)
ORDER BY n_tables DESC, key_name;


-- Generic names left unpaired on purpose: not key-like, and in more than 12 tables.
WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
cols AS (      -- the same joinable columns as Query 1
    SELECT c.table_schema, c.table_name, c.column_name
    FROM information_schema.columns c
    JOIN pg_namespace n ON n.nspname = c.table_schema
    JOIN pg_class cl    ON cl.relnamespace = n.oid AND cl.relname = c.table_name
    WHERE cl.relkind IN ('r', 'p') AND NOT cl.relispartition
      AND c.table_schema IN (SELECT schema_name FROM scope)
      AND c.column_name !~* '(_id|_key|_uuid|_code|_hash)$|zip|postcode'
      AND c.data_type NOT IN ('date', 'timestamp without time zone', 'timestamp with time zone', 'boolean',
                              'real', 'double precision', 'json', 'xml', 'point', 'line', 'lseg', 'box',
                              'path', 'polygon', 'circle', 'ARRAY')
),
single_col_unique AS (   -- DISTINCT: a column may carry both a PK and a unique index
    SELECT DISTINCT n.nspname AS table_schema, cl.relname AS table_name, a.attname AS column_name
    FROM pg_index i
    JOIN pg_class cl    ON cl.oid = i.indrelid
    JOIN pg_namespace n ON n.oid = cl.relnamespace
    JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
    WHERE i.indisunique AND i.indisvalid AND i.indnkeyatts = 1
      AND i.indpred IS NULL AND i.indexprs IS NULL
      AND NOT cl.relispartition
)
SELECT c.column_name AS name,
       count(*) AS n_tables,
       string_agg(u.table_schema || '.' || u.table_name, ', ' ORDER BY u.table_schema, u.table_name) AS unique_in,
       'not paired by name: generic and widespread; if it really is a key, adapt a statement from 06 by hand' AS note
FROM cols c
LEFT JOIN single_col_unique u USING (table_schema, table_name, column_name)
GROUP BY c.column_name
HAVING count(*) > 12
ORDER BY n_tables DESC, name;
