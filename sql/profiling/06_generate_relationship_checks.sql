-- =====================================================================
-- 06_generate_relationship_checks.sql  ·  prove each join before you trust it
-- =====================================================================
-- INTUITION: every join in a feature pipeline silently assumes a cardinality.
-- If you believe "each order has one review" but some orders have three, a join
-- triples those orders' rows and every SUM/COUNT feature becomes wrong. Orphans
-- (child keys with no parent) vanish in an INNER JOIN and turn into NULLs in a
-- LEFT JOIN. So we measure, for each relationship child -> parent:
--
--   orphan_child_rows        child rows whose key has no parent  (should be 0)
--   childless_parents        parents never referenced            (often fine)
--   max/avg_children_per_parent  1 => one-to-one; > 1 => one-to-many
--   parent_key_duplicates    > 0 means the "parent" key is not unique, so the
--                            join is MANY-TO-MANY: aggregate before joining!
--                            (NULL keys are ignored: UNIQUE permits many NULLs.)
--
-- Covers declared single-column FOREIGN KEYs plus undeclared candidates whose
-- names match exactly and whose parent side is a single-column PK/UNIQUE key
-- (the safe subset of 04_candidate_join_keys). Run the output with \gexec.
-- ---------------------------------------------------------------------

WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
single_col_unique AS (
    SELECT n.nspname AS sch, cl.relname AS tbl, a.attname AS col
    FROM pg_constraint con
    JOIN pg_class cl    ON cl.oid = con.conrelid
    JOIN pg_namespace n ON n.oid = cl.relnamespace
    JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = con.conkey[1]
    WHERE con.contype IN ('p', 'u') AND cardinality(con.conkey) = 1
),
declared AS (
    SELECT n.nspname AS c_sch, cl.relname AS c_tbl, a.attname AS c_col,
           fn.nspname AS p_sch, fcl.relname AS p_tbl, fa.attname AS p_col, 'declared FK' AS origin
    FROM pg_constraint con
    JOIN pg_class cl     ON cl.oid = con.conrelid
    JOIN pg_namespace n  ON n.oid = cl.relnamespace
    JOIN pg_class fcl    ON fcl.oid = con.confrelid
    JOIN pg_namespace fn ON fn.oid = fcl.relnamespace
    JOIN pg_attribute a  ON a.attrelid = con.conrelid  AND a.attnum = con.conkey[1]
    JOIN pg_attribute fa ON fa.attrelid = con.confrelid AND fa.attnum = con.confkey[1]
    WHERE con.contype = 'f' AND cardinality(con.conkey) = 1
      AND n.nspname IN (SELECT schema_name FROM scope)
),
candidates AS (
    SELECT c.table_schema, c.table_name, c.column_name, u.sch, u.tbl, u.col, 'undeclared candidate'
    FROM information_schema.columns c
    JOIN information_schema.tables t
      ON t.table_schema = c.table_schema AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE'
    JOIN single_col_unique u ON u.col = c.column_name AND (u.sch, u.tbl) <> (c.table_schema, c.table_name)
    JOIN information_schema.columns pc
      ON (pc.table_schema, pc.table_name, pc.column_name) = (u.sch, u.tbl, u.col) AND pc.data_type = c.data_type
    WHERE c.table_schema IN (SELECT schema_name FROM scope)
      AND u.sch IN (SELECT schema_name FROM scope)
      AND NOT EXISTS (SELECT 1 FROM single_col_unique s2      -- skip key-to-key (1:1 twins)
                      WHERE (s2.sch, s2.tbl, s2.col) = (c.table_schema, c.table_name, c.column_name))
      AND NOT EXISTS (SELECT 1 FROM declared d
                      WHERE (d.c_sch, d.c_tbl, d.c_col, d.p_sch, d.p_tbl, d.p_col)
                          = (c.table_schema, c.table_name, c.column_name, u.sch, u.tbl, u.col))
),
rels AS (SELECT * FROM declared UNION ALL SELECT * FROM candidates)
SELECT format(
    'WITH child AS (SELECT %3$I AS k FROM %1$I.%2$I), '
    'parent AS (SELECT %6$I AS k FROM %4$I.%5$I), '
    'per_parent AS (SELECT k, count(*) AS n FROM child WHERE k IS NOT NULL GROUP BY k) '
    'SELECT %7$L AS relationship, %8$L AS origin, '
    '(SELECT count(*) FROM child) AS child_rows, '
    '(SELECT count(*) FROM child WHERE k IS NULL) AS child_null_keys, '
    '(SELECT count(*) FROM child c WHERE c.k IS NOT NULL AND NOT EXISTS (SELECT 1 FROM parent p WHERE p.k = c.k)) AS orphan_child_rows, '
    '(SELECT count(*) FROM parent) AS parent_rows, '
    '(SELECT count(k) - count(DISTINCT k) FROM parent) AS parent_key_duplicates, '
    '(SELECT count(*) FROM parent p WHERE NOT EXISTS (SELECT 1 FROM per_parent c WHERE c.k = p.k)) AS childless_parents, '
    '(SELECT max(n) FROM per_parent) AS max_children_per_parent, '
    '(SELECT round(avg(n), 3) FROM per_parent) AS avg_children_per_parent',
    c_sch, c_tbl, c_col, p_sch, p_tbl, p_col,
    format('%s.%s.%s -> %s.%s.%s', c_sch, c_tbl, c_col, p_sch, p_tbl, p_col), origin) AS sql
FROM rels
ORDER BY origin, c_tbl, c_col;
