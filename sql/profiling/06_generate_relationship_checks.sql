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
--   orphan_rate              orphans / child rows that have a key
--   childless_parents        parents (with a key) never referenced (often fine)
--   max/avg_children_per_parent  over parents that DO have children:
--                            1 => one-to-one; > 1 => one-to-many
--   parent_null_keys         parent rows whose key is NULL. NULL never equals
--                            anything, so these rows can never be joined to.
--   parent_key_duplicates    always 0 here, by construction: every parent key in
--                            this file is a PRIMARY KEY, UNIQUE constraint or
--                            unique index, so joining to it cannot duplicate
--                            child rows. Many-to-many look-alikes (no unique
--                            side) are listed by 04: aggregate before joining!
--
-- Covers declared FOREIGN KEYs (composite ones as a whole key), plus undeclared
-- candidates whose parent side is a single-column PK/UNIQUE key: same column
-- name (never the generic "id"), or the <entity>_id -> <entity>.id convention.
-- A name that does not look like a key (status, name, email, ...) and sits in
-- more than 12 tables is not paired: one lookup table with a UNIQUE "status"
-- would otherwise send a scan to every table that has a status column. Query 3
-- of 04 lists those names.
-- Constraint copies that PostgreSQL keeps for each partition are skipped, and
-- a partitioned table is checked once, as a whole. Run the output with \gexec.
--
-- BIG CHILD TABLES: a child estimated above fe.sample_rows (see 00) is read as a
-- block sample. Orphans are then counted in the sample and scaled up
-- (est_orphan_rows_in_table); the max children seen is only a lower bound, and
-- childless parents and the average cannot be measured from a sample (NULL).
-- Parents are always read in full, through their unique index. A never-analysed
-- child that another session holds locked while you generate is not measured
-- (see 01) and counts as small.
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
src AS (      -- the block-sample clause for big child tables
    SELECT e.*, e.est_rows > lim.cut AS sampled,
           CASE WHEN e.est_rows > lim.cut
                THEN format(' TABLESAMPLE SYSTEM (%s) REPEATABLE (42)', least(greatest(round(100 * lim.n / e.est_rows, 4), 0.0001), 100))
                ELSE '' END AS sample_clause
    FROM est e
    CROSS JOIN (SELECT coalesce(nullif(current_setting('fe.sample_threshold', true), '')::numeric, 1000000) AS cut,
                       coalesce(nullif(current_setting('fe.sample_rows', true), '')::numeric, 200000) AS n) lim
),
uniq AS (     -- columns that are unique on their own: PK, UNIQUE constraint or plain unique index
    SELECT i.indrelid AS relid, i.indkey[0] AS attnum
    FROM pg_index i
    WHERE i.indisunique AND i.indisvalid AND i.indnkeyatts = 1
      AND i.indpred IS NULL AND i.indexprs IS NULL   -- not partial, not on an expression
),
generic AS (  -- names that do not look like keys yet sit in more than 12 tables in scope (as in 04)
    SELECT a.attname
    FROM src s
    JOIN pg_attribute a ON a.attrelid = s.oid AND a.attnum > 0 AND NOT a.attisdropped
    WHERE a.attname !~* '(_id|_key|_uuid|_code|_hash)$|zip|postcode'
      AND a.atttypid NOT IN ('date'::regtype, 'timestamp'::regtype, 'timestamptz'::regtype,
                             'bool'::regtype, 'float4'::regtype, 'float8'::regtype)
    GROUP BY a.attname
    HAVING count(*) > 12                                   -- a table has each column name once
),
fk AS (       -- foreign keys as declared; conparentid <> 0 marks the per-partition copies
    SELECT con.conrelid AS c_oid, con.confrelid AS p_oid, con.conkey, con.confkey
    FROM pg_constraint con
    WHERE con.contype = 'f' AND con.conparentid = 0
),
declared AS (
    SELECT 'declared FK' AS origin, f.c_oid, f.p_oid,
           ARRAY(SELECT a.attname FROM unnest(f.conkey) WITH ORDINALITY AS k(att, ord)
                 JOIN pg_attribute a ON a.attrelid = f.c_oid AND a.attnum = k.att ORDER BY k.ord) AS c_cols,
           ARRAY(SELECT a.attname FROM unnest(f.confkey) WITH ORDINALITY AS k(att, ord)
                 JOIN pg_attribute a ON a.attrelid = f.p_oid AND a.attnum = k.att ORDER BY k.ord) AS p_cols
    FROM fk f
    WHERE f.c_oid IN (SELECT oid FROM src)        -- the child is a table in scope (partitions are not)
),
candidates AS (
    SELECT 'undeclared candidate' AS origin, c.oid AS c_oid, p.oid AS p_oid,
           ARRAY[ca.attname] AS c_cols, ARRAY[pa.attname] AS p_cols
    FROM src c
    JOIN pg_attribute ca ON ca.attrelid = c.oid AND ca.attnum > 0 AND NOT ca.attisdropped
    JOIN uniq u          ON u.relid <> c.oid
    JOIN src p           ON p.oid = u.relid       -- the parent is a table in scope too
    JOIN pg_attribute pa ON pa.attrelid = u.relid AND pa.attnum = u.attnum
    WHERE ca.atttypid = pa.atttypid
      -- equal timestamps, booleans or floats are coincidences, not keys
      AND ca.atttypid NOT IN ('date'::regtype, 'timestamp'::regtype, 'timestamptz'::regtype,
                              'bool'::regtype, 'float4'::regtype, 'float8'::regtype)
      AND (   (ca.attname = pa.attname AND ca.attname <> 'id'     -- every table has its own "id"
               AND ca.attname NOT IN (SELECT attname FROM generic))
           OR (pa.attname = 'id' AND ca.attname ~ '_id$' AND p.table_schema = c.table_schema
               AND p.table_name IN (left(ca.attname, -3), left(ca.attname, -3) || 's',
                                    left(ca.attname, -3) || 'es',
                                    regexp_replace(left(ca.attname, -3), 'y$', 'ies'))))
      AND NOT EXISTS (SELECT 1 FROM uniq s2              -- skip key-to-key (1:1 twins)
                      WHERE s2.relid = c.oid AND s2.attnum = ca.attnum)
      AND NOT EXISTS (SELECT 1 FROM fk f CROSS JOIN LATERAL unnest(f.conkey, f.confkey) AS k(att, fatt)
                      WHERE f.c_oid = c.oid AND f.p_oid = u.relid AND k.att = ca.attnum AND k.fatt = u.attnum)
),
rels AS (     -- both kinds, limited to keys you may read on both sides
    SELECT r.origin, r.c_cols, r.p_cols, c.table_schema AS c_sch, c.table_name AS c_tbl, c.relkind AS c_kind,
           c.sampled, c.sample_clause, c.est_rows, pn.nspname AS p_sch, pc.relname AS p_tbl, pc.relkind AS p_kind
    FROM (SELECT * FROM declared UNION ALL SELECT * FROM candidates) r
    JOIN src c           ON c.oid = r.c_oid
    JOIN pg_class pc     ON pc.oid = r.p_oid
    JOIN pg_namespace pn ON pn.oid = pc.relnamespace
    WHERE (SELECT bool_and(has_column_privilege(r.c_oid, x, 'SELECT')) FROM unnest(r.c_cols) AS x)
      AND (SELECT bool_and(has_column_privilege(r.p_oid, x, 'SELECT')) FROM unnest(r.p_cols) AS x)
      AND has_schema_privilege(pn.oid, 'USAGE')   -- a declared parent may live in a schema outside scope
),
parts AS (    -- the pieces of each statement; a composite key compares column by column
    SELECT r.*,
           (SELECT string_agg(format('t.%I AS k%s', x, n), ', ' ORDER BY n) FROM unnest(r.c_cols) WITH ORDINALITY AS u(x, n)) AS child_sel,
           (SELECT string_agg(format('c.k%s', n), ', ' ORDER BY n) FROM unnest(r.c_cols) WITH ORDINALITY AS u(x, n)) AS c_keys,
           (SELECT string_agg(format('c.k%s IS NOT NULL', n), ' AND ' ORDER BY n) FROM unnest(r.c_cols) WITH ORDINALITY AS u(x, n)) AS c_has_key,
           (SELECT string_agg(format('p.%I = c.k%s', x, n), ' AND ' ORDER BY n) FROM unnest(r.p_cols) WITH ORDINALITY AS u(x, n)) AS eq,
           (SELECT string_agg(format('p.%I IS NOT NULL', x), ' AND ' ORDER BY n) FROM unnest(r.p_cols) WITH ORDINALITY AS u(x, n)) AS p_has_key,
           format('%s%I.%I AS t', CASE WHEN r.c_kind = 'r' THEN 'ONLY ' ELSE '' END, r.c_sch, r.c_tbl) || r.sample_clause AS c_from,
           format('%s%I.%I AS p', CASE WHEN r.p_kind = 'r' THEN 'ONLY ' ELSE '' END, r.p_sch, r.p_tbl) AS p_from,
           format('%s.%s(%s) -> %s.%s(%s)', r.c_sch, r.c_tbl, array_to_string(r.c_cols, ', '),
                  r.p_sch, r.p_tbl, array_to_string(r.p_cols, ', ')) AS label
    FROM rels r
)
SELECT format(
    'WITH child AS (SELECT %1$s FROM %2$s), '
    'matched AS (SELECT %3$s, count(*) AS n FROM child c '
                'WHERE %4$s AND EXISTS (SELECT 1 FROM %5$s WHERE %6$s) GROUP BY %3$s) '
    'SELECT %7$L AS relationship, %8$L AS origin, %9$L::boolean AS child_sampled, '
    '(SELECT count(*) FROM child) AS child_rows, '
    '(SELECT count(*) FROM child c WHERE NOT (%4$s)) AS child_null_keys, '
    'o.orphan_child_rows, '
    'round(o.orphan_child_rows::numeric / nullif((SELECT count(*) FROM child c WHERE %4$s), 0), 4) AS orphan_rate, '
    '%10$s AS est_orphan_rows_in_table, '
    '(SELECT count(*) FROM %5$s) AS parent_rows, '
    '(SELECT count(*) FROM %5$s WHERE NOT (%11$s)) AS parent_null_keys, '
    '0 AS parent_key_duplicates, '
    '%12$s AS childless_parents, '
    'm.max_n AS max_children_per_parent, '
    '%13$s AS avg_children_per_parent, '
    'CASE WHEN m.max_n IS NULL THEN ''no matches'' WHEN m.max_n = 1 THEN %14$L ELSE %15$L END AS cardinality '
    'FROM (SELECT count(*) AS orphan_child_rows FROM child c '
          'WHERE %4$s AND NOT EXISTS (SELECT 1 FROM %5$s WHERE %6$s)) AS o '
    'CROSS JOIN (SELECT max(n) AS max_n, round(avg(n), 3) AS avg_n FROM matched) AS m',
    child_sel, c_from, c_keys, c_has_key, p_from, eq, label, origin, sampled,
    CASE WHEN sampled
         THEN format('round(o.orphan_child_rows::numeric / nullif((SELECT count(*) FROM child), 0) * %s)', round(est_rows))
         ELSE 'o.orphan_child_rows' END,
    p_has_key,
    CASE WHEN sampled THEN 'NULL::bigint'
         ELSE format('(SELECT count(*) FROM %s WHERE %s AND NOT EXISTS (SELECT 1 FROM matched c WHERE %s))', p_from, p_has_key, eq) END,
    CASE WHEN sampled THEN 'NULL::numeric' ELSE 'm.avg_n' END,
    CASE WHEN sampled THEN 'one-to-one in the sample (not proven)' ELSE 'one-to-one' END,
    CASE WHEN sampled THEN 'one-to-many (max seen in a sample: a lower bound)' ELSE 'one-to-many' END) AS sql
FROM parts
ORDER BY origin, c_sch, c_tbl, label;
