-- =====================================================================
-- 05_generate_column_profiles.sql  ·  SQL that writes SQL (exact profiles)
-- =====================================================================
-- INTUITION: pg_stats (file 02) is a sample-based estimate. To get EXACT numbers
-- we must scan the data, and we would rather not hand-type one query per
-- column. So these queries read the catalogue and *generate* the profiling
-- SQL for every column. Each row returned is a ready-to-run statement.
--
-- HOW TO RUN THE GENERATED SQL:
--   psql     : replace the final ';' of a generator with \gexec and psql runs
--              every generated statement for you.
--   pgAdmin / DBeaver : copy the generated statements into a new editor tab.
--   Python   : src/fe/profile_db.py does all of this automatically.
--
-- ONE SCAN PER 8 COLUMNS: each generated statement profiles up to eight
-- columns of one table in a single pass, then unpivots the answers into one
-- row per column (CROSS JOIN LATERAL (VALUES ...)). A wide table therefore
-- costs a handful of scans instead of one per column, while no statement
-- grows so big that it runs out of memory or hits PostgreSQL's limits.
--
-- SAFETY: a table whose estimated row count (the never -1 estimate explained
-- in 01_inventory.sql) exceeds fe.sample_threshold (default 1,000,000; see 00)
-- is profiled on a TABLESAMPLE SYSTEM block sample of about fe.sample_rows rows
-- (default 200,000: every DISTINCT and percentile sorts its rows, and big sorts
-- spill to temporary files on the server, so a modest sample is kinder),
-- REPEATABLE so reruns match. Plain tables are read with ONLY, so the rows of
-- inheritance children are not counted twice; a partitioned parent is read as
-- one table (its partitions are not profiled again separately). Columns you
-- may not SELECT are skipped. A never-analysed table that another session
-- holds locked while you generate (see 01) is not measured and counts as
-- small; its statements wait for that lock (up to lock_timeout) when run.
-- format('%I') quotes identifiers, so odd table/column names cannot break or
-- inject into the generated SQL.
-- ---------------------------------------------------------------------

-- Generator 1: completeness and cardinality for EVERY column.
-- Output per column: rows, non-null, null rate, distinct count, min, max
-- (min/max cut to 80 characters so long texts stay readable).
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
src AS (      -- how each table is read: ONLY for plain tables, a block sample when it is big
    SELECT e.*, e.est_rows > lim.cut AS sampled,
           format('%s%I.%I AS t', CASE WHEN e.relkind = 'r' THEN 'ONLY ' ELSE '' END, e.table_schema, e.table_name)
           || CASE WHEN e.est_rows > lim.cut
                   THEN format(' TABLESAMPLE SYSTEM (%s) REPEATABLE (42)', least(greatest(round(100 * lim.n / e.est_rows, 4), 0.0001), 100))
                   ELSE '' END AS from_clause
    FROM est e
    CROSS JOIN (SELECT coalesce(nullif(current_setting('fe.sample_threshold', true), '')::numeric, 1000000) AS cut,
                       coalesce(nullif(current_setting('fe.sample_rows', true), '')::numeric, 200000) AS n) lim
),
cols AS (     -- readable columns; the type is resolved through domains, and citext/enums recognised
    SELECT s.oid, s.table_schema, s.table_name, s.from_clause, s.sampled, a.attnum, a.attname AS column_name,
           format_type(a.atttypid, NULL) AS data_type,
           bt.typname AS base_type, bt.typtype = 'e' AS is_enum,
           coalesce(et.typname, bt.typname) AS elem_type          -- for arrays: the element type
    FROM src s
    JOIN pg_attribute a  ON a.attrelid = s.oid AND a.attnum > 0 AND NOT a.attisdropped
    JOIN pg_type ty      ON ty.oid = a.atttypid
    JOIN pg_type bt      ON bt.oid = CASE WHEN ty.typtype = 'd' THEN ty.typbasetype ELSE ty.oid END
    LEFT JOIN pg_type et ON et.oid = bt.typelem AND bt.typcategory = 'A'
    WHERE has_column_privilege(s.oid, a.attnum, 'SELECT')
),
batch AS (
    SELECT c.*,
           row_number() OVER w AS i,
           (row_number() OVER w - 1) / 8 AS batch_no,
           -- DISTINCT needs an equality operator: json, xml and geometric types (and arrays of them) have none
           c.elem_type NOT IN ('json', 'xml', 'point', 'line', 'lseg', 'box', 'path', 'polygon', 'circle') AS has_equality,
           -- min/max only for types with a natural order
           (c.base_type IN ('int2', 'int4', 'int8', 'numeric', 'float4', 'float8', 'text', 'varchar', 'bpchar',
                            'citext', 'date', 'timestamp', 'timestamptz') OR c.is_enum) AS orderable
    FROM cols c
    WINDOW w AS (PARTITION BY c.oid ORDER BY c.attnum)
)
SELECT format(
    'SELECT %L AS table_name, v.column_name, v.data_type, %L::boolean AS sampled, agg.n_rows, v.n_non_null, '
    'round(1 - v.n_non_null::numeric / nullif(agg.n_rows, 0), 4) AS null_rate, '
    'v.n_distinct, v.min_value, v.max_value '
    'FROM (SELECT count(*) AS n_rows, %s FROM %s) AS agg '
    'CROSS JOIN LATERAL (VALUES %s) AS v(pos, column_name, data_type, n_non_null, n_distinct, min_value, max_value) '
    'ORDER BY v.pos',
    table_schema || '.' || table_name, sampled,
    string_agg(format('count(t.%1$I) AS c%2$s, %3$s AS d%2$s, %4$s AS lo%2$s, %5$s AS hi%2$s',
                      column_name, i,
                      CASE WHEN has_equality THEN format('count(DISTINCT t.%I)', column_name) ELSE 'NULL::bigint' END,
                      CASE WHEN orderable THEN format('left(min(t.%I)::text, 80)', column_name) ELSE 'NULL::text' END,
                      CASE WHEN orderable THEN format('left(max(t.%I)::text, 80)', column_name) ELSE 'NULL::text' END),
               ', ' ORDER BY i),
    from_clause,
    string_agg(format('(%1$s, %2$L, %3$L, agg.c%1$s, agg.d%1$s, agg.lo%1$s, agg.hi%1$s)', i, column_name, data_type),
               ', ' ORDER BY i)) AS sql
FROM batch
GROUP BY oid, table_schema, table_name, from_clause, sampled, batch_no
ORDER BY table_schema, table_name, batch_no;


-- Generator 2: distribution shape for every NUMERIC column.
-- Percentiles show spread robustly; skewness says whether a log/Yeo-Johnson
-- transform is worth trying (|skew| > 1 is strongly skewed); excess kurtosis
-- > 3 warns of heavy tails/outliers; share_zero exposes zero-inflation.
-- Floating-point and numeric columns can hold NaN and ±Infinity: those are
-- counted in n_nan_or_infinite and kept out of every statistic (one Infinity
-- would otherwise turn the mean and spread into Infinity or NaN). A constant
-- column has no shape, so its skewness and kurtosis are left empty rather
-- than computed from rounding noise.
WITH RECURSIVE scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
    -- A schema you may not USE makes every scan inside it fail, so it is left out here
    -- (file 00 names it in schemas_not_usable). The exact-name match keeps "Sales" and sales apart.
    WHERE EXISTS (SELECT 1 FROM pg_namespace ns WHERE ns.nspname = trim(s) AND has_schema_privilege(ns.oid, 'USAGE'))
),
tbl AS (
    SELECT c.oid, n.nspname AS table_schema, c.relname AS table_name, c.relkind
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
locked AS (   -- tables another session holds, or queues for, in ACCESS EXCLUSIVE mode (see 01)
    SELECT k.relation AS relid FROM pg_locks k
    WHERE k.locktype = 'relation' AND k.mode = 'AccessExclusiveLock'
      AND k.database = (SELECT oid FROM pg_database WHERE datname = current_database())
),
est AS (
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
src AS (
    SELECT e.*, e.est_rows > lim.cut AS sampled,
           format('%s%I.%I AS t', CASE WHEN e.relkind = 'r' THEN 'ONLY ' ELSE '' END, e.table_schema, e.table_name)
           || CASE WHEN e.est_rows > lim.cut
                   THEN format(' TABLESAMPLE SYSTEM (%s) REPEATABLE (42)', least(greatest(round(100 * lim.n / e.est_rows, 4), 0.0001), 100))
                   ELSE '' END AS from_clause
    FROM est e
    CROSS JOIN (SELECT coalesce(nullif(current_setting('fe.sample_threshold', true), '')::numeric, 1000000) AS cut,
                       coalesce(nullif(current_setting('fe.sample_rows', true), '')::numeric, 200000) AS n) lim
),
batch AS (
    SELECT s.oid, s.table_schema, s.table_name, s.from_clause, s.sampled, a.attname AS column_name,
           row_number() OVER w AS i,
           (row_number() OVER w - 1) / 8 AS batch_no
    FROM src s
    JOIN pg_attribute a ON a.attrelid = s.oid AND a.attnum > 0 AND NOT a.attisdropped
    JOIN pg_type ty     ON ty.oid = a.atttypid
    JOIN pg_type bt     ON bt.oid = CASE WHEN ty.typtype = 'd' THEN ty.typbasetype ELSE ty.oid END
    WHERE bt.typname IN ('int2', 'int4', 'int8', 'numeric', 'float4', 'float8')
      AND has_column_privilege(s.oid, a.attnum, 'SELECT')
    WINDOW w AS (PARTITION BY s.oid ORDER BY a.attnum)
)
SELECT format(
    'WITH u AS (SELECT v.pos, v.column_name, v.raw, '
               'CASE WHEN v.raw NOT IN (''NaN'', ''Infinity'', ''-Infinity'') THEN v.raw END AS x '
               'FROM %s CROSS JOIN LATERAL (VALUES %s) AS v(pos, column_name, raw) WHERE v.raw IS NOT NULL), '
    'm AS (SELECT pos, avg(x) AS mu, stddev_pop(x) AS sd FROM u GROUP BY pos) '
    'SELECT %L AS table_name, u.column_name, %L::boolean AS sampled, count(*) AS n_non_null, '
    'count(*) - count(u.x) AS n_nan_or_infinite, '
    'round(min(u.x)::numeric, 4) AS min, round(max(u.x)::numeric, 4) AS max, '
    'round(m.mu::numeric, 4) AS mean, round(stddev_samp(u.x)::numeric, 4) AS std, '
    'percentile_cont(ARRAY[0.01, 0.25, 0.5, 0.75, 0.99]) WITHIN GROUP (ORDER BY u.x) AS p01_p25_p50_p75_p99, '
    'CASE WHEN m.sd > 1e-12 * greatest(1, abs(m.mu)) '
         'THEN round(avg(power((u.x - m.mu) / nullif(m.sd, 0), 3))::numeric, 3) END AS skewness, '
    'CASE WHEN m.sd > 1e-12 * greatest(1, abs(m.mu)) '
         'THEN round((avg(power((u.x - m.mu) / nullif(m.sd, 0), 4)) - 3)::numeric, 3) END AS excess_kurtosis, '
    'round(avg((u.x = 0)::int)::numeric, 4) AS share_zero, '
    'round(avg((u.x < 0)::int)::numeric, 4) AS share_negative '
    'FROM u JOIN m USING (pos) GROUP BY u.pos, u.column_name, m.mu, m.sd ORDER BY u.pos',
    from_clause,
    string_agg(format('(%s, %L, t.%I::float8)', i, column_name, column_name), ', ' ORDER BY i),
    table_schema || '.' || table_name, sampled) AS sql
FROM batch
GROUP BY oid, table_schema, table_name, from_clause, sampled, batch_no
ORDER BY table_schema, table_name, batch_no;


-- Generator 3: hygiene of every TEXT column (citext and text domains included).
-- Blank strings and stray whitespace are "invisible missing values"; mixed
-- case duplicates ('Recomendo' vs 'recomendo') inflate categorical cardinality;
-- digit-only codes of varying length (zip 9790 vs 01037: min_digit_len <
-- max_digit_len) signal lost leading zeros.
WITH RECURSIVE scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
    -- A schema you may not USE makes every scan inside it fail, so it is left out here
    -- (file 00 names it in schemas_not_usable). The exact-name match keeps "Sales" and sales apart.
    WHERE EXISTS (SELECT 1 FROM pg_namespace ns WHERE ns.nspname = trim(s) AND has_schema_privilege(ns.oid, 'USAGE'))
),
tbl AS (
    SELECT c.oid, n.nspname AS table_schema, c.relname AS table_name, c.relkind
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
locked AS (   -- tables another session holds, or queues for, in ACCESS EXCLUSIVE mode (see 01)
    SELECT k.relation AS relid FROM pg_locks k
    WHERE k.locktype = 'relation' AND k.mode = 'AccessExclusiveLock'
      AND k.database = (SELECT oid FROM pg_database WHERE datname = current_database())
),
est AS (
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
src AS (
    SELECT e.*, e.est_rows > lim.cut AS sampled,
           format('%s%I.%I AS t', CASE WHEN e.relkind = 'r' THEN 'ONLY ' ELSE '' END, e.table_schema, e.table_name)
           || CASE WHEN e.est_rows > lim.cut
                   THEN format(' TABLESAMPLE SYSTEM (%s) REPEATABLE (42)', least(greatest(round(100 * lim.n / e.est_rows, 4), 0.0001), 100))
                   ELSE '' END AS from_clause
    FROM est e
    CROSS JOIN (SELECT coalesce(nullif(current_setting('fe.sample_threshold', true), '')::numeric, 1000000) AS cut,
                       coalesce(nullif(current_setting('fe.sample_rows', true), '')::numeric, 200000) AS n) lim
),
batch AS (
    SELECT s.oid, s.table_schema, s.table_name, s.from_clause, s.sampled, a.attname AS column_name,
           row_number() OVER w AS i,
           (row_number() OVER w - 1) / 8 AS batch_no
    FROM src s
    JOIN pg_attribute a ON a.attrelid = s.oid AND a.attnum > 0 AND NOT a.attisdropped
    JOIN pg_type ty     ON ty.oid = a.atttypid
    JOIN pg_type bt     ON bt.oid = CASE WHEN ty.typtype = 'd' THEN ty.typbasetype ELSE ty.oid END
    WHERE bt.typname IN ('text', 'varchar', 'bpchar', 'citext')
      AND has_column_privilege(s.oid, a.attnum, 'SELECT')
    WINDOW w AS (PARTITION BY s.oid ORDER BY a.attnum)
)
SELECT format(
    'SELECT %L AS table_name, v.column_name, %L::boolean AS sampled, count(v.val) AS n_non_null, '
    'min(length(v.val)) AS min_len, round(avg(length(v.val)), 1) AS avg_len, max(length(v.val)) AS max_len, '
    'count(*) FILTER (WHERE trim(v.val) = '''') AS n_blank, '
    'count(*) FILTER (WHERE v.val <> trim(v.val)) AS n_padded, '
    'count(DISTINCT v.val) - count(DISTINCT lower(trim(v.val))) AS n_case_or_space_variants, '
    'count(*) FILTER (WHERE v.val ~ ''^[0-9]+$'') AS n_digits_only, '
    'min(length(v.val)) FILTER (WHERE v.val ~ ''^[0-9]+$'') AS min_digit_len, '
    'max(length(v.val)) FILTER (WHERE v.val ~ ''^[0-9]+$'') AS max_digit_len '
    'FROM %s CROSS JOIN LATERAL (VALUES %s) AS v(pos, column_name, val) '
    'GROUP BY v.pos, v.column_name ORDER BY v.pos',
    table_schema || '.' || table_name, sampled, from_clause,
    string_agg(format('(%s, %L, t.%I::text)', i, column_name, column_name), ', ' ORDER BY i)) AS sql
FROM batch
GROUP BY oid, table_schema, table_name, from_clause, sampled, batch_no
ORDER BY table_schema, table_name, batch_no;
