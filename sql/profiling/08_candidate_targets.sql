-- =====================================================================
-- 08_candidate_targets.sql  ·  what could we predict? (a shortlist, not a verdict)
-- =====================================================================
-- INTUITION: a model needs a TARGET, i.e. the thing to predict, known at a later
-- time than the features. The catalogue cannot tell you what matters to the
-- business, but it can shortlist columns whose *shape* suits each problem type:
--
--   classification  few distinct values (2-20), not a key: statuses, scores, flags,
--                   enum columns. Needs at least 100 labelled (non-NULL) rows and
--                   must not be nearly unique, so tiny lookup tables stay out.
--                   The evidence shows the class balance AMONG LABELLED ROWS
--                   (pg_stats counts shares over all rows, NULLs included, so we
--                   rescale), plus how much of the column is unlabelled (NULL).
--   regression      numeric with many distinct values, not an id/key:
--                   amounts, durations, quantities.
--   time-series     a timestamp in a sizeable table: count or sum events per day.
--
-- The best targets are often DERIVED rather than stored, e.g. "late delivery" =
-- delivered_date > estimated_date, or "churn" = no purchase in the next 90 days.
-- Use this list as conversation material, then define the target precisely,
-- including WHEN it becomes known (that moment is your leakage boundary).
--
-- PARTITIONED TABLES are listed once, under the parent's name. Autovacuum never
-- analyses a partitioned parent, so until someone runs ANALYZE on it the
-- evidence comes from its largest partition (the evidence says so), and
-- est_distinct is then only a lower bound for the whole table. Row counts use
-- the never -1 estimate of 01; a never-analysed table that another session
-- holds locked is not measured (counts as 0 rows) until you run this again.
-- ---------------------------------------------------------------------

WITH RECURSIVE scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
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
key_cols AS (            -- columns taking part in any declared PK, UNIQUE or FK constraint
    SELECT DISTINCT con.conrelid AS relid, a.attname AS col
    FROM pg_constraint con
    JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = ANY (con.conkey)
    WHERE con.contype IN ('p', 'u', 'f')
      AND con.conparentid = 0       -- skip the copies PostgreSQL makes for each partition
),
stats AS (               -- one pg_stats row per column of each table in scope
    SELECT DISTINCT ON (r.oid, st.attname)
           r.oid AS relid, r.table_schema AS sch, r.table_name AS tbl, st.attname AS col, r.est_rows,
           CASE WHEN cl.oid <> r.oid THEN cl.relname END AS via_partition,
           (CASE WHEN st.n_distinct < 0 THEN -st.n_distinct * greatest(cl.reltuples, 0)
                 ELSE st.n_distinct END) AS est_distinct,
           st.null_frac, st.most_common_vals::text::text[] AS mcv, st.most_common_freqs AS mcf,
           st.histogram_bounds::text::text[] AS hist
    FROM pg_stats st
    JOIN pg_namespace n ON n.nspname = st.schemaname
    JOIN pg_class cl    ON cl.relnamespace = n.oid AND cl.relname = st.tablename
    JOIN est r          ON r.oid = coalesce(pg_partition_root(cl.oid), cl.oid)
    WHERE st.schemaname IN (SELECT schema_name FROM scope)
      AND st.inherited = (cl.relkind = 'p')   -- a parent's own stats; plain tables' non-inherited ones
    -- prefer the parent's own statistics, else those of its largest partition
    ORDER BY r.oid, st.attname, (cl.oid = r.oid) DESC, cl.reltuples DESC
),
typed AS (               -- the column's real type: enums and citext show up as USER-DEFINED elsewhere
    SELECT s.*, format_type(a.atttypid, NULL) AS data_type,
           CASE WHEN bt.typtype = 'e' THEN 'enum'
                WHEN bt.typname = 'bool' THEN 'boolean'
                WHEN bt.typname IN ('int2', 'int4', 'int8') THEN 'integer'
                WHEN bt.typname IN ('numeric', 'float4', 'float8') THEN 'decimal'
                WHEN bt.typname IN ('text', 'varchar', 'bpchar', 'citext') THEN 'text'
                WHEN bt.typname IN ('date', 'timestamp', 'timestamptz') THEN 'temporal' END AS kind,
           CASE WHEN s.via_partition IS NOT NULL
                THEN format('; stats of partition %s (ANALYZE %s.%s for whole-table stats)', s.via_partition, s.sch, s.tbl)
                ELSE '' END AS stats_note
    FROM stats s
    JOIN pg_attribute a ON a.attrelid = s.relid AND a.attname = s.col AND NOT a.attisdropped
    JOIN pg_type ty     ON ty.oid = a.atttypid
    JOIN pg_type bt     ON bt.oid = CASE WHEN ty.typtype = 'd' THEN ty.typbasetype ELSE ty.oid END
    WHERE NOT EXISTS (SELECT 1 FROM key_cols k WHERE k.relid = s.relid AND k.col = s.col)
      AND s.col !~* '(^id$|_id$|_key$|_uuid$|_code$|zip|postcode)'
)
SELECT 'classification' AS problem_type, sch || '.' || tbl AS table_name, col AS column_name, data_type,
       round(est_distinct) AS est_distinct, round(null_frac::numeric, 3) AS null_frac,
       array_to_string(
         ARRAY(SELECT mcv[i] || ' (' || round((100 * mcf[i] / nullif(1 - null_frac, 0))::numeric, 1) || '%)'
               FROM generate_subscripts(mcv, 1) AS i ORDER BY i LIMIT 6), ', ')
       || CASE WHEN null_frac > 0 THEN format('; %s%% unlabelled (NULL)', round((100 * null_frac)::numeric, 1)) ELSE '' END
       || stats_note AS evidence
FROM typed
WHERE kind IN ('boolean', 'integer', 'text', 'enum')
  AND est_distinct BETWEEN 2 AND 20
  AND est_rows * (1 - null_frac) >= 100                    -- enough labelled rows to learn from
  AND est_distinct <= 0.5 * est_rows * (1 - null_frac)     -- not (nearly) unique per row
UNION ALL
-- pg_stats splits values into most_common_vals (frequent) and histogram_bounds
-- (the rest), so the true range spans BOTH arrays; reading the histogram alone
-- can show only the rare tail. NaN and ±Infinity are skipped: they are not part
-- of a range (and before PostgreSQL 14 'Infinity' cannot even become numeric).
SELECT 'regression', sch || '.' || tbl, col, data_type, round(est_distinct), round(null_frac::numeric, 3),
       (SELECT 'range~' || min(v::numeric) || '..' || max(v::numeric)
          FROM unnest(coalesce(mcv, '{}'::text[]) || coalesce(hist, '{}'::text[])) AS v
          WHERE v NOT IN ('NaN', 'Infinity', '-Infinity'))
       || CASE WHEN mcv IS NOT NULL THEN '; most common ' || mcv[1] || ' (' || round((mcf[1] * 100)::numeric, 1) || '%)' ELSE '' END
       || stats_note
FROM typed
WHERE kind IN ('integer', 'decimal') AND est_distinct > 50
  AND col !~* '(lat|lng|lon|latitude|longitude)$'
UNION ALL
SELECT 'time-series anchor', sch || '.' || tbl, col, data_type, round(est_distinct), round(null_frac::numeric, 3),
       'table rows~' || est_rows::bigint || '; aggregate per day/week with date_trunc' || stats_note
FROM typed
WHERE kind = 'temporal' AND est_rows >= 1000
ORDER BY problem_type, table_name, column_name;
