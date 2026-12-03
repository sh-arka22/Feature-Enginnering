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
-- SAFETY: tables with more than 1,000,000 rows (planner estimate) are profiled
-- on a ~1M-row TABLESAMPLE SYSTEM block sample, REPEATABLE so reruns match.
-- format('%I') quotes identifiers, so odd table/column names cannot break or
-- inject into the generated SQL.
-- ---------------------------------------------------------------------

-- Generator 1: completeness and cardinality for EVERY column.
-- Output per column: rows, non-null, null rate, distinct count, min, max.
WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
targets AS (
    SELECT c.table_schema, c.table_name, c.column_name, c.data_type, c.ordinal_position,
           CASE WHEN cl.reltuples > 1000000
                THEN format(' TABLESAMPLE SYSTEM (%s) REPEATABLE (42)', round((100 * 1000000 / cl.reltuples)::numeric, 4))
                ELSE '' END AS sampling,
           -- min/max only exist for orderable types; DISTINCT needs equality (json has none)
           c.data_type IN ('smallint','integer','bigint','numeric','real','double precision',
                           'text','character varying','character','date',
                           'timestamp without time zone','timestamp with time zone') AS orderable,
           c.data_type NOT IN ('json','xml','point','line','lseg','box','path','polygon','circle') AS has_equality
    FROM information_schema.columns c
    JOIN information_schema.tables t
      ON t.table_schema = c.table_schema AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE'
    JOIN pg_namespace n ON n.nspname = c.table_schema
    JOIN pg_class cl    ON cl.relnamespace = n.oid AND cl.relname = c.table_name
    WHERE c.table_schema IN (SELECT schema_name FROM scope)
)
SELECT format(
    'SELECT %L AS table_name, %L AS column_name, %L AS data_type, %L AS sampled, '
    'count(*) AS n_rows, count(%I) AS n_non_null, '
    'round(1 - count(%I)::numeric / nullif(count(*), 0), 4) AS null_rate, '
    '%s AS n_distinct, %s AS min_value, %s AS max_value '
    'FROM %I.%I%s',
    table_schema || '.' || table_name, column_name, data_type, (sampling <> ''),
    column_name, column_name,
    CASE WHEN has_equality THEN format('count(DISTINCT %I)', column_name) ELSE 'NULL::bigint' END,
    CASE WHEN orderable THEN format('min(%I)::text', column_name) ELSE 'NULL::text' END,
    CASE WHEN orderable THEN format('max(%I)::text', column_name) ELSE 'NULL::text' END,
    table_schema, table_name, sampling) AS sql
FROM targets
ORDER BY table_schema, table_name, ordinal_position;


-- Generator 2: distribution shape for every NUMERIC column.
-- Percentiles show spread robustly; skewness says whether a log/Yeo-Johnson
-- transform is worth trying (|skew| > 1 is strongly skewed); excess kurtosis
-- > 3 warns of heavy tails/outliers; share_zero exposes zero-inflation.
WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
targets AS (
    SELECT c.table_schema, c.table_name, c.column_name, c.ordinal_position,
           CASE WHEN cl.reltuples > 1000000
                THEN format(' TABLESAMPLE SYSTEM (%s) REPEATABLE (42)', round((100 * 1000000 / cl.reltuples)::numeric, 4))
                ELSE '' END AS sampling
    FROM information_schema.columns c
    JOIN information_schema.tables t
      ON t.table_schema = c.table_schema AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE'
    JOIN pg_namespace n ON n.nspname = c.table_schema
    JOIN pg_class cl    ON cl.relnamespace = n.oid AND cl.relname = c.table_name
    WHERE c.table_schema IN (SELECT schema_name FROM scope)
      AND c.data_type IN ('smallint','integer','bigint','numeric','real','double precision')
)
SELECT format(
    'WITH v AS (SELECT %I::float8 AS x FROM %I.%I%s WHERE %I IS NOT NULL), '
    'm AS (SELECT avg(x) AS mu, stddev_pop(x) AS sd FROM v) '
    'SELECT %L AS table_name, %L AS column_name, count(*) AS n, '
    'round(min(x)::numeric, 4) AS min, round(max(x)::numeric, 4) AS max, '
    'round(avg(x)::numeric, 4) AS mean, round(stddev_samp(x)::numeric, 4) AS std, '
    'percentile_cont(ARRAY[0.01, 0.25, 0.5, 0.75, 0.99]) WITHIN GROUP (ORDER BY x) AS p01_p25_p50_p75_p99, '
    'round(avg(power((x - m.mu) / nullif(m.sd, 0), 3))::numeric, 3) AS skewness, '
    'round((avg(power((x - m.mu) / nullif(m.sd, 0), 4)) - 3)::numeric, 3) AS excess_kurtosis, '
    'round(avg((x = 0)::int)::numeric, 4) AS share_zero, '
    'round(avg((x < 0)::int)::numeric, 4) AS share_negative '
    'FROM v CROSS JOIN m GROUP BY m.mu, m.sd',
    column_name, table_schema, table_name, sampling, column_name,
    table_schema || '.' || table_name, column_name) AS sql
FROM targets
ORDER BY table_schema, table_name, ordinal_position;


-- Generator 3: hygiene of every TEXT column.
-- Blank strings and stray whitespace are "invisible missing values"; mixed
-- case duplicates ('Recomendo' vs 'recomendo') inflate categorical cardinality;
-- digit-only codes of varying length (zip 9790 vs 01037) signal lost leading zeros.
WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
targets AS (
    SELECT c.table_schema, c.table_name, c.column_name, c.ordinal_position,
           CASE WHEN cl.reltuples > 1000000
                THEN format(' TABLESAMPLE SYSTEM (%s) REPEATABLE (42)', round((100 * 1000000 / cl.reltuples)::numeric, 4))
                ELSE '' END AS sampling
    FROM information_schema.columns c
    JOIN information_schema.tables t
      ON t.table_schema = c.table_schema AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE'
    JOIN pg_namespace n ON n.nspname = c.table_schema
    JOIN pg_class cl    ON cl.relnamespace = n.oid AND cl.relname = c.table_name
    WHERE c.table_schema IN (SELECT schema_name FROM scope)
      AND c.data_type IN ('text', 'character varying', 'character')
)
SELECT format(
    'SELECT %L AS table_name, %L AS column_name, count(%I) AS n_non_null, '
    'min(length(%I)) AS min_len, round(avg(length(%I)), 1) AS avg_len, max(length(%I)) AS max_len, '
    'count(*) FILTER (WHERE trim(%I) = '''') AS n_blank, '
    'count(*) FILTER (WHERE %I <> trim(%I)) AS n_padded, '
    'count(DISTINCT %I) - count(DISTINCT lower(trim(%I))) AS n_case_or_space_variants, '
    'count(*) FILTER (WHERE %I ~ ''^[0-9]+$'') AS n_digits_only, '
    'count(DISTINCT length(%I)) FILTER (WHERE %I ~ ''^[0-9]+$'') AS n_distinct_digit_lengths '
    'FROM %I.%I%s',
    table_schema || '.' || table_name, column_name, column_name,
    column_name, column_name, column_name,
    column_name, column_name, column_name, column_name, column_name,
    column_name, column_name, column_name,
    table_schema, table_name, sampling) AS sql
FROM targets
ORDER BY table_schema, table_name, ordinal_position;
