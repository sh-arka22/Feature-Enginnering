-- =====================================================================
-- 08_candidate_targets.sql  ·  what could we predict? (a shortlist, not a verdict)
-- =====================================================================
-- INTUITION: a model needs a TARGET, i.e. the thing to predict, known at a later
-- time than the features. The catalogue cannot tell you what matters to the
-- business, but it can shortlist columns whose *shape* suits each problem type:
--
--   classification  few distinct values (2-20), not a key: statuses, scores, flags.
--                   top values + freqs show the class balance immediately.
--   regression      numeric with many distinct values, not an id/key:
--                   amounts, durations, quantities.
--   time-series     a timestamp in a sizeable table: count or sum events per day.
--
-- The best targets are often DERIVED rather than stored, e.g. "late delivery" =
-- delivered_date > estimated_date, or "churn" = no purchase in the next 90 days.
-- Use this list as conversation material, then define the target precisely,
-- including WHEN it becomes known (that moment is your leakage boundary).
-- ---------------------------------------------------------------------

WITH scope AS (
    SELECT trim(s) AS schema_name
    FROM unnest(string_to_array(coalesce(nullif(current_setting('fe.schemas', true), ''), 'public'), ',')) AS s
),
key_cols AS (            -- columns taking part in any PK, UNIQUE or FK constraint
    SELECT DISTINCT n.nspname AS sch, cl.relname AS tbl, a.attname AS col
    FROM pg_constraint con
    JOIN pg_class cl    ON cl.oid = con.conrelid
    JOIN pg_namespace n ON n.oid = cl.relnamespace
    JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = ANY (con.conkey)
    WHERE con.contype IN ('p', 'u', 'f')
),
stats AS (
    SELECT st.schemaname AS sch, st.tablename AS tbl, st.attname AS col, cl.reltuples,
           (CASE WHEN st.n_distinct < 0 THEN -st.n_distinct * greatest(cl.reltuples, 0)
                 ELSE st.n_distinct END) AS est_distinct,
           st.null_frac, st.most_common_vals::text::text[] AS mcv, st.most_common_freqs AS mcf,
           st.histogram_bounds::text::text[] AS hist,
           col.data_type
    FROM pg_stats st
    JOIN pg_namespace n ON n.nspname = st.schemaname
    JOIN pg_class cl    ON cl.relnamespace = n.oid AND cl.relname = st.tablename
    JOIN information_schema.columns col
      ON (col.table_schema, col.table_name, col.column_name) = (st.schemaname, st.tablename, st.attname)
    WHERE st.schemaname IN (SELECT schema_name FROM scope)
      AND NOT EXISTS (SELECT 1 FROM key_cols k WHERE (k.sch, k.tbl, k.col) = (st.schemaname, st.tablename, st.attname))
      AND st.attname !~* '(^id$|_id$|_key$|_uuid$|_code$|zip|postcode)'
)
SELECT 'classification' AS problem_type, sch || '.' || tbl AS table_name, col AS column_name, data_type,
       round(est_distinct) AS est_distinct, round(null_frac::numeric, 3) AS null_frac,
       array_to_string(
         ARRAY(SELECT mcv[i] || ' (' || round((mcf[i] * 100)::numeric, 1) || '%)'
               FROM generate_subscripts(mcv, 1) AS i ORDER BY i LIMIT 6), ', ') AS evidence
FROM stats
WHERE est_distinct BETWEEN 2 AND 20
  AND data_type IN ('boolean','smallint','integer','bigint','text','character varying','character',
                    'USER-DEFINED')  -- USER-DEFINED here is almost always an enum, e.g. a status
UNION ALL
-- pg_stats splits values into most_common_vals (frequent) and histogram_bounds
-- (the rest), so the true range spans BOTH arrays; reading the histogram alone
-- can show only the rare tail.
SELECT 'regression', sch || '.' || tbl, col, data_type, round(est_distinct), round(null_frac::numeric, 3),
       (SELECT 'range~' || min(v::numeric) || '..' || max(v::numeric)
          FROM unnest(coalesce(mcv, '{}'::text[]) || coalesce(hist, '{}'::text[])) AS v)
       || CASE WHEN mcv IS NOT NULL THEN '; most common ' || mcv[1] || ' (' || round((mcf[1] * 100)::numeric, 1) || '%)' ELSE '' END
FROM stats
WHERE est_distinct > 50 AND data_type IN ('smallint','integer','bigint','numeric','real','double precision')
  AND col !~* '(lat|lng|lon|latitude|longitude)$'
UNION ALL
SELECT 'time-series anchor', sch || '.' || tbl, col, data_type, round(est_distinct), round(null_frac::numeric, 3),
       'table rows~' || reltuples::bigint || '; aggregate per day/week with date_trunc'
FROM stats
WHERE data_type IN ('date','timestamp without time zone','timestamp with time zone') AND reltuples >= 1000
ORDER BY problem_type, table_name, column_name;
