-- =====================================================================
-- tests/fixtures/edge_cases_extra.sql  ·  extra awkward objects for the profiler tests
-- =====================================================================
-- Builds schema "edge_extra" in the sandbox database fe_edge_twin, next to (and
-- independent of) schema "edge" from edge_cases.sql. tests/verify_cp2_edges.py
-- rebuilds it on every run, as the database owner:
--     psql -d fe_edge_twin -v ON_ERROR_STOP=1 -f tests/fixtures/edge_cases_extra.sql
-- ---------------------------------------------------------------------
SET client_min_messages = warning;
DROP SCHEMA IF EXISTS edge_extra CASCADE;
CREATE SCHEMA edge_extra;
SET search_path = edge_extra, public;

-- A. An ORM-style schema: 15 tables share a non-unique key-like column (tenant_id) and the
--    usual audit columns. Name matching must stay linear and say "tenant_id" once, not 105 times,
--    and must never pair created_at / status / name.
DO $$
BEGIN
  FOR i IN 1..15 LOOP
    EXECUTE format('CREATE TABLE edge_extra.orm_%s (pk%s int PRIMARY KEY, tenant_id int, status text, name text,
                    created_at timestamptz DEFAULT now())', i, i);
    EXECUTE format('INSERT INTO edge_extra.orm_%s (pk%s, tenant_id, status, name)
                    SELECT g, g %% 3, ''s'' || (g %% 2), ''n'' || g FROM generate_series(1, 20) g', i, i);
  END LOOP;
END $$;
-- The generic "status" is UNIQUE in one lookup table: that must not trigger 15 child scans.
CREATE TABLE status_lookup (status text PRIMARY KEY, label text);
INSERT INTO status_lookup VALUES ('s0', 'zero'), ('s1', 'one');

-- A2. A generic name shared by only a few tables (well under the 12-table cap), UNIQUE in one
--     lookup, with values that never overlap: book and film titles are not genres. Sharing the
--     name "title" is a coincidence, so it must not be reported as 100 orphan rows each.
CREATE TABLE genre (genre_pk int PRIMARY KEY, title text UNIQUE);
INSERT INTO genre VALUES (1, 'Drama'), (2, 'Comedy'), (3, 'Horror');
CREATE TABLE book (book_pk int PRIMARY KEY, title text, published_on date);
INSERT INTO book SELECT g, 'Book ' || g, date '2024-01-01' + g FROM generate_series(1, 100) g;
CREATE TABLE film (film_pk int PRIMARY KEY, title text);
INSERT INTO film SELECT g, 'Film ' || g FROM generate_series(1, 100) g;
-- truth: 0 of book.title and 0 of film.title occur in genre.title

-- B. A table big enough to be block-sampled, with a column that is NULL except in its very last
--    rows (a sample is likely to miss them) and a column that is truly entirely NULL.
CREATE TABLE sparse_big (id bigint, mostly_null int, all_null int) WITH (autovacuum_enabled = false);
INSERT INTO sparse_big SELECT g, CASE WHEN g > 199990 THEN g END, NULL FROM generate_series(1, 200000) g;
ANALYZE sparse_big;

-- B2. Values so large that the fourth central moment overflows double precision (|x - mean|^4 > 1e308):
--     pass 2 genuinely fails for column x. Its spread must be reported as unknown, not as 0.
CREATE TABLE huge_values (id int PRIMARY KEY, x double precision);
INSERT INTO huge_values SELECT g, g * 1e100 FROM generate_series(1, 100) g;

-- C. A table the read-only role may INSERT into: proves the read-only guard, not the
--    privilege system, is what refuses the write.
CREATE TABLE write_probe (id int, note text);

GRANT USAGE ON SCHEMA edge_extra TO fe_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA edge_extra TO fe_reader;
GRANT INSERT ON edge_extra.write_probe TO fe_reader;
ANALYZE status_lookup, write_probe, genre, book, film, huge_values;

-- D. A schema the reader may not USE, holding a table it may SELECT. Every scan inside it would
--    fail with "permission denied for schema", so the profiler must list the table as not
--    accessible (naming the missing USAGE) and the SQL kit must leave the schema out; file 00
--    names it in schemas_not_usable.
DROP SCHEMA IF EXISTS edge_nousage CASCADE;
CREATE SCHEMA edge_nousage;
CREATE TABLE edge_nousage.t (i int PRIMARY KEY, ts timestamptz, v numeric);
INSERT INTO edge_nousage.t
SELECT g, timestamptz '2024-01-01' + g * interval '1 hour', g FROM generate_series(1, 50) g;
GRANT SELECT ON edge_nousage.t TO fe_reader;   -- a table privilege, deliberately no USAGE on the schema
ANALYZE edge_nousage.t;
