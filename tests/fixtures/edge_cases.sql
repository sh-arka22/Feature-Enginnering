-- =====================================================================
-- tests/fixtures/edge_cases.sql  ·  a deliberately awkward database
-- =====================================================================
-- Builds schema "edge" in the sandbox database fe_edge_twin. Every object
-- reproduces a defect found by the adversarial review of Checkpoint 2, so the
-- profiler and the SQL kit can be proved against them (tests/verify_cp2_edges.py).
-- One-time setup (as a superuser):  createdb -O fe_owner fe_edge_twin
-- Then:  python tests/verify_cp2_edges.py --build
-- ---------------------------------------------------------------------
SET client_min_messages = warning;
DROP SCHEMA IF EXISTS edge CASCADE;
CREATE SCHEMA edge;
CREATE EXTENSION IF NOT EXISTS citext;          -- trusted extension: the DB owner may create it
SET search_path = edge, public;

-- 1. FK that REFERENCES a partitioned table (PG12+ stores one pg_constraint row per partition)
CREATE TABLE acct (acct_id int, region text, opened_at date NOT NULL, PRIMARY KEY (acct_id, region)) PARTITION BY LIST (region);
CREATE TABLE acct_eu PARTITION OF acct FOR VALUES IN ('eu');
CREATE TABLE acct_us PARTITION OF acct FOR VALUES IN ('us');
INSERT INTO acct SELECT g, CASE WHEN g % 2 = 0 THEN 'eu' ELSE 'us' END, date '2023-01-01' + (g % 365) FROM generate_series(1, 2000) g;
CREATE TABLE acct_txn (txn_id bigint PRIMARY KEY, acct_id int NOT NULL, region text NOT NULL, amount numeric(10,2),
                       FOREIGN KEY (acct_id, region) REFERENCES acct);
INSERT INTO acct_txn SELECT g, a, CASE WHEN a % 2 = 0 THEN 'eu' ELSE 'us' END, (g % 500) / 3.0
FROM generate_series(1, 5000) g, LATERAL (SELECT 1 + (g % 2000) AS a) x;          -- truth: 0 orphans

-- 2. Partitioned CHILD with an FK to a plain parent; the partitioned parent is never analysed
CREATE TABLE sensor (sensor_id int PRIMARY KEY, kind text NOT NULL);
INSERT INTO sensor SELECT g, (ARRAY['temp','humidity','pressure'])[1 + g % 3] FROM generate_series(1, 300) g;
CREATE TABLE reading (sensor_id int NOT NULL REFERENCES sensor, read_at timestamp NOT NULL, value double precision)
    PARTITION BY RANGE (read_at);
CREATE TABLE reading_2023 PARTITION OF reading FOR VALUES FROM ('2023-01-01') TO ('2024-01-01');
CREATE TABLE reading_2024 PARTITION OF reading FOR VALUES FROM ('2024-01-01') TO ('2025-01-01');
INSERT INTO reading SELECT 1 + g % 300, timestamp '2023-01-01' + (g % 730) * interval '1 day' + (g % 24) * interval '1 hour',
                           (g % 1000) / 10.0 FROM generate_series(1, 150000) g;
CREATE INDEX reading_read_at_idx ON reading (read_at);

-- 3. Large table that has NEVER been analysed (reltuples = -1). No index: CREATE INDEX would set reltuples.
CREATE TABLE big_unanalyzed (id bigint, payload text, created_at timestamptz) WITH (autovacuum_enabled = false);
INSERT INTO big_unanalyzed SELECT g, md5(g::text), timestamptz '2024-01-01' + g * interval '1 minute'
FROM generate_series(1, 300000) g;

-- 4. Very wide tables: beyond PostgreSQL's 1664-entry target-list limit if profiled in one SELECT
DO $$
BEGIN
  EXECUTE 'CREATE TABLE edge.wide_text (id int PRIMARY KEY, ' ||
          (SELECT string_agg(format('t%s text', i), ', ') FROM generate_series(1, 150) i) || ')';
  EXECUTE 'INSERT INTO edge.wide_text SELECT g, ' ||
          (SELECT string_agg(format('''v'' || (g %% %s)', 3 + i % 7), ', ') FROM generate_series(1, 150) i) ||
          ' FROM generate_series(1, 300) g';
  EXECUTE 'CREATE TABLE edge.wide_num (id int PRIMARY KEY, ' ||
          (SELECT string_agg(format('n%s int', i), ', ') FROM generate_series(1, 250) i) || ')';
  EXECUTE 'INSERT INTO edge.wide_num SELECT g, ' ||
          (SELECT string_agg(format('g %% %s', 5 + i), ', ') FROM generate_series(1, 250) i) ||
          ' FROM generate_series(1, 300) g';
END $$;

-- 5. Awkward types in a PK-less table: json[] (no equality), json, jsonb/inet/text[] holding PII, bytea, point
CREATE TABLE odd_types (j json, ja json[], jb jsonb, ip inet, tags text[], blob bytea, pt point, note text);
INSERT INTO odd_types
SELECT json_build_object('k', g % 3), ARRAY[json_build_object('a', g % 2)],
       jsonb_build_object('email', 'pii-person' || (g % 4) || '@corp.example', 'dob', '1980-01-0' || (1 + g % 4)),
       ('10.0.0.' || (g % 4))::inet, ARRAY['+44 7700 90000' || (g % 4)], decode(md5((g % 4)::text), 'hex'),
       point(g % 2, 0), repeat('long-text-', 50) || (g % 3)
FROM generate_series(1, 40) g;
INSERT INTO odd_types SELECT * FROM odd_types LIMIT 5;                               -- 5+ exact duplicates

-- 6. Enum, citext with padding/case variants, a NULL-majority column, 'infinity' timestamps
CREATE TYPE ticket_state AS ENUM ('open', 'pending', 'closed');
CREATE TABLE ticket (ticket_id int PRIMARY KEY, state ticket_state NOT NULL, cancel_reason text, team citext,
                     contact_email citext, opened_at timestamptz NOT NULL, closed_at timestamptz);
INSERT INTO ticket
SELECT g, (ARRAY['open','pending','closed']::ticket_state[])[1 + g % 3],
       CASE WHEN g % 20 = 0 THEN (ARRAY['price','late'])[1 + g % 2] END,
       (ARRAY['  carol  ', 'Carol', 'bob', 'Bob '])[1 + g % 4],
       'person' || g || '@corp.example',
       timestamptz '2024-01-01' + g * interval '3 hours',
       CASE WHEN g % 3 = 0 THEN timestamptz '2024-01-02' + g * interval '3 hours'
            WHEN g % 100 = 1 THEN 'infinity'::timestamptz END
FROM generate_series(1, 1000) g;

-- 7. An empty table (no column is "entirely NULL" in any meaningful sense)
CREATE TABLE empty_t (id int PRIMARY KEY, label text, created_at timestamptz);

-- 8. Nullable UNIQUE parent key holding NULLs, referenced by an undeclared child
CREATE TABLE coupon (coupon_pk int PRIMARY KEY, coupon_code text UNIQUE, created_at timestamptz DEFAULT now());
INSERT INTO coupon (coupon_pk, coupon_code) SELECT g, CASE WHEN g > 150 THEN NULL ELSE 'C' || g END FROM generate_series(1, 200) g;
CREATE TABLE redemption (redemption_id int PRIMARY KEY, coupon_code text, created_at timestamptz DEFAULT now());
INSERT INTO redemption (redemption_id, coupon_code) SELECT g, 'C' || (1 + g % 150) FROM generate_series(1, 600) g;
-- truth: 0 orphans, 0 parent duplicates (NULLs never join), 0 childless non-null parents, exactly 4 children each

-- 9. Matview with a NON-unique generic "id", plus audit columns repeated everywhere
CREATE MATERIALIZED VIEW mv_cust AS SELECT (g % 50) AS id, now() AS created_at FROM generate_series(1, 200) g;

-- 10. Parent key enforced by a UNIQUE INDEX (no constraint) and the <entity>_id -> <entity>.id convention
CREATE TABLE customer (id int PRIMARY KEY, email text);
CREATE UNIQUE INDEX customer_email_uq ON customer (email);
INSERT INTO customer SELECT g, 'c' || g || '@corp.example' FROM generate_series(1, 100) g;
CREATE TABLE purchase (purchase_id int PRIMARY KEY, customer_id int, email text, created_at timestamptz DEFAULT now());
INSERT INTO purchase (purchase_id, customer_id, email)
SELECT g, CASE WHEN g <= 3 THEN 1000 + g ELSE 1 + g % 100 END, 'c' || (1 + g % 100) || '@corp.example'
FROM generate_series(1, 400) g;                                                      -- truth: 3 orphans

-- 11. Daily event tables, physically ordered by time: 365 days x 400 rows, 100% daily coverage
CREATE TABLE events_ts (event_id bigint, ts timestamp NOT NULL);
INSERT INTO events_ts SELECT g, timestamp '2023-01-01' + ((g - 1) / 400) * interval '1 day' + (g % 400) * interval '1 minute'
FROM generate_series(1, 146000) g;
CREATE TABLE events_idx (event_id bigint PRIMARY KEY, ts timestamp NOT NULL);
INSERT INTO events_idx SELECT * FROM events_ts;
CREATE INDEX events_idx_ts_idx ON events_idx (ts);

-- 12. Non-finite and constant floating-point values
CREATE TABLE floats (id int PRIMARY KEY, f double precision, constant_f double precision, n numeric);
INSERT INTO floats SELECT g, CASE WHEN g = 1 THEN 'NaN'::float8 WHEN g = 2 THEN 'Infinity'::float8 ELSE g END, 0.1,
                          CASE WHEN g = 3 THEN 'NaN'::numeric ELSE g END
FROM generate_series(1, 500) g;

-- 13. Privileges: INSERT-only table and column-level SELECT
CREATE TABLE audit_log (id bigserial PRIMARY KEY, msg text, logged_at timestamptz DEFAULT now());
INSERT INTO audit_log (msg) SELECT 'm' || g FROM generate_series(1, 50) g;
CREATE TABLE col_secret (id int PRIMARY KEY, public_col text, secret_col text);
INSERT INTO col_secret SELECT g, 'p' || (g % 5), 'top-secret-' || g FROM generate_series(1, 50) g;

-- 14. A table name containing a dot, with a column matching sensor's key by name
CREATE TABLE "odd.name" (k int PRIMARY KEY, sensor_id int);
INSERT INTO "odd.name" SELECT g, 1 + g % 300 FROM generate_series(1, 100) g;

-- 15. Classic inheritance (not partitioning): the parent must be profiled with ONLY
CREATE TABLE log_parent (id int, msg text);
CREATE TABLE log_child () INHERITS (log_parent);
INSERT INTO log_parent SELECT g, 'parent' FROM generate_series(1, 100) g;
INSERT INTO log_child SELECT g, 'child' FROM generate_series(101, 400) g;

-- 16. A table the test harness locks with ACCESS EXCLUSIVE while profiling runs
CREATE TABLE lock_me (id int PRIMARY KEY, v text);
INSERT INTO lock_me SELECT g, 'v' || g FROM generate_series(1, 10) g;

-- Privileges for the read-only role
GRANT USAGE ON SCHEMA edge TO fe_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA edge TO fe_reader;
REVOKE SELECT ON edge.audit_log FROM fe_reader;
GRANT INSERT ON edge.audit_log TO fe_reader;
REVOKE SELECT ON edge.col_secret FROM fe_reader;
GRANT SELECT (id, public_col) ON edge.col_secret TO fe_reader;

-- Statistics: analyse leaf tables only (autovacuum never analyses partitioned parents),
-- and leave big_unanalyzed untouched on purpose.
ANALYZE acct_eu, acct_us, acct_txn, sensor, reading_2023, reading_2024, wide_text, wide_num, odd_types, ticket,
        empty_t, coupon, redemption, mv_cust, customer, purchase, events_ts, events_idx, floats, audit_log,
        col_secret, "odd.name", log_parent, log_child, lock_me;
