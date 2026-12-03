-- =====================================================================
-- 00_session_safety.sql  ·  run this FIRST in every exploratory session
-- =====================================================================
-- WHY: exploring a live (often shared, often company) database must be harmless
-- by construction. These settings make PostgreSQL itself refuse every write and
-- cancel any runaway query, so a typo cannot damage data or starve colleagues.
--
-- HOW: they apply to *this session only*; closing the connection resets them.
-- Works in psql, pgAdmin, DBeaver and from Python (src/fe/db.py sets the same).
--
-- MANUAL-COMMIT GUI SESSIONS (pgAdmin or DBeaver with auto-commit switched off):
-- the tool quietly opens a transaction before your first statement, and that
-- has two traps. (1) A read-only default only applies to transactions that
-- START after it is set, so the transaction already open stays writable.
-- (2) SET is transactional: a later ROLLBACK silently undoes every guard.
-- So the file first ends any open transaction (COMMIT), sets the guards, and
-- COMMITs again so they stick. In psql (auto-commit) each COMMIT only prints
-- "WARNING: there is no transaction in progress", which is harmless.
--
-- STRONGER STILL: set the guards on the connection itself, so they hold before
-- you type anything. In the connection's "options" field (libpq / JDBC
-- property) enter: -c default_transaction_read_only=on -c statement_timeout=60s
-- In DBeaver also tick "Read-only connection". Best of all, connect as a role
-- that has only SELECT privileges: then no setting can be forgotten.
--
-- EDIT the fe.schemas line to list the schemas you want to explore
-- (comma-separated); every other profiling file reads that list via
-- current_setting('fe.schemas').
-- ---------------------------------------------------------------------

COMMIT;                                          -- end any transaction the GUI already opened

SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;  -- same as default_transaction_read_only = on:
                                                       -- INSERT/UPDATE/DELETE/CREATE/DROP now fail
SET statement_timeout = '60s';           -- any single statement longer than this is cancelled
SET lock_timeout = '5s';                 -- never queue for long behind somebody else's lock
SET application_name = 'fe-exploration'; -- lets a DBA recognise you in pg_stat_activity
SET fe.schemas = 'public';               -- <-- schemas in scope, e.g. 'sales,crm'
SET fe.sample_threshold = '1000000';     -- tables estimated above this many rows are sampled (05-07)
SET fe.sample_rows = '200000';           -- ... on a block sample of about this many rows; sorts of
                                         --     bigger samples spill more temporary files on the server

COMMIT;                                  -- make the settings above survive a later ROLLBACK

-- Proof that the guards are active. Expect read_only = on and this_transaction_read_only = on.
SELECT current_user                                   AS connected_as,
       current_database()                             AS database,
       current_setting('default_transaction_read_only') AS read_only,
       current_setting('transaction_read_only')       AS this_transaction_read_only,
       current_setting('statement_timeout')           AS statement_timeout,
       current_setting('fe.schemas')                  AS schemas_in_scope,
       -- Expect NULL. A name here is misspelt (names are case-sensitive) or lacks USAGE for you,
       -- and files 01-08 will skip it: fix fe.schemas or ask the DBA for GRANT USAGE ON SCHEMA.
       (SELECT string_agg(trim(s), ', ' ORDER BY i)
          FROM unnest(string_to_array(current_setting('fe.schemas'), ',')) WITH ORDINALITY AS u(s, i)
         WHERE NOT EXISTS (SELECT 1 FROM pg_namespace ns WHERE ns.nspname = trim(s)
                             AND has_schema_privilege(ns.oid, 'USAGE'))) AS schemas_not_usable,
       current_setting('TimeZone')                    AS time_zone,  -- decides where "a day" starts in file 07
       split_part(version(), ' on ', 1)               AS server_version;
