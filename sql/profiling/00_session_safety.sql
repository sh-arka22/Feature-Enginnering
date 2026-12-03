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
-- EDIT the last SET to list the schemas you want to explore (comma-separated);
-- every other profiling file reads that list via current_setting('fe.schemas').
-- ---------------------------------------------------------------------

SET default_transaction_read_only = on;  -- INSERT/UPDATE/DELETE/CREATE/DROP now fail
SET statement_timeout = '60s';           -- any single statement longer than this is cancelled
SET lock_timeout = '5s';                 -- never queue for long behind somebody else's lock
SET application_name = 'fe-exploration'; -- lets a DBA recognise you in pg_stat_activity
SET fe.schemas = 'public';               -- <-- schemas in scope, e.g. 'sales,crm'

-- Proof that the guards are active. Expect read_only = on.
SELECT current_user                                   AS connected_as,
       current_database()                             AS database,
       current_setting('default_transaction_read_only') AS read_only,
       current_setting('statement_timeout')           AS statement_timeout,
       current_setting('fe.schemas')                  AS schemas_in_scope,
       split_part(version(), ' on ', 1)               AS server_version;
