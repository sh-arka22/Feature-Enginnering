"""Automated, read-only PostgreSQL profiler for feature engineering.

    python scripts/profile_db.py --env-file .env                # your database
    python scripts/profile_db.py --env-file .env --redact       # no example values for text-like columns
    python scripts/profile_db.py --env-file .env --show-values  # every example value (practice data only)

It answers, for every table in the chosen schemas, the questions you must settle
before engineering a single feature (breadth first, then depth):

1. Inventory      what tables exist, how large, how fresh their statistics are,
                  and which ones you are not allowed to read.
2. Columns        completeness, cardinality, ranges, distribution shape (skew,
                  kurtosis, zeros, NaN/Infinity), text hygiene (blanks, padding,
                  case variants, lost leading zeros), class balance for categoricals.
3. Relationships  declared keys, undeclared join candidates, orphans, and
                  join cardinality, including many-to-many fan-out hazards.
4. Time           span, coverage and gaps of every date/timestamp column.
5. Targets        a shortlist of plausible classification / regression /
                  time-series targets, as material for a human decision.

Design choices (the intuition first, then the mechanism)
--------------------------------------------------------
* Harmless to the server. The session refuses writes (see ``fe.db``). We never
  wait on someone else's lock: the inventory reads only the system catalogue
  (which takes no table locks), every scan runs under ``lock_timeout``, and a
  table that is locked is skipped and reported instead of stalling the run.
* Small statements. A table's columns are profiled in batches (at most ~600
  target entries and 8 DISTINCT aggregates per statement), because PostgreSQL
  caps a SELECT at 1664 entries and every DISTINCT holds its own sort of up to
  ``work_mem`` until the scan ends. A failing batch is retried column by column,
  so one awkward column costs only itself.
* Honest estimates. Row counts come from the planner (``EXPLAIN``), which copes
  with never-analysed and partitioned tables; plain tables are read with
  ``ONLY`` so inheritance children are not counted twice.
* Two passes per table: pass 1 gets counts/means, pass 2 computes central moments
  around those means. One-pass formulas (sum of x^4 minus ...) suffer
  catastrophic cancellation on large values; two passes do not.
* Tables above ``--sample-threshold`` rows are profiled on a repeatable
  ``TABLESAMPLE SYSTEM`` block sample of about ``--sample-rows`` rows. Anything a
  sample cannot prove (gaps in time, childless parents, one-to-one joins,
  "entirely NULL", the full duplicate count) is either measured another way,
  labelled an estimate, or left unmeasured, never stated as fact.
* Light on temporary files. Every DISTINCT and percentile is a sort, and a sort
  larger than ``work_mem`` (4 MB by default) spills to temporary files on the
  server, read-only session or not. Spill volume grows with the rows sorted, so
  the default sample is a modest 200,000 rows and the duplicate-row check reads
  the same sample as everything else. A DBA can cap the spill outright with
  ``ALTER ROLE <you> SET temp_file_limit = '2GB'`` (superuser only); the report
  shows the current limit.
* Values policy. Example values are personal data waiting to leak, so by default
  only frequent values of low-cardinality columns are shown; ``--redact`` hides
  them for every text-like type and ``--show-values`` shows everything.
* Resilient. Every step is guarded, and a table that another session locks part-way
  through is marked locked, so its remaining checks are skipped rather than each
  waiting ``lock_timeout``. Each finished table is appended as one JSON line to
  ``profile.partial.jsonl`` (appending keeps the cost linear in the number of
  tables), and a Ctrl+C or lost connection still produces a report marked INCOMPLETE.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import decimal
import itertools
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from .db import DbSettings, connect_readonly, load_settings

NUMERIC = {"smallint", "integer", "bigint", "numeric", "real", "double precision"}
FLOATING = {"numeric", "real", "double precision"}  # the types that can hold NaN / +-Infinity
TEXT = {"text", "character varying", "character", "citext"}
TEMPORAL = {"date", "timestamp without time zone", "timestamp with time zone"}
BOOLEAN = {"boolean"}
CATEGORICAL = {"enum"}
NO_EQUALITY = {"json", "xml", "point", "line", "lseg", "box", "path", "polygon", "circle"}
NEVER_SHOW = {"bytea"}  # binary blobs never appear in a report, whatever the policy
SAFE_TO_SHOW = NUMERIC | BOOLEAN | TEMPORAL | CATEGORICAL  # values --redact still shows
NOT_A_KEY = TEMPORAL | BOOLEAN | NO_EQUALITY | {"real", "double precision", "jsonb", "bytea", "interval", "ARRAY"}
ID_LIKE = re.compile(r"(^id$|_id$|_key$|_uuid$|_code$|zip|postcode|_hash$)", re.I)
GEO_LIKE = re.compile(r"(lat|lng|lon|latitude|longitude)$", re.I)
PERCENTILES = [0.01, 0.25, 0.5, 0.75, 0.99]

MAX_TARGET_ENTRIES = 600   # per statement, well under PostgreSQL's 1664
MAX_DISTINCT_SORTS = 8     # count(DISTINCT ...) per statement: peak memory ~ 8 x work_mem
MAX_PERCENTILE_SORTS = 8   # percentile_cont(...) per statement in pass 2
VALUE_CHARS = 80           # example values are cut on the server to this many characters
DEFAULT_SAMPLE_ROWS = 200_000   # rows in a block sample: bounds sort spill (temp files) per statement
PROBE_TIMEOUT_MS = 2_000   # cheap checks (confirm NULL, overlap probe) give up after this
LOCK_CHECK_MS = 200        # lock_timeout of the probe that finds which table someone has locked
OVERLAP_PROBE_ROWS = 1_000  # child values probed before a name-only join candidate is measured
OVERLAP_MIN_SHARE = 0.5     # ... at least this share must occur in the parent to be worth measuring
MAX_TABLES_PER_NAME = 12   # a non-key-like name shared by more tables is not paired at all
MAX_PAIRS_PER_NAME = 10    # look-alike pairs listed per column name
VALUE_MODES = {
    "frequent": "default: example values only for low-cardinality columns and only values seen at least "
                "{k} times in the scanned rows, cut to 80 characters; never text minimum/maximum, never bytea",
    "redact": "--redact: no example values for text, citext, JSON, arrays, network, uuid, bytea or other "
              "non-numeric types; numeric, boolean, date/time and enum columns show frequent values only (>= {k})",
    "all": "--show-values: every example value including text minimum/maximum, cut to 80 characters "
           "(use on practice data only)",
}


class ConnectionLost(RuntimeError):
    """The session died (network, server restart, a DBA ending it) and could not be re-established."""


class _TableLocked(Exception):
    """Internal: another session holds a lock on the table being profiled."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, decimal.Decimal):
        return None if not value.is_finite() else float(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    return _jsonable(obj)


def _first_line(exc: BaseException) -> str:
    return (str(exc).strip().splitlines() or [type(exc).__name__])[0]


INVENTORY_SQL = """
WITH RECURSIVE tree AS (   -- members of each partition tree, read from pg_inherits: no table locks
    SELECT p.oid AS root, i.inhrelid AS relid
    FROM pg_class p JOIN pg_namespace pn ON pn.oid = p.relnamespace JOIN pg_inherits i ON i.inhparent = p.oid
    WHERE p.relkind = 'p' AND NOT p.relispartition AND pn.nspname = ANY(%(schemas)s)
    UNION ALL
    SELECT t.root, i.inhrelid FROM tree t JOIN pg_inherits i ON i.inhparent = t.relid
)
SELECT c.oid::bigint AS oid, n.nspname AS schema, c.relname AS table, c.relkind::text AS relkind,
       c.reltuples::float8 AS reltuples, c.relispopulated AS populated,
       ((SELECT coalesce(sum(r.relpages::bigint
                 + coalesce((SELECT tt.relpages FROM pg_class tt WHERE tt.oid = r.reltoastrelid), 0)
                 + coalesce((SELECT sum(ic.relpages) FROM pg_index x JOIN pg_class ic ON ic.oid = x.indexrelid
                             WHERE x.indrelid = r.oid), 0)), 0)
        FROM pg_class r WHERE r.oid = c.oid OR r.oid IN (SELECT relid FROM tree WHERE root = c.oid))
         * current_setting('block_size')::bigint)::bigint AS approx_bytes,
       greatest(st.last_analyze, st.last_autoanalyze) AS last_analyzed,
       obj_description(c.oid, 'pg_class') AS comment,
       EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conrelid = c.oid AND k.contype = 'p') AS has_pk,
       has_any_column_privilege(c.oid, 'SELECT')
         AND has_schema_privilege(n.oid, 'USAGE') AS readable,  -- without USAGE every scan would fail
       has_schema_privilege(n.oid, 'USAGE') AS schema_usable
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
LEFT JOIN pg_stat_all_tables st ON st.relid = c.oid
WHERE c.relkind IN ('r','p','m','v','f') AND NOT c.relispartition AND n.nspname = ANY(%(schemas)s)
ORDER BY n.nspname, c.relname"""

# Types are resolved from pg_type, not information_schema (which says USER-DEFINED for enums and
# citext, and hides columns you cannot read). Domains are looked through to their base type.
COLUMNS_SQL = """
SELECT a.attname AS name, format_type(a.atttypid, a.atttypmod) AS full_type,
       CASE WHEN bt.typcategory = 'A' THEN 'ARRAY'
            WHEN bt.typtype = 'e' THEN 'enum'
            WHEN bt.typname = 'citext' THEN 'citext'
            ELSE format_type(bt.oid, NULL) END AS data_type,
       CASE WHEN bt.typcategory = 'A' THEN format_type(bt.typelem, NULL) END AS element_type,
       NOT a.attnotnull AS nullable, a.attnum AS position,
       has_column_privilege(a.attrelid, a.attnum, 'SELECT') AS readable,
       col_description(a.attrelid, a.attnum) AS comment
FROM pg_attribute a
JOIN pg_type t ON t.oid = a.atttypid
JOIN pg_type bt ON bt.oid = CASE WHEN t.typtype = 'd' THEN t.typbasetype ELSE t.oid END
WHERE a.attrelid = %s::oid AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum"""

# Declared PK/UNIQUE/FK constraints, without the per-partition copies PostgreSQL keeps
# (conparentid <> 0, or a constraint whose table is itself a partition), plus unique indexes that
# enforce uniqueness without a constraint (kind 'i').
CONSTRAINTS_SQL = """
SELECT n.nspname AS schema, cl.relname AS table, con.conname AS name, con.contype::text AS kind,
       ARRAY(SELECT a.attname::text FROM unnest(con.conkey) WITH ORDINALITY k(attnum, ord)
             JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum ORDER BY k.ord) AS columns,
       fn.nspname AS ref_schema, fcl.relname AS ref_table, fcl.relkind::text AS ref_relkind,
       ARRAY(SELECT a.attname::text FROM unnest(con.confkey) WITH ORDINALITY k(attnum, ord)
             JOIN pg_attribute a ON a.attrelid = con.confrelid AND a.attnum = k.attnum ORDER BY k.ord) AS ref_columns
FROM pg_constraint con
JOIN pg_class cl ON cl.oid = con.conrelid JOIN pg_namespace n ON n.oid = cl.relnamespace
LEFT JOIN pg_class fcl ON fcl.oid = con.confrelid LEFT JOIN pg_namespace fn ON fn.oid = fcl.relnamespace
WHERE con.contype IN ('p','u','f') AND con.conparentid = 0 AND NOT cl.relispartition AND n.nspname = ANY(%(schemas)s)
UNION ALL
SELECT n.nspname, c.relname, ic.relname, 'i',
       ARRAY(SELECT a.attname::text FROM unnest(i.indkey::int2[]) WITH ORDINALITY k(attnum, ord)
             JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum
             WHERE k.ord <= i.indnkeyatts ORDER BY k.ord),
       NULL, NULL, NULL, NULL
FROM pg_index i
JOIN pg_class ic ON ic.oid = i.indexrelid JOIN pg_class c ON c.oid = i.indrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE i.indisunique AND i.indisvalid AND i.indpred IS NULL AND i.indexprs IS NULL
  AND NOT c.relispartition AND n.nspname = ANY(%(schemas)s)
  AND NOT EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conindid = i.indexrelid AND k.conrelid = i.indrelid
                  AND k.contype IN ('p','u','x'))
ORDER BY 1, 2, 4 DESC, 3"""

# Columns that lead a usable btree index: distinct days can then be read exactly, one index probe per day.
LEADING_BTREE_SQL = """
SELECT n.nspname AS schema, c.relname AS table, a.attname AS column
FROM pg_index i
JOIN pg_class ic ON ic.oid = i.indexrelid JOIN pg_am am ON am.oid = ic.relam
JOIN pg_class c ON c.oid = i.indrelid JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = i.indkey[0]
WHERE am.amname = 'btree' AND i.indisvalid AND i.indpred IS NULL AND i.indkey[0] <> 0
  AND NOT c.relispartition AND n.nspname = ANY(%(schemas)s)"""


class Profiler:
    def __init__(self, conn: psycopg.Connection, schemas: tuple[str, ...], *, sample_threshold: int = 1_000_000,
                 sample_rows: int = DEFAULT_SAMPLE_ROWS, categorical_max: int = 50, top_k: int = 8, values: str = "frequent",
                 min_value_count: int = 5, reconnect: Callable[[], psycopg.Connection] | None = None,
                 checkpoint: Callable[[dict], None] | None = None, max_seconds: float | None = None,
                 progress: Callable[[str], None] | None = print):
        if values not in VALUE_MODES:
            raise ValueError(f"values must be one of {sorted(VALUE_MODES)}")
        self.conn = conn
        self.schemas = list(schemas)
        self.sample_threshold = sample_threshold
        self.sample_rows = sample_rows
        self.categorical_max = categorical_max
        self.top_k = top_k
        self.values = values
        self.min_value_count = min_value_count
        self.reconnect = reconnect
        self.checkpoint = checkpoint
        self.max_seconds = max_seconds
        self.progress = progress or (lambda _msg: None)
        self.events: list[str] = []
        self.notes: list[str] = []
        self.failure: str | None = None       # kind of the last guarded failure: timeout | locked | error
        self.last_error: str = ""
        self.reconnected = False
        self.started = time.monotonic()
        self.report: dict[str, Any] | None = None
        self.stats = {"statements": 0, "max_target_entries": 0, "max_distinct_aggregates": 0,
                      "max_percentile_sorts": 0}

    # ----------------------------------------------------------- helpers
    def _execute(self, query: sql.Composable | str, params: Any) -> list[dict]:
        self.stats["statements"] += 1
        with self.conn.cursor(row_factory=dict_row) as cur:
            cur.execute(query, params)
            return cur.fetchall() if cur.description else []

    def _lost(self) -> bool:
        return self.conn.closed or self.conn.broken

    def _recover(self, exc: BaseException) -> None:
        """Reconnect once after a network-level loss (guards re-checked); give up on a deliberate shutdown."""
        why = _first_line(exc)
        deliberate = getattr(exc, "sqlstate", None) == "57P01" or "administrator command" in why
        if deliberate or self.reconnect is None or self.reconnected:
            raise ConnectionLost(why) from exc
        self.reconnected = True
        try:
            self.conn = self.reconnect()
        except Exception as exc2:  # noqa: BLE001 - any failure to reconnect ends the run
            raise ConnectionLost(f"{why}; reconnect failed ({type(exc2).__name__})") from exc2
        self.events.append(f"reconnected once after a lost connection ({why})")

    def rows(self, query: sql.Composable | str, params: Any = None) -> list[dict]:
        try:
            return self._execute(query, params)
        except psycopg.OperationalError as exc:
            if not self._lost():
                raise
            self._recover(exc)
            return self._execute(query, params)

    def _fail(self, label: str, exc: psycopg.Error) -> str:
        if isinstance(exc, psycopg.errors.LockNotAvailable):
            self.failure = "locked"
            return f"locked: {label}: another session holds a conflicting lock (gave up after lock_timeout)"
        if isinstance(exc, psycopg.errors.QueryCanceled):
            self.failure = "timeout"
            return f"timeout: {label}"
        self.failure = "error"
        return f"error: {label}: {type(exc).__name__}: {_first_line(exc)}"

    def safe_rows(self, label: str, query: sql.Composable | str, params: Any = None, *,
                  record: bool = True) -> list[dict] | None:
        """Run a statement; on timeout, lock or error, note it and return None instead of crashing the run."""
        self.failure = None
        try:
            return self.rows(query, params)
        except psycopg.Error as exc:
            if self._lost():
                raise ConnectionLost(_first_line(exc)) from exc
            self.last_error = self._fail(label, exc)
            if record:
                self.events.append(self.last_error)
            return None

    def probe(self, label: str, query: sql.Composable, timeout_ms: int,
              lock_timeout_ms: int | None = None) -> list[dict] | None:
        """A cheap check under short per-transaction timeouts (SET LOCAL leaks nothing, even behind a pooler).
        The lock timeout is the shorter of the two, so a lock is reported as a lock, not as a slow query."""
        self.failure = None
        lock_ms = lock_timeout_ms if lock_timeout_ms is not None else timeout_ms // 2
        try:
            with self.conn.transaction():
                self.conn.execute(sql.SQL("SET LOCAL statement_timeout = {}").format(sql.Literal(int(timeout_ms))))
                self.conn.execute(sql.SQL("SET LOCAL lock_timeout = {}").format(sql.Literal(int(lock_ms))))
                return self._execute(query, None)
        except psycopg.Error as exc:
            if self._lost():
                self._recover(exc)
                return None
            self.last_error = self._fail(label, exc)
            return None

    def out_of_time(self) -> bool:
        return self.max_seconds is not None and time.monotonic() - self.started > self.max_seconds

    @staticmethod
    def tref(schema: str, table: str) -> sql.Composed:
        return sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(table))

    @staticmethod
    def scan_ref(schema: str, table: str, relkind: str | None) -> sql.Composable:
        """What a scan reads: ONLY the table itself for plain tables and matviews (inheritance
        children are profiled on their own), the whole tree for a partitioned table."""
        ref = Profiler.tref(schema, table)
        return ref if relkind == "p" else sql.SQL("ONLY {}").format(ref)

    def sample_clause(self, est_rows: float) -> tuple[sql.Composable, bool, float]:
        if est_rows > self.sample_threshold:
            pct = min(100.0, max(0.0001, round(100.0 * self.sample_rows / est_rows, 4)))
            if pct < 100.0:
                return sql.SQL(" TABLESAMPLE SYSTEM ({}) REPEATABLE (42)").format(sql.Literal(pct)), True, pct
        return sql.SQL(""), False, 100.0

    def table_sample(self, t: dict) -> tuple[sql.Composable, bool, float]:
        """The sample a profiled table was read with, so every later check sees the same rows.
        (Deciding afresh could disagree: after a full scan est_rows holds the exact count.)"""
        if t.get("sampled"):
            pct = t["sample_pct"]
            return sql.SQL(" TABLESAMPLE SYSTEM ({}) REPEATABLE (42)").format(sql.Literal(pct)), True, pct
        if t.get("profiled"):
            return sql.SQL(""), False, 100.0
        return self.sample_clause(t["est_rows"])

    def _mark_locked(self, t: dict, when: str) -> None:
        """Someone locked a table after we had started on it: note it once, then leave it alone,
        so each remaining statement does not wait lock_timeout in turn."""
        if t.get("locked"):
            return
        t["locked"] = True
        t["note"] = f"locked by another session {when}: its remaining checks were skipped"
        self.events.append(f"locked: {t['schema']}.{t['table']}: another session took a lock {when}; "
                           "its remaining checks were skipped")

    def _find_locked(self, tables: list[dict | None], when: str) -> None:
        """A statement over several tables hit a lock. Find the holder with a near-instant probe
        (planning a query takes the same lock a scan needs) and mark only that table."""
        for t in tables:
            if t is None or t.get("locked"):
                continue
            q = sql.SQL("SELECT 1 FROM {} LIMIT 0").format(self.scan_ref(t["schema"], t["table"], t["relkind"]))
            if self.probe(f"lock check {t['schema']}.{t['table']}", q, PROBE_TIMEOUT_MS, LOCK_CHECK_MS) is None \
                    and self.failure == "locked":
                self._mark_locked(t, when)

    def show_values(self, c: dict) -> bool:
        """May example values of this column appear in the report at all?"""
        if c["data_type"] in NEVER_SHOW:
            return False
        return self.values != "redact" or c["data_type"] in SAFE_TO_SHOW

    def values_policy(self) -> dict:
        return {"mode": self.values, "min_value_count": self.min_value_count, "max_value_chars": VALUE_CHARS,
                "description": VALUE_MODES[self.values].format(k=self.min_value_count)}

    # ----------------------------------------------------------- 0. session
    def session(self) -> dict:
        r = self.rows("""SELECT current_database() AS database, current_user AS connected_as,
                                split_part(version(), ' on ', 1) AS server_version,
                                current_setting('default_transaction_read_only') AS read_only,
                                current_setting('statement_timeout') AS statement_timeout,
                                current_setting('lock_timeout') AS lock_timeout,
                                current_setting('TimeZone') AS timezone,
                                current_setting('work_mem') AS work_mem,
                                current_setting('temp_file_limit') AS temp_file_limit""")[0]
        r["ssl_in_use"] = bool(self.conn.pgconn.ssl_in_use)
        return r

    # ----------------------------------------------------------- 1. inventory
    def inventory(self) -> list[dict] | None:
        tables = self.safe_rows("inventory", INVENTORY_SQL, {"schemas": self.schemas})
        for t in tables or []:
            t.update(est_rows=max(t["reltuples"], 0.0), est_source="reltuples", total_bytes=t["approx_bytes"],
                     size_source="catalogue estimate (as of last VACUUM/ANALYZE)", profiled=False, sampled=False,
                     columns=[], unreadable_columns=[])
        return tables

    def columns(self, t: dict) -> list[dict] | None:
        cols = self.safe_rows(f"columns {t['schema']}.{t['table']}", COLUMNS_SQL, (t["oid"],))
        for c in cols or []:
            element = c["element_type"] or re.sub(r"(\[\])+$", "", c["full_type"])
            c["equality"] = c["data_type"] not in NO_EQUALITY and not (c["data_type"] == "ARRAY" and element in NO_EQUALITY)
        return cols

    # ----------------------------------------------------------- 2. columns
    def _select(self, label: str, src: sql.Composable, exprs: list[sql.Composable], *, distinct: int = 0,
                sorts: int = 0) -> list[dict] | None:
        self.stats["max_target_entries"] = max(self.stats["max_target_entries"], len(exprs) + 1)
        self.stats["max_distinct_aggregates"] = max(self.stats["max_distinct_aggregates"], distinct)
        self.stats["max_percentile_sorts"] = max(self.stats["max_percentile_sorts"], sorts)
        q = sql.SQL("SELECT {} FROM {}").format(sql.SQL(", ").join([sql.SQL("count(*) AS n_rows"), *exprs]), src)
        got = self.safe_rows(label, q, record=False)
        if got is None and self.failure == "locked":
            raise _TableLocked(self.last_error)
        return got

    @staticmethod
    def _batches(groups: list[tuple[int, list, int]], cap: int) -> list[list[tuple[int, list, int]]]:
        """Pack per-column expression groups into statements under both the entry and the sort budget."""
        out, cur, entries, cost = [], [], 1, 0
        for g in groups:
            if cur and (entries + len(g[1]) > MAX_TARGET_ENTRIES or cost + g[2] > cap):
                out.append(cur)
                cur, entries, cost = [], 1, 0
            cur.append(g)
            entries += len(g[1])
            cost += g[2]
        return out + ([cur] if cur else [])

    def _run_batched(self, label: str, src: sql.Composable, groups: list[tuple[int, list, int]],
                     cols: list[dict], *, cap: int, kind: str, minimal: bool) -> tuple[dict, dict]:
        """Run expression groups in batches; retry a failed batch column by column, and a failed
        column with only count(col) when ``minimal``. Returns (merged row, {column index: n_rows})."""
        merged: dict[str, Any] = {}
        n_of: dict[int, int] = {}
        cost_kw = "distinct" if kind == "pass1" else "sorts"
        for batch in self._batches(groups, cap):
            span = f"{cols[batch[0][0]]['name']}..{cols[batch[-1][0]]['name']}"
            got = self._select(f"{label} [{span}]", src, [e for g in batch for e in g[1]],
                               **{cost_kw: sum(g[2] for g in batch)})
            if got:
                merged.update(got[0])
                n_of.update({g[0]: got[0]["n_rows"] for g in batch})
                continue
            for i, exprs, cost in batch:
                col = cols[i]["name"]
                got = self._select(f"{label} {col}", src, exprs, **{cost_kw: cost}) if len(batch) > 1 else None
                if got:
                    merged.update(got[0])
                    n_of[i] = got[0]["n_rows"]
                    continue
                reason = self.last_error
                if minimal:
                    nn = sql.SQL("count({}) AS {}").format(sql.Identifier(col), sql.Identifier(f"c{i}_nn"))
                    got = self._select(f"{label} {col} (count only)", src, [nn])
                    if got:
                        merged.update(got[0])
                        n_of[i] = got[0]["n_rows"]
                        cols[i]["profile_note"] = f"only counted: {reason}"
                        self.events.append(f"{reason} (column {col} kept with its non-null count only)")
                        continue
                cols[i].setdefault("profile_error", reason)
                self.events.append(f"{reason} (column {col})")
        return merged, n_of

    def _pass1_exprs(self, i: int, c: dict) -> tuple[list[sql.Composable], int]:
        col, dtype = sql.Identifier(c["name"]), c["data_type"]
        a = lambda suffix: sql.Identifier(f"c{i}_{suffix}")  # noqa: E731
        x = sql.SQL("({}::text)").format(col) if dtype in TEXT else col
        exprs = [sql.SQL("count({}) AS {}").format(col, a("nn"))]
        distinct = 0
        if c["equality"]:
            exprs.append(sql.SQL("count(DISTINCT {}) AS {}").format(x, a("nd")))
            distinct += 1
        if dtype in NUMERIC:
            f = sql.SQL("({}::float8)").format(col)
            fin = (sql.SQL(" FILTER (WHERE {} NOT IN ('NaN', 'Infinity', '-Infinity'))").format(f)
                   if dtype in FLOATING else sql.SQL(""))
            exprs += [sql.SQL("min({}){} AS {}").format(f, fin, a("min")), sql.SQL("max({}){} AS {}").format(f, fin, a("max")),
                      sql.SQL("avg({}){} AS {}").format(f, fin, a("mean")),
                      sql.SQL("count(*) FILTER (WHERE {} = 0) AS {}").format(col, a("zero")),
                      sql.SQL("count(*) FILTER (WHERE {} < 0) AS {}").format(col, a("neg"))]
            if dtype in FLOATING:
                exprs += [sql.SQL("count(*) FILTER (WHERE {} = 'NaN') AS {}").format(f, a("nan")),
                          sql.SQL("count(*) FILTER (WHERE {} IN ('Infinity', '-Infinity')) AS {}").format(f, a("inf"))]
        elif dtype in TEXT:
            if self.values == "all":
                exprs += [sql.SQL("left(min({}), {}) AS {}").format(x, sql.Literal(VALUE_CHARS), a("min")),
                          sql.SQL("left(max({}), {}) AS {}").format(x, sql.Literal(VALUE_CHARS), a("max"))]
            digits = sql.SQL("{} ~ '^[0-9]+$'").format(x)
            exprs += [sql.SQL("min(length({})) AS {}").format(x, a("minlen")),
                      sql.SQL("avg(length({}))::float8 AS {}").format(x, a("avglen")),
                      sql.SQL("max(length({})) AS {}").format(x, a("maxlen")),
                      sql.SQL("count(*) FILTER (WHERE trim({}) = '') AS {}").format(x, a("blank")),
                      sql.SQL("count(*) FILTER (WHERE {} <> trim({})) AS {}").format(x, x, a("padded")),
                      sql.SQL("count(DISTINCT lower(trim({}))) AS {}").format(x, a("lnd")),
                      sql.SQL("count(*) FILTER (WHERE {}) AS {}").format(digits, a("digits")),
                      sql.SQL("min(length({})) FILTER (WHERE {}) AS {}").format(x, digits, a("dminlen")),
                      sql.SQL("max(length({})) FILTER (WHERE {}) AS {}").format(x, digits, a("dmaxlen"))]
            distinct += 1
        elif dtype in TEMPORAL:
            fin = sql.SQL("isfinite({})").format(col)
            exprs += [sql.SQL("(min({}) FILTER (WHERE {}))::text AS {}").format(col, fin, a("min")),
                      sql.SQL("(max({}) FILTER (WHERE {}))::text AS {}").format(col, fin, a("max")),
                      sql.SQL("count(DISTINCT {}::date) FILTER (WHERE {}) AS {}").format(col, fin, a("days")),
                      sql.SQL("count(*) FILTER (WHERE NOT {}) AS {}").format(fin, a("inf"))]
            distinct += 1
        elif dtype in BOOLEAN:
            exprs.append(sql.SQL("count(*) FILTER (WHERE {}) AS {}").format(col, a("true")))
        return exprs, distinct

    def _pass2_exprs(self, i: int, c: dict, mean: float) -> list[sql.Composable]:
        col = sql.Identifier(c["name"])
        f = sql.SQL("({}::float8)").format(col)
        fin = (sql.SQL(" FILTER (WHERE {} NOT IN ('NaN', 'Infinity', '-Infinity'))").format(f)
               if c["data_type"] in FLOATING else sql.SQL(""))
        d = sql.SQL("({} - {})").format(f, sql.Literal(mean))
        a = lambda suffix: sql.Identifier(f"c{i}_{suffix}")  # noqa: E731
        return [sql.SQL("avg(power({}, 2)){} AS {}").format(d, fin, a("m2")),
                sql.SQL("avg(power({}, 3)){} AS {}").format(d, fin, a("m3")),
                sql.SQL("avg(power({}, 4)){} AS {}").format(d, fin, a("m4")),
                sql.SQL("percentile_cont({}::float8[]) WITHIN GROUP (ORDER BY {}){} AS {}").format(
                    sql.Literal(PERCENTILES), f, fin, a("pct"))]

    def _locked(self, t: dict) -> None:
        t.update(profiled=False, locked=True, note="skipped: another session holds a lock on it (lock_timeout)")

    def profile_table(self, t: dict) -> None:
        schema, table, name = t["schema"], t["table"], f"{t['schema']}.{t['table']}"
        t["visited"] = True
        cols = self.columns(t)
        t["columns"] = cols or []
        if not t["readable"]:
            t["note"] = ("no SELECT privilege: listed, not scanned" if t.get("schema_usable", True) else
                         f"no USAGE privilege on schema {schema} (ask for GRANT USAGE ON SCHEMA): listed, not scanned")
            return
        if t["relkind"] in ("v", "f"):
            t["note"] = "views/foreign tables are listed but not scanned (they may be expensive to evaluate)"
            return
        if t["relkind"] == "m" and not t["populated"]:
            t["note"] = "materialized view has not been populated (REFRESH it first)"
            return
        if cols is None:
            t["note"] = "column list unavailable (see events)"
            return
        t["unreadable_columns"] = [c["name"] for c in cols if not c["readable"]]
        ref = self.scan_ref(schema, table, t["relkind"])

        # Planner estimate: handles never-analysed tables (size-based) and sums partitions. It is
        # also the canary for locks: a table someone holds exclusively fails here, after lock_timeout.
        got = self.safe_rows(f"estimate {name}", sql.SQL("EXPLAIN (FORMAT JSON) SELECT 1 FROM {}").format(ref))
        if got is None and self.failure == "locked":
            return self._locked(t)
        with contextlib.suppress(TypeError, IndexError, KeyError, ValueError):
            t["est_rows"], t["est_source"] = float(got[0]["QUERY PLAN"][0]["Plan"]["Plan Rows"]), "planner"
        size_q = (sql.SQL("WITH RECURSIVE tree AS (SELECT %s::oid AS relid UNION ALL SELECT i.inhrelid FROM tree "
                          "JOIN pg_inherits i ON i.inhparent = tree.relid) "
                          "SELECT sum(pg_total_relation_size(relid))::bigint AS b FROM tree") if t["relkind"] == "p"
                  else sql.SQL("SELECT pg_total_relation_size(%s::oid) AS b"))
        got = self.safe_rows(f"size {name}", size_q, (t["oid"],))
        if got is None and self.failure == "locked":
            return self._locked(t)
        if got and got[0]["b"] is not None:
            t["total_bytes"], t["size_source"] = got[0]["b"], "exact (pg_total_relation_size)"

        sample, sampled, pct = self.sample_clause(t["est_rows"])
        t["sampled"], t["sample_pct"] = sampled, pct if sampled else None
        src = sql.SQL("{}{}").format(ref, sample)
        readable = [(i, c) for i, c in enumerate(cols) if c["readable"]]
        try:
            self._profile_columns(t, cols, readable, src)
            if t["profiled"]:
                self._duplicates(t, ref, sample)
        except _TableLocked:
            self.events.append(f"locked: {name}: another session took a lock while it was being profiled")
            self._locked(t)

    def _profile_columns(self, t: dict, cols: list[dict], readable: list[tuple[int, dict]],
                         src: sql.Composable) -> None:
        name = f"{t['schema']}.{t['table']}"
        # Pass 1: counts, distincts, ranges, means, text hygiene, temporal spans (in small statements).
        groups = [(i, *self._pass1_exprs(i, c)) for i, c in readable]
        r1, n_of = self._run_batched(f"pass1 {name}", src, groups, cols, cap=MAX_DISTINCT_SORTS,
                                     kind="pass1", minimal=True)
        if not readable:
            got = self._select(f"pass1 {name}", src, [])
            n_of = {-1: got[0]["n_rows"]} if got else {}
        if not n_of:
            t["note"] = "not profiled: every statement failed (see events)"
            return
        n = next(iter(n_of.values()))
        t["profiled"], t["rows_scanned"] = True, n
        if not t["sampled"]:  # a full scan has just counted the rows: better than any estimate
            t["planner_rows"], t["est_rows"], t["est_source"] = t["est_rows"], n, "full scan count"

        # Pass 2: central moments around the pass-1 means, plus percentiles, over finite values.
        g2 = []
        for i, c in readable:
            mean = r1.get(f"c{i}_mean")
            if c["data_type"] in NUMERIC and i in n_of and mean is not None and "profile_note" not in c:
                g2.append((i, self._pass2_exprs(i, c, mean), 1))
        r2, _ = self._run_batched(f"pass2 {name}", src, g2, cols, cap=MAX_PERCENTILE_SORTS,
                                  kind="pass2", minimal=False) if g2 else ({}, {})

        for i, c in readable:
            if i not in n_of:
                c["profile"] = {"error": c.get("profile_error", "not profiled")}
                continue
            self._column_profile(t, c, i, r1, r2, n_of[i], src)

    def _column_profile(self, t: dict, c: dict, i: int, r1: dict, r2: dict, n: int, src: sql.Composable) -> None:
        g = lambda k: r1.get(f"c{i}_{k}")  # noqa: E731
        name, dtype = f"{t['schema']}.{t['table']}", c["data_type"]
        nn = g("nn") or 0
        prof: dict[str, Any] = {"non_null": nn, "null_rate": round(1 - nn / n, 6) if n else None, "distinct": g("nd")}
        if "profile_note" in c:
            prof["note"] = c["profile_note"]
        if prof["distinct"] is not None and nn:
            prof["distinct_ratio"] = round(prof["distinct"] / nn, 6)
        if dtype in NUMERIC and nn and "profile_note" not in c:
            nan, inf = g("nan") or 0, g("inf") or 0
            mean = g("mean")
            m2, m3, m4 = r2.get(f"c{i}_m2"), r2.get(f"c{i}_m3"), r2.get(f"c{i}_m4")
            # No m2 means pass 2 failed (timeout, overflow) or there was no finite value: the spread is
            # then unknown, which is not the same as zero, so it is never mistaken for a constant.
            std = math.sqrt(max(m2, 0.0)) if m2 is not None else None
            constant = prof["distinct"] == 1 or (std is not None and mean is not None
                                                 and std <= 1e-12 * max(1.0, abs(mean)))
            if constant:
                std = 0.0
            pct = r2.get(f"c{i}_pct")
            prof.update(min=g("min"), max=g("max"), mean=mean, std=std,
                        share_zero=round((g("zero") or 0) / nn, 6), share_negative=round((g("neg") or 0) / nn, 6),
                        percentiles=dict(zip(["p01", "p25", "p50", "p75", "p99"], pct)) if pct else None,
                        skewness=round(m3 / std ** 3, 4) if std and m3 is not None else None,
                        excess_kurtosis=round(m4 / std ** 4 - 3, 4) if std and m4 is not None else None)
            if m2 is None and c.get("profile_error"):
                prof["note"] = f"spread, shape and percentiles not measured: {c['profile_error']}"
            if dtype in FLOATING:
                prof.update(nan=nan, infinite=inf)
        elif dtype in TEXT and nn and "profile_note" not in c:
            nd, lnd = g("nd"), g("lnd")
            prof.update(min_length=g("minlen"), avg_length=round(g("avglen") or 0, 2), max_length=g("maxlen"),
                        blank=g("blank"), padded=g("padded"),
                        case_or_space_variants=(nd - lnd) if nd is not None and lnd is not None else None,
                        digits_only=g("digits"), digit_length_range=[g("dminlen"), g("dmaxlen")])
            if self.values == "all":
                prof.update(min=g("min"), max=g("max"))
        elif dtype in TEMPORAL and nn and "profile_note" not in c:
            prof.update(min=g("min"), max=g("max"), distinct_days=g("days"), infinite=g("inf") or 0)
        elif dtype in BOOLEAN and nn and "profile_note" not in c:
            prof["share_true"] = round((g("true") or 0) / nn, 6)
        c["profile"] = prof

        # A block sample can miss every non-null row; confirm "entirely NULL" on the full table cheaply.
        if nn == 0 and n and t["sampled"]:
            got = self.probe(f"confirm NULL {name}.{c['name']}", sql.SQL(
                "SELECT 1 AS x FROM {} WHERE {} IS NOT NULL LIMIT 1").format(
                self.scan_ref(t["schema"], t["table"], t["relkind"]), sql.Identifier(c["name"])),
                PROBE_TIMEOUT_MS)
            if got is None and self.failure == "locked":
                raise _TableLocked(self.last_error)
            prof["all_null_confirmed"] = None if got is None else not got

        # Class balance for low-cardinality columns. NULL is not a class: shares are over non-null rows.
        nd = prof.get("distinct")
        if c["equality"] and nd and nd <= self.categorical_max and nn and "profile_note" not in c:
            key = sql.SQL("({}::text)").format(sql.Identifier(c["name"])) if dtype in TEXT else sql.Identifier(c["name"])
            show = self.show_values(c)
            value = (sql.SQL("left({}::text, {}) AS value, ").format(key, sql.Literal(VALUE_CHARS)) if show
                     else sql.SQL(""))
            order = sql.SQL("ORDER BY n DESC, value") if show else sql.SQL("ORDER BY n DESC")
            top = self.safe_rows(f"top values {name}.{c['name']}", sql.SQL(
                "SELECT {value}count(*) AS n FROM {src} WHERE {col} IS NOT NULL GROUP BY {key} {order} LIMIT {k}"
            ).format(value=value, src=src, col=sql.Identifier(c["name"]), key=key, order=order,
                     k=sql.Literal(self.top_k)), record=False)
            if top is None:
                if self.failure == "locked":  # locked after pass 2: stop here, not once per column
                    raise _TableLocked(self.last_error)
                self.events.append(self.last_error)
            if top:
                prof["mode_share"] = round(top[0]["n"] / nn, 6)
                prof["top_shares"] = [round(x["n"] / nn, 6) for x in top]
                if show:
                    keep = [x for x in top if self.values == "all" or x["n"] >= self.min_value_count]
                    prof["top_values"] = [{"value": x["value"], "count": x["n"], "share": round(x["n"] / nn, 6)}
                                          for x in keep]
                    withheld = len(top) - len(keep)
                else:
                    withheld = len(top)
                if withheld:
                    prof["values_withheld"] = withheld

    def _duplicates(self, t: dict, ref: sql.Composable, sample: sql.Composable) -> None:
        """Exact duplicate rows of a PK-less table: count(*) - count(DISTINCT md5(row as text)), which also
        works when a column (json, point ...) has no equality operator. It reads the same rows as the
        column profile: the whole table when that was small enough, else the block sample, where the
        count is a lower bound. (A full-table DISTINCT over every row is one of the largest temp-file
        spills a profiler can cause.)"""
        if t.get("has_pk") or t["relkind"] not in ("r", "p", "m") or t["unreadable_columns"]:
            return
        name = f"{t['schema']}.{t['table']}"
        got = self.safe_rows(f"duplicates {name}", sql.SQL(
            "SELECT count(*) - count(DISTINCT md5(ROW(_fe_row.*)::text)) AS dup FROM {} AS _fe_row{}").format(
            ref, sample), record=False)
        if got is None:
            if self.failure == "locked":
                raise _TableLocked(self.last_error)
            self.events.append(self.last_error)
            return
        t["duplicate_rows"] = got[0]["dup"]
        t["duplicate_basis"] = "block sample (lower bound)" if t["sampled"] else "full table"

    # ----------------------------------------------------------- 3. relationships
    def constraints(self) -> list[dict]:
        return self.safe_rows("constraints", CONSTRAINTS_SQL, {"schemas": self.schemas}) or []

    @staticmethod
    def _join_type(c: dict) -> str:
        return c["full_type"] if c["data_type"] in ("enum", "ARRAY", "USER-DEFINED") else c["data_type"]

    def relationship_candidates(self, tables: list[dict], constraints: list[dict]) -> tuple[list[dict], list[dict]]:
        """Join candidates by column name, built in one pass over name buckets (no all-pairs loop).

        Many-to-one: a non-unique column whose namesake is a single-column PK/UNIQUE key (constraint
        or unique index) elsewhere, or the convention <entity>_id -> <entity>(s).id. A name that is
        not key-like (email, name, status ...) is marked ``key_like: False``: sharing such a name is
        weak evidence, so the check first probes whether the values overlap at all. Look-alikes:
        key-like names that are non-unique in several tables, reported once per name.
        """
        unique1 = {(k["schema"], k["table"], k["columns"][0]) for k in constraints
                   if k["kind"] in ("p", "u", "i") and len(k["columns"]) == 1}
        declared = {(k["schema"], k["table"], c, k["ref_schema"], k["ref_table"], rc)
                    for k in constraints if k["kind"] == "f" for c, rc in zip(k["columns"], k["ref_columns"])}
        cols = {}
        for t in tables:
            if t["relkind"] not in ("r", "p", "m"):
                continue
            for c in t.get("columns", []):
                if c["data_type"] not in NOT_A_KEY and c["equality"] and c["readable"]:
                    key = (t["schema"], t["table"], c["name"])
                    cols[key] = {"key": key, "jtype": self._join_type(c), "unique": key in unique1}
        strip = lambda n: re.sub(r"^[a-z0-9]+_", "", n)  # noqa: E731
        buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for m in cols.values():
            buckets[("same name", m["key"][2])].append(m)
            stripped = strip(m["key"][2])
            if stripped != m["key"][2] and len(stripped) >= 8:
                buckets[("same name after prefix", stripped)].append(m)

        out, hazards, seen = [], [], set()

        def emit(left: dict, right: dict, match: str, kind: str, key_like: bool = True) -> None:
            pair = left["key"] + right["key"]
            if pair in seen or (left["key"][:2] == right["key"][:2]):
                return
            seen.add(pair)
            out.append({"left": ".".join(left["key"]), "right": ".".join(right["key"]),
                        "left_key": list(left["key"]), "right_key": list(right["key"]), "match": match, "kind": kind,
                        "key_like": key_like, "declared": pair in declared})

        for (match, name), members in sorted(buckets.items()):
            n_tables = len({m["key"][:2] for m in members})
            if n_tables < 2:
                continue
            if match == "same name after prefix" and len({m["key"][2] for m in members}) == 1:
                continue  # every member has the same full name: the exact-name bucket already covers it
            key_like = bool(ID_LIKE.search(name)) and name.lower() != "id"
            if n_tables > MAX_TABLES_PER_NAME and not key_like:
                self.notes.append(f"join candidates: '{name}' appears in {n_tables} tables but is not key-like; not paired")
                continue
            uniques = [m for m in members if m["unique"]]
            others = [m for m in members if not m["unique"]]
            if name.lower() != "id":  # a non-unique bare "id" is that relation's own row number, not a reference
                for left in others:
                    for right in uniques:
                        if left["jtype"] == right["jtype"]:
                            emit(left, right, match, "many-to-one", key_like)
            if not key_like:
                continue
            # Count the look-alike pairs arithmetically (same type, different tables, not a declared FK)
            # and list only the first few, so a name shared by thousands of tables stays cheap.
            jtype_of = {m["key"]: m["jtype"] for m in others}
            n_pairs = -sum(1 for d in declared if d[:3] in jtype_of and jtype_of[d[:3]] == jtype_of.get(d[3:]))
            for _, grp in itertools.groupby(sorted(others, key=lambda m: m["jtype"]), key=lambda m: m["jtype"]):
                grp = list(grp)
                n_pairs += math.comb(len(grp), 2) - sum(math.comb(v, 2) for v in Counter(m["key"][:2] for m in grp).values())
            if n_pairs <= 0:
                continue
            pairs = ((lft, rgt) for lft, rgt in itertools.combinations(others, 2)
                     if lft["key"][:2] != rgt["key"][:2] and lft["jtype"] == rgt["jtype"]
                     and lft["key"] + rgt["key"] not in declared and rgt["key"] + lft["key"] not in declared)
            listed = list(itertools.islice(pairs, MAX_PAIRS_PER_NAME))
            for lft, rgt in listed:
                emit(lft, rgt, match, "many-to-many (fan-out hazard: aggregate one side first)")
            if n_pairs > len(listed):
                self.notes.append(f"join candidates: {n_pairs - len(listed)} more look-alike pairs for "
                                  f"'{name}' not listed (cap {MAX_PAIRS_PER_NAME} per name)")
            hazards.append({"column": name, "match": match,
                            "non_unique_in": sorted({".".join(m["key"][:2]) for m in others}),
                            "unique_in": sorted({".".join(m["key"][:2]) for m in uniques}),
                            "pairs": n_pairs, "pairs_listed": len(listed)})

        # Convention: orders.customer_id -> customer(s).id (Rails, Django and friends).
        for m in cols.values():
            s, t, c = m["key"]
            hit = re.fullmatch(r"(.+)_id", c, re.I)
            if not hit or m["unique"]:
                continue
            ent = hit.group(1).lower()
            for parent in dict.fromkeys([ent, ent + "s", ent + "es"] + ([ent[:-1] + "ies"] if ent.endswith("y") else [])):
                pk = cols.get((s, parent, "id"))
                if pk and pk["unique"] and pk["jtype"] == m["jtype"] and parent != t:
                    emit(m, pk, "<entity>_id -> <entity>.id", "many-to-one")
                    break
        return sorted(out, key=lambda r: (r["declared"], r["kind"], r["left"])), hazards

    @staticmethod
    def _unmeasurable(t: dict | None, cols: list[str]) -> str | None:
        if t is None:
            return None
        if not t.get("readable"):
            return f"{t['schema']}.{t['table']} is not accessible"
        if t.get("locked"):
            return f"{t['schema']}.{t['table']} was locked"
        if not t.get("profiled"):
            return f"{t['schema']}.{t['table']} was not profiled"
        unreadable = set(t.get("unreadable_columns") or []) & set(cols)
        return f"no SELECT privilege on {sorted(unreadable)}" if unreadable else None

    def _measure(self, child: tuple[str, str], ccols: list[str], parent: tuple[str, str], pcols: list[str],
                 origin: str, tmap: dict, parent_relkind: str | None, gate: bool = False) -> dict:
        """Measure one child -> parent relationship. ``gate``: the pair shares only a generic name, so a
        quick probe must first show that most child values occur in the parent (else it is a naming
        coincidence, and its 'orphans' would be every child row)."""
        (cs, ct), (ps, pt) = child, parent
        label = f"{cs}.{ct}({', '.join(ccols)}) -> {ps}.{pt}({', '.join(pcols)})"
        rec: dict[str, Any] = {"relationship": label, "child": [cs, ct, list(ccols)], "parent": [ps, pt, list(pcols)],
                               "origin": origin, "child_sampled": False, "parent_key_duplicates": 0,
                               "parent_key_unique": "by declaration (PRIMARY KEY, UNIQUE or unique index)"}
        ctab, ptab = tmap.get(child), tmap.get(parent)
        why = self._unmeasurable(ctab, ccols) or self._unmeasurable(ptab, pcols)
        if why or ctab is None:
            rec["note"] = f"not measured: {why or 'child table not in scope'}"
            return rec
        sample, sampled, pct = self.table_sample(ctab)
        rec["child_sampled"], rec["child_sample_pct"] = sampled, pct if sampled else None
        cref = self.scan_ref(cs, ct, ctab["relkind"])
        pref = self.scan_ref(ps, pt, ptab["relkind"] if ptab else parent_relkind)
        ck = [sql.SQL("c.{}").format(sql.Identifier(x)) for x in ccols]
        pk = [sql.SQL("p.{}").format(sql.Identifier(x)) for x in pcols]
        has_key = sql.SQL(" AND ").join(sql.SQL("{} IS NOT NULL").format(k) for k in ck)
        match = sql.SQL(" AND ").join(sql.SQL("{} = {}").format(p, c) for p, c in zip(pk, ck))

        def failed(note: str, suspects: list[dict | None]) -> dict:
            if self.failure == "locked":
                self._find_locked(suspects, "during the relationship checks")
                note = "not measured: a table was locked by another session (see events)"
            rec["note"] = note
            return rec

        if gate:
            # Up to OVERLAP_PROBE_ROWS index probes decide whether the shared name means shared values.
            got = self.probe(f"overlap {label}", sql.SQL(
                "SELECT count(*) AS probed, count(*) FILTER (WHERE EXISTS (SELECT 1 FROM {pref} AS p WHERE {match})) "
                "AS matched FROM (SELECT {ck} FROM {cref} AS c WHERE {has_key} LIMIT {n}) AS c").format(
                pref=pref, match=match, ck=sql.SQL(", ").join(ck), cref=cref, has_key=has_key,
                n=sql.Literal(OVERLAP_PROBE_ROWS)), PROBE_TIMEOUT_MS)
            if got is None:
                return failed(f"not measured: overlap probe failed ({self.last_error})", [ctab, ptab])
            rec["overlap_probe"] = got[0]
            probed, matched = got[0]["probed"], got[0]["matched"]
            if probed and matched / probed < OVERLAP_MIN_SHARE:
                rec["note"] = (f"not measured: only {matched:,} of {probed:,} probed child values occur in the parent; "
                               "a shared column name, probably not a join key")
                return rec
        # Group the child by key first, then probe the parent once per distinct key through its unique
        # index (EXISTS, per-column equality): no parent is materialised, NULL keys never match.
        q = sql.SQL("""
            SELECT coalesce(sum(g.n), 0)::bigint AS child_rows,
                   coalesce(sum(g.n) FILTER (WHERE NOT g.has_key), 0)::bigint AS child_null_keys,
                   coalesce(sum(g.n) FILTER (WHERE g.has_key AND NOT g.matched), 0)::bigint AS orphan_child_rows,
                   count(*) FILTER (WHERE g.matched) AS parents_with_children,
                   max(g.n) FILTER (WHERE g.matched) AS max_children_per_parent,
                   (avg(g.n) FILTER (WHERE g.matched))::float8 AS avg_children_per_parent
            FROM (SELECT count(*) AS n, ({has_key}) AS has_key,
                         EXISTS (SELECT 1 FROM {pref} AS p WHERE {match}) AS matched
                  FROM {cref} AS c{samp} GROUP BY {ck}) g""").format(
            has_key=has_key, match=match, pref=pref, cref=cref, samp=sample, ck=sql.SQL(", ").join(ck))
        got = self.safe_rows(f"relationship {label}", q)
        if not got:
            return failed("not measured (see events)", [ctab, ptab])
        rec.update(got[0])
        any_null = sql.SQL(" OR ").join(sql.SQL("{} IS NULL").format(k) for k in pk)
        not_null = ptab is not None and all(not c["nullable"] for c in ptab["columns"] if c["name"] in pcols)
        parent_small = ptab is not None and ptab["est_rows"] <= self.sample_threshold
        mx = rec["max_children_per_parent"]
        if not sampled and parent_small:
            pr = self.safe_rows(f"relationship parent {label}", sql.SQL(
                "SELECT count(*) AS parent_rows, count(*) FILTER (WHERE {}) AS parent_null_keys FROM {} AS p").format(
                any_null, pref))
            if pr:
                rec.update(pr[0])
                rec["childless_parents"] = (rec["parent_rows"] - rec["parent_null_keys"]
                                            - rec["parents_with_children"])
            elif self.failure == "locked":
                self._find_locked([ptab], "during the relationship checks")
        else:
            if not_null:
                rec["parent_null_keys"] = 0
            else:
                pr = self.safe_rows(f"relationship parent NULLs {label}", sql.SQL(
                    "SELECT count(*) AS parent_null_keys FROM {} AS p WHERE {}").format(pref, any_null))
                rec["parent_null_keys"] = pr[0]["parent_null_keys"] if pr else None
                if pr is None and self.failure == "locked":
                    self._find_locked([ptab], "during the relationship checks")
            rec["childless_parents"] = None
            if not sampled:
                rec["note"] = ("parent outside the profiled schemas: childless parents not counted" if ptab is None
                               else "parent too large to count childless parents exactly")
        if sampled:
            rows = rec["child_rows"] or 0
            rec["orphan_rate"] = round(rec["orphan_child_rows"] / rows, 6) if rows else None
            # TABLESAMPLE SYSTEM keeps each block with probability pct/100, so 100/pct scales a sample
            # count up to the table (unbiased, and independent of any planner estimate).
            rec["orphan_estimate"] = round(rec["orphan_child_rows"] * 100.0 / pct)
            rec["avg_children_per_parent"] = None
            rec["parents_with_children"] = None
            rec["max_is_lower_bound"] = True
            rec["cardinality"] = ("no matches in sample" if not mx else
                                  "one-to-many (seen in sample)" if mx > 1 else
                                  "at most one child per parent in sample (one-to-one not proven)")
        else:
            rec["cardinality"] = "no matches" if not mx else "one-to-many" if mx > 1 else "one-to-one"
        return rec

    def relationship_checks(self, tables: list[dict], constraints: list[dict], candidates: list[dict]) -> list[dict]:
        tmap = {(t["schema"], t["table"]): t for t in tables}
        rels = [((k["schema"], k["table"]), k["columns"], (k["ref_schema"], k["ref_table"]), k["ref_columns"],
                 "declared FK", k["ref_relkind"], False) for k in constraints if k["kind"] == "f"]
        for cand in candidates:
            if not cand["declared"] and cand["kind"] == "many-to-one" and cand["match"] != "same name after prefix":
                (ls, lt, lc), (rs, rt, rc) = cand["left_key"], cand["right_key"]
                rels.append(((ls, lt), [lc], (rs, rt), [rc], f"undeclared candidate ({cand['match']})", None,
                             not cand.get("key_like", True)))
        out = []
        for child, ccols, parent, pcols, origin, prelkind, gate in rels:
            if self.out_of_time():
                self.events.append("skipped: remaining relationship checks (time budget exhausted)")
                self.report["incomplete"] = self.report.get("incomplete") or "time budget exhausted"
                break
            out.append(self._measure(child, ccols, parent, pcols, origin, tmap, prelkind, gate))
        return out

    # ----------------------------------------------------------- 4. time
    def temporal_coverage(self, tables: list[dict]) -> list[dict]:
        indexed = {(r["schema"], r["table"], r["column"])
                   for r in self.safe_rows("btree index list", LEADING_BTREE_SQL, {"schemas": self.schemas}) or []}
        out = []
        for t in tables:
            if not t.get("profiled"):
                continue
            for c in t["columns"]:
                if t.get("locked"):  # locked during an earlier check: leave the rest of it alone
                    break
                p = c.get("profile") or {}
                if c["data_type"] not in TEMPORAL or not p.get("non_null") or p.get("note") or "min" not in p:
                    continue
                if p["non_null"] - (p.get("infinite") or 0) <= 0:
                    continue
                if self.out_of_time():
                    self.events.append("skipped: remaining temporal checks (time budget exhausted)")
                    self.report["incomplete"] = self.report.get("incomplete") or "time budget exhausted"
                    return out
                rec = (self._temporal_sampled(t, c, (t["schema"], t["table"], c["name"]) in indexed)
                       if t["sampled"] else self._temporal_exact(t, c))
                if rec:
                    rec["infinite"] = p.get("infinite") or 0
                    out.append(rec)
        return out

    def _temporal_exact(self, t: dict, c: dict) -> dict | None:
        q = sql.SQL("""
            WITH d AS (SELECT {c}::date AS day, count(*) AS n FROM {tab} WHERE {c} IS NOT NULL AND isfinite({c}) GROUP BY 1),
                 g AS (SELECT day, n, day - lag(day) OVER (ORDER BY day) AS gap FROM d),
                 b AS (SELECT min(day) AS first_day, max(day) AS last_day FROM d)
            SELECT b.first_day, b.last_day, (b.last_day - b.first_day + 1) AS span_days,
                   count(*) AS days_with_data,
                   count(*)::float8 / nullif(b.last_day - b.first_day + 1, 0) AS coverage_ratio,
                   coalesce(max(g.gap) - 1, 0) AS longest_gap_days,
                   avg(g.n)::float8 AS avg_rows_per_active_day,
                   (sum(g.n) FILTER (WHERE g.day < b.first_day + 30))::bigint AS rows_first_30d,
                   (sum(g.n) FILTER (WHERE g.day > b.last_day - 30))::bigint AS rows_last_30d,
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY g.n) AS median_rows_per_active_day
            FROM g CROSS JOIN b GROUP BY b.first_day, b.last_day""").format(
            c=sql.Identifier(c["name"]), tab=self.scan_ref(t["schema"], t["table"], t["relkind"]))
        got = self.safe_rows(f"temporal {t['schema']}.{t['table']}.{c['name']}", q)
        if not got:
            if self.failure == "locked":
                self._mark_locked(t, "during the temporal checks")
            return None
        return {"table": f"{t['schema']}.{t['table']}", "column": c["name"], "sampled": False, "estimated": [],
                "method": "exact (full scan)", **got[0]}

    def _temporal_sampled(self, t: dict, c: dict, indexed: bool) -> dict | None:
        """Block samples drop whole days of time-ordered data, so a sample can never show a gap.
        With a btree index we read the distinct days exactly (one index probe per day, a 'loose
        index scan'); otherwise coverage and gaps are left unmeasured. Row counts are scaled."""
        name = f"{t['schema']}.{t['table']}.{c['name']}"
        col, tab = sql.Identifier(c["name"]), self.scan_ref(t["schema"], t["table"], t["relkind"])
        days = None
        if indexed:
            q = sql.SQL("""
                WITH RECURSIVE days(day) AS (
                    (SELECT {c}::date FROM {tab} WHERE {c} > '-infinity' AND {c} < 'infinity' ORDER BY {c} LIMIT 1)
                  UNION ALL
                    SELECT (SELECT n.{c}::date FROM {tab} AS n WHERE n.{c} >= (d.day + 1)::{typ} AND n.{c} < 'infinity'
                            ORDER BY n.{c} LIMIT 1)
                    FROM days d WHERE d.day IS NOT NULL),
                g AS (SELECT day, day - lag(day) OVER (ORDER BY day) AS gap FROM days WHERE day IS NOT NULL)
                SELECT min(day) AS first_day, max(day) AS last_day, max(day) - min(day) + 1 AS span_days,
                       count(*) AS days_with_data, count(*)::float8 / nullif(max(day) - min(day) + 1, 0) AS coverage_ratio,
                       coalesce(max(gap) - 1, 0) AS longest_gap_days FROM g""").format(
                c=col, tab=tab, typ=sql.SQL(c["data_type"]))
            got = self.safe_rows(f"temporal days {name}", q)
            if got is None and self.failure == "locked":
                self._mark_locked(t, "during the temporal checks")
                return None
            days = got[0] if got and got[0]["days_with_data"] else None
        sample, _, pct = self.table_sample(t)
        per_day = self.safe_rows(f"temporal sample {name}", sql.SQL(
            "SELECT {c}::date AS day, count(*) AS n FROM {tab}{samp} WHERE {c} IS NOT NULL AND isfinite({c}) "
            "GROUP BY 1 ORDER BY 1").format(c=col, tab=tab, samp=sample))
        if per_day is None and self.failure == "locked":
            self._mark_locked(t, "during the temporal checks")
            return None
        if per_day is None and days is None:
            return None
        per_day = per_day or []
        scale = 100.0 / pct  # each block is kept with probability pct/100 (see _measure)
        rec: dict[str, Any] = {"table": f"{t['schema']}.{t['table']}", "column": c["name"], "sampled": True,
                               "sample_pct": pct, "median_rows_per_active_day": None}
        if days:
            rec.update(days)
            rec["method"] = f"days exact (loose index scan); row counts scaled from a {pct:g}% block sample"
            rec["estimated"] = ["avg_rows_per_active_day", "rows_first_30d", "rows_last_30d"]
        elif per_day:
            first, last = per_day[0]["day"], per_day[-1]["day"]
            rec.update(first_day=first, last_day=last, span_days=(last - first).days + 1, days_with_data=None,
                       coverage_ratio=None, longest_gap_days=None)
            rec["method"] = (f"{pct:g}% block sample: span approximate, coverage and gaps not measurable "
                             "(no btree index on the column)")
            rec["estimated"] = ["first_day", "last_day", "span_days", "avg_rows_per_day", "rows_first_30d", "rows_last_30d"]
        else:
            return None
        total = sum(d["n"] for d in per_day) * scale
        first, last = rec["first_day"], rec["last_day"]
        rec["rows_first_30d"] = round(sum(d["n"] for d in per_day if (d["day"] - first).days < 30) * scale)
        rec["rows_last_30d"] = round(sum(d["n"] for d in per_day if (last - d["day"]).days < 30) * scale)
        if rec.get("days_with_data"):
            rec["avg_rows_per_active_day"] = total / rec["days_with_data"]
        else:
            rec["avg_rows_per_active_day"] = None
            rec["avg_rows_per_day"] = total / rec["span_days"] if rec.get("span_days") else None
        return rec

    # ----------------------------------------------------------- 5. targets & flags
    @staticmethod
    def key_columns(constraints: list[dict]) -> set[tuple[str, str, str]]:
        return {(k["schema"], k["table"], col) for k in constraints for col in k["columns"]}

    def candidate_targets(self, tables: list[dict], constraints: list[dict], temporal: list[dict]) -> list[dict]:
        keys, out = self.key_columns(constraints), []
        for t in tables:
            for c in t.get("columns", []):
                p, name, dtype = c.get("profile") or {}, c["name"], c["data_type"]
                if not p.get("non_null") or (t["schema"], t["table"], name) in keys or ID_LIKE.search(name):
                    continue
                nd, nn = p.get("distinct") or 0, p["non_null"]
                where = f"{t['schema']}.{t['table']}.{name}"
                if 2 <= nd <= 20 and nn >= 100 and nd / nn <= 0.5 and dtype in NUMERIC | TEXT | BOOLEAN | CATEGORICAL:
                    top = p.get("top_values") or []
                    if top:
                        evidence = ", ".join(f"{x['value']} ({x['share']:.1%})" for x in top[:6])
                    elif p.get("top_shares"):
                        evidence = "values withheld by policy; class shares " + ", ".join(f"{s:.1%}" for s in p["top_shares"][:6])
                    else:
                        evidence = "values withheld by policy"
                    if p.get("null_rate"):
                        evidence += f"; {p['null_rate']:.0%} unlabelled (NULL)"
                    out.append({"problem": "classification", "column": where, "distinct": nd,
                                "majority_class_share": p.get("mode_share"), "evidence": evidence})
                elif nd > 50 and dtype in NUMERIC and not GEO_LIKE.search(name):
                    skew = p.get("skewness")
                    out.append({"problem": "regression", "column": where, "distinct": nd, "skewness": skew,
                                "evidence": f"median {(p.get('percentiles') or {}).get('p50', 'not measured')}, range {p.get('min')}..{p.get('max')}"
                                            + ("; right-skewed: consider log1p target" if skew and skew > 1 and (p.get('min') or 0) >= 0 else "")})
        for tc in temporal:
            cov = tc.get("coverage_ratio")
            if (tc.get("span_days") or 0) >= 90 and (cov is None or cov >= 0.8):
                per_day = tc.get("median_rows_per_active_day") or tc.get("avg_rows_per_active_day") or tc.get("avg_rows_per_day")
                rate = (f"median {per_day:.0f} rows/day" if tc.get("median_rows_per_active_day") is not None
                        else f"about {per_day:.0f} rows/day (estimated)" if per_day is not None else "rows/day unknown")
                coverage = f"coverage {cov:.0%}" if cov is not None else "coverage not measurable from a block sample"
                out.append({"problem": "time-series", "column": f"{tc['table']}.{tc['column']}",
                            "evidence": f"{tc['span_days']} days spanned{' (approx.)' if 'span_days' in tc.get('estimated', []) else ''}, "
                                        f"{coverage}, {rate}: aggregate per day/week"})
        multi_ts: dict[str, list[str]] = {}
        for tc in temporal:
            multi_ts.setdefault(tc["table"], []).append(tc["column"])
        for table, cols in multi_ts.items():
            if len(cols) >= 2:
                out.append({"problem": "derived (durations / lateness)", "column": table,
                            "evidence": f"{len(cols)} timestamps ({', '.join(cols)}): differences between them are classic "
                                        "regression targets (days between two events) or flags (actual later than promised)"})
        return out

    @staticmethod
    def quality_flags(tables: list[dict], relationships: list[dict], hazards: list[dict],
                      keys: set[tuple[str, str, str]] = frozenset()) -> list[dict]:
        flags = []
        add = lambda sev, where, msg: flags.append({"severity": sev, "where": where, "issue": msg})  # noqa: E731
        for t in tables:
            tname = f"{t['schema']}.{t['table']}"
            sampled = t.get("sampled")
            ins = f" (in a {t.get('sample_pct') or 0:g}% block sample)" if sampled else ""
            if t["relkind"] in ("r", "p") and not t.get("has_pk"):
                dup, basis = t.get("duplicate_rows"), t.get("duplicate_basis")
                extra = ""
                if dup and basis == "full table":
                    extra = f"; {dup:,} exact duplicate rows"
                elif dup:
                    extra = f"; {dup:,} exact duplicate rows in a block sample (the full table has at least as many)"
                add("high", tname, "no primary key: grain undeclared" + extra)
            if t.get("last_analyzed") is None and t["relkind"] in ("r", "m"):
                add("low", tname, "never ANALYZEd: pg_stats unavailable; row estimates are size-based")
            elif t.get("last_analyzed") is None and t["relkind"] == "p":
                add("low", tname, "partitioned parent never ANALYZEd (autovacuum never does it): run ANALYZE on it "
                                  "for parent-level pg_stats")
            if not t.get("profiled"):
                continue
            if t.get("rows_scanned") == 0:
                if sampled:
                    add("low", tname, "the block sample returned 0 rows: column statistics unavailable "
                                      "(rerun with a larger --sample-rows)")
                else:
                    add("info", tname, "table is empty: no column statistics")
                continue
            for c in t.get("columns", []):
                p, where = c.get("profile") or {}, f"{tname}.{c['name']}"
                if not p or p.get("null_rate") is None:
                    continue
                if p.get("non_null") == 0:
                    confirmed = p.get("all_null_confirmed")
                    if not sampled or confirmed:
                        add("high", where, "column is entirely NULL" + (" (confirmed on the full table)" if sampled else ""))
                    elif confirmed is False:
                        add("medium", where, f"no non-null values{ins}, but the full table has some: very sparse column")
                    else:
                        add("medium", where, f"entirely NULL{ins}; not confirmed on the full table")
                    continue
                if p.get("distinct") == 1:
                    if p.get("null_rate"):
                        add("low", where, f"one distinct non-null value plus NULLs{ins}: behaves as a yes/no indicator")
                    else:
                        add("medium", where, f"constant column (one distinct value){ins}: carries no signal")
                if (p.get("null_rate") or 0) > 0.5:
                    add("medium", where, f"{p['null_rate']:.0%} missing{ins}: is missingness itself informative?")
                if p.get("blank"):
                    add("medium", where, f"{p['blank']:,} blank strings{ins} (invisible missing values)")
                if p.get("padded"):
                    add("low", where, f"{p['padded']:,} values with leading/trailing whitespace{ins}")
                if p.get("case_or_space_variants"):
                    add("low", where, f"{p['case_or_space_variants']:,} extra distinct values caused by case/whitespace{ins}")
                lo, hi = (p.get("digit_length_range") or [None, None])
                if lo is not None and hi is not None and lo != hi and p.get("digits_only") == p.get("non_null"):
                    add("medium", where, "digit-only codes of varying length: leading zeros probably lost (store as text, lpad)")
                if p.get("nan") or (p.get("infinite") and c["data_type"] in NUMERIC):
                    add("low", where, f"{p.get('nan') or 0:,} NaN and {p.get('infinite') or 0:,} +-Infinity values{ins} "
                                      "(excluded from min/max/mean/percentiles)")
                elif p.get("infinite"):
                    add("info", where, f"{p['infinite']:,} infinite dates/timestamps{ins} (excluded from min/max and coverage)")
                is_key = (t["schema"], t["table"], c["name"]) in keys or ID_LIKE.search(c["name"])
                if p.get("skewness") is not None and abs(p["skewness"]) > 2 and not is_key:
                    add("info", where, f"strongly skewed (skew {p['skewness']}){ins}: consider log/Yeo-Johnson for linear models")
        for r in relationships:
            if r.get("orphan_child_rows"):
                if r.get("child_sampled"):
                    add("high", r["relationship"],
                        f"about {r.get('orphan_estimate') or 0:,} orphan child rows estimated ({r['orphan_child_rows']:,} in a "
                        f"{r.get('child_sample_pct') or 0:g}% sample, {r.get('orphan_rate') or 0:.2%}; lost in INNER JOIN)")
                else:
                    add("high", r["relationship"], f"{r['orphan_child_rows']:,} orphan child rows (lost in INNER JOIN)")
            if r.get("parent_null_keys"):
                add("low", r["relationship"], f"{r['parent_null_keys']:,} parent rows have a NULL key (they never join)")
        for h in hazards:
            where = f"{h['column']} ({h['match']})"
            if h["unique_in"]:
                add("medium", where, f"non-unique in {len(h['non_unique_in'])} tables ({', '.join(h['non_unique_in'][:5])}"
                                     f"{', ...' if len(h['non_unique_in']) > 5 else ''}), unique in {', '.join(h['unique_in'][:3])}: "
                                     "joining two of the non-unique tables directly multiplies rows; aggregate one side first")
            else:
                add("medium", where, f"appears in {len(h['non_unique_in'])} tables, unique nowhere: many-to-many look-alike key; "
                                     "aggregate one side before joining")
        order = {"high": 0, "medium": 1, "low": 2, "info": 3}
        return sorted(flags, key=lambda f: (order[f["severity"]], f["where"]))

    # ----------------------------------------------------------- orchestration
    def save(self, kind: str, record: dict) -> None:
        """Hand one finished piece (a table, the relationship results) to the checkpoint writer.
        Appending pieces keeps checkpointing linear; rewriting the growing report after every table
        would cost time and disk writes proportional to the square of the number of tables."""
        if self.checkpoint:
            self.checkpoint({"kind": kind, **_clean(record)})

    def run(self) -> dict:
        report: dict[str, Any] = {
            "session": self.session(), "schemas": self.schemas,
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "sampling": {"threshold_rows": self.sample_threshold, "sample_rows": self.sample_rows},
            "values_policy": self.values_policy(), "incomplete": None, "tables": [], "constraints": [],
            "join_candidates": [], "fanout_hazards": [], "relationships": [], "temporal": [], "candidate_targets": [],
            "quality_flags": [], "events": self.events, "notes": self.notes, "run_stats": self.stats}
        self.report = report
        if report["session"]["read_only"] != "on":
            raise RuntimeError("Session is not read-only; refusing to profile.")
        self.save("run", {k: report[k] for k in ("session", "schemas", "generated_at", "sampling", "values_policy")})
        tables = self.inventory()
        if tables is None:
            report["incomplete"] = "the inventory query failed (see events)"
            return _clean(report)
        report["tables"] = tables
        skipped = 0
        for i, t in enumerate(tables, 1):
            if self.out_of_time():
                t["note"] = "skipped: time budget exhausted"
                skipped += 1
                continue
            t0, before = time.monotonic(), len(self.events)
            self.profile_table(t)
            state = ("not accessible" if not t["readable"] else "LOCKED, skipped" if t.get("locked") else
                     f"sampled {t['sample_pct']:g}%" if t.get("sampled") else "full scan" if t.get("profiled") else
                     t.get("note", "not scanned"))
            new = len(self.events) - before
            self.progress(f"  [{i}/{len(tables)}] {t['schema']}.{t['table']}: ~{t['est_rows']:,.0f} rows ({t['est_source']}), "
                          f"{state}, {len(t['columns'])} columns, {time.monotonic() - t0:.1f}s"
                          + (f", {new} event(s)" if new else ""))
            self.save("table", t)
        if skipped:
            report["incomplete"] = f"time budget exhausted: {skipped} table(s) not scanned"
            self.events.append(f"skipped: {skipped} table(s) (time budget of {self.max_seconds / 60:g} min exhausted)")
        report["constraints"] = constraints = self.constraints()
        report["join_candidates"], report["fanout_hazards"] = self.relationship_candidates(tables, constraints)
        report["relationships"] = self.relationship_checks(tables, constraints, report["join_candidates"])
        self.save("relationships", {k: report[k] for k in ("constraints", "join_candidates", "fanout_hazards",
                                                            "relationships")})
        report["temporal"] = self.temporal_coverage(tables)
        report["candidate_targets"] = self.candidate_targets(tables, constraints, report["temporal"])
        report["quality_flags"] = self.quality_flags(tables, report["relationships"], report["fanout_hazards"],
                                                     self.key_columns(constraints))
        return _clean(report)

    def abort(self, why: str) -> dict | None:
        """Turn whatever has been measured so far into a report marked INCOMPLETE."""
        r = self.report
        if r is None:
            return None
        r["incomplete"] = why
        self.events.append(f"ABORTED: {why}: report INCOMPLETE; re-run to finish")
        for t in r["tables"]:
            if not t.get("visited"):
                t.setdefault("note", "not reached (run aborted)")
        r["quality_flags"] = self.quality_flags(r["tables"], r["relationships"], r["fanout_hazards"],
                                                self.key_columns(r["constraints"]))
        return _clean(r)


# ------------------------------------------------------------------- markdown
def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:,.{digits}f}" if abs(v) < 1e6 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def _pct(v: Any, digits: int = 1, missing: str = "") -> str:
    return missing if v is None else f"{v:.{digits}%}"


def to_markdown(r: dict, target: str) -> str:
    s = r["session"]
    L = [f"# Data profile: `{s['database']}`", ""]
    if r.get("incomplete"):
        L += [f"> **INCOMPLETE: {_fmt(r['incomplete'])}.** Everything below was measured before the run stopped; "
              "re-run to finish.", ""]
    L += [f"*Generated {r['generated_at']} as `{s['connected_as']}` on {s['server_version']}; "
          f"read-only = **{s['read_only']}**, statement timeout = {s['statement_timeout']}, lock timeout = "
          f"{s.get('lock_timeout')}, TLS = {'on' if s.get('ssl_in_use') else 'off'}, TimeZone = {s.get('timezone')} "
          f"(timestamptz values are bucketed into days in this zone); schemas: {', '.join(r['schemas'])}; "
          f"target: `{target}`.*", ""]
    if s.get("temp_file_limit") == "-1":
        L += [f"Server note: sorts larger than work_mem ({s.get('work_mem')}) spill to temporary files and "
              "temp_file_limit is unlimited for this role; to cap what profiling can write, a DBA can run "
              "`ALTER ROLE <you> SET temp_file_limit = '2GB'`.", ""]
    L += [f"Tables above {r['sampling']['threshold_rows']:,} estimated rows are profiled on a "
          f"~{r['sampling']['sample_rows']:,}-row repeatable block sample (marked *sampled*); figures from a sample "
          "are labelled as such. Row counts of fully scanned tables are exact (source: full scan count).", "",
          f"Values policy: {r['values_policy']['description']}.", ""]
    L += ["## 1. Inventory", "", "| table | kind | rows (source) | size | PK | sampled | last analysed |",
          "|---|---|---:|---:|---|---|---|"]
    kinds = {"r": "table", "p": "partitioned", "m": "mat. view", "v": "view", "f": "foreign"}
    for t in r["tables"]:
        size = t.get("total_bytes") or 0
        approx = "" if str(t.get("size_source", "")).startswith("exact") else "~"
        sampled = "yes ({:g}%)".format(t["sample_pct"]) if t.get("sampled") else ""
        L.append(f"| {_fmt(t['schema'] + '.' + t['table'])} | {kinds.get(t['relkind'], t['relkind'])} | "
                 f"{_fmt(int(t.get('est_rows') or 0))} ({t.get('est_source', 'reltuples')}) | {approx}{size / 1048576:,.1f} MB | "
                 f"{'yes' if t['has_pk'] else '**no**'} | {sampled} | {str(t.get('last_analyzed') or 'never')[:10]} |")
    hidden = [t for t in r["tables"] if not t.get("readable") or t.get("locked") or t.get("unreadable_columns")]
    if hidden:
        L += ["", "### Not accessible or skipped", "", "| table | reason |", "|---|---|"]
        for t in hidden:
            if not t.get("readable"):
                why = t.get("note") or "no SELECT privilege: not scanned"
            elif t.get("locked"):
                why = t.get("note") or "locked by another session: skipped"
            else:
                why = f"columns without SELECT privilege (not scanned): {', '.join(t['unreadable_columns'])}"
            L.append(f"| {_fmt(t['schema'] + '.' + t['table'])} | {_fmt(why)} |")
    L += ["", "## 2. Data-quality flags", "", "| severity | where | issue |", "|---|---|---|"]
    L += [f"| {f['severity']} | `{_fmt(f['where'])}` | {_fmt(f['issue'])} |" for f in r["quality_flags"]] or ["| none | | |"]
    L += ["", "## 3. Keys and relationships", "", "### Declared keys", "", "| table | kind | columns | references |",
          "|---|---|---|---|"]
    kk = {"p": "PRIMARY KEY", "u": "UNIQUE", "i": "UNIQUE INDEX", "f": "FOREIGN KEY"}
    for k in r["constraints"]:
        ref = f"{k['ref_schema']}.{k['ref_table']}({', '.join(k['ref_columns'])})" if k["kind"] == "f" else ""
        L.append(f"| {_fmt(k['schema'] + '.' + k['table'])} | {kk[k['kind']]} | {_fmt(', '.join(k['columns']))} | {_fmt(ref)} |")
    L += ["", "### Relationship checks (measured)", "",
          "Parent keys are unique by declaration, so parent duplicates are 0 by construction. With a sampled child, "
          "orphans are scaled estimates, the maximum is a lower bound and childless parents are not measured.", "",
          "| relationship | origin | child sampled | child rows | orphans | parent NULL keys | childless parents | "
          "max / avg children | cardinality |", "|---|---|---|---:|---:|---:|---:|---|---|"]
    for x in r["relationships"]:
        if x.get("child_sampled") and x.get("orphan_child_rows") is not None:
            orphans = f"{_fmt(x['orphan_child_rows'])} in sample (≈{_fmt(x.get('orphan_estimate'))})"
        else:
            orphans = _fmt(x.get("orphan_child_rows"))
        childless = "n/a (child sampled)" if x.get("child_sampled") else _fmt(x.get("childless_parents"))
        mx = ("≥ " if x.get("max_is_lower_bound") and x.get("max_children_per_parent") else "") + _fmt(x.get("max_children_per_parent"))
        csamp = "{:g}%".format(x["child_sample_pct"]) if x.get("child_sampled") else ""
        L.append(f"| {_fmt(x['relationship'])} | {_fmt(x['origin'])} | {csamp} | "
                 f"{_fmt(x.get('child_rows'))} | {orphans} | {_fmt(x.get('parent_null_keys'))} | {childless} | "
                 f"{mx} / {_fmt(x.get('avg_children_per_parent'), 2)} | {_fmt(x.get('cardinality') or x.get('note', 'not measured'))} |")
    L += ["", "### Join-key candidates by name", "", "| left | right | match | kind | declared |", "|---|---|---|---|---|"]
    L += [f"| {_fmt(c['left'])} | {_fmt(c['right'])} | {_fmt(c['match'])} | {c['kind']} | {'yes' if c['declared'] else 'no'} |"
          for c in r["join_candidates"]]
    if r.get("fanout_hazards"):
        L += ["", "### Look-alike keys (one line per name)", "", "| column | non-unique in | unique in | pairs (listed) |",
              "|---|---|---|---:|"]
        L += [f"| {_fmt(h['column'])} | {_fmt(', '.join(h['non_unique_in']))} | {_fmt(', '.join(h['unique_in'])) or 'nowhere'} | "
              f"{h['pairs']} ({h['pairs_listed']}) |" for h in r["fanout_hazards"]]
    if r.get("notes"):
        L += [""] + [f"*{_fmt(n)}*" for n in r["notes"]]
    L += ["", "## 4. Temporal coverage", "",
          "| column | sampled | first day | last day | span (days) | days with data | coverage | longest gap | rows/day | "
          "rows first 30d | rows last 30d | infinite | method |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for x in r["temporal"]:
        est = set(x.get("estimated") or [])
        mark = lambda k, v: (f"≈{v}" if v and k in est else v)  # noqa: E731
        per_day = x.get("median_rows_per_active_day")
        per_day_txt = (_fmt(per_day, 1) if per_day is not None else
                       f"≈{_fmt(x.get('avg_rows_per_active_day') or x.get('avg_rows_per_day'), 1)}"
                       if (x.get("avg_rows_per_active_day") or x.get("avg_rows_per_day")) is not None else "")
        L.append(f"| {_fmt(x['table'] + '.' + x['column'])} | {'yes' if x.get('sampled') else ''} | "
                 f"{mark('first_day', _fmt(x.get('first_day')))} | {mark('last_day', _fmt(x.get('last_day')))} | "
                 f"{mark('span_days', _fmt(x.get('span_days')))} | {_fmt(x.get('days_with_data')) or 'n/a'} | "
                 f"{_pct(x.get('coverage_ratio'), missing='n/a (sampled)')} | "
                 f"{_fmt(x.get('longest_gap_days')) if x.get('longest_gap_days') is not None else 'n/a'} | {per_day_txt} | "
                 f"{mark('rows_first_30d', _fmt(x.get('rows_first_30d')))} | {mark('rows_last_30d', _fmt(x.get('rows_last_30d')))} | "
                 f"{_fmt(x.get('infinite'))} | {_fmt(x.get('method'))} |")
    L += ["", "## 5. Candidate targets (a shortlist for discussion, not a decision)", "",
          "| problem | column / table | evidence |", "|---|---|---|"]
    L += [f"| {c['problem']} | `{_fmt(c['column'])}` | {_fmt(c['evidence'])} |" for c in r["candidate_targets"]]
    L += ["", "## 6. Column profiles", ""]
    for t in r["tables"]:
        L += [f"### {_fmt(t['schema'] + '.' + t['table'])}" + (f" *(sampled, {t['sample_pct']:g}%)*" if t.get("sampled") else ""), ""]
        if not t.get("profiled"):
            L += [f"*Not profiled: {_fmt(t.get('note', 'see events'))}.*", ""]
            continue
        L += ["| column | type | null % | distinct | min | p50 | max | skew | notes |", "|---|---|---:|---:|---|---|---|---:|---|"]
        for c in t["columns"]:
            p = c.get("profile", {})
            if not c.get("readable", True):
                L.append(f"| {_fmt(c['name'])} | {_fmt(c['full_type'])} | | | | | | | no SELECT privilege: not scanned |")
                continue
            notes = []
            if p.get("error") or p.get("note"):
                notes.append(p.get("error") or p.get("note"))
            if p.get("top_values"):
                notes.append("top: " + ", ".join(f"{v['value']} ({v['share']:.0%})" for v in p["top_values"][:4]))
            elif p.get("values_withheld"):
                notes.append(f"{p['values_withheld']} top value(s) withheld by policy")
            for key, label in (("blank", "blank"), ("padded", "padded"), ("case_or_space_variants", "case variants"),
                               ("nan", "NaN"), ("infinite", "infinite")):
                if p.get(key):
                    notes.append(f"{label} {p[key]:,}")
            if p.get("share_zero"):
                notes.append(f"zeros {p['share_zero']:.0%}")
            if "share_true" in p:
                notes.append(f"true {p['share_true']:.0%}")
            null_pct = "" if p.get("null_rate") is None else f"{p['null_rate'] * 100:.1f}"
            L.append(f"| {_fmt(c['name'])} | {_fmt(c['full_type'])} | {null_pct} | {_fmt(p.get('distinct'))} | "
                     f"{_fmt(p.get('min'))} | {_fmt((p.get('percentiles') or {}).get('p50'))} | {_fmt(p.get('max'))} | "
                     f"{_fmt(p.get('skewness'), 2)} | {_fmt('; '.join(notes))} |")
        if t.get("duplicate_rows"):
            basis = t.get("duplicate_basis")
            L.append(f"\n*{t['duplicate_rows']:,} exact duplicate rows (no primary key; "
                     f"{'counted on the full table' if basis == 'full table' else 'a lower bound from the block sample'}).*")
        L.append("")
    if r["events"]:
        L += ["## Events (timeouts / locks / errors)", ""] + [f"* {_fmt(e)}" for e in r["events"]]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None, settings: DbSettings | None = None) -> int:
    """Profile, write profile.json and profile.md; exit code 0 = complete, 2 = INCOMPLETE report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-file", default=".env", help="credentials file (never committed)")
    ap.add_argument("--schemas", help="comma-separated schemas (default: PG_SCHEMAS from the env file, else public)")
    ap.add_argument("--out", default="outputs", help="output folder (gitignored)")
    ap.add_argument("--sample-threshold", type=int, default=1_000_000,
                    help="tables estimated above this many rows are read as a block sample (default 1,000,000)")
    ap.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS,
                    help="approximate rows in that sample (default 200,000); larger samples sort more rows, and "
                         "sorts beyond work_mem write temporary files on the server")
    values = ap.add_mutually_exclusive_group()
    values.add_argument("--redact", action="store_true",
                        help="no example values for any column that is not numeric, boolean, date/time or enum")
    values.add_argument("--show-values", action="store_true",
                        help="show every example value, including text min/max (practice data only)")
    ap.add_argument("--min-value-count", type=int, default=5,
                    help="show an example value only if it occurs at least this often (default 5)")
    ap.add_argument("--max-minutes", type=float, help="stop scanning new tables after this many minutes")
    args = ap.parse_args(argv)

    settings = settings or load_settings(args.env_file)
    schemas = tuple(s.strip() for s in args.schemas.split(",")) if args.schemas else settings.schemas
    print(f"Profiling {settings.describe()} schemas={list(schemas)} (read-only)", flush=True)
    conn = connect_readonly(settings, application_name="fe-profiler")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) / f"profile_{settings.dbname}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "profile.partial.jsonl"  # one JSON line per finished piece; removed once the report is written

    def checkpoint(record: dict) -> None:
        with partial.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    prof = Profiler(conn, schemas, sample_threshold=args.sample_threshold, sample_rows=args.sample_rows,
                    values="redact" if args.redact else "all" if args.show_values else "frequent",
                    min_value_count=args.min_value_count,
                    reconnect=lambda: connect_readonly(settings, application_name="fe-profiler"),
                    checkpoint=checkpoint,
                    max_seconds=args.max_minutes * 60 if args.max_minutes else None,
                    progress=lambda msg: print(msg, flush=True))
    try:
        report = prof.run()
    except (ConnectionLost, KeyboardInterrupt) as exc:
        why = "interrupted (Ctrl+C)" if isinstance(exc, KeyboardInterrupt) else f"connection lost: {exc}"
        report = prof.abort(why)
        if report is None:
            raise
    finally:
        for c in {id(conn): conn, id(prof.conn): prof.conn}.values():
            with contextlib.suppress(Exception):
                c.close()
    (out_dir / "profile.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "profile.md").write_text(to_markdown(report, settings.describe()), encoding="utf-8")
    partial.unlink(missing_ok=True)
    n_cols = sum(len(t.get("columns", [])) for t in report["tables"])
    status = f"INCOMPLETE ({report['incomplete']})" if report.get("incomplete") else "Done"
    print(f"{status}: {len(report['tables'])} tables, {n_cols} columns, {len(report['quality_flags'])} flags, "
          f"{len(report['events'])} events -> {out_dir}", flush=True)
    return 2 if report.get("incomplete") else 0


if __name__ == "__main__":
    sys.exit(main())
