"""Automated, read-only PostgreSQL profiler for feature engineering.

    python scripts/profile_db.py --env-file .env            # your database
    python scripts/profile_db.py --env-file .env --redact   # hide example text values

It answers, for every table in the chosen schemas, the questions you must settle
before engineering a single feature (breadth first, then depth):

1. Inventory      what tables exist, how large, how fresh their statistics are.
2. Columns        completeness, cardinality, ranges, distribution shape (skew,
                  kurtosis, zeros), text hygiene (blanks, padding, case variants,
                  lost leading zeros), exact class balance for categoricals.
3. Relationships  declared keys, undeclared join candidates, orphans, and
                  join cardinality, including many-to-many fan-out hazards.
4. Time           span, coverage and gaps of every date/timestamp column.
5. Targets        a shortlist of plausible classification / regression /
                  time-series targets, as material for a human decision.

Design choices
--------------
* Read-only by construction: the session refuses writes (see ``fe.db``).
* Identifiers are composed with ``psycopg.sql`` so odd names cannot inject SQL.
* Two passes per table: pass 1 gets counts/means, pass 2 computes central moments
  around those means. One-pass formulas (sum of x^4 minus ...) suffer
  catastrophic cancellation on large values; two passes do not.
* Tables above ``--sample-threshold`` rows are profiled on a repeatable
  ``TABLESAMPLE SYSTEM`` block sample; such results are flagged ``sampled``.
* Every query runs under the server-side statement timeout; a timed-out step is
  recorded as such instead of crashing the whole run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import decimal
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from .db import connect_readonly, load_settings

NUMERIC = {"smallint", "integer", "bigint", "numeric", "real", "double precision"}
TEXT = {"text", "character varying", "character", "citext"}
TEMPORAL = {"date", "timestamp without time zone", "timestamp with time zone"}
BOOLEAN = {"boolean"}
NO_EQUALITY = {"json", "xml", "point", "line", "lseg", "box", "path", "polygon", "circle"}
ID_LIKE = re.compile(r"(^id$|_id$|_key$|_uuid$|_code$|zip|postcode|_hash$)", re.I)
GEO_LIKE = re.compile(r"(lat|lng|lon|latitude|longitude)$", re.I)
PERCENTILES = [0.01, 0.25, 0.5, 0.75, 0.99]


def _jsonable(value: Any) -> Any:
    if isinstance(value, decimal.Decimal):
        return float(value)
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
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return _jsonable(obj)


class Profiler:
    def __init__(self, conn: psycopg.Connection, schemas: tuple[str, ...], *, sample_threshold: int = 1_000_000,
                 sample_rows: int = 1_000_000, categorical_max: int = 50, top_k: int = 8, redact: bool = False):
        self.conn = conn
        self.schemas = list(schemas)
        self.sample_threshold = sample_threshold
        self.sample_rows = sample_rows
        self.categorical_max = categorical_max
        self.top_k = top_k
        self.redact = redact
        self.events: list[str] = []
        self.last_failure: str | None = None

    # ----------------------------------------------------------- helpers
    def rows(self, query: sql.Composable | str, params: Any = None) -> list[dict]:
        with self.conn.cursor(row_factory=dict_row) as cur:
            cur.execute(query, params)
            return cur.fetchall() if cur.description else []

    def safe_rows(self, label: str, query: sql.Composable | str, params: Any = None, *,
                  record: bool = True) -> list[dict] | None:
        """Run a query; on timeout or error, note it (unless ``record`` is False) and return None."""
        self.last_failure = None
        try:
            return self.rows(query, params)
        except psycopg.errors.QueryCanceled:
            self.last_failure = f"timeout: {label}"
        except psycopg.Error as exc:
            self.last_failure = f"error: {label}: {type(exc).__name__}: {str(exc).strip().splitlines()[0]}"
        if record:
            self.events.append(self.last_failure)
        return None

    def aggregate(self, label: str, groups: list[tuple[str, list[sql.Composable]]], src: sql.Composable) -> dict | None:
        """One SELECT of many aggregates, degrading gracefully to one SELECT per column.

        Profiling a table in a single scan is fast, but a single bad expression (a
        type without equality, a float overflow) or a timeout would then lose the
        whole table. On failure we retry column by column so that only the
        offending column goes unprofiled. After a per-column *timeout* we stop,
        because the table is evidently too heavy and every retry would wait the
        full timeout again.
        """
        def select(exprs: list[sql.Composable]) -> sql.Composed:
            return sql.SQL("SELECT {} FROM {}").format(sql.SQL(", ").join(exprs), src)

        everything = [sql.SQL("count(*) AS n_rows")] + [e for _, exprs in groups for e in exprs]
        got = self.safe_rows(label, select(everything), record=False)
        if got:
            return got[0]
        if len(groups) <= 1:
            self.events.append(self.last_failure)
            return None
        merged: dict[str, Any] = {}
        for name, exprs in groups:
            part = self.safe_rows(f"{label} column {name}", select([sql.SQL("count(*) AS n_rows")] + exprs))
            if part:
                merged.update(part[0])
            elif self.last_failure and self.last_failure.startswith("timeout"):
                self.events.append(f"skipped remaining columns of {label} after a timeout")
                break
        return merged or None

    @staticmethod
    def tref(schema: str, table: str) -> sql.Composed:
        return sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(table))

    def sample_clause(self, approx_rows: float) -> tuple[sql.Composable, bool]:
        if approx_rows > self.sample_threshold:
            pct = round(100.0 * self.sample_rows / approx_rows, 4)
            return sql.SQL(" TABLESAMPLE SYSTEM ({}) REPEATABLE (42)").format(sql.Literal(pct)), True
        return sql.SQL(""), False

    # ----------------------------------------------------------- 0. session
    def session(self) -> dict:
        r = self.rows("""SELECT current_database() AS database, current_user AS connected_as,
                                split_part(version(), ' on ', 1) AS server_version,
                                current_setting('default_transaction_read_only') AS read_only,
                                current_setting('statement_timeout') AS statement_timeout""")[0]
        return r

    # ----------------------------------------------------------- 1. inventory
    def inventory(self) -> list[dict]:
        return self.rows("""
            SELECT n.nspname AS schema, c.relname AS table, c.relkind::text AS relkind,
                   CASE WHEN c.relkind = 'p'   -- a partitioned parent stores no rows; sum its leaf partitions
                        THEN (SELECT coalesce(sum(greatest(pc.reltuples, 0)), 0)::float8
                                FROM pg_partition_tree(c.oid) pt JOIN pg_class pc ON pc.oid = pt.relid WHERE pt.isleaf)
                        ELSE c.reltuples::float8 END AS approx_rows,
                   CASE WHEN c.relkind = 'p'
                        THEN (SELECT coalesce(sum(pg_total_relation_size(pt.relid)), 0) FROM pg_partition_tree(c.oid) pt)
                        ELSE pg_total_relation_size(c.oid) END AS total_bytes,
                   greatest(st.last_analyze, st.last_autoanalyze) AS last_analyzed,
                   obj_description(c.oid, 'pg_class') AS comment,
                   EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conrelid = c.oid AND k.contype = 'p') AS has_pk
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN pg_stat_all_tables st ON st.relid = c.oid
            WHERE c.relkind IN ('r','p','m','v','f') AND NOT c.relispartition
              AND n.nspname = ANY(%s) AND has_table_privilege(c.oid, 'SELECT')
            ORDER BY n.nspname, c.relname""", (self.schemas,))

    def columns(self, schema: str, table: str) -> list[dict]:
        return self.rows("""
            SELECT a.attname AS name, format_type(a.atttypid, a.atttypmod) AS full_type,
                   CASE WHEN t.typcategory = 'A' THEN 'ARRAY' ELSE
                        coalesce(ic.data_type, format_type(a.atttypid, NULL)) END AS data_type,
                   NOT a.attnotnull AS nullable, a.attnum AS position, t.typtype = 'e' AS is_enum,
                   col_description(a.attrelid, a.attnum) AS comment
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_type t ON t.oid = a.atttypid
            LEFT JOIN information_schema.columns ic
              ON ic.table_schema = n.nspname AND ic.table_name = c.relname AND ic.column_name = a.attname
            WHERE n.nspname = %s AND c.relname = %s AND a.attnum > 0 AND NOT a.attisdropped
            ORDER BY a.attnum""", (schema, table))

    # ----------------------------------------------------------- 2. columns
    def profile_table(self, t: dict) -> None:
        schema, table = t["schema"], t["table"]
        cols = self.columns(schema, table)
        t["columns"] = cols
        if t["relkind"] in ("v", "f"):
            t["profiled"] = False
            t["note"] = "views/foreign tables are listed but not scanned (they may be expensive to evaluate)"
            return
        sample, sampled = self.sample_clause(t["approx_rows"])
        t["sampled"] = sampled
        src = sql.SQL("{}{}").format(self.tref(schema, table), sample)

        # Pass 1: counts, distincts, ranges, means, text hygiene, temporal spans.
        groups: list[tuple[str, list[sql.Composable]]] = []
        for i, c in enumerate(cols):
            col, dtype = sql.Identifier(c["name"]), c["data_type"]
            a = lambda suffix: sql.Identifier(f"c{i}_{suffix}")  # noqa: E731
            exprs: list[sql.Composable] = []
            groups.append((c["name"], exprs))
            exprs.append(sql.SQL("count({}) AS {}").format(col, a("nn")))
            if dtype not in NO_EQUALITY:
                exprs.append(sql.SQL("count(DISTINCT {}) AS {}").format(col, a("nd")))
            if dtype in NUMERIC:
                x = sql.SQL("{}::float8").format(col)
                exprs += [sql.SQL("min({}) AS {}").format(x, a("min")), sql.SQL("max({}) AS {}").format(x, a("max")),
                          # avg(float8) also accumulates x^2 internally and overflows near 1e154;
                          # numeric averaging does not.
                          sql.SQL("avg({}::numeric)::float8 AS {}").format(col, a("mean")),
                          sql.SQL("count(*) FILTER (WHERE {} = 0) AS {}").format(col, a("zero")),
                          sql.SQL("count(*) FILTER (WHERE {} < 0) AS {}").format(col, a("neg"))]
            elif dtype in TEXT:
                exprs += [sql.SQL("min({})::text AS {}").format(col, a("min")), sql.SQL("max({})::text AS {}").format(col, a("max")),
                          sql.SQL("min(length({})) AS {}").format(col, a("minlen")),
                          sql.SQL("avg(length({}))::float8 AS {}").format(col, a("avglen")),
                          sql.SQL("max(length({})) AS {}").format(col, a("maxlen")),
                          sql.SQL("count(*) FILTER (WHERE trim({}) = '') AS {}").format(col, a("blank")),
                          sql.SQL("count(*) FILTER (WHERE {} <> trim({})) AS {}").format(col, col, a("padded")),
                          sql.SQL("count(DISTINCT {}) - count(DISTINCT lower(trim({}))) AS {}").format(col, col, a("variants")),
                          sql.SQL("count(*) FILTER (WHERE {} ~ '^[0-9]+$') AS {}").format(col, a("digits")),
                          sql.SQL("count(DISTINCT length({})) FILTER (WHERE {} ~ '^[0-9]+$') AS {}").format(col, col, a("digitlens"))]
            elif dtype in TEMPORAL:
                exprs += [sql.SQL("min({})::text AS {}").format(col, a("min")), sql.SQL("max({})::text AS {}").format(col, a("max")),
                          sql.SQL("count(DISTINCT {}::date) AS {}").format(col, a("days"))]
            elif dtype in BOOLEAN:
                exprs.append(sql.SQL("count(*) FILTER (WHERE {}) AS {}").format(col, a("true")))
        r1 = self.aggregate(f"pass1 {schema}.{table}", groups, src)
        if not r1:
            t["profiled"] = False
            return
        n = r1["n_rows"]
        t["profiled"], t["rows_scanned"] = True, n

        # Pass 2: central moments around pass-1 means, plus percentiles.
        p2: list[tuple[str, list[sql.Composable]]] = []
        for i, c in enumerate(cols):
            if c["data_type"] in NUMERIC and r1.get(f"c{i}_nn") and r1.get(f"c{i}_mean") is not None:
                col, mu = sql.Identifier(c["name"]), r1[f"c{i}_mean"]
                d = sql.SQL("({}::float8 - {})").format(col, sql.Literal(mu))
                p2.append((c["name"], [sql.SQL("avg(power({}, 2)) AS {}").format(d, sql.Identifier(f"c{i}_m2")),
                       sql.SQL("avg(power({}, 3)) AS {}").format(d, sql.Identifier(f"c{i}_m3")),
                       sql.SQL("avg(power({}, 4)) AS {}").format(d, sql.Identifier(f"c{i}_m4")),
                       sql.SQL("percentile_cont({}::float8[]) WITHIN GROUP (ORDER BY {}::float8) AS {}").format(
                           sql.Literal(PERCENTILES), col, sql.Identifier(f"c{i}_pct"))]))
        r2 = (self.aggregate(f"pass2 {schema}.{table}", p2, src) or {}) if p2 else {}

        for i, c in enumerate(cols):
            g = lambda k: r1.get(f"c{i}_{k}")  # noqa: E731
            if f"c{i}_nn" not in r1:  # this column failed in the per-column fallback
                continue
            nn = g("nn") or 0
            prof: dict[str, Any] = {"non_null": nn, "null_rate": round(1 - nn / n, 6) if n else None,
                                    "distinct": g("nd")}
            if prof["distinct"] is not None and nn:
                prof["distinct_ratio"] = round(prof["distinct"] / nn, 6)
            dtype = c["data_type"]
            if dtype in NUMERIC and nn:
                m2, m3, m4 = r2.get(f"c{i}_m2"), r2.get(f"c{i}_m3"), r2.get(f"c{i}_m4")
                std = math.sqrt(m2) if m2 else 0.0
                prof.update(min=g("min"), max=g("max"), mean=g("mean"), std=std,
                            share_zero=round((g("zero") or 0) / nn, 6), share_negative=round((g("neg") or 0) / nn, 6),
                            percentiles=dict(zip(["p01", "p25", "p50", "p75", "p99"], r2.get(f"c{i}_pct") or [])),
                            skewness=round(m3 / std ** 3, 4) if std else None,
                            excess_kurtosis=round(m4 / std ** 4 - 3, 4) if std else None)
            elif dtype in TEXT and nn:
                prof.update(min_length=g("minlen"), avg_length=round(g("avglen") or 0, 2), max_length=g("maxlen"),
                            blank=g("blank"), padded=g("padded"), case_or_space_variants=g("variants"),
                            digits_only=g("digits"), distinct_digit_lengths=g("digitlens"))
                if not self.redact:
                    prof.update(min=g("min"), max=g("max"))
            elif dtype in TEMPORAL and nn:
                prof.update(min=g("min"), max=g("max"), distinct_days=g("days"))
            elif dtype in BOOLEAN and nn:
                prof["share_true"] = round((g("true") or 0) / nn, 6)
            c["profile"] = prof

            # Exact class balance for low-cardinality columns (cheap and decisive).
            nd = prof.get("distinct")
            if nd and nd <= self.categorical_max and dtype not in NO_EQUALITY and not (self.redact and dtype in TEXT):
                top = self.safe_rows(f"top values {schema}.{table}.{c['name']}", sql.SQL(
                    "SELECT {col}::text AS value, count(*) AS n FROM {src} GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {k}"
                ).format(col=sql.Identifier(c["name"]), src=src, k=sql.Literal(self.top_k)))
                if top:
                    prof["top_values"] = [{"value": x["value"], "count": x["n"], "share": round(x["n"] / n, 6)} for x in top]

        if not t.get("has_pk") and t["relkind"] in ("r", "p", "m"):
            # The alias must precede TABLESAMPLE: FROM tbl AS t TABLESAMPLE SYSTEM (...)
            dup = self.safe_rows(f"duplicates {schema}.{table}", sql.SQL(
                "SELECT count(*) - count(DISTINCT t) AS dup FROM {} AS t{}").format(self.tref(schema, table), sample))
            if dup:
                t["duplicate_rows"] = dup[0]["dup"]

    # ----------------------------------------------------------- 3. relationships
    def constraints(self) -> list[dict]:
        return self.rows("""
            SELECT n.nspname AS schema, cl.relname AS table, con.conname AS name, con.contype::text AS kind,
                   ARRAY(SELECT a.attname::text FROM unnest(con.conkey) WITH ORDINALITY k(attnum, ord)
                         JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum ORDER BY k.ord) AS columns,
                   fn.nspname AS ref_schema, fcl.relname AS ref_table,
                   ARRAY(SELECT a.attname::text FROM unnest(con.confkey) WITH ORDINALITY k(attnum, ord)
                         JOIN pg_attribute a ON a.attrelid = con.confrelid AND a.attnum = k.attnum ORDER BY k.ord) AS ref_columns
            FROM pg_constraint con
            JOIN pg_class cl ON cl.oid = con.conrelid JOIN pg_namespace n ON n.oid = cl.relnamespace
            LEFT JOIN pg_class fcl ON fcl.oid = con.confrelid LEFT JOIN pg_namespace fn ON fn.oid = fcl.relnamespace
            WHERE con.contype IN ('p','u','f') AND n.nspname = ANY(%s)
            ORDER BY 1, 2, 4 DESC, 3""", (self.schemas,))

    def relationship_candidates(self, tables: list[dict], constraints: list[dict]) -> list[dict]:
        """Same-name (or same-name-after-prefix) columns across tables, labelled by join safety."""
        unique1 = {(k["schema"], k["table"], k["columns"][0]) for k in constraints
                   if k["kind"] in ("p", "u") and len(k["columns"]) == 1}
        declared = {(k["schema"], k["table"], k["columns"][0], k["ref_schema"], k["ref_table"], k["ref_columns"][0])
                    for k in constraints if k["kind"] == "f" and len(k["columns"]) == 1}
        cols = [(t["schema"], t["table"], c["name"], c["data_type"]) for t in tables
                if t["relkind"] in ("r", "p", "m") for c in t.get("columns", [])]
        strip = lambda name: re.sub(r"^[a-z0-9]+_", "", name)  # noqa: E731
        out = []
        for ls, lt, lc, ld in cols:
            for rs, rt, rc, rd in cols:
                if (ls, lt) == (rs, rt) or ld != rd:
                    continue
                same = lc == rc
                if not (same or (len(strip(lc)) >= 8 and strip(lc) == strip(rc))):
                    continue
                l_u, r_u = (ls, lt, lc) in unique1, (rs, rt, rc) in unique1
                if r_u and not l_u:
                    kind = "many-to-one"
                elif not r_u and not l_u and (lt, lc) < (rt, rc):
                    kind = "many-to-many (fan-out hazard: aggregate one side first)"
                else:
                    continue
                out.append({"left": f"{ls}.{lt}.{lc}", "right": f"{rs}.{rt}.{rc}", "match": "same name" if same else
                            "same name after prefix", "kind": kind,
                            "declared": (ls, lt, lc, rs, rt, rc) in declared})
        return sorted(out, key=lambda r: (r["declared"], r["kind"], r["left"]))

    def relationship_checks(self, tables: list[dict], constraints: list[dict], candidates: list[dict]) -> list[dict]:
        approx = {(t["schema"], t["table"]): t["approx_rows"] for t in tables}
        rels = [(k["schema"], k["table"], k["columns"], k["ref_schema"], k["ref_table"], k["ref_columns"], "declared FK")
                for k in constraints if k["kind"] == "f"]
        for cand in candidates:
            if not cand["declared"] and cand["kind"] == "many-to-one" and cand["match"] == "same name":
                ls, lt, lc = cand["left"].split(".", 2)
                rs, rt, rc = cand["right"].split(".", 2)
                rels.append((ls, lt, [lc], rs, rt, [rc], "undeclared candidate"))
        results = []
        for cs, ct, ccols, ps, pt, pcols, origin in rels:
            key = lambda cols: (sql.Identifier(cols[0]) if len(cols) == 1 else  # noqa: E731
                                sql.SQL("ROW({})").format(sql.SQL(", ").join(map(sql.Identifier, cols))))
            cs_clause, c_sampled = self.sample_clause(approx.get((cs, ct), 0))
            q = sql.SQL("""
                WITH child AS (SELECT {ck} AS k FROM {ctab}{csamp}),
                     parent AS (SELECT {pk} AS k FROM {ptab}),
                     per_parent AS (SELECT k, count(*) AS n FROM child WHERE k IS NOT NULL GROUP BY k)
                SELECT (SELECT count(*) FROM child) AS child_rows,
                       (SELECT count(*) FROM child WHERE k IS NULL) AS child_null_keys,
                       (SELECT count(*) FROM child c WHERE c.k IS NOT NULL
                          AND NOT EXISTS (SELECT 1 FROM parent p WHERE p.k = c.k)) AS orphan_child_rows,
                       (SELECT count(*) FROM parent) AS parent_rows,
                       (SELECT count(k) - count(DISTINCT k) FROM parent) AS parent_key_duplicates,
                       (SELECT count(*) FROM parent p WHERE NOT EXISTS (SELECT 1 FROM per_parent c WHERE c.k = p.k)) AS childless_parents,
                       (SELECT max(n) FROM per_parent) AS max_children_per_parent,
                       (SELECT avg(n)::float8 FROM per_parent) AS avg_children_per_parent
            """).format(ck=key(ccols), ctab=self.tref(cs, ct), csamp=cs_clause, pk=key(pcols), ptab=self.tref(ps, pt))
            label = f"{cs}.{ct}({', '.join(ccols)}) -> {ps}.{pt}({', '.join(pcols)})"
            got = self.safe_rows(f"relationship {label}", q)
            rec = {"relationship": label, "origin": origin, "child_sampled": c_sampled}
            if got:
                rec.update(got[0])
                if c_sampled:  # a sample of children leaves most parents "childless" by construction
                    rec["childless_parents"] = None
                mx = rec.get("max_children_per_parent")
                rec["cardinality"] = ("many-to-many (parent key not unique)" if rec["parent_key_duplicates"]
                                      else "one-to-one" if mx == 1 else "one-to-many" if mx else "no matches")
            results.append(rec)
        return results

    # ----------------------------------------------------------- 4. time
    def temporal_coverage(self, tables: list[dict]) -> list[dict]:
        out = []
        for t in tables:
            if not t.get("profiled"):
                continue
            for c in t["columns"]:
                if c["data_type"] not in TEMPORAL or not c.get("profile", {}).get("non_null"):
                    continue
                sample, sampled = self.sample_clause(t["approx_rows"])
                q = sql.SQL("""
                    WITH d AS (SELECT {c}::date AS day, count(*) AS n FROM {tab}{samp} WHERE {c} IS NOT NULL GROUP BY 1),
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
                    c=sql.Identifier(c["name"]), tab=self.tref(t["schema"], t["table"]), samp=sample)
                got = self.safe_rows(f"temporal {t['schema']}.{t['table']}.{c['name']}", q)
                if got:
                    out.append({"table": f"{t['schema']}.{t['table']}", "column": c["name"], "sampled": sampled, **got[0]})
        return out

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
                nd = p.get("distinct") or 0
                where = f"{t['schema']}.{t['table']}.{name}"
                if 2 <= nd <= 20 and (dtype in NUMERIC | TEXT | BOOLEAN or c.get("is_enum")):
                    top = p.get("top_values") or []
                    majority = top[0]["share"] if top else None
                    out.append({"problem": "classification", "column": where, "distinct": nd,
                                "majority_class_share": majority,
                                "evidence": ", ".join(f"{x['value']} ({x['share']:.1%})" for x in top[:6]) or "values redacted"})
                elif nd > 50 and dtype in NUMERIC and not GEO_LIKE.search(name):
                    skew = p.get("skewness")
                    out.append({"problem": "regression", "column": where, "distinct": nd, "skewness": skew,
                                "evidence": f"median {p.get('percentiles', {}).get('p50')}, range {p.get('min')}..{p.get('max')}"
                                            + ("; right-skewed: consider log1p target" if skew and skew > 1 and (p.get('min') or 0) >= 0 else "")})
        for tc in temporal:
            if (tc.get("span_days") or 0) >= 90 and (tc.get("coverage_ratio") or 0) >= 0.8:
                out.append({"problem": "time-series", "column": f"{tc['table']}.{tc['column']}",
                            "evidence": f"{tc['span_days']} days spanned, coverage {tc['coverage_ratio']:.0%}, "
                                        f"median {tc['median_rows_per_active_day']:.0f} rows/day: aggregate per day/week"})
        multi_ts = {}
        for tc in temporal:
            multi_ts.setdefault(tc["table"], []).append(tc["column"])
        for table, cols in multi_ts.items():
            if len(cols) >= 2:
                out.append({"problem": "derived (durations / lateness)", "column": table,
                            "evidence": f"{len(cols)} timestamps ({', '.join(cols)}): differences between them are classic "
                                        "regression targets (days between two events) or flags (actual later than promised)"})
        return out

    @staticmethod
    def quality_flags(tables: list[dict], relationships: list[dict], candidates: list[dict],
                      keys: set[tuple[str, str, str]] = frozenset()) -> list[dict]:
        flags = []
        add = lambda sev, where, msg: flags.append({"severity": sev, "where": where, "issue": msg})  # noqa: E731
        for t in tables:
            tname = f"{t['schema']}.{t['table']}"
            if t["relkind"] in ("r", "p") and not t.get("has_pk"):
                add("high", tname, "no primary key: grain undeclared" +
                    (f"; {t['duplicate_rows']:,} exact duplicate rows" if t.get("duplicate_rows") else ""))
            if t.get("last_analyzed") is None and t["relkind"] in ("r", "p", "m"):
                add("low", tname, "never ANALYZEd: pg_stats-based estimates unavailable or stale")
            for c in t.get("columns", []):
                p, where = c.get("profile") or {}, f"{tname}.{c['name']}"
                if not p:
                    continue
                if p.get("non_null") == 0:
                    add("high", where, "column is entirely NULL")
                    continue
                if p.get("distinct") == 1:
                    add("medium", where, "constant column (one distinct value): carries no signal")
                if (p.get("null_rate") or 0) > 0.5:
                    add("medium", where, f"{p['null_rate']:.0%} missing: is missingness itself informative?")
                if p.get("blank"):
                    add("medium", where, f"{p['blank']:,} blank strings (invisible missing values)")
                if p.get("padded"):
                    add("low", where, f"{p['padded']:,} values with leading/trailing whitespace")
                if p.get("case_or_space_variants"):
                    add("low", where, f"{p['case_or_space_variants']:,} extra distinct values caused by case/whitespace")
                if (p.get("distinct_digit_lengths") or 0) > 1 and p.get("digits_only") == p.get("non_null"):
                    add("medium", where, "digit-only codes of varying length: leading zeros probably lost (store as text, lpad)")
                is_key = (t["schema"], t["table"], c["name"]) in keys
                if p.get("skewness") is not None and abs(p["skewness"]) > 2 and not is_key:
                    add("info", where, f"strongly skewed (skew {p['skewness']}): consider log/Yeo-Johnson for linear models")
        for r in relationships:
            if r.get("orphan_child_rows"):
                add("high", r["relationship"], f"{r['orphan_child_rows']:,} orphan child rows (lost in INNER JOIN)")
            if r.get("parent_key_duplicates"):
                add("high", r["relationship"], "parent key not unique: join will duplicate rows")
        for c in candidates:
            if c["kind"].startswith("many-to-many"):
                add("medium", f"{c['left']} ~ {c['right']}", "many-to-many look-alike keys: aggregate one side before joining")
        order = {"high": 0, "medium": 1, "low": 2, "info": 3}
        return sorted(flags, key=lambda f: (order[f["severity"]], f["where"]))

    # ----------------------------------------------------------- orchestration
    def run(self) -> dict:
        report: dict[str, Any] = {"session": self.session(), "schemas": self.schemas,
                                  "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
                                  "sampling": {"threshold_rows": self.sample_threshold, "sample_rows": self.sample_rows},
                                  "redacted": self.redact}
        if report["session"]["read_only"] != "on":
            raise RuntimeError("Session is not read-only; refusing to profile.")
        tables = self.inventory()
        for t in tables:
            self.profile_table(t)
        constraints = self.constraints()
        candidates = self.relationship_candidates(tables, constraints)
        relationships = self.relationship_checks(tables, constraints, candidates)
        temporal = self.temporal_coverage(tables)
        report.update(tables=tables, constraints=constraints, join_candidates=candidates,
                      relationships=relationships, temporal=temporal,
                      candidate_targets=self.candidate_targets(tables, constraints, temporal),
                      quality_flags=self.quality_flags(tables, relationships, candidates, self.key_columns(constraints)),
                      events=self.events)
        return _clean(report)


# ------------------------------------------------------------------- markdown
def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:,.{digits}f}" if abs(v) < 1e6 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def to_markdown(r: dict, target: str) -> str:
    s = r["session"]
    L = [f"# Data profile: `{s['database']}`", "",
         f"*Generated {r['generated_at']} as `{s['connected_as']}` on {s['server_version']}; "
         f"read-only = **{s['read_only']}**, statement timeout = {s['statement_timeout']}; "
         f"schemas: {', '.join(r['schemas'])}; target: `{target}`.*", "",
         f"Tables above {r['sampling']['threshold_rows']:,} rows are profiled on a ~{r['sampling']['sample_rows']:,}-row "
         "repeatable block sample (marked *sampled*)." + (" Example text values are **redacted**." if r["redacted"] else ""), ""]
    L += ["## 1. Inventory", "", "| table | kind | approx rows | size | PK | sampled | last analysed |", "|---|---|---:|---:|---|---|---|"]
    kinds = {"r": "table", "p": "partitioned", "m": "mat. view", "v": "view", "f": "foreign"}
    for t in r["tables"]:
        L.append(f"| {t['schema']}.{t['table']} | {kinds.get(t['relkind'], t['relkind'])} | {_fmt(int(t['approx_rows']))} | "
                 f"{t['total_bytes'] / 1048576:,.1f} MB | {'yes' if t['has_pk'] else '**no**'} | "
                 f"{'yes' if t.get('sampled') else ''} | {str(t.get('last_analyzed') or 'never')[:10]} |")
    L += ["", "## 2. Data-quality flags", "", "| severity | where | issue |", "|---|---|---|"]
    L += [f"| {f['severity']} | `{f['where']}` | {_fmt(f['issue'])} |" for f in r["quality_flags"]] or ["| none | | |"]
    L += ["", "## 3. Keys and relationships", "", "### Declared constraints", "", "| table | kind | columns | references |", "|---|---|---|---|"]
    kk = {"p": "PRIMARY KEY", "u": "UNIQUE", "f": "FOREIGN KEY"}
    for k in r["constraints"]:
        ref = f"{k['ref_schema']}.{k['ref_table']}({', '.join(k['ref_columns'])})" if k["kind"] == "f" else ""
        L.append(f"| {k['schema']}.{k['table']} | {kk[k['kind']]} | {', '.join(k['columns'])} | {ref} |")
    L += ["", "### Relationship checks (measured)", "",
          "| relationship | origin | child rows | orphans | parent dupes | childless parents | max/avg children | cardinality |",
          "|---|---|---:|---:|---:|---:|---|---|"]
    for x in r["relationships"]:
        L.append(f"| {x['relationship']} | {x['origin']} | {_fmt(x.get('child_rows'))} | {_fmt(x.get('orphan_child_rows'))} | "
                 f"{_fmt(x.get('parent_key_duplicates'))} | {_fmt(x.get('childless_parents'))} | "
                 f"{_fmt(x.get('max_children_per_parent'))} / {_fmt(x.get('avg_children_per_parent'), 2)} | {x.get('cardinality', 'not measured')} |")
    L += ["", "### Join-key candidates by name", "", "| left | right | match | kind | declared |", "|---|---|---|---|---|"]
    L += [f"| {c['left']} | {c['right']} | {c['match']} | {c['kind']} | {'yes' if c['declared'] else 'no'} |" for c in r["join_candidates"]]
    L += ["", "## 4. Temporal coverage", "",
          "| column | first day | last day | span (days) | coverage | longest gap | median rows/day | rows first 30d | rows last 30d |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in r["temporal"]:
        L.append(f"| {x['table']}.{x['column']} | {x['first_day']} | {x['last_day']} | {_fmt(x['span_days'])} | "
                 f"{x['coverage_ratio']:.1%} | {_fmt(x['longest_gap_days'])} | {_fmt(x['median_rows_per_active_day'], 1)} | "
                 f"{_fmt(x['rows_first_30d'])} | {_fmt(x['rows_last_30d'])} |")
    L += ["", "## 5. Candidate targets (a shortlist for discussion, not a decision)", "",
          "| problem | column / table | evidence |", "|---|---|---|"]
    L += [f"| {c['problem']} | `{c['column']}` | {_fmt(c['evidence'])} |" for c in r["candidate_targets"]]
    L += ["", "## 6. Column profiles", ""]
    for t in r["tables"]:
        L += [f"### {t['schema']}.{t['table']}" + (" *(sampled)*" if t.get("sampled") else ""), ""]
        if not t.get("profiled"):
            L += [f"*Not profiled: {t.get('note', 'see events')}.*", ""]
            continue
        L += ["| column | type | null % | distinct | min | p50 | max | skew | notes |", "|---|---|---:|---:|---|---|---|---:|---|"]
        for c in t["columns"]:
            p = c.get("profile", {})
            notes = []
            if p.get("top_values"):
                notes.append("top: " + ", ".join(f"{v['value']} ({v['share']:.0%})" for v in p["top_values"][:4]))
            for key, label in (("blank", "blank"), ("padded", "padded"), ("case_or_space_variants", "case variants")):
                if p.get(key):
                    notes.append(f"{label} {p[key]:,}")
            if p.get("share_zero"):
                notes.append(f"zeros {p['share_zero']:.0%}")
            if "share_true" in p:
                notes.append(f"true {p['share_true']:.0%}")
            L.append(f"| {c['name']} | {c['data_type']} | {(p.get('null_rate') or 0) * 100:.1f} | {_fmt(p.get('distinct'))} | "
                     f"{_fmt(p.get('min'))} | {_fmt(p.get('percentiles', {}).get('p50'))} | {_fmt(p.get('max'))} | "
                     f"{_fmt(p.get('skewness'), 2)} | {_fmt('; '.join(notes))} |")
        if t.get("duplicate_rows"):
            L.append(f"\n*{t['duplicate_rows']:,} exact duplicate rows (no primary key).*")
        L.append("")
    if r["events"]:
        L += ["## Events (timeouts / errors)", ""] + [f"* {e}" for e in r["events"]]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-file", default=".env", help="credentials file (never committed)")
    ap.add_argument("--schemas", help="comma-separated schemas (default: PG_SCHEMAS from the env file, else public)")
    ap.add_argument("--out", default="outputs", help="output folder (gitignored)")
    ap.add_argument("--sample-threshold", type=int, default=1_000_000)
    ap.add_argument("--sample-rows", type=int, default=1_000_000)
    ap.add_argument("--redact", action="store_true", help="omit example text values (min/max/top values of text columns)")
    args = ap.parse_args(argv)

    settings = load_settings(args.env_file)
    schemas = tuple(s.strip() for s in args.schemas.split(",")) if args.schemas else settings.schemas
    print(f"Profiling {settings.describe()} schemas={list(schemas)} (read-only)")
    with connect_readonly(settings, application_name="fe-profiler") as conn:
        report = Profiler(conn, schemas, sample_threshold=args.sample_threshold, sample_rows=args.sample_rows,
                          redact=args.redact).run()
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) / f"profile_{settings.dbname}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "profile.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "profile.md").write_text(to_markdown(report, settings.describe()), encoding="utf-8")
    n_cols = sum(len(t.get("columns", [])) for t in report["tables"])
    print(f"Done: {len(report['tables'])} tables, {n_cols} columns, {len(report['quality_flags'])} flags, "
          f"{len(report['events'])} events -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
