"""Checkpoint 2 review fixes, proved one by one against a deliberately awkward database.

    python tests/verify_cp2_edges.py --owner-env .env.twin --reader-env .env.twin.reader

Why a second test file: the Olist twin is tidy, so it cannot show that the profiler copes
with partitions, locks, NULL keys, NaN, json[] or a table wider than PostgreSQL's target
list. Database fe_edge_twin holds one object per review finding:

* schema ``edge``       built once from tests/fixtures/edge_cases.sql (``--build`` rebuilds it);
* schemas ``edge_extra`` and ``edge_nousage`` rebuilt from tests/fixtures/edge_cases_extra.sql on
  every run.

Each check prints ``[PASS]`` or ``[FAIL]`` with the finding ids it proves, compares the
profiler against an independent SQL "truth" query where one exists, and the run ends with
exit code 1 if anything failed. The log goes to tests/logs/cp2_edges.log with paths relative
to the repository, so it can be committed without revealing whose machine ran it.
Only fake credentials are written to (temporary) files; real passwords are never printed.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import psycopg  # noqa: E402

import fe.db as dbmod  # noqa: E402
from fe.db import connect_readonly, connect_sandbox_writer, load_settings, readonly_engine  # noqa: E402
from fe.profile_db import Profiler, main as profile_main  # noqa: E402

EDGE_DB = "fe_edge_twin"
LOG: list[str] = []
RESULTS: dict[str, bool] = {}


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG.append(msg)


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS[name] = bool(ok)
    log(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def rel(path: Path) -> str:
    with contextlib.suppress(ValueError):
        return str(Path(path).resolve().relative_to(ROOT))
    return Path(path).name


def psql_file(settings, path: Path) -> None:
    env = dict(os.environ, PGHOST=settings.host, PGPORT=str(settings.port), PGDATABASE=settings.dbname,
               PGUSER=settings.user)
    if settings.password:
        env["PGPASSWORD"] = settings.password  # child process only, never logged
    run = subprocess.run(["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-f", rel(path)], cwd=ROOT, env=env,
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode:
        raise RuntimeError(f"building {rel(path)} failed: {run.stderr.strip()[:300]}")


@contextlib.contextmanager
def clean_pg_environ():
    """Hide the caller's PG* environment variables so the credential tests are deterministic."""
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("PG")}
    try:
        yield
    finally:
        os.environ.update(saved)


@contextlib.contextmanager
def hook_table(table: str, action):
    """Run ``action(profiler)`` just before the profiler reaches ``table``."""
    original = Profiler.profile_table

    def wrapped(self, t):
        if t["table"] == table:
            action(self)
        return original(self, t)

    Profiler.profile_table = wrapped
    try:
        yield
    finally:
        Profiler.profile_table = original


def run_profile(settings, out: Path, *extra: str) -> tuple[int, dict | None, str, str]:
    """Run the CLI entry point in-process; return (exit code, report, markdown, captured stdout)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = profile_main(["--out", str(out), "--sample-threshold", "100000", "--sample-rows", "20000", *extra],
                          settings=settings)
    found = sorted(out.rglob("profile.json"), key=lambda p: p.stat().st_mtime)
    if not found:
        return rc, None, "", buf.getvalue()
    return rc, json.loads(found[-1].read_text(encoding="utf-8")), (found[-1].parent / "profile.md").read_text(
        encoding="utf-8"), buf.getvalue()


def table(report: dict, name: str) -> dict:
    return next(t for t in report["tables"] if t["table"] == name)


def column(report: dict, tname: str, cname: str) -> dict:
    return next(c for c in table(report, tname)["columns"] if c["name"] == cname)


def rel_of(report: dict, child: str, parent: str) -> dict | None:
    return next((x for x in report["relationships"] if x["child"][1] == child and x["parent"][1] == parent), None)


# --------------------------------------------------------------------------- A. connection layer
def section_connection(reader) -> None:
    log("\n== A. Connection layer (src/fe/db.py)")
    fake_pw = "Zq9/x#Wv?kL"
    with tempfile.TemporaryDirectory() as tmp, clean_pg_environ():
        d = Path(tmp)

        def env(name: str, text: str, encoding: str = "utf-8") -> Path:
            p = d / name
            p.write_bytes(text.encode(encoding) if encoding != "raw" else text)
            return p

        # U00: special characters in the password must not leak through the parser's error.
        p = env("url.env", f"DATABASE_URL=postgresql://alice:{fake_pw}@db.example:5432/sales\n")
        try:
            load_settings(p)
            ok, detail = False, "malformed URL was accepted"
        except ValueError as exc:
            msg = str(exc)
            leaked = [fake_pw[i:i + 3] for i in range(len(fake_pw) - 2) if fake_pw[i:i + 3] in msg]
            ok = not leaked and exc.__cause__ is None and exc.__suppress_context__
            detail = f"ValueError without any 3-character piece of the password (leaked={leaked}); original error suppressed"
        check("A1 U00 malformed URL error leaks nothing", ok, detail)

        # U05: a URL is the whole truth; bare generic aliases are ignored.
        p = env("precedence.env", "DATABASE_URL=postgresql://alice:fakeSecret1@db.example:6543/sales\n"
                                  "PORT=1234\nHOST=wrong\nPASSWORD=other\nDB_PORT=9999\nDATABASE=nope\n")
        s = load_settings(p)
        p2 = env("generic.env", "HOST=wronghost\nPORT=1\nPASSWORD=x\nPGDATABASE=db\nPGUSER=u\n")
        s2 = load_settings(p2)
        check("A2 U05 URL wins, bare aliases dropped",
              (s.host, s.port, s.dbname, s.password) == ("db.example", 6543, "sales", "fakeSecret1")
              and (s2.host, s2.port, s2.password) == ("localhost", 5432, None),
              f"url -> {s.describe()}; no-url file with HOST/PORT/PASSWORD -> {s2.describe()} (password set: {s2.password is not None})")

        # C06: TLS options pass through (URL query first, then file aliases, then OS PG* variables).
        p = env("tls.env", "DATABASE_URL=postgresql://alice:pw@db.example/sales?sslmode=verify-full&sslrootcert=/c/root.crt\n"
                           "DB_SSLMODE=disable\nPGSSLCERT=/c/client.crt\n")
        s = load_settings(p)
        p2 = env("tls2.env", "PGDATABASE=db\nPGUSER=u\nDB_SSLMODE=require\n")
        os.environ["PGTARGETSESSIONATTRS"] = "read-only"
        try:
            s2 = load_settings(p2)
        finally:
            os.environ.pop("PGTARGETSESSIONATTRS")
        refused = []  # options= is named (it is our own word); an unknown key is never echoed
        for q, named in (("options=-c%20default_transaction_read_only%3Doff", True), ("foo=1", False)):
            try:
                load_settings(env("bad.env", f"DATABASE_URL=postgresql://a:b@h/db?{q}\n"))
            except ValueError as exc:
                refused.append((q.split("=")[0] in str(exc)) == named)
        opts, opts2 = dict(s.libpq_opts), dict(s2.libpq_opts)
        parsed_ok = (opts == {"sslmode": "verify-full", "sslrootcert": "/c/root.crt", "sslcert": "/c/client.crt"}
                     and opts2 == {"sslmode": "require", "target_session_attrs": "read-only"}
                     and refused == [True, True] and "verify-full" not in repr(s))
    # A real connection proves libpq receives sslmode: this server has no TLS, so 'require' must fail.
    try:
        with connect_readonly(dataclasses.replace(reader, libpq_opts=(("sslmode", "require"),))) as conn:
            live = f"connected with TLS in use = {bool(conn.pgconn.ssl_in_use)}"
            live_ok = bool(conn.pgconn.ssl_in_use)
    except psycopg.OperationalError as exc:
        live_ok, live = "SSL" in str(exc), "sslmode=require refused by a server without TLS"
    with connect_readonly(dataclasses.replace(reader, libpq_opts=(("sslmode", "disable"),))) as conn:
        live_ok &= not conn.pgconn.ssl_in_use
    check("A3 C06 TLS options reach libpq", parsed_ok and live_ok,
          f"URL query + file aliases + PG* env parsed; options=/unknown keys refused; {live}; sslmode=disable connects")

    with tempfile.TemporaryDirectory() as tmp, clean_pg_environ():
        d = Path(tmp)
        msgs = []
        for name, data in (("u16.env", "PGDATABASE=db\nPGUSER=u\nPGPASSWORD=caféX\n".encode("utf-16")),
                           ("ansi.env", "PGDATABASE=db\nPGUSER=u\nPGPASSWORD=caféX\n".encode("cp1252"))):
            (d / name).write_bytes(data)
            try:
                load_settings(d / name)
                msgs.append("accepted")
            except ValueError as exc:
                msgs.append(str(exc))
        (d / "bom.env").write_bytes("PGDATABASE=db\nPGUSER=u\nPGPASSWORD=pa${HOME}ss\n".encode("utf-8-sig"))
        s = load_settings(d / "bom.env")
        ok = (all("UTF-8" in m and "caf" not in m for m in msgs) and s.dbname == "db" and s.password == "pa${HOME}ss")
    check("A4 U19 encodings and no interpolation", ok,
          "UTF-16 and ANSI files give a friendly 'save as UTF-8' error without the value; UTF-8 BOM parsed; ${...} kept literally")

    # U00/C06 residuals: an unencoded '&' in ?password=... must not echo the tail of the password as a
    # "key"; a multi-host URL gets an explanation instead of the percent-encoding hint; a junk number
    # in a setting is named, not quoted.
    with tempfile.TemporaryDirectory() as tmp, clean_pg_environ():
        d = Path(tmp)
        cases = (("amp.env", "DATABASE_URL=postgresql://alice@db.example/sales?password=Tr0ub4dor&horsebattery\n",  # secrets-scan: allow (fake)
                  ("Tr0ub4dor", "horsebattery"), "%26"),
                 ("multi.env", "DATABASE_URL=postgresql://u:Pw9secretX@db1.example:5432,db2.example:5433/db\n",
                  ("Pw9secretX",), "several hosts"),
                 ("num.env", "PGDATABASE=db\nPGUSER=u\nPG_STATEMENT_TIMEOUT_MS=Pw9secretX\n",
                  ("Pw9secretX",), "not a whole number"))
        outcomes = []
        for name, text, secrets, expect in cases:
            (d / name).write_text(text, encoding="utf-8")
            try:
                load_settings(d / name)
                outcomes.append(f"{name}: accepted")
            except ValueError as exc:
                msg = str(exc)
                pieces = [x[i:i + 4] for x in secrets for i in range(len(x) - 3) if x[i:i + 4] in msg]
                outcomes.append("ok" if expect in msg and not pieces else f"{name}: leaked {pieces} or missing '{expect}'")
        (d / "hosts.env").write_text("PGHOST=h1,h2\nPGPORT=5433\nPGDATABASE=db\nPGUSER=u\n", encoding="utf-8")
        hosts = load_settings(d / "hosts.env")
    check("A4b U00/C06 query-key, multi-host and number errors leak nothing",
          outcomes == ["ok", "ok", "ok"] and (hosts.host, hosts.port) == ("h1,h2", 5433),
          f"no 4-character piece of any value in the three messages ({outcomes}); PGHOST list + one PGPORT accepted")

    # C05/U12: a pooler that rejects 'options' is refused; no session-level SET is ever attempted.
    calls: list[dict] = []
    real_connect = dbmod.psycopg.connect

    def fake_connect(*_a, **kw):
        calls.append(kw)
        raise psycopg.OperationalError("connection failed: FATAL: unsupported startup parameter: options")

    dbmod.psycopg.connect = fake_connect
    try:
        connect_readonly(reader)
        ok, detail = False, "connected despite the pooler"
    except RuntimeError as exc:
        ok, detail = "pooler" in str(exc) and len(calls) == 1, f"refused after {len(calls)} connect attempt(s): pooler message"
    finally:
        dbmod.psycopg.connect = real_connect
    check("A5 C05/U12 pooler fails closed", ok, detail)

    with connect_readonly(reader) as conn:
        params = conn.info.get_parameters()
        lock_timeout = conn.execute("SHOW lock_timeout").fetchone()[0]
    check("A6 C11/C12 lock_timeout and TCP keepalives", lock_timeout == "5s" and params.get("keepalives_idle") == "30"
          and params.get("keepalives_interval") == "10", f"lock_timeout={lock_timeout}, keepalives_idle={params.get('keepalives_idle')}")

    # readonly_engine: same guards, checked on connect (the reader may INSERT into write_probe).
    from sqlalchemy.exc import DBAPIError
    engine = readonly_engine(reader)
    try:
        with engine.connect() as c:
            c.exec_driver_sql("INSERT INTO edge_extra.write_probe VALUES (1, 'must not land')")
        ro_ok = False
    except DBAPIError as exc:
        ro_ok = "read-only transaction" in str(exc)
    finally:
        engine.dispose()
    real_opts = dbmod._session_options
    dbmod._session_options = lambda *_a, **_k: "-c application_name=no_guards"
    try:
        engine = readonly_engine(reader)
        with engine.connect():
            pass
        guard_ok = False
    except Exception as exc:  # noqa: BLE001 - the listener's RuntimeError may arrive wrapped
        guard_ok = "Safety guards not active" in str(exc)
    finally:
        dbmod._session_options = real_opts
        engine.dispose()
    check("A7 C05 readonly_engine guards + connect check", ro_ok and guard_ok,
          "INSERT the role is allowed to do is refused as read-only; an engine without guards is refused on connect")


# --------------------------------------------------------------------------- B. main run with a lock held
def section_main_run(owner, reader, out: Path, truth: dict) -> dict:
    log("\n== B. Profile of schema edge while another session holds ACCESS EXCLUSIVE on edge.lock_me")
    seen_partial: list[tuple[int, int]] = []

    def partial_state(p) -> None:
        """At 'floats': JSON lines written so far vs tables already finished (must match one to one)."""
        files = list(out.rglob("profile.partial.jsonl"))
        lines = [json.loads(x) for f in files for x in f.read_text(encoding="utf-8").splitlines()]
        seen_partial.append((sum(1 for x in lines if x["kind"] == "table"),
                             sum(1 for t in p.report["tables"] if t.get("visited"))))
    lock_conn = connect_sandbox_writer(owner, application_name="fe-edge-locker")
    try:
        for attempt in range(5):
            try:
                lock_conn.execute("BEGIN")
                lock_conn.execute("LOCK TABLE edge.lock_me IN ACCESS EXCLUSIVE MODE")
                break
            except psycopg.errors.LockNotAvailable:
                lock_conn.execute("ROLLBACK")
                time.sleep(2)
        else:
            raise RuntimeError("could not take the test lock on edge.lock_me")
        t0 = time.perf_counter()
        with hook_table("floats", partial_state):
            rc, r, md, stdout = run_profile(reader, out)
        elapsed = time.perf_counter() - t0
    finally:
        with contextlib.suppress(Exception):
            lock_conn.execute("ROLLBACK")
        lock_conn.close()

    lock_t = table(r, "lock_me")
    lock_events = [e for e in r["events"] if "lock_me" in e]
    check("B1 C11 locked table skipped, run finishes", rc == 0 and lock_t.get("locked") and lock_events and elapsed < 60
          and "locked" in md.lower(),
          f"exit {rc} in {elapsed:.1f}s; lock_me locked={lock_t.get('locked')}; event: {lock_events[:1]}")
    audit, secret = table(r, "audit_log"), table(r, "col_secret")
    check("B2 U21 unreadable tables and columns listed, not scanned",
          not audit["readable"] and not audit["profiled"] and secret["unreadable_columns"] == ["secret_col"]
          and "profile" in column(r, "col_secret", "public_col") and "profile" not in column(r, "col_secret", "secret_col")
          and "Not accessible" in md and "top-secret" not in json.dumps(r) + md,
          "audit_log listed as not accessible; col_secret.secret_col listed, not scanned; public_col profiled")

    part_names = {"acct_eu", "acct_us", "reading_2023", "reading_2024"}
    con_tables = {k["table"] for k in r["constraints"]} | {k["ref_table"] for k in r["constraints"] if k["ref_table"]}
    acct = rel_of(r, "acct_txn", "acct")
    sensor_checks = [x for x in r["relationships"] if x["parent"][1] == "sensor" and x["child"][1] == "reading"]
    rel_text = json.dumps(r["relationships"])
    check("B3 C00/C09 partition constraint copies ignored",
          not (con_tables & part_names) and acct and acct["orphan_child_rows"] == truth["acct_orphans"] == 0
          and len(sensor_checks) == 1 and not any(p in rel_text for p in part_names),
          f"acct_txn -> acct orphans {acct and acct['orphan_child_rows']} (truth {truth['acct_orphans']}); "
          f"{len(sensor_checks)} reading -> sensor check; no partition named in constraints/relationships")

    big, reading, log_parent = table(r, "big_unanalyzed"), table(r, "reading"), table(r, "log_parent")
    check("B4 C01/C10 planner estimates, ONLY, partition sizes",
          big["est_source"] == "planner" and big["est_rows"] > 250_000 and big["sampled"]
          and abs(reading["est_rows"] - 150_000) < 1 and reading["sampled"] and reading["total_bytes"] > 0
          and table(r, "acct")["total_bytes"] > 0 and log_parent["rows_scanned"] == 100
          and log_parent.get("duplicate_rows") == 0,
          f"big_unanalyzed ~{big['est_rows']:,.0f} rows (planner, sampled); reading ~{reading['est_rows']:,.0f} rows, "
          f"{reading['total_bytes']:,} bytes; log_parent scanned {log_parent['rows_scanned']} rows (ONLY), 0 duplicates")

    # R-est-rows: after a full scan the inventory shows the exact count, not the planner's guess (which
    # clamps an empty table to 1 row); sampled counts are scaled by 100/sample_pct, the block fraction.
    empty = table(r, "empty_t")
    exact_ok = (empty["est_rows"] == 0 and empty["est_source"] == "full scan count" and empty.get("planner_rows") == 1
                and log_parent["est_rows"] == 100 and "| 0 (full scan count) |" in md)
    et_t = table(r, "events_ts")
    et_rec = next(x for x in r["temporal"] if x["table"] == "edge.events_ts")
    with connect_readonly(reader) as conn:
        n_sample = conn.execute(f"SELECT count(*) FROM ONLY edge.events_ts TABLESAMPLE SYSTEM ({et_t['sample_pct']}) "
                                "REPEATABLE (42)").fetchone()[0]
    scaled = et_rec["avg_rows_per_day"] * et_rec["span_days"]
    check("B4b R-est-rows exact counts after full scans; samples scaled by 100/pct",
          exact_ok and abs(scaled - n_sample * 100 / et_t["sample_pct"]) < 1e-6 * scaled
          and et_t["est_rows"] != et_t["rows_scanned"] * 100 / et_t["sample_pct"],
          f"empty_t 0 rows (planner said {empty.get('planner_rows')}); events_ts rows/day x span = {scaled:,.0f} = "
          f"{n_sample:,} sampled rows x 100/{et_t['sample_pct']:g}")

    def all_profiled(name: str) -> tuple[int, int]:
        cols = table(r, name)["columns"]
        return sum(1 for c in cols if c.get("profile") and "error" not in c["profile"] and "note" not in c["profile"]), len(cols)

    wt, wn, ot = all_profiled("wide_text"), all_profiled("wide_num"), all_profiled("odd_types")
    stats = r["run_stats"]
    wide_events = [e for e in r["events"] if "wide_" in e or "odd_types" in e]
    check("B5 C04/C13/C15/C14/U02 batched statements, no lost tables",
          wt == (151, 151) and wn == (251, 251) and ot == (8, 8) and not wide_events
          and column(r, "odd_types", "ja")["profile"].get("distinct") is None
          and stats["max_target_entries"] <= 600 and stats["max_distinct_aggregates"] <= 8
          and stats["max_percentile_sorts"] <= 8,
          f"wide_text {wt[0]}/{wt[1]}, wide_num {wn[0]}/{wn[1]}, odd_types {ot[0]}/{ot[1]} columns; per statement "
          f"<= {stats['max_target_entries']} entries, <= {stats['max_distinct_aggregates']} DISTINCT, "
          f"<= {stats['max_percentile_sorts']} percentile sorts")

    shown = [(t["table"], c["name"], v) for t in r["tables"] for c in t["columns"]
             for v in (c.get("profile") or {}).get("top_values", [])]
    text_minmax = [c["name"] for t in r["tables"] for c in t["columns"]
                   if c["data_type"] in ("text", "citext", "character varying") and "min" in (c.get("profile") or {})]
    blob = column(r, "odd_types", "blob")["profile"]
    check("B6 C08/U09 default values policy",
          r["values_policy"]["mode"] == "frequent" and not text_minmax and "top_values" not in blob
          and all(v["count"] >= 5 and len(v["value"]) <= 80 for _, _, v in shown)
          and "top_values" not in column(r, "ticket", "contact_email")["profile"]
          and not any(v["value"].startswith("person") for _, _, v in shown) and "Values policy" in md,
          f"{len(shown)} example values shown, all seen >= 5 times and <= 80 chars; no text min/max; bytea withheld; "
          "unique e-mails never shown")

    reason, state, team = (column(r, "ticket", n)["profile"] for n in ("cancel_reason", "state", "team"))
    targets = {c["column"]: c for c in r["candidate_targets"]}
    check("B7 C22 NULL is not a class; enum and citext typed",
          all(v["value"] is not None for v in reason.get("top_values", [])) and reason.get("mode_share") == 1.0
          and column(r, "ticket", "state")["data_type"] == "enum" and "edge.ticket.state" in targets
          and column(r, "ticket", "team")["data_type"] == "citext" and team.get("padded") == truth["team_padded"]
          and team.get("case_or_space_variants") == 2,
          f"cancel_reason top={reason.get('top_values')} (shares over non-null); ticket.state is an enum target; "
          f"team (citext) padded={team.get('padded')} (truth {truth['team_padded']}), variants={team.get('case_or_space_variants')}")

    coupon, rd = rel_of(r, "redemption", "coupon"), rel_of(r, "reading", "sensor")
    check("B8 C02/C16/C19 NULL keys and sampled children",
          coupon and coupon["orphan_child_rows"] == 0 and coupon["parent_key_duplicates"] == 0
          and coupon["parent_null_keys"] == truth["coupon_null_keys"] and coupon["childless_parents"] == 0
          and coupon["max_children_per_parent"] == 4 and coupon["avg_children_per_parent"] == 4.0
          and rd and rd["child_sampled"] and rd["childless_parents"] is None and rd["avg_children_per_parent"] is None
          and rd.get("max_is_lower_bound") and rd.get("orphan_estimate") == 0 and "sample" in rd["cardinality"],
          f"redemption -> coupon: dupes 0, parent NULL keys {coupon and coupon['parent_null_keys']} (truth "
          f"{truth['coupon_null_keys']}), childless 0, 4 children each; reading -> sensor: '{rd and rd['cardinality']}'")

    cands = r["join_candidates"]
    conv = rel_of(r, "purchase", "customer")
    email = next((x for x in r["relationships"] if x["child"] == ["edge", "purchase", ["email"]]), None)
    check("B9 C20 name heuristics: no bare id, unique index, <entity>_id",
          not any(c["match"] == "same name" and "id" in (c["left_key"][2], c["right_key"][2]) for c in cands)
          and conv and conv["parent"][2] == ["id"] and conv["orphan_child_rows"] == truth["purchase_orphans"]
          and email and email["orphan_child_rows"] == 0
          and email.get("overlap_probe") == {"probed": 400, "matched": 400}
          and any(k["kind"] == "i" and k["name"] == "customer_email_uq" for k in r["constraints"]),
          f"purchase.customer_id -> customer.id found by convention with {conv and conv['orphan_child_rows']} orphans "
          f"(truth {truth['purchase_orphans']}); purchase.email -> customer.email via a unique index (name-only match, "
          f"overlap probe {email and email.get('overlap_probe')}); no 'id' pairs")

    odd = next((x for x in r["relationships"] if x["child"][1] == "odd.name"), None)
    check("B10 U15 dotted table names kept as tuples", odd and odd["child"] == ["edge", "odd.name", ["sensor_id"]]
          and odd["orphan_child_rows"] == 0, f"{odd and odd['relationship']}: orphans {odd and odd['orphan_child_rows']}")

    tmp = {(x["table"], x["column"]): x for x in r["temporal"]}
    ei, et, closed = tmp.get(("edge.events_idx", "ts")), tmp.get(("edge.events_ts", "ts")), tmp.get(("edge.ticket", "closed_at"))
    check("B11 C03/C17/U14/U17 temporal coverage on samples, infinity, TimeZone",
          ei and ei["days_with_data"] == truth["events_days"] and ei["coverage_ratio"] == 1.0 and ei["longest_gap_days"] == 0
          and abs(ei["avg_rows_per_active_day"] - 400) < 100
          and et and et["coverage_ratio"] is None and et["longest_gap_days"] is None and "not measurable" in et["method"]
          and "edge.events_ts.ts" in targets and "edge.events_idx.ts" in targets
          and closed and closed["infinite"] == truth["closed_infinite"] and r["session"].get("timezone")
          and "TimeZone" in md,
          f"events_idx: {ei and ei['days_with_data']} days exact (truth {truth['events_days']}), ~{ei and ei['avg_rows_per_active_day']:.0f} "
          f"rows/day; events_ts: coverage not measured, still a time-series candidate; closed_at infinite="
          f"{closed and closed['infinite']} (truth {truth['closed_infinite']}); TimeZone={r['session'].get('timezone')}")

    empty_flags = [f for f in r["quality_flags"] if f["where"].startswith("edge.empty_t")]
    const, f, n = (column(r, "floats", c)["profile"] for c in ("constant_f", "f", "n"))
    odd_t = table(r, "odd_types")
    check("B12 C21/U18/U16/U13 empty tables, constants, NaN/Infinity, json duplicates",
          len(empty_flags) == 1 and empty_flags[0]["severity"] == "info"
          and const["std"] == 0 and const["skewness"] is None and const["excess_kurtosis"] is None
          and f["nan"] == 1 and f["infinite"] == 1 and f["min"] == 3 and f["max"] == 500
          and abs(f["mean"] - truth["floats_mean"]) < 1e-9 and n["nan"] == 1
          and odd_t.get("duplicate_rows") == truth["odd_dups"] and odd_t.get("duplicate_basis") == "full table",
          f"empty_t: 1 info flag; constant_f std 0, skew/kurtosis None; floats.f NaN 1, Inf 1, mean {f['mean']} "
          f"(truth {truth['floats_mean']}); odd_types duplicates {odd_t.get('duplicate_rows')} (truth {truth['odd_dups']})")

    done = seen_partial[0] if seen_partial else (0, -1)
    check("B13 C12/R-checkpoint partial report appended per table",
          len(seen_partial) == 1 and done[0] == done[1] > 0 and not any(out.rglob("profile.partial.*")),
          f"profile.partial.jsonl held {done[0]} table line(s) for {done[1]} finished table(s) mid-run (append-only, "
          "linear in the number of tables) and was removed once the final files were written")
    return r


# --------------------------------------------------------------------------- C-F. other modes and failures
def section_modes(reader, extra, out: Path) -> None:
    log("\n== C. Values policies")
    rc, r, md, _ = run_profile(reader, out / "redact", "--redact")
    blob = json.dumps(r) + md
    markers = ["pii-person", "10.0.0.", "+44 7700", "carol", "Carol", "Bob", "long-text", "price", "humidity", "top-secret"]
    found = [m for m in markers if m in blob]
    state = column(r, "ticket", "state")["profile"]
    check("C1 C08/C22 --redact hides every text-like value", rc == 0 and not found and r["values_policy"]["mode"] == "redact"
          and state.get("top_values"),
          f"no example values for citext/jsonb/inet/text[]/text/bytea (found {found}); enum ticket.state still shows classes")

    rc, r, md, _ = run_profile(extra, out / "show", "--show-values")
    name = column(r, "orm_1", "name")["profile"]
    check("C2 C08 --show-values keeps the old behaviour", rc == 0 and name.get("min") == "n1" and len(name.get("top_values", [])) == 8,
          f"orm_1.name min={name.get('min')!r}, {len(name.get('top_values', []))} top values shown although each occurs once")

    log("\n== D. ORM-style schema edge_extra (C18/C20/U08)")
    rc, r, md, _ = run_profile(extra, out / "extra")
    tenant_flags = [f for f in r["quality_flags"] if "tenant_id" in f["where"]]
    noisy = [f for f in r["quality_flags"] if any(w in f["where"] for w in ("created_at (", "status (", "name ("))]
    pairs = [c for c in r["join_candidates"] if c["left_key"][2] == "tenant_id"]
    status_checks = [x for x in r["relationships"] if x["parent"][1] == "status_lookup"]
    check("D1 C18/C20 one flag per look-alike name, capped pairs, audit columns ignored",
          len(tenant_flags) == 1 and not noisy and len(pairs) == 10 and not status_checks
          and any("95 more look-alike pairs for 'tenant_id'" in n for n in r["notes"]),
          f"{len(tenant_flags)} tenant_id flag, {len(pairs)} pairs listed + note for 95 more; 0 checks against status_lookup; "
          f"no flags for created_at/status/name")
    mostly, allnull = (column(r, "sparse_big", c)["profile"] for c in ("mostly_null", "all_null"))
    flags = {f["where"]: f for f in r["quality_flags"]}
    check("D2 U08 'entirely NULL' on a sample is confirmed or withdrawn",
          table(r, "sparse_big")["sampled"] and mostly.get("all_null_confirmed") is False
          and allnull.get("all_null_confirmed") is True and flags["edge_extra.sparse_big.all_null"]["severity"] == "high"
          and flags["edge_extra.sparse_big.mostly_null"]["severity"] == "medium",
          f"mostly_null: {flags['edge_extra.sparse_big.mostly_null']['issue']}; all_null: {flags['edge_extra.sparse_big.all_null']['issue']}")

    # C18/C20 residual: "title" is UNIQUE in genre and shared by only 3 tables (under the 12-table cap),
    # but book and film titles are not genres. A quick overlap probe must stop the check before it
    # reports every child row as an orphan.
    titles = [x for x in r["relationships"] if x["parent"][1] == "genre" and x["parent"][2] == ["title"]]
    title_flags = [f for f in r["quality_flags"] if "(title)" in f["where"]]
    check("D3 C18/C20 name-only candidates need overlapping values",
          len(titles) == 2 and all(x.get("orphan_child_rows") is None and x.get("overlap_probe") == {"probed": 100, "matched": 0}
                                   and "not a join key" in x.get("note", "") for x in titles) and not title_flags,
          f"book/film(title) -> genre(title): {[x.get('overlap_probe') for x in titles]}, not measured, no orphan flags "
          "(truth: 0 of 200 titles are genres)")

    huge = column(r, "huge_values", "x")["profile"]
    check("D4 R-pass2 a failed pass 2 is reported, not shown as std 0",
          huge.get("std") is None and huge.get("skewness") is None and huge.get("percentiles") is None
          and "overflow" in huge.get("note", "") and "overflow" in md and huge.get("mean", 0) > 1e100,
          f"huge_values.x (|x - mean|^4 overflows float8): std={huge.get('std')}, note={huge.get('note', '')[:70]!r}")

    log("\n== E. Interruptions (C12/U10)")

    def interrupt(_p):
        raise KeyboardInterrupt

    with hook_table("orm_5", interrupt):
        rc, r, md, _ = run_profile(extra, out / "ctrlc")
    check("E1 C12 Ctrl+C writes an INCOMPLETE report", rc == 2 and r and "interrupted" in (r.get("incomplete") or "")
          and "INCOMPLETE" in md and table(r, "orm_9").get("note") == "not reached (run aborted)",
          f"exit {rc}; incomplete={r and r.get('incomplete')!r}; banner in markdown")

    with hook_table("orm_5", lambda p: p.conn.close()):
        rc, r, md, _ = run_profile(extra, out / "drop")
    reconnected = [e for e in r["events"] if e.startswith("reconnected once")]
    check("E2 C12 one reconnect after a dropped connection", rc == 0 and reconnected
          and all(t["profiled"] for t in r["tables"]), f"exit {rc}; {reconnected[:1]}; all {len(r['tables'])} tables profiled")

    def terminate(p):
        with connect_readonly(extra) as killer:
            killer.execute("SELECT pg_terminate_backend(%s)", (p.conn.info.backend_pid,))
        time.sleep(0.2)

    with hook_table("orm_5", terminate):
        rc, r, md, _ = run_profile(extra, out / "kill")
    check("E3 C12 a session ended by an administrator is not resurrected", rc == 2 and r
          and "connection lost" in (r.get("incomplete") or "") and "INCOMPLETE" in md,
          f"exit {rc}; incomplete={r and r.get('incomplete')!r}")

    rc, r, md, _ = run_profile(extra, out / "budget", "--max-minutes", "0.000001")
    check("E4 U10 time budget stops cleanly", rc == 2 and "time budget" in (r.get("incomplete") or "")
          and all(not t["profiled"] for t in r["tables"]), f"exit {rc}; incomplete={r.get('incomplete')!r}")


def section_late_locks(owner, extra, out: Path) -> None:
    log("\n== F. Locks taken part-way through a table (C11 residual)")
    locker = connect_sandbox_writer(owner, application_name="fe-edge-late-locker")
    taken: dict[str, float] = {}
    waits: list[tuple[str, float]] = []
    orig_cp, orig_rc, orig_ex = Profiler._column_profile, Profiler.relationship_checks, Profiler._execute

    def column_profile(self, t, *a, **k):  # orm_3: locked right after its pass 1 and pass 2
        if t["table"] == "orm_3" and "orm_3" not in taken:
            locker.execute("BEGIN")
            locker.execute("LOCK TABLE edge_extra.orm_3 IN ACCESS EXCLUSIVE MODE")
            taken["orm_3"] = time.perf_counter()
        return orig_cp(self, t, *a, **k)

    def relationship_checks(self, *a, **k):  # book: fully profiled, then locked before the later phases
        if not taken:
            locker.execute("BEGIN")
        locker.execute("LOCK TABLE edge_extra.book IN ACCESS EXCLUSIVE MODE")
        taken["book"] = time.perf_counter()
        return orig_rc(self, *a, **k)

    def execute(self, query, params):  # count every statement that queued behind a lock
        t0 = time.perf_counter()
        try:
            return orig_ex(self, query, params)
        except psycopg.errors.LockNotAvailable:
            text = query.as_string(self.conn) if hasattr(query, "as_string") else str(query)
            waits.append(("orm_3" if '"orm_3"' in text else "book" if '"book"' in text else "?",
                          time.perf_counter() - t0))
            raise

    Profiler._column_profile, Profiler.relationship_checks, Profiler._execute = column_profile, relationship_checks, execute
    try:
        t0 = time.perf_counter()
        rc, r, md, _ = run_profile(extra, out / "late_locks")
        elapsed = time.perf_counter() - t0
    finally:
        Profiler._column_profile, Profiler.relationship_checks, Profiler._execute = orig_cp, orig_rc, orig_ex
        with contextlib.suppress(Exception):
            locker.execute("ROLLBACK")
        locker.close()
    long_waits = [(tab, round(s, 1)) for tab, s in waits if s >= 0.5]  # the 0.2 s lock-finding probe excluded
    orm3, book = table(r, "orm_3"), table(r, "book")
    book_rel = rel_of(r, "book", "genre")
    check("F1 C11 a lock taken mid-table or mid-run costs one lock_timeout per table",
          rc == 0 and sorted(tab for tab, _ in long_waits) == ["book", "orm_3"]
          and orm3.get("locked") and not orm3["profiled"]
          and book.get("locked") and book["profiled"] and not table(r, "genre").get("locked")
          and not any(x["table"] == "edge_extra.book" for x in r["temporal"])
          and book_rel and "locked" in book_rel.get("note", "") and "locked by another session" in md,
          f"exit {rc} in {elapsed:.1f}s; statements that waited for lock_timeout: {long_waits} (one per table); "
          f"orm_3 skipped from its first top-values query; book keeps its column profile, its overlap probe "
          f"found the lock and its temporal check was skipped")


def section_schema_usage_and_sql_kit(reader, out: Path) -> None:
    log("\n== G. A schema without USAGE, and the SQL kit on this awkward database")
    # G1: a table the reader may SELECT inside a schema it may not USE is listed, never scanned.
    rc, rep, md, _ = run_profile(dataclasses.replace(reader, schemas=("edge_nousage",)), out / "nousage")
    t = table(rep, "t") if rep else {}
    check("G1 schema without USAGE listed, not scanned",
          rc == 0 and t.get("readable") is False and "USAGE" in (t.get("note") or "") and not rep["events"]
          and "USAGE" in md,
          f"exit {rc}; readable={t.get('readable')}; note={t.get('note')!r}; events={rep['events'] if rep else None}")

    env = dict(os.environ, PGHOST=reader.host, PGPORT=str(reader.port), PGDATABASE=reader.dbname,
               PGUSER=reader.user)
    if reader.password:
        env["PGPASSWORD"] = reader.password  # child process only, never logged

    def psql(args, stdin=None):
        return subprocess.run(["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-P", "pager=off", *args], cwd=ROOT,
                              env=env, input=stdin, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")

    # G2: file 00 as a user would edit it; the unusable and the wrongly-cased schema are named.
    f00 = (ROOT / "sql" / "profiling" / "00_session_safety.sql").read_text(encoding="utf-8")
    edited = f00.replace("SET fe.schemas = 'public';", "SET fe.schemas = 'edge,edge_nousage,Edge';", 1)
    run = psql(["--csv", "-f", "-"], stdin=edited)
    rows = list(csv.DictReader(io.StringIO(run.stdout))) if not run.returncode else []
    flagged = rows[-1].get("schemas_not_usable", "") if rows else ""
    check("G2 file 00 names schemas that cannot be used",
          edited != f00 and not run.returncode
          and sorted(x.strip() for x in flagged.split(",")) == ["Edge", "edge_nousage"],
          f"schemas_not_usable={flagged!r} {run.stderr.strip()[:200]}")

    # G3: every kit file and every generated statement, read-only, 0 errors, nothing aimed at edge_nousage.
    for label, schemas, extra_set in (("edge+edge_extra+edge_nousage", "edge,edge_extra,edge_nousage", []),
                                      ("edge, sampled paths", "edge", ["-c", "SET fe.sample_threshold = '100000'",
                                                                 "-c", "SET fe.sample_rows = '20000'"])):
        base = ["-c", "SET default_transaction_read_only = on", "-c", "SET lock_timeout = '5s'",
                "-c", f"SET fe.schemas = '{schemas}'", *extra_set]
        errors, executed, aimed, sampled = [], 0, 0, 0
        for f in sorted((ROOT / "sql" / "profiling").glob("*.sql")):
            if "generate" in f.name:
                gen = psql(base + ["-tA", "-0", "-f", rel(f)])
                if gen.returncode:
                    errors.append(f"{f.name}: generator: {gen.stderr.strip()[:150]}")
                    continue
                for stmt in (s.strip() for s in gen.stdout.split("\0") if s.strip()):
                    aimed += "edge_nousage" in stmt
                    sampled += "TABLESAMPLE" in stmt
                    run = psql(base + ["-c", stmt])
                    executed += 1
                    if run.returncode:
                        errors.append(f"{f.name}: {run.stderr.strip()[:150]}")
            else:
                run = psql(base + ["-f", rel(f)])
                executed += 1
                if run.returncode:
                    errors.append(f"{f.name}: {run.stderr.strip()[:150]}")
        want_sampling = "sampled" in label
        check(f"G3 SQL kit on fe_edge_twin ({label})",
              not errors and not aimed and executed > 100 and (sampled > 0) == want_sampling,
              f"{executed} statements, {len(errors)} errors, {aimed} aimed at edge_nousage, "
              f"{sampled} block-sampled {errors[:2]}")


def truth_values(reader) -> dict:
    with connect_readonly(reader) as conn:
        q = lambda s: conn.execute(s).fetchone()[0]  # noqa: E731
        return {
            "acct_orphans": q("SELECT count(*) FROM edge.acct_txn t WHERE NOT EXISTS "
                              "(SELECT 1 FROM edge.acct a WHERE a.acct_id = t.acct_id AND a.region = t.region)"),
            "purchase_orphans": q("SELECT count(*) FROM edge.purchase p WHERE NOT EXISTS "
                                  "(SELECT 1 FROM edge.customer c WHERE c.id = p.customer_id)"),
            "coupon_null_keys": q("SELECT count(*) FROM edge.coupon WHERE coupon_code IS NULL"),
            "odd_dups": q("SELECT count(*) - count(DISTINCT t::text) FROM edge.odd_types t"),
            "closed_infinite": q("SELECT count(*) FROM edge.ticket WHERE NOT isfinite(closed_at)"),
            "team_padded": q("SELECT count(*) FROM edge.ticket WHERE team::text <> trim(team::text)"),
            "floats_mean": q("SELECT avg(f) FROM edge.floats WHERE f NOT IN ('NaN', 'Infinity', '-Infinity')"),
            "events_days": q("SELECT count(DISTINCT ts::date) FROM edge.events_idx"),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner-env", default=".env.twin")
    ap.add_argument("--reader-env", default=".env.twin.reader")
    ap.add_argument("--build", action="store_true", help="also rebuild schema edge from tests/fixtures/edge_cases.sql")
    ap.add_argument("--keep", action="store_true", help="keep the generated profiles under outputs/")
    ap.add_argument("--log", default=str(ROOT / "tests" / "logs" / "cp2_edges.log"))
    args = ap.parse_args()

    owner = dataclasses.replace(load_settings(args.owner_env), dbname=EDGE_DB)
    reader = dataclasses.replace(load_settings(args.reader_env), dbname=EDGE_DB, schemas=("edge",))
    extra = dataclasses.replace(reader, schemas=("edge_extra",))
    if args.build:
        psql_file(owner, ROOT / "tests" / "fixtures" / "edge_cases.sql")
    psql_file(owner, ROOT / "tests" / "fixtures" / "edge_cases_extra.sql")
    with connect_readonly(reader) as conn:
        version = conn.execute("SELECT split_part(version(), ' on ', 1)").fetchone()[0]
    log(f"CP2 edge-case verification · {version} · reader={reader.describe()} · fixtures: "
        "tests/fixtures/edge_cases.sql + edge_cases_extra.sql")

    (ROOT / "outputs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="cp2_edges_", dir=ROOT / "outputs"))
    try:
        section_connection(reader)
        truth = truth_values(reader)
        section_main_run(owner, reader, out / "main", truth)
        section_modes(reader, extra, out)
        section_late_locks(owner, extra, out)
        section_schema_usage_and_sql_kit(reader, out)
    finally:
        if not args.keep:
            shutil.rmtree(out, ignore_errors=True)

    passed = sum(RESULTS.values())
    log(f"\nSUMMARY: {passed}/{len(RESULTS)} checks passed -> {'ALL PASSED' if passed == len(RESULTS) else 'FAILED'}"
        + (f" (profiles kept in {rel(out)})" if args.keep else ""))
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text("\n".join(LOG) + "\n", encoding="utf-8")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
