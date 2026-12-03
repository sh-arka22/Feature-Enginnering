"""Checkpoint 2 exit criteria, verified mechanically against the Olist practice twin.

    python tests/verify_cp2.py --owner-env .env.twin --reader-env .env.twin.reader

Criteria (from plan/BUILD_PLAN.md):
  1. Table row counts equal CSV row counts for all 9 tables (orders = 99,441).
  2. Every sql/profiling/*.sql file runs with 0 errors as a read-only user,
     including every statement the generator files produce.
  3. The profiler covers 100 % of the columns in scope, with no timeouts/errors.
  4. A write attempted through the read-only guard fails with "read-only transaction",
     even for the OWNER role (which does have write privileges); plus the timeout
     guard, the sandbox-name guard and the no-password-in-output guarantees.

Requires psql on PATH for criterion 2. Writes tests/logs/cp2_verification.log; every path in it
is relative to the repository (an absolute path would reveal the user name of whoever ran it).
Edge cases (partitions, locks, NULL keys, NaN, wide tables ...) are proved by tests/verify_cp2_edges.py.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import psycopg  # noqa: E402

from fe.db import connect_readonly, connect_sandbox_writer, load_settings  # noqa: E402
from fe.profile_db import main as profile_main  # noqa: E402

EXPECTED_TABLES = {
    "customers": "olist_customers_dataset.csv", "sellers": "olist_sellers_dataset.csv",
    "product_category_name_translation": "product_category_name_translation.csv",
    "products": "olist_products_dataset.csv", "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv", "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv", "geolocation": "olist_geolocation_dataset.csv",
}

LOG: list[str] = []
RESULTS: dict[str, bool] = {}


def log(msg: str = "") -> None:
    print(msg)
    LOG.append(msg)


def verdict(name: str, ok: bool, detail: str) -> None:
    RESULTS[name] = ok
    log(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return sum(1 for _ in csv.reader(fh)) - 1


def criterion_1(reader, data_dir: Path) -> None:
    log("\n== 1. Row counts: CSV vs PostgreSQL")
    all_ok = True
    with connect_readonly(reader) as conn:
        for table, fname in EXPECTED_TABLES.items():
            expected = csv_rows(data_dir / fname)
            actual = conn.execute(f"SELECT count(*) FROM olist.{table}").fetchone()[0]
            all_ok &= expected == actual
            log(f"   {table:36s} csv={expected:>9,} table={actual:>9,} {'ok' if expected == actual else 'MISMATCH'}")
        orders = conn.execute("SELECT count(*) FROM olist.orders").fetchone()[0]
    verdict("1 row counts", all_ok and orders == 99_441, f"9/9 tables match; orders = {orders:,}")


def rel(path: Path) -> str:
    """A path relative to the repository root, for commands and logs."""
    return str(Path(path).resolve().relative_to(ROOT))


def psql_env(settings) -> dict:
    env = dict(os.environ, PGHOST=settings.host, PGPORT=str(settings.port), PGDATABASE=settings.dbname,
               PGUSER=settings.user)
    if settings.password:
        env["PGPASSWORD"] = settings.password  # passed to the child process only, never logged
    return env


def criterion_2(reader) -> None:
    log("\n== 2. Every profiling SQL file (and every generated statement) as a read-only user")
    env = psql_env(reader)
    base = ["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-P", "pager=off",
            "-c", "SET default_transaction_read_only = on", "-c", "SET fe.schemas = 'olist'"]
    files = sorted((ROOT / "sql" / "profiling").glob("*.sql"))
    total_errors = executed = 0
    for f in files:
        if "generate" in f.name:
            # -0 = record separator NUL (one generated statement per record); -z would be the FIELD separator.
            gen = subprocess.run(base + ["-tA", "-0", "-f", rel(f)], capture_output=True, text=True, env=env, cwd=ROOT)
            if gen.returncode:
                total_errors += 1
                log(f"   {f.name}: GENERATOR ERROR {gen.stderr.strip()[:300]}")
                continue
            stmts = [s.strip() for s in gen.stdout.split("\0") if s.strip()]
            errs = 0
            for s in stmts:
                run = subprocess.run(base + ["-c", s], capture_output=True, text=True, env=env, cwd=ROOT)
                executed += 1
                if run.returncode:
                    errs += 1
                    log(f"      ERROR {run.stderr.strip()[:200]} :: {s[:120]}")
            total_errors += errs
            log(f"   {f.name}: generated {len(stmts)} statements, {len(stmts) - errs} ran, {errs} errors")
        else:
            run = subprocess.run(base + ["-f", rel(f)], capture_output=True, text=True, env=env, cwd=ROOT)
            executed += 1
            rows = sum(1 for line in run.stdout.splitlines() if line.strip().startswith("(") and "row" in line)
            if run.returncode:
                total_errors += 1
                log(f"   {f.name}: ERROR {run.stderr.strip()[:300]}")
            else:
                log(f"   {f.name}: ok ({rows} result set(s))")
    verdict("2 SQL files", total_errors == 0, f"{len(files)} files, {executed} statements executed, {total_errors} errors")


def criterion_3(reader_env_file: str, reader) -> Path:
    log("\n== 3. Profiler coverage")
    (ROOT / "outputs").mkdir(exist_ok=True)  # gitignored
    out = Path(tempfile.mkdtemp(prefix="cp2_profile_", dir=ROOT / "outputs"))
    t0 = time.perf_counter()
    rc = profile_main(["--env-file", reader_env_file, "--out", str(out)])
    elapsed = time.perf_counter() - t0
    report_path = next(out.rglob("profile.json"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    log(f"   profile written to {rel(report_path.parent)} (exit code {rc})")
    profiled = {(t["schema"], t["table"], c["name"]) for t in report["tables"] for c in t.get("columns", []) if "profile" in c}
    with connect_readonly(reader) as conn:
        expected = set(conn.execute(
            "SELECT table_schema, table_name, column_name FROM information_schema.columns WHERE table_schema = 'olist'"
        ).fetchall())
    missing = expected - profiled
    cov = len(expected & profiled) / len(expected)
    log(f"   columns in scope={len(expected)}, profiled={len(expected & profiled)}, missing={sorted(missing)}")
    log(f"   events={report['events']}, flags={len(report['quality_flags'])}, targets={len(report['candidate_targets'])}, "
        f"relationships measured={len(report['relationships'])}, runtime={elapsed:.1f}s")
    verdict("3 profiler coverage", cov == 1.0 and not report["events"] and rc == 0 and not report.get("incomplete"),
            f"{cov:.0%} of columns profiled, {len(report['events'])} timeouts/errors")
    return out


def criterion_4(owner, reader, profile_dir: Path) -> None:
    log("\n== 4. Safety guards")
    # 4a: read-only guard holds even for the owner role, which has write privileges.
    msgs = []
    with connect_readonly(owner) as conn:
        for stmt in ("INSERT INTO olist.sellers VALUES ('x','00000','nowhere','XX')",
                     "CREATE TABLE olist.should_not_exist (i int)",
                     "UPDATE olist.orders SET order_status = 'tampered' WHERE false"):
            try:
                conn.execute(stmt)
                msgs.append(f"WRITE SUCCEEDED: {stmt}")
            except psycopg.errors.ReadOnlySqlTransaction as exc:
                msgs.append(str(exc).strip())
    ro_ok = all("read-only transaction" in m for m in msgs)
    for m in msgs:
        log(f"   owner write attempt -> {m}")
    verdict("4a read-only guard", ro_ok, "INSERT, CREATE and UPDATE all refused for the owner role")

    # 4b: statement timeout guard cancels runaway queries.
    quick = dataclasses.replace(reader, statement_timeout_ms=500)
    try:
        with connect_readonly(quick) as conn:
            conn.execute("SELECT pg_sleep(3)")
        to_ok, detail = False, "pg_sleep(3) was NOT cancelled"
    except psycopg.errors.QueryCanceled as exc:
        to_ok, detail = True, f"pg_sleep(3) cancelled at 500 ms: {str(exc).strip()}"
    verdict("4b timeout guard", to_ok, detail)

    # 4c: sandbox-name guard refuses to write to non-'_twin' databases.
    try:
        connect_sandbox_writer(dataclasses.replace(owner, dbname="postgres"))
        sb_ok, detail = False, "writer connected to a non-twin database"
    except PermissionError as exc:
        sb_ok, detail = True, str(exc)
    verdict("4c sandbox guard", sb_ok, detail)

    # 4d: passwords never appear in reprs, descriptions or profiler output.
    secrets = [s.password for s in (owner, reader) if s.password]
    texts = [repr(owner), repr(reader), owner.describe(), reader.describe()]
    texts += [p.read_text(encoding="utf-8") for p in profile_dir.rglob("*") if p.is_file()]
    leaked = any(secret in text for secret in secrets for text in texts)
    scan = subprocess.run([sys.executable, rel(ROOT / "scripts" / "check_secrets.py"), rel(profile_dir)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    verdict("4d no secrets in output", not leaked and scan.returncode == 0,
            f"password substrings found: {leaked}; check_secrets on profile output: {scan.stdout.strip()}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner-env", default=".env.twin")
    ap.add_argument("--reader-env", default=".env.twin.reader")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "olist"))
    ap.add_argument("--log", default=str(ROOT / "tests" / "logs" / "cp2_verification.log"))
    args = ap.parse_args()

    owner, reader = load_settings(args.owner_env), load_settings(args.reader_env)
    with connect_readonly(reader) as conn:
        version = conn.execute("SELECT split_part(version(), ' on ', 1)").fetchone()[0]
    log(f"CP2 verification · {version} · reader={reader.describe()} · owner={owner.describe()}")
    criterion_1(reader, Path(args.data_dir))
    criterion_2(reader)
    profile_dir = criterion_3(args.reader_env, reader)
    criterion_4(owner, reader, profile_dir)

    passed = sum(RESULTS.values())
    log(f"\nSUMMARY: {passed}/{len(RESULTS)} criteria passed -> {'CHECKPOINT 2 PASSED' if passed == len(RESULTS) else 'CHECKPOINT 2 FAILED'}")
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text("\n".join(LOG) + "\n", encoding="utf-8")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
