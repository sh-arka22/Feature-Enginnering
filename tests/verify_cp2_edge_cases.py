"""Regression tests for the profiler's awkward cases (found in the CP2 review).

    python tests/verify_cp2_edge_cases.py --owner-env .env.twin --reader-env .env.twin.reader

Builds a small schema ``fe_edge`` inside the practice twin (the sandbox guard
refuses any database not ending in ``_twin``), profiles it read-only, and checks:

  1. A column type without equality (json[]) costs only that column, not the table.
  2. A float that overflows power(x, 4) costs only that column's moments.
  3. A UNIQUE parent key with several NULLs is not reported as duplicated.
  4. An enum status column is shortlisted as a classification target.
  5. A partitioned table's size is the sum of its partitions, so it is sampled.
  6. Every text value comes back as str, never bytes (SQL_ASCII databases).

Writes tests/logs/cp2_edge_cases.log and drops the schema afterwards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fe.db import connect_readonly, connect_sandbox_writer, load_settings  # noqa: E402
from fe.profile_db import Profiler  # noqa: E402

SCHEMA = "fe_edge"
SETUP = f"""
DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
CREATE SCHEMA {SCHEMA};
CREATE TYPE {SCHEMA}.ticket_status AS ENUM ('open', 'pending', 'closed');
CREATE TABLE {SCHEMA}.parent (code text UNIQUE, label text);
INSERT INTO {SCHEMA}.parent VALUES ('a', 'A'), ('b', 'B'), (NULL, 'n1'), (NULL, 'n2'), (NULL, 'n3');
CREATE TABLE {SCHEMA}.child (id int PRIMARY KEY, code text, status {SCHEMA}.ticket_status,
                             tags json[], huge float8, amount numeric);
INSERT INTO {SCHEMA}.child
SELECT g, CASE WHEN g % 3 = 0 THEN 'a' ELSE 'b' END,
       (ARRAY['open','pending','closed']::{SCHEMA}.ticket_status[])[1 + g % 3],
       ARRAY['{{"k": 1}}'::json], CASE WHEN g = 1 THEN 1e300 ELSE g END, g * 1.5
FROM generate_series(1, 300) g;
CREATE TABLE {SCHEMA}.events (id int, happened date) PARTITION BY RANGE (happened);
CREATE TABLE {SCHEMA}.events_2025 PARTITION OF {SCHEMA}.events FOR VALUES FROM ('2025-01-01') TO ('2026-01-01');
CREATE TABLE {SCHEMA}.events_2026 PARTITION OF {SCHEMA}.events FOR VALUES FROM ('2026-01-01') TO ('2027-01-01');
INSERT INTO {SCHEMA}.events SELECT g, date '2025-01-01' + (g % 700) FROM generate_series(1, 5000) g;
ANALYZE;
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner-env", default=".env.twin")
    ap.add_argument("--reader-env", default=".env.twin.reader")
    ap.add_argument("--reader-role", default="fe_reader")
    ap.add_argument("--log", default=str(ROOT / "tests" / "logs" / "cp2_edge_cases.log"))
    args = ap.parse_args()
    owner, reader = load_settings(args.owner_env), load_settings(args.reader_env)

    with connect_sandbox_writer(owner) as conn:
        conn.execute(SETUP)
        conn.execute(f"GRANT USAGE ON SCHEMA {SCHEMA} TO {args.reader_role}")
        conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO {args.reader_role}")
    try:
        with connect_readonly(reader) as conn:
            encoding = conn.execute("SHOW server_encoding").fetchone()[0]
            # A low threshold makes the 5,000-row partitioned table qualify for sampling.
            report = Profiler(conn, (SCHEMA,), sample_threshold=1_000, sample_rows=500).run()
    finally:
        with connect_sandbox_writer(owner) as conn:
            conn.execute(f"DROP SCHEMA {SCHEMA} CASCADE")

    tables = {t["table"]: t for t in report["tables"]}
    cols = {(t["table"], c["name"]): c for t in report["tables"] for c in t.get("columns", [])}
    rels = {r["relationship"]: r for r in report["relationships"]}
    targets = {c["column"] for c in report["candidate_targets"] if c["problem"] == "classification"}

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
        else:
            yield o

    huge = cols[("child", "huge")].get("profile", {})
    parent_rel = next((r for k, r in rels.items() if "child(code)" in k and "parent(code)" in k), {})
    checks = [
        ("1 json[] column isolated",
         "profile" not in cols[("child", "tags")] and all("profile" in cols[("child", c)]
                                                          for c in ("id", "code", "status", "huge", "amount")),
         f"tags profiled={'profile' in cols[('child', 'tags')]}, others profiled"),
        ("2 overflow isolated to one column",
         huge.get("min") is not None and huge.get("skewness") is None
         and cols[("child", "amount")]["profile"].get("skewness") is not None,
         f"huge: min={huge.get('min')}, skewness={huge.get('skewness')}; "
         f"amount skewness={cols[('child', 'amount')]['profile'].get('skewness')}"),
        ("3 NULLs in a UNIQUE parent are not duplicates",
         parent_rel.get("parent_key_duplicates") == 0 and parent_rel.get("cardinality") == "one-to-many",
         f"parent_key_duplicates={parent_rel.get('parent_key_duplicates')}, cardinality={parent_rel.get('cardinality')}"),
        ("4 enum shortlisted as classification target", f"{SCHEMA}.child.status" in targets,
         f"classification targets={sorted(targets)}"),
        ("5 partitioned table sized from its partitions and sampled",
         tables["events"]["approx_rows"] >= 5000 and tables["events"].get("sampled") is True,
         f"approx_rows={tables['events']['approx_rows']}, sampled={tables['events'].get('sampled')}"),
        ("6 no bytes anywhere in the report", not any(isinstance(v, (bytes, bytearray)) for v in walk(report)),
         f"server_encoding={encoding}"),
    ]
    lines = [f"CP2 edge cases · server_encoding={encoding} · events recorded: {len(report['events'])}"]
    lines += [f"   event: {e}" for e in report["events"]]
    for name, ok, detail in checks:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    passed = sum(ok for _, ok, _ in checks)
    lines.append(f"SUMMARY: {passed}/{len(checks)} edge cases passed")
    print("\n".join(lines))
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
