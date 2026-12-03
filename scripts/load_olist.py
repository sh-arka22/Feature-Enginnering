"""Build the Olist practice twin inside a *sandbox* PostgreSQL database.

    python scripts/load_olist.py --env-file .env.twin --reader-role fe_reader

What it does, and why
---------------------
1. Downloads the 9 Olist CSVs (Brazilian e-commerce, CC BY-NC-SA 4.0) from Olist's
   own GitHub into ``data/olist/`` (gitignored: we do not redistribute the data).
2. Creates schema ``olist`` with *typed* tables. Types matter for feature
   engineering: a timestamp stored as text cannot be windowed, and a zip code
   stored as an integer silently loses its leading zero (Olist's customers file
   already shows that scar: ``9790`` vs geolocation's ``01037``).
3. Bulk-loads with ``COPY ... FROM STDIN`` (orders of magnitude faster than INSERTs).
4. Adds primary and foreign keys *after* loading, so a violated assumption fails
   loudly with a precise message, then indexes FK columns and runs ``ANALYZE`` so
   ``pg_stats`` is populated for the profiler.
5. Grants read-only access to a reader role and verifies table row counts against
   the CSV row counts.

Deliberately kept realistic: no PK on ``geolocation`` (it has exact duplicate
rows), no FK from ``products.product_category_name`` to the translation table
(two categories are missing there). The profiler is expected to *discover* both.

Safety: it connects through ``connect_sandbox_writer``, which refuses any database
whose name does not end in ``_twin``.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fe.db import connect_sandbox_writer, load_settings  # noqa: E402

BASE_URL = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets"

# table -> (csv file, column DDL). Column order must match the CSV header order.
TABLES: dict[str, tuple[str, str]] = {
    "customers": ("olist_customers_dataset.csv", """
        customer_id text NOT NULL,
        customer_unique_id text NOT NULL,
        customer_zip_code_prefix text,
        customer_city text,
        customer_state text"""),
    "sellers": ("olist_sellers_dataset.csv", """
        seller_id text NOT NULL,
        seller_zip_code_prefix text,
        seller_city text,
        seller_state text"""),
    "product_category_name_translation": ("product_category_name_translation.csv", """
        product_category_name text NOT NULL,
        product_category_name_english text"""),
    "products": ("olist_products_dataset.csv", """
        product_id text NOT NULL,
        product_category_name text,
        product_name_lenght integer,
        product_description_lenght integer,
        product_photos_qty integer,
        product_weight_g integer,
        product_length_cm integer,
        product_height_cm integer,
        product_width_cm integer"""),
    "orders": ("olist_orders_dataset.csv", """
        order_id text NOT NULL,
        customer_id text NOT NULL,
        order_status text NOT NULL,
        order_purchase_timestamp timestamp NOT NULL,
        order_approved_at timestamp,
        order_delivered_carrier_date timestamp,
        order_delivered_customer_date timestamp,
        order_estimated_delivery_date timestamp"""),
    "order_items": ("olist_order_items_dataset.csv", """
        order_id text NOT NULL,
        order_item_id smallint NOT NULL,
        product_id text NOT NULL,
        seller_id text NOT NULL,
        shipping_limit_date timestamp,
        price numeric(10,2),
        freight_value numeric(10,2)"""),
    "order_payments": ("olist_order_payments_dataset.csv", """
        order_id text NOT NULL,
        payment_sequential smallint NOT NULL,
        payment_type text,
        payment_installments smallint,
        payment_value numeric(10,2)"""),
    "order_reviews": ("olist_order_reviews_dataset.csv", """
        review_id text NOT NULL,
        order_id text NOT NULL,
        review_score smallint,
        review_comment_title text,
        review_comment_message text,
        review_creation_date timestamp,
        review_answer_timestamp timestamp"""),
    "geolocation": ("olist_geolocation_dataset.csv", """
        geolocation_zip_code_prefix text,
        geolocation_lat double precision,
        geolocation_lng double precision,
        geolocation_city text,
        geolocation_state text"""),
}

CONSTRAINTS = [
    "ALTER TABLE {s}.customers ADD CONSTRAINT customers_pk PRIMARY KEY (customer_id)",
    "ALTER TABLE {s}.sellers ADD CONSTRAINT sellers_pk PRIMARY KEY (seller_id)",
    "ALTER TABLE {s}.product_category_name_translation ADD CONSTRAINT category_translation_pk PRIMARY KEY (product_category_name)",
    "ALTER TABLE {s}.products ADD CONSTRAINT products_pk PRIMARY KEY (product_id)",
    "ALTER TABLE {s}.orders ADD CONSTRAINT orders_pk PRIMARY KEY (order_id)",
    "ALTER TABLE {s}.order_items ADD CONSTRAINT order_items_pk PRIMARY KEY (order_id, order_item_id)",
    "ALTER TABLE {s}.order_payments ADD CONSTRAINT order_payments_pk PRIMARY KEY (order_id, payment_sequential)",
    # review_id alone is NOT unique in Olist (814 repeats), so the natural key is composite.
    "ALTER TABLE {s}.order_reviews ADD CONSTRAINT order_reviews_pk PRIMARY KEY (review_id, order_id)",
    "ALTER TABLE {s}.orders ADD CONSTRAINT orders_customer_fk FOREIGN KEY (customer_id) REFERENCES {s}.customers",
    "ALTER TABLE {s}.order_items ADD CONSTRAINT order_items_order_fk FOREIGN KEY (order_id) REFERENCES {s}.orders",
    "ALTER TABLE {s}.order_items ADD CONSTRAINT order_items_product_fk FOREIGN KEY (product_id) REFERENCES {s}.products",
    "ALTER TABLE {s}.order_items ADD CONSTRAINT order_items_seller_fk FOREIGN KEY (seller_id) REFERENCES {s}.sellers",
    "ALTER TABLE {s}.order_payments ADD CONSTRAINT order_payments_order_fk FOREIGN KEY (order_id) REFERENCES {s}.orders",
    "ALTER TABLE {s}.order_reviews ADD CONSTRAINT order_reviews_order_fk FOREIGN KEY (order_id) REFERENCES {s}.orders",
]
INDEXES = [
    "CREATE INDEX ON {s}.orders (customer_id)",
    "CREATE INDEX ON {s}.orders (order_purchase_timestamp)",
    "CREATE INDEX ON {s}.customers (customer_unique_id)",
    "CREATE INDEX ON {s}.order_items (product_id)",
    "CREATE INDEX ON {s}.order_items (seller_id)",
    "CREATE INDEX ON {s}.order_reviews (order_id)",
    "CREATE INDEX ON {s}.geolocation (geolocation_zip_code_prefix)",
]


def csv_row_count(path: Path) -> int:
    """Count data rows with a real CSV parser (review texts contain embedded newlines)."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return sum(1 for _ in csv.reader(fh)) - 1


def ensure_csvs(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for csv_name, _ in TABLES.values():
        target = data_dir / csv_name
        if target.exists() and target.stat().st_size > 0:
            continue
        print(f"  downloading {csv_name} ...")
        urllib.request.urlretrieve(f"{BASE_URL}/{csv_name}", target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-file", default=".env.twin", help="credentials of the sandbox owner role")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "olist"))
    parser.add_argument("--schema", default="olist")
    parser.add_argument("--reader-role", default=None, help="role to grant read-only access to")
    args = parser.parse_args()

    data_dir, s = Path(args.data_dir), args.schema
    if not s.isidentifier():
        raise SystemExit(f"Schema name must be a plain identifier, got {s!r}")
    started = time.perf_counter()
    print("1/5 Ensuring CSVs are present"); ensure_csvs(data_dir)

    settings = load_settings(args.env_file)
    print(f"2/5 Creating schema {s!r} on {settings.describe()}")
    with connect_sandbox_writer(settings) as conn:
        conn.execute(f"SET statement_timeout = 0")  # bulk load and constraint checks may take a while
        conn.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        conn.execute(f"CREATE SCHEMA {s}")
        for table, (_, ddl) in TABLES.items():
            conn.execute(f"CREATE TABLE {s}.{table} ({ddl})")

        print("3/5 Bulk loading with COPY")
        for table, (csv_name, _) in TABLES.items():
            with conn.cursor() as cur, (data_dir / csv_name).open("rb") as fh:
                with cur.copy(f"COPY {s}.{table} FROM STDIN WITH (FORMAT csv, HEADER true, ENCODING 'UTF8')") as copy:
                    while chunk := fh.read(1 << 20):
                        copy.write(chunk)

        print("4/5 Adding keys, indexes and statistics")
        for stmt in CONSTRAINTS + INDEXES:
            conn.execute(stmt.format(s=s))
        conn.execute(f"COMMENT ON SCHEMA {s} IS 'Olist practice twin (CC BY-NC-SA 4.0); loaded by scripts/load_olist.py'")
        conn.execute(f"ANALYZE")
        if args.reader_role:
            if not args.reader_role.replace("_", "").isalnum():
                raise SystemExit(f"Unsafe role name {args.reader_role!r}")
            conn.execute(f"GRANT USAGE ON SCHEMA {s} TO {args.reader_role}")
            conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA {s} TO {args.reader_role}")

        print("5/5 Verifying row counts against the CSV files")
        ok = True
        for table, (csv_name, _) in TABLES.items():
            expected = csv_row_count(data_dir / csv_name)
            actual = conn.execute(f"SELECT count(*) FROM {s}.{table}").fetchone()[0]
            flag = "OK " if expected == actual else "BAD"
            ok &= expected == actual
            print(f"  [{flag}] {table:36s} csv={expected:>9,}  table={actual:>9,}")
    print(f"Done in {time.perf_counter() - started:.1f}s; all counts match: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
