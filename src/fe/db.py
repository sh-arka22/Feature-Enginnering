"""Read-only PostgreSQL connections built from a local credentials file.

First principles
----------------
A connection needs five facts: host, port, database, user and password. Those
facts are *secrets* when they point at a real database, so they live in a local
file (``.env``) that git ignores, and they are never printed: every
human-readable description of a connection omits the password.

Exploring someone's live database must be *harmless by construction*, not by
good intentions. So every session opened here is started with
``default_transaction_read_only=on`` (PostgreSQL itself then refuses INSERT,
UPDATE, DELETE, CREATE, DROP ...) and a ``statement_timeout`` (a runaway query is
cancelled by the server instead of hogging it). We verify both settings after
connecting and refuse to continue if either is missing.

Credentials files in the wild use many spellings (``PGPASSWORD``,
``DB_PASSWORD``, ``POSTGRES_PASSWORD``, a single ``DATABASE_URL`` ...), so we
accept the common aliases, reading generic names *only from the file itself*
(never from the operating-system environment, where e.g. ``USERNAME`` is your
Windows login, not your database user).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

import psycopg
from dotenv import dotenv_values
from psycopg.adapt import Loader

ALIASES: dict[str, tuple[str, ...]] = {
    "host": ("PGHOST", "DB_HOST", "POSTGRES_HOST", "DATABASE_HOST", "SQL_HOST", "HOST"),
    "port": ("PGPORT", "DB_PORT", "POSTGRES_PORT", "DATABASE_PORT", "SQL_PORT", "PORT"),
    "dbname": ("PGDATABASE", "DB_NAME", "POSTGRES_DB", "DATABASE_NAME", "DB_DATABASE",
               "SQL_DATABASE", "DATABASE"),
    "user": ("PGUSER", "DB_USER", "POSTGRES_USER", "DATABASE_USER", "DB_USERNAME", "SQL_USER",
             "SQL_USERNAME"),
    "password": ("PGPASSWORD", "DB_PASSWORD", "POSTGRES_PASSWORD", "DATABASE_PASSWORD", "DB_PASS",
                 "SQL_PASSWORD", "PASSWORD"),
}
URL_KEYS = ("DATABASE_URL", "POSTGRES_URL", "POSTGRESQL_URL", "PG_URL", "DB_URL",
            "SQLALCHEMY_DATABASE_URI")
# Only the libpq-standard names are trusted from the OS environment.
OS_ENV_FALLBACK = {"host": "PGHOST", "port": "PGPORT", "dbname": "PGDATABASE",
                   "user": "PGUSER", "password": "PGPASSWORD"}

DEFAULT_TIMEOUT_MS = 60_000


@dataclass(frozen=True)
class DbSettings:
    """Connection facts. The password is excluded from ``repr`` so it never reaches a log."""

    host: str
    port: int
    dbname: str
    user: str
    password: str | None = field(default=None, repr=False)
    statement_timeout_ms: int = DEFAULT_TIMEOUT_MS
    schemas: tuple[str, ...] = ("public",)

    def describe(self) -> str:
        """Human-readable target, deliberately without the password."""
        return f"{self.user}@{self.host}:{self.port}/{self.dbname}"


def env_file_keys(env_file: str | Path) -> list[str]:
    """Return the *names* defined in a credentials file, never the values."""
    return sorted(dotenv_values(env_file).keys())


def _from_url(url: str) -> dict[str, str]:
    parsed = urlparse(url)
    if not parsed.scheme.startswith("postgres"):
        raise ValueError(f"Unsupported database URL scheme: {parsed.scheme!r}")
    out = {
        "host": parsed.hostname or "",
        "port": str(parsed.port or ""),
        "dbname": unquote(parsed.path.lstrip("/")),
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
    }
    return {k: v for k, v in out.items() if v}


def load_settings(env_file: str | Path | None = None) -> DbSettings:
    """Build :class:`DbSettings` from a credentials file (default: ``./.env``)."""
    path = Path(env_file) if env_file else Path(".env")
    values: dict[str, str] = {}
    if path.exists():
        values = {k: v for k, v in dotenv_values(path).items() if v not in (None, "")}
    elif env_file:
        raise FileNotFoundError(f"Credentials file not found: {path}")

    resolved: dict[str, str] = {}
    for key in URL_KEYS:
        if key in values:
            resolved.update(_from_url(values[key]))
            break
    for fld, names in ALIASES.items():
        if fld in resolved:
            continue
        for name in names:
            if name in values:
                resolved[fld] = values[name]
                break
        else:
            env_value = os.environ.get(OS_ENV_FALLBACK[fld])
            if env_value:
                resolved[fld] = env_value

    missing = [f for f in ("dbname", "user") if f not in resolved]
    if missing:
        looked = {f: ALIASES[f] for f in missing}
        raise ValueError(f"Missing {missing} in {path}; looked for {looked} or one of {URL_KEYS}")

    schemas = tuple(s.strip() for s in values.get("PG_SCHEMAS", "public").split(",") if s.strip())
    return DbSettings(
        host=resolved.get("host", "localhost"),
        port=int(resolved.get("port", 5432)),
        dbname=resolved["dbname"],
        user=resolved["user"],
        password=resolved.get("password"),  # None -> libpq may still use pgpass.conf
        statement_timeout_ms=int(values.get("PG_STATEMENT_TIMEOUT_MS", DEFAULT_TIMEOUT_MS)),
        schemas=schemas or ("public",),
    )


def _session_options(timeout_ms: int, read_only: bool) -> str:
    opts = [f"-c statement_timeout={int(timeout_ms)}", "-c idle_in_transaction_session_timeout=300000"]
    if read_only:
        opts.insert(0, "-c default_transaction_read_only=on")
    return " ".join(opts)


class _LenientTextLoader(Loader):
    """Decode text as UTF-8, replacing undecodable bytes instead of failing."""

    def load(self, data):  # noqa: D401 - psycopg loader protocol
        return bytes(data).decode("utf-8", "replace")


def _decode_sql_ascii(conn: psycopg.Connection) -> None:
    """Make a SQL_ASCII database return ``str`` rather than ``bytes``.

    A database created with ``ENCODING 'SQL_ASCII'`` (still common on old
    installations, and the default when a cluster is initialised under the C
    locale) promises nothing about its bytes, so psycopg hands back raw
    ``bytes`` for every text value. Comparisons such as ``SHOW ... = 'on'`` then
    fail and JSON output breaks. We decode as UTF-8 and replace any stray byte
    rather than crash; nothing is ever written back.
    """
    if conn.info.encoding != "ascii":  # psycopg reports SQL_ASCII as 'ascii'
        return
    for type_name in ("text", "varchar", "bpchar", "name", '"char"'):
        conn.adapters.register_loader(type_name, _LenientTextLoader)
    conn.adapters.register_loader(0, _LenientTextLoader)  # unknown types (e.g. enums) fall back to text


def _connect(settings: DbSettings, *, read_only: bool, application_name: str) -> psycopg.Connection:
    kwargs = dict(host=settings.host, port=settings.port, dbname=settings.dbname, user=settings.user,
                  password=settings.password, application_name=application_name, connect_timeout=15,
                  autocommit=True)
    try:
        conn = psycopg.connect(**kwargs, options=_session_options(settings.statement_timeout_ms, read_only))
    except psycopg.OperationalError as exc:
        # Connection poolers such as PgBouncer can reject the startup "options" parameter;
        # fall back to setting the same guards with SET immediately after connecting.
        if "options" not in str(exc).lower():
            raise
        conn = psycopg.connect(**kwargs)
        if read_only:
            conn.execute("SET default_transaction_read_only = on")
        conn.execute(f"SET statement_timeout = {int(settings.statement_timeout_ms)}")
    _decode_sql_ascii(conn)
    return conn


def connect_readonly(settings: DbSettings, application_name: str = "fe-toolkit") -> psycopg.Connection:
    """Open an autocommit session in which PostgreSQL itself refuses every write."""
    conn = _connect(settings, read_only=True, application_name=application_name)
    ro = conn.execute("SHOW default_transaction_read_only").fetchone()[0]
    timeout = conn.execute("SHOW statement_timeout").fetchone()[0]
    if ro != "on" or timeout in ("0", "0ms"):
        conn.close()
        raise RuntimeError(f"Safety guards not active (read_only={ro}, statement_timeout={timeout}); refusing.")
    return conn


def readonly_engine(settings: DbSettings, application_name: str = "fe-toolkit"):
    """SQLAlchemy engine (for ``pandas.read_sql``) with the same read-only guards."""
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL

    from sqlalchemy import event

    url = URL.create("postgresql+psycopg", username=settings.user, password=settings.password,
                     host=settings.host, port=settings.port, database=settings.dbname)
    engine = create_engine(url, pool_pre_ping=True, connect_args={
        "options": _session_options(settings.statement_timeout_ms, read_only=True),
        "application_name": application_name,
    })
    event.listen(engine, "connect", lambda dbapi_conn, _record: _decode_sql_ascii(dbapi_conn))
    return engine


def connect_sandbox_writer(settings: DbSettings, application_name: str = "fe-twin-loader") -> psycopg.Connection:
    """Writable session for the *practice twin only*.

    Refuses any database whose name does not end in ``_twin`` so that loader
    scripts can never write to a real (company) database by accident.
    """
    if not settings.dbname.endswith("_twin"):
        raise PermissionError(f"Refusing to write to {settings.dbname!r}: sandbox database names must end in '_twin'.")
    return _connect(settings, read_only=False, application_name=application_name)
