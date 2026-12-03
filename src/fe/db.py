"""Read-only PostgreSQL connections built from a local credentials file.

First principles
----------------
A connection needs five facts: host, port, database, user and password. Those
facts are *secrets* when they point at a real database, so they live in a local
file (``.env``) that git ignores, and they are never printed: every
human-readable description of a connection omits the password, and every error
raised while reading the file is worded so that it contains no part of a value.

Exploring someone's live database must be *harmless by construction*, not by
good intentions. So every session opened here is started with
``default_transaction_read_only=on`` (PostgreSQL itself then refuses INSERT,
UPDATE, DELETE, CREATE, DROP ...), a ``statement_timeout`` (a runaway query is
cancelled by the server instead of hogging it) and a ``lock_timeout`` (a query
that would queue behind someone else's lock gives up after a few seconds instead
of waiting, and making others wait behind it). We verify the guards after
connecting and refuse to continue if they are missing.

The guards travel in the libpq startup packet (the ``options`` parameter), so
they apply to the server session from its first moment. Connection poolers such
as PgBouncer reject that parameter. We then refuse rather than fall back to
``SET``: behind a transaction pooler a session-level ``SET`` lands on a shared
server connection, so the guard can miss our next query *and* leak into other
applications' sessions.

Credentials files in the wild use many spellings (``PGPASSWORD``,
``DB_PASSWORD``, ``POSTGRES_PASSWORD``, a single ``DATABASE_URL`` ...), so we
accept the common aliases. Generic names are read *only from the file itself*
(never from the operating-system environment, where e.g. ``USERNAME`` is your
Windows login, not your database user), and bare words such as ``PORT`` or
``PASSWORD`` are ignored because they usually belong to some other program.
When the file has a URL, the URL is the single source of the connection facts.
TLS settings (``sslmode`` and friends) are passed through to libpq, so a server
that requires verified encryption gets it. A list of servers (libpq's
``host1,host2`` form, for a primary with standbys) goes in ``PGHOST`` with one
shared ``PGPORT``, not in a URL.
"""

from __future__ import annotations

import codecs
import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

import psycopg
from dotenv import dotenv_values

ALIASES: dict[str, tuple[str, ...]] = {
    "host": ("PGHOST", "DB_HOST", "POSTGRES_HOST", "DATABASE_HOST", "SQL_HOST"),
    "port": ("PGPORT", "DB_PORT", "POSTGRES_PORT", "DATABASE_PORT", "SQL_PORT"),
    "dbname": ("PGDATABASE", "DB_NAME", "POSTGRES_DB", "DATABASE_NAME", "DB_DATABASE", "SQL_DATABASE"),
    "user": ("PGUSER", "DB_USER", "POSTGRES_USER", "DATABASE_USER", "DB_USERNAME", "SQL_USER",
             "SQL_USERNAME"),
    "password": ("PGPASSWORD", "DB_PASSWORD", "POSTGRES_PASSWORD", "DATABASE_PASSWORD", "DB_PASS",
                 "SQL_PASSWORD"),
}
URL_KEYS = ("DATABASE_URL", "POSTGRES_URL", "POSTGRESQL_URL", "PG_URL", "DB_URL",
            "SQLALCHEMY_DATABASE_URI")
# Only the libpq-standard names are trusted from the OS environment (libpq reads them itself).
OS_ENV_FALLBACK = {"host": "PGHOST", "port": "PGPORT", "dbname": "PGDATABASE",
                   "user": "PGUSER", "password": "PGPASSWORD"}

# TLS / authentication / routing options handed straight to libpq. Each maps to the names a
# credentials file may use for it; the first name is libpq's own environment variable where one exists.
LIBPQ_OPTIONS: dict[str, tuple[str, ...]] = {
    "sslmode": ("PGSSLMODE", "DB_SSLMODE", "POSTGRES_SSLMODE", "DATABASE_SSLMODE", "SSLMODE"),
    "sslrootcert": ("PGSSLROOTCERT", "DB_SSLROOTCERT", "POSTGRES_SSLROOTCERT"),
    "sslcert": ("PGSSLCERT", "DB_SSLCERT", "POSTGRES_SSLCERT"),
    "sslkey": ("PGSSLKEY", "DB_SSLKEY", "POSTGRES_SSLKEY"),
    "sslpassword": ("PGSSLPASSWORD", "DB_SSLPASSWORD"),
    "sslcrl": ("PGSSLCRL", "DB_SSLCRL"),
    "channel_binding": ("PGCHANNELBINDING", "DB_CHANNEL_BINDING"),
    "gssencmode": ("PGGSSENCMODE", "DB_GSSENCMODE"),
    "target_session_attrs": ("PGTARGETSESSIONATTRS", "DB_TARGET_SESSION_ATTRS"),
}
OS_ENV_LIBPQ = {"sslmode": "PGSSLMODE", "sslrootcert": "PGSSLROOTCERT", "sslcert": "PGSSLCERT",
                "sslkey": "PGSSLKEY", "sslcrl": "PGSSLCRL", "channel_binding": "PGCHANNELBINDING",
                "gssencmode": "PGGSSENCMODE", "target_session_attrs": "PGTARGETSESSIONATTRS"}
# Query-string keys a database URL may carry. Anything else (notably options=, which could
# override the read-only guard) is refused loudly rather than silently ignored.
URL_QUERY_OK = set(LIBPQ_OPTIONS) | {"host", "port", "dbname", "user", "password"}

DEFAULT_TIMEOUT_MS = 60_000
DEFAULT_LOCK_TIMEOUT_MS = 5_000
# Client-side TCP keepalives: a silently dropped VPN/Wi-Fi link is noticed in about a minute
# instead of the operating-system default of roughly two hours.
KEEPALIVES = {"keepalives": 1, "keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 3}

POOLER_HELP = (
    "The server rejected the startup 'options' parameter, so you are probably connected through a "
    "connection pooler (PgBouncer, Supavisor, a cloud 'pooled' endpoint; often port 6432 or 6543). "
    "A session-level SET behind a transaction pooler would leak to other applications' connections "
    "and might not even guard our own next query, so this toolkit refuses. Either use the direct, "
    "unpooled host and port (usually 5432), or ask the DBA to give your role the guards at login: "
    "ALTER ROLE <you> SET default_transaction_read_only = on; ALTER ROLE <you> SET statement_timeout = '60s'; "
    "ALTER ROLE <you> SET lock_timeout = '5s'."
)


@dataclass(frozen=True)
class DbSettings:
    """Connection facts. Secrets are excluded from ``repr`` so they never reach a log."""

    host: str
    port: int
    dbname: str
    user: str
    password: str | None = field(default=None, repr=False)
    statement_timeout_ms: int = DEFAULT_TIMEOUT_MS
    schemas: tuple[str, ...] = ("public",)
    lock_timeout_ms: int = DEFAULT_LOCK_TIMEOUT_MS
    # (keyword, value) pairs for libpq: sslmode, sslrootcert ... (a tuple keeps the dataclass hashable;
    # repr=False because sslpassword is a secret too).
    libpq_opts: tuple[tuple[str, str], ...] = field(default=(), repr=False)

    def describe(self) -> str:
        """Human-readable target, deliberately without the password."""
        return f"{self.user}@{self.host}:{self.port}/{self.dbname}"


def _read_env_file(path: Path) -> dict[str, str | None]:
    """Parse a dotenv file without interpolation, with a friendly error for non-UTF-8 files.

    Windows PowerShell 5.1 writes UTF-16 by default and Notepad may save ANSI (cp1252). Both
    would otherwise fail with a decoding error whose text quotes the offending bytes, which
    may be part of a password, so the original error is never chained.
    """
    raw = path.read_bytes()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) or b"\x00" in raw[:64]:
        raise ValueError(f"{path.name} is saved as UTF-16. Save it as UTF-8 instead "
                         "(PowerShell: Set-Content -Encoding utf8; Notepad: Save as > Encoding UTF-8).")
    try:
        text = raw.decode("utf-8-sig")  # -sig also accepts the BOM Notepad adds
    except UnicodeDecodeError:
        raise ValueError(f"{path.name} is not valid UTF-8 (probably saved as ANSI/Windows-1252). "
                         "Save it as UTF-8 (Notepad: Save as > Encoding UTF-8).") from None
    # interpolate=False: a password such as 'pa${ss}' must be taken literally, not expanded.
    return dotenv_values(stream=io.StringIO(text), interpolate=False)


def env_file_keys(env_file: str | Path) -> list[str]:
    """Return the *names* defined in a credentials file, never the values."""
    return sorted(_read_env_file(Path(env_file)).keys())


def _from_url(url: str, key: str) -> tuple[dict[str, str], dict[str, str]]:
    """Split a postgresql:// URL into connection facts and libpq options.

    Every error message is generic on purpose: a password containing an unencoded '/', '#' or
    '?' makes the URL parser cut it in two, and quoting either half would leak it.
    """
    malformed = (f"{key} could not be parsed. Percent-encode special characters in the user name and "
                 "password (/ -> %2F, # -> %23, ? -> %3F, @ -> %40, : -> %3A, % -> %25, & -> %26).")
    multi_host = False
    try:
        parsed = urlsplit(url.strip())
        if not parsed.scheme.lower().startswith("postgres"):
            raise ValueError
        if parsed.fragment or "@" in parsed.path or "@" in parsed.query:
            raise ValueError  # an unencoded '#', '/' or '?' inside the password
        # A comma after the last '@' is libpq's multi-host form (h1:5432,h2:5433). Commas before
        # it belong to the password, which is never inspected further.
        multi_host = "," in parsed.netloc.rpartition("@")[2]
        if multi_host:
            raise ValueError
        port = parsed.port  # raises ValueError when the password swallowed the ':port' part
        query = parse_qsl(parsed.query, keep_blank_values=True)
        fields = {"host": unquote(parsed.hostname or ""), "port": str(port or ""),
                  "dbname": unquote(parsed.path.lstrip("/")), "user": unquote(parsed.username or ""),
                  "password": unquote(parsed.password or "")}
    except ValueError:
        if multi_host:
            raise ValueError(f"{key} lists several hosts (host1:port1,host2:port2), which this toolkit does not "
                             "read from a URL. Use the separate settings instead: PGHOST=host1,host2 with one "
                             "PGPORT shared by all hosts, plus PGTARGETSESSIONATTRS (e.g. read-only or "
                             "prefer-standby) if libpq should choose a particular server.") from None
        raise ValueError(malformed) from None
    keys = {k for k, _ in query}
    if keys - URL_QUERY_OK:
        # Never echo the unknown names: an unencoded '&' in a password given as ?password=...
        # turns the rest of the password into a "key", and printing it would leak it.
        refused = (" options= is refused because it could override the read-only guard."
                   if any(k.lower() == "options" for k in keys) else "")
        raise ValueError(f"{key} has an unsupported (or unencoded) query parameter; allowed: "
                         f"{sorted(URL_QUERY_OK)}.{refused} A '&' inside a password must be written %26.")
    fields = {k: v for k, v in fields.items() if v}
    opts: dict[str, str] = {}
    for k, v in query:
        if k in LIBPQ_OPTIONS:
            opts[k] = v
        elif not fields.get(k):  # host/port/... in the query only fill gaps (e.g. socket URLs)
            fields[k] = v
    return fields, opts


def load_settings(env_file: str | Path | None = None) -> DbSettings:
    """Build :class:`DbSettings` from a credentials file (default: ``./.env``)."""
    path = Path(env_file) if env_file else Path(".env")
    values: dict[str, str] = {}
    if path.exists():
        values = {k: v for k, v in _read_env_file(path).items() if v not in (None, "")}
    elif env_file:
        raise FileNotFoundError(f"Credentials file not found: {path}")

    resolved: dict[str, str] = {}
    opts: dict[str, str] = {}
    url_key = next((k for k in URL_KEYS if k in values), None)
    if url_key:
        # The URL is the whole truth about where to connect: aliases are not merged into it,
        # so a stray PORT or PASSWORD meant for another program can never sneak in.
        resolved, opts = _from_url(values[url_key], url_key)
    else:
        for fld, names in ALIASES.items():
            name = next((n for n in names if n in values), None)
            if name:
                resolved[fld] = values[name]
    for fld, env_name in OS_ENV_FALLBACK.items():
        if fld not in resolved and os.environ.get(env_name):
            resolved[fld] = os.environ[env_name]

    for opt, names in LIBPQ_OPTIONS.items():
        if opt in opts:
            continue
        name = next((n for n in names if n in values), None)
        if name:
            opts[opt] = values[name]
        elif os.environ.get(OS_ENV_LIBPQ.get(opt, "")):
            opts[opt] = os.environ[OS_ENV_LIBPQ[opt]]

    missing = [f for f in ("dbname", "user") if f not in resolved]
    if missing:
        looked = {f: ALIASES[f] for f in missing}
        raise ValueError(f"Missing {missing} in {path}; looked for {looked} or one of {URL_KEYS}")
    def number(value: str | int, what: str) -> int:
        try:
            return int(value)
        except ValueError:  # the message names the setting, never its value
            raise ValueError(f"{what} in {path} is not a whole number.") from None

    port = number(resolved.get("port", 5432), "The port (several hosts in PGHOST must share one port)")

    schemas = tuple(s.strip() for s in values.get("PG_SCHEMAS", "public").split(",") if s.strip())
    return DbSettings(
        host=resolved.get("host", "localhost"),
        port=port,
        dbname=resolved["dbname"],
        user=resolved["user"],
        password=resolved.get("password"),  # None -> libpq may still use pgpass.conf
        statement_timeout_ms=number(values.get("PG_STATEMENT_TIMEOUT_MS", DEFAULT_TIMEOUT_MS), "PG_STATEMENT_TIMEOUT_MS"),
        schemas=schemas or ("public",),
        lock_timeout_ms=number(values.get("PG_LOCK_TIMEOUT_MS", DEFAULT_LOCK_TIMEOUT_MS), "PG_LOCK_TIMEOUT_MS"),
        libpq_opts=tuple(sorted(opts.items())),
    )


def _session_options(timeout_ms: int, read_only: bool, lock_timeout_ms: int = DEFAULT_LOCK_TIMEOUT_MS) -> str:
    opts = [f"-c statement_timeout={int(timeout_ms)}", f"-c lock_timeout={int(lock_timeout_ms)}",
            "-c idle_in_transaction_session_timeout=300000"]
    if read_only:
        opts.insert(0, "-c default_transaction_read_only=on")
    return " ".join(opts)


def _connect_kwargs(settings: DbSettings, *, read_only: bool, application_name: str) -> dict:
    """Every libpq parameter we send, shared by psycopg and SQLAlchemy connections."""
    return dict(host=settings.host, port=settings.port, dbname=settings.dbname, user=settings.user,
                password=settings.password, application_name=application_name, connect_timeout=15,
                **KEEPALIVES, **dict(settings.libpq_opts),
                options=_session_options(settings.statement_timeout_ms, read_only, settings.lock_timeout_ms))


def _connect(settings: DbSettings, *, read_only: bool, application_name: str) -> psycopg.Connection:
    try:
        return psycopg.connect(**_connect_kwargs(settings, read_only=read_only, application_name=application_name),
                               autocommit=True)
    except psycopg.OperationalError as exc:
        if "options" in str(exc).lower():
            raise RuntimeError(POOLER_HELP) from None
        raise


def _guard_problem(read_only: str, statement_timeout: str) -> str | None:
    """Why the session is not safe to explore with, or None when both guards hold."""
    if read_only != "on" or statement_timeout in ("0", "0ms"):
        return (f"Safety guards not active (read_only={read_only}, statement_timeout={statement_timeout}); "
                "refusing. A pooler with ignore_startup_parameters=options drops them silently: use the "
                "direct port, or ask the DBA for ALTER ROLE ... SET default_transaction_read_only = on.")
    return None


def connect_readonly(settings: DbSettings, application_name: str = "fe-toolkit") -> psycopg.Connection:
    """Open an autocommit session in which PostgreSQL itself refuses every write."""
    conn = _connect(settings, read_only=True, application_name=application_name)
    ro = conn.execute("SHOW default_transaction_read_only").fetchone()[0]
    timeout = conn.execute("SHOW statement_timeout").fetchone()[0]
    problem = _guard_problem(ro, timeout)
    if problem:
        conn.close()
        raise RuntimeError(problem)
    return conn


def readonly_engine(settings: DbSettings, application_name: str = "fe-toolkit"):
    """SQLAlchemy engine (for ``pandas.read_sql``) with the same read-only guards, checked on every new connection."""
    from sqlalchemy import create_engine, event
    from sqlalchemy.engine import URL

    url = URL.create("postgresql+psycopg", username=settings.user, password=settings.password,
                     host=settings.host, port=settings.port, database=settings.dbname)
    kwargs = _connect_kwargs(settings, read_only=True, application_name=application_name)
    connect_args = {k: v for k, v in kwargs.items() if k not in ("host", "port", "dbname", "user", "password")}
    engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)

    @event.listens_for(engine, "connect")
    def _check_guards(dbapi_conn, _record):  # runs once per new pooled connection
        with dbapi_conn.cursor() as cur:
            cur.execute("SHOW default_transaction_read_only")
            ro = cur.fetchone()[0]
            cur.execute("SHOW statement_timeout")
            timeout = cur.fetchone()[0]
        dbapi_conn.rollback()
        problem = _guard_problem(ro, timeout)
        if problem:
            raise RuntimeError(problem)

    return engine


def connect_sandbox_writer(settings: DbSettings, application_name: str = "fe-twin-loader") -> psycopg.Connection:
    """Writable session for the *practice twin only*.

    Refuses any database whose name does not end in ``_twin`` so that loader
    scripts can never write to a real (company) database by accident.
    """
    if not settings.dbname.endswith("_twin"):
        raise PermissionError(f"Refusing to write to {settings.dbname!r}: sandbox database names must end in '_twin'.")
    return _connect(settings, read_only=False, application_name=application_name)
