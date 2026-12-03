"""Secret scanner: refuse to let credentials reach this public repository.

Usage
-----
    python scripts/check_secrets.py              # scan what git would publish (run before every push)
    python scripts/check_secrets.py --history    # scan every commit ever made (final verification)
    python scripts/check_secrets.py PATH [...]   # scan arbitrary files/folders (e.g. outputs/)

Exit status is 0 when clean and 1 when anything suspicious is found, so it can
gate a push or a CI job. Files that cannot be read as text are listed as
warnings; they do not fail the scan, but you should look at them. A line can be
exempted deliberately by appending the marker ``secrets-scan: allow``; keep it for
genuine documentation examples.

Intuition: secrets leak in two shapes, a *file* that should never be tracked
(``.env``, ``company.env``, ``pgpass.conf``, ``client_secret.json``, private keys) or a
*value* pasted into code or config. Values come in many spellings: ``DB_PASSWORD=...``,
``dbPassword``, ``{"password": "..."}``, ``password: ...`` in YAML, ``CREATE ROLE ...
PASSWORD '...'`` in SQL, ``postgresql://user:pass@host`` in a URL. [secrets-scan: allow]
We look for both shapes, and we whitelist obvious placeholders so the scanner stays quiet on
docs. Files that are not code or prose are read strictly, as config: a credentials file can
have any name, and in it even an unquoted ``Xk{9pQ2w!vB`` is a password.

"What git would publish" means three things. First, the copy of each file in the git
index (``git show :path``), because that, not the file on disk, is what the next commit
records. Second, working-tree edits that are not staged yet. Third, untracked files that
are not ignored, because ``git add -A`` would sweep them in.
"""

from __future__ import annotations

import argparse
import codecs
import os
import re
import subprocess
import sys
from pathlib import Path

ALLOW_MARKER = "secrets-scan: allow"

# --- Files that are credentials by nature -------------------------------------------------
# These mirror the "Secrets" block of .gitignore. Like a .gitignore pattern without a slash,
# each one may match any component of the path, so a folder called secrets/ counts too.
FORBIDDEN_NAMES = re.compile(
    r"(?i)(?:^|/)(?:"
    r"[^/]*\.env(?:[.~_-][^/]*)?|\.envrc|env\.txt|database\.ini"             # .env, prod.env, .env_prod, .env~
    r"|[^/]*pgpass[^/]*"                                                     # libpq password files
    r"|[^/]*secret[^/]*|[^/]*credential[^/]*"                                # secrets.toml, client_secret.json
    r"|[^/]*service[-_]?account[^/]*\.json"                                  # cloud service-account keys
    r"|id_rsa[^/]*|id_ed25519[^/]*|[^/]+\.pem|[^/]+\.key"                    # private keys
    r")(?:/|$)"
)
# The template is meant to be public, and this scanner's own name contains "secret".
ALLOWED_NAMES = re.compile(r"(?i)(?:^|/)(?:\.env\.example|scripts/check_secrets\.py)$")

# --- Keys -----------------------------------------------------------------------------------
# A key "smells secret" when one of its words is a secret word. Words are split at '_', '-' and
# camelCase humps, so DB_PASSWORD, db-pass, dbPassword, clientSecret and x-api-key all yield
# their words; all-caps spellings fuse them (PGPASSWORD, DBPASSWORD, PGPASS), so those are
# matched as one word. Whole words, never substrings, keep bypass=, compass= and tokenizer= quiet.
KEY_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
# password, passwd and pwd mean nothing else, so they count anywhere in the key.
STRONG_WORD = re.compile(r"[a-z0-9]*passw(?:or)?d|(?:db|pg)?pwd|(?:api|access|private|secret)key")
STRONG_PAIRS = {("api", "key"), ("access", "key"), ("private", "key"), ("secret", "key")}
# pass, token and secret also mean "a second pass", "a text token", "a secret word count", so
# they count only as the key's last word: DB_PASS, API_TOKEN, CLIENT_SECRET, but not pass_rate,
# MAX_TOKEN_LEN or secret_word_count.
WEAK_LAST_WORD = re.compile(r"(?:db|pg)?pass|[a-z]*(?:token|secret)")


def secret_key_kind(key: str) -> str | None:
    """How a key names a secret. "strong": DB_PASSWORD, API_KEY; "weak": DB_PASS, API_TOKEN;
    "inner": a secret word with more words after it, as in password_max_length; else None."""
    words = [w.lower() for w in KEY_WORDS.findall(key)]
    while words and words[-1].isdigit():  # DB_PASSWORD_2: the last real word is PASSWORD
        words.pop()
    if not words:
        return None
    last = len(words) - 1
    strong_at = [i for i, w in enumerate(words) if STRONG_WORD.fullmatch(w)]
    strong_at += [i + 1 for i in range(last) if (words[i], words[i + 1]) in STRONG_PAIRS]
    if last in strong_at:
        return "strong"
    if WEAK_LAST_WORD.fullmatch(words[last]):
        return "weak"
    return "inner" if strong_at else None


# --- Values ---------------------------------------------------------------------------------
# A key-shaped run, an optional closing quote and bracket (JSON keys, cfg["password"] = ...),
# then ':' or '='. The key is judged in Python and only then is VALUE tried, so the regex stays
# linear: a nested-repetition version once took minutes on one long a_a_a_... line. As before,
# a key glued to a backslash escape inside a string ("...\nPASSWORD=...") is not looked at.
ASSIGNMENT = re.compile(r"(?<![A-Za-z0-9_\\-])(?P<key>[A-Za-z0-9_-]{1,64})['\"]?\]?\s*(?P<sep>[:=])\s*")
# The value is either quoted (everything up to the closing quote) or a bare run of characters.
VALUE = re.compile(r"(?:(?P<q>['\"])(?P<qvalue>[^'\"\r\n]{3,})(?P=q)|['\"]?(?P<value>[^\s'\"`#,;)]{3,}))")
# SQL: CREATE ROLE x LOGIN PASSWORD '...' and ALTER ROLE / ALTER USER ... PASSWORD '...'.
SQL_PASSWORD = re.compile(r"(?i)\bPASSWORD\s+(?P<q>')(?P<qvalue>[^'\r\n]{3,})'")
URL_WITH_PASSWORD = re.compile(
    r"(?i)\b(postgres(?:ql)?|mysql|mssql|redis|mongodb)(\+\w+)?://[^:/\s@]+:(?P<value>[^@\s]{3,})@"
    r"(?P<host>[^/\s:?#]*)"
)
# Hosts reserved for documentation (RFC 2606/6761) can never hold a real database.
EXAMPLE_HOST = re.compile(r"(?i)(?:^|\.)(?:example(?:\.(?:com|org|net))?|test|invalid)$")
HARD_PATTERNS = {
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
}
# Values that are obviously not a secret: placeholders, templates, booleans, type names.
PLACEHOLDER = re.compile(
    r"(?i)^(change_?me|your_[a-z0-9_]*|<[^>]*>|\$[a-z0-9_]+|x{3,}|\*{3,}|.*(?:\.{3}|\u2026)|"
    r"none|null|nil|true|false|yes|no|on|off|redacted|placeholder|example|password|pass|pw|secret|"
    r"dummy|test|str|bool|int|optional\[str\]|"
    r"\$\{.*|\$\(.*|\{\{.*|\{[^{}\s]+\}|%\([a-z0-9_]+\)s|%s|\[[a-z_]+\])$"  # ${VAR:?}, ${{ }}, $(cmd), [CLS]
)
# An upper-case variable *name* that itself names a secret (PGPASSWORD, DB_PASSWORD) points at
# the secret; db.py's alias table ("password": "PGPASSWORD") relies on this. It is case-sensitive
# and may not end in a digit, so Password_1, Secret_2024 and PASSWORD_123 still count as values.
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*[A-Z]$")
NUMBER = re.compile(r"^[+-]?[0-9]+(?:\.[0-9]+)?$")
# In code and prose an unquoted value can be an expression: a call or subscript (cfg["db"],
# get_password()), a container literal, an attribute of a config object, or a plain lower-case
# variable (pwd = cwd). A password such as Xk{9pQ2w!vB or S3cr(t!word is none of these shapes,
# and a quoted value is a literal, so these tests never apply to "Xk{9pQ2w!vB".
CODE_LIKE = re.compile(
    r"environ|getenv|getpass|^[({\[]|^[A-Za-z_][\w.]*[(\[][\w.\[(=:-]*$"
    r"|^(?:self|args|cfg|config|settings|kwargs|opts|options)\."
)
VARIABLE = re.compile(r"^[a-z_]+(?:\.[a-z_]+)*$")
# Code and prose files may hold such expressions. Everything else is read strictly, as config,
# because a credentials file can have any name (.env_prod, .env~, docker-compose.yml, creds):
# there an unquoted Xk{9pQ2w!vB, db_password or 1234 is the value itself.
CODE_OR_PROSE_FILE = re.compile(
    r"(?i)\.(?:py|pyi|ipynb|r|rmd|qmd|jl|sql|js|mjs|cjs|ts|jsx|tsx|java|kt|scala|go|rs|rb|cs|c|h|"
    r"cpp|hpp|swift|php|md|markdown|rst|adoc|tex|html?|sh|bash|zsh|ps1|psm1|bat|cmd)$"
)
# After 'key:' prose continues with more words ("Set PGPASSWORD: libpq reads it"), whereas a
# YAML value ends the line, or is followed by a comment or a closing brace.
COLON_VALUE_END = re.compile(r"^\s*(?:$|#|//|\}|\])")
# This scanner's own name contains "secret". A folder scan sees names relative to the folder
# (check_secrets.py, not scripts/check_secrets.py), so the file itself is recognised by path.
SELF = Path(__file__).resolve()


def is_forbidden(name: str) -> bool:
    return bool(FORBIDDEN_NAMES.search(name)) and not ALLOWED_NAMES.search(name)


def _literal_looks_real(value: str) -> bool:
    """URL passwords and SQL literals are literal text: only a placeholder excuses them."""
    value = value.strip()
    return bool(value) and not PLACEHOLDER.match(value)


def _value_looks_real(value: str, quoted: bool, strict: bool, kind: str) -> bool:
    value = value.strip()
    if not _literal_looks_real(value) or (ENV_NAME.match(value) and secret_key_kind(value)):
        return False
    # password_max_length = 128 is a setting; in code, n_pass = 300 counts passes. A number that
    # is the whole secret still counts: an all-digit DB_PASSWORD anywhere, or DB_PASS in config.
    if NUMBER.match(value) and (kind == "inner" or (kind == "weak" and not strict)):
        return False
    return quoted or strict or not (CODE_LIKE.search(value) or VARIABLE.match(value))


def scan_line(label: str, lineno: int, line: str, path: str = "") -> list[str]:
    """Findings for one line of text; ``path`` (for the file-type rules) defaults to ``label``."""
    if ALLOW_MARKER in line:
        return []
    path = path or label
    if path.lower().endswith(".ipynb"):
        # Notebooks are JSON: each line of a cell is stored with a trailing \n escape.
        line = line.replace("\\n", " ")
    # JSON (notebooks included) stores  password="x"  as  password=\"x\"; unescape the quotes.
    line = line.replace('\\"', '"').replace("\\'", "'")
    strict = not CODE_OR_PROSE_FILE.search(path)
    findings = [f"{label}:{lineno}: {name}" for name, pattern in HARD_PATTERNS.items() if pattern.search(line)]
    pos = 0
    while match := ASSIGNMENT.search(line, pos):
        pos = match.end("key")  # resume after the key: in ?user=a&password=x, "a&password=x" is a value
        kind = secret_key_kind(match.group("key"))
        value_match = VALUE.match(line, match.end()) if kind else None
        if not value_match:
            continue
        pos = value_match.end()
        quoted = value_match.group("qvalue") is not None
        value = value_match.group("qvalue") if quoted else value_match.group("value")
        if match.group("sep") == ":" and not quoted and not COLON_VALUE_END.match(line[value_match.end():]):
            continue  # "word: more words" is prose, not a key/value pair
        if _value_looks_real(value, quoted, strict, kind):
            findings.append(f"{label}:{lineno}: secret-looking assignment")
    for pattern, kind_name, group in ((SQL_PASSWORD, "SQL PASSWORD literal", "qvalue"),
                                      (URL_WITH_PASSWORD, "URL with password", "value")):
        for match in pattern.finditer(line):
            if pattern is URL_WITH_PASSWORD and EXAMPLE_HOST.search(match.group("host")):
                continue
            if _literal_looks_real(match.group(group)):
                findings.append(f"{label}:{lineno}: {kind_name}")
    return findings


def scan_text(label: str, text: str, path: str = "") -> list[str]:
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        findings.extend(scan_line(label, lineno, line, path))
    return findings


def decode(data: bytes) -> str | None:
    """Bytes -> text, or None for binary. Sniff BOMs first: Windows tools often write UTF-16."""
    if data.startswith(codecs.BOM_UTF8):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    head = data[:4096]
    if b"\0" in head:
        # UTF-16 without a BOM: plain-ASCII text then has a zero in every other byte.
        half = max(1, len(head) // 2)
        if head[1::2].count(0) > 0.4 * half:
            return data.decode("utf-16-le", errors="replace")
        if head[0::2].count(0) > 0.4 * half:
            return data.decode("utf-16-be", errors="replace")
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")  # legacy Windows text: still worth scanning


def scan_blob(label: str, data: bytes, path: str, findings: list[str], warnings: list[str]) -> None:
    text = decode(data)
    if text is None:
        warnings.append(f"{label}: binary file, not scanned")
    else:
        findings.extend(scan_text(label, text, path))


# --- Talking to git -----------------------------------------------------------------------
# Raw bytes in, explicit decoding out: Windows' default code page (cp1252) cannot decode the
# UTF-8 git prints, and -z gives paths verbatim (no "quoted\303\251" escapes for non-ASCII).

def _git_bytes(*args: str, cwd: Path | None = None, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-c", "core.quotepath=off", *args], check=True,
                          capture_output=True, input=stdin, cwd=cwd).stdout


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", "-c", "core.quotepath=off", *args], check=True, capture_output=True,
                          encoding="utf-8", errors="replace", cwd=cwd).stdout


def _paths(raw: bytes) -> list[str]:
    return [os.fsdecode(p.strip(b"\n")) for p in raw.split(b"\0") if p.strip(b"\n")]


def _repo_root() -> Path:
    return Path(_git("rev-parse", "--show-toplevel").strip())


def _index_blobs(root: Path) -> dict[str, bytes]:
    """Path -> content as staged in the git index (what the next commit will contain)."""
    entries: list[tuple[str, bytes]] = []
    for record in _git_bytes("ls-files", "-z", "--stage", cwd=root).split(b"\0"):
        if not record:
            continue
        meta, _, raw_path = record.partition(b"\t")
        mode, sha = meta.split()[:2]
        if mode != b"160000":  # 160000 = submodule: its content lives in another repository
            entries.append((os.fsdecode(raw_path), sha))
    if not entries:
        return {}
    out = _git_bytes("cat-file", "--batch", cwd=root, stdin=b"".join(sha + b"\n" for _, sha in entries))
    blobs: dict[str, bytes] = {}
    pos = 0
    for path, _ in entries:
        header_end = out.index(b"\n", pos)
        header = out[pos:header_end].split()
        pos = header_end + 1
        if len(header) < 3:  # "<sha> missing"
            continue
        size = int(header[2])
        blobs[path] = out[pos:pos + size]
        pos += size + 1
    return blobs


def scan_repository() -> tuple[list[str], list[str]]:
    findings: list[str] = []
    warnings: list[str] = []
    root = _repo_root()
    staged = _index_blobs(root)
    for path, data in sorted(staged.items()):
        if is_forbidden(path):
            findings.append(f"{path}: forbidden file type (credentials/keys must not be tracked)")
        else:
            scan_blob(path, data, path, findings, warnings)
    unstaged = set(_paths(_git_bytes("diff", "--name-only", "-z", cwd=root)))
    untracked = set(_paths(_git_bytes("ls-files", "-z", "--others", "--exclude-standard", cwd=root)))
    for path in sorted(unstaged | untracked):
        full = root / path
        if not full.is_file():
            continue  # deleted in the working tree
        if is_forbidden(path):  # a tracked one was reported above already
            if path in untracked:
                findings.append(f"{path} (untracked): forbidden file type; `git add -A` would publish it")
            continue
        try:
            data = full.read_bytes()
        except OSError as exc:
            warnings.append(f"{path}: unreadable, not scanned ({exc.strerror})")
            continue
        if staged.get(path) != data:
            label = f"{path} (untracked)" if path in untracked else f"{path} (unstaged edit)"
            scan_blob(label, data, path, findings, warnings)
    return findings, warnings


def scan_paths(paths: list[str]) -> tuple[list[str], list[str]]:
    findings: list[str] = []
    warnings: list[str] = []
    for raw in paths:
        p = Path(raw)
        # Name rules apply below the folder you asked for, so scanning C:/secrets/outputs is fine.
        if p.is_dir():
            candidates = [(q, q.relative_to(p).as_posix()) for q in sorted(p.rglob("*")) if q.is_file()]
        else:
            candidates = [(p, p.name)]
        for f, name in candidates:
            rel = f.as_posix()
            if is_forbidden(name) and f.resolve() != SELF:
                findings.append(f"{rel}: forbidden file type (credentials/keys must not be tracked)")
                continue
            try:
                data = f.read_bytes()
            except OSError as exc:
                warnings.append(f"{rel}: unreadable, not scanned ({exc.strerror})")
                continue
            scan_blob(rel, data, name, findings, warnings)
    return findings, warnings


HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)")


def scan_history() -> tuple[list[str], list[str]]:
    """Every line ever added, in every commit on every branch, labelled commit:path:line."""
    findings: list[str] = []
    root = _repo_root()
    for name in sorted(set(_paths(_git_bytes("log", "--all", "--name-only", "-z", "--pretty=format:", cwd=root)))):
        if is_forbidden(name):
            findings.append(f"history: {name}: forbidden file was committed at some point")
    patch = _git("log", "--all", "-p", "--no-color", "--no-ext-diff", "--no-textconv",
                 "--pretty=format:commit %H", cwd=root)
    commit = path = ""
    lineno = 0
    in_header = False
    for line in patch.splitlines():
        if line.startswith("commit "):  # diff lines start with + - space or a header word, never this
            commit, in_header = line[7:15], False
        elif line.startswith("diff --git "):
            in_header = True
        elif in_header and line.startswith("+++ "):
            # git appends a TAB to "+++ b/my db.ini" when the path has a space; drop it first.
            target = line[4:].rstrip("\t").strip('"')
            path = target[2:] if target[:2] == "b/" else target
        elif line.startswith("@@"):
            in_header = False
            hunk = HUNK.match(line)
            lineno = int(hunk.group(1)) if hunk else 0
        elif not in_header and line.startswith("+"):
            findings.extend(scan_line(f"history {commit}:{path}", lineno, line[1:], path))
            lineno += 1
        elif not in_header and line.startswith(" "):
            lineno += 1
    return findings, []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="files or folders to scan instead of the git index")
    parser.add_argument("--history", action="store_true", help="scan every commit in the repository")
    args = parser.parse_args()
    # A Windows console or pipe may be cp1252; a path it cannot encode must not crash the report.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    if args.history:
        (findings, warnings), scope = scan_history(), "entire git history"
    elif args.paths:
        (findings, warnings), scope = scan_paths(args.paths), ", ".join(args.paths)
    else:
        (findings, warnings), scope = scan_repository(), "staged, unstaged and untracked-not-ignored files"

    for item in warnings:
        print(f"WARNING: {item}")
    if findings:
        print(f"SECRET SCAN FAILED ({scope}): {len(findings)} finding(s)")
        for item in findings:
            print("  -", item)
        return 1
    print(f"Secret scan clean ({scope}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
