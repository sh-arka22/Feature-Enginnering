"""Secret scanner: refuse to let credentials reach this public repository.

Usage
-----
    python scripts/check_secrets.py              # scan tracked + staged files (run before every push)
    python scripts/check_secrets.py --history    # scan every commit ever made (final verification)
    python scripts/check_secrets.py PATH [...]   # scan arbitrary files/folders (e.g. outputs/)

Exit status is 0 when clean and 1 when anything suspicious is found, so it can
gate a push or a CI job. A line can be exempted deliberately by appending the
marker ``secrets-scan: allow``.

Intuition: secrets leak in two shapes, a *file* that should never be tracked
(``.env``, ``pgpass.conf``, private keys) or a *value* pasted into code
(``password = "hunter2"``, ``postgresql://user:pass@host``). [secrets-scan: allow] We look for both,
and we whitelist obvious placeholders so the scanner stays quiet on docs.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ALLOW_MARKER = "secrets-scan: allow"

FORBIDDEN_NAMES = re.compile(
    r"(^|/)(\.env(\..+)?|\.pgpass|pgpass\.conf|id_rsa[^/]*|id_ed25519[^/]*|[^/]+\.pem|[^/]+\.key)$"
)
ALLOWED_NAMES = re.compile(r"(^|/)\.env\.example$")

# A "key = value" assignment where the key smells secret.
ASSIGNMENT = re.compile(
    r"(?i)\b(pg_?password|password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)"
    r"\b\s*[:=]\s*['\"]?(?P<value>[^\s'\"#,;)]{3,})"
)
URL_WITH_PASSWORD = re.compile(
    r"(?i)\b(postgres(?:ql)?|mysql|mssql|redis|mongodb)(\+\w+)?://[^:/\s@]+:(?P<value>[^@\s]+)@"
)
HARD_PATTERNS = {
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
}
PLACEHOLDER = re.compile(
    r"(?i)^(change_?me|your_[a-z0-9_]*|<[^>]*>|\$\{?[a-z0-9_]+\}?|x{3,}|\*{3,}|\.{3}|none|null|"
    r"redacted|placeholder|example|password|pass|pw|secret|dummy|test|str|bool|int|optional\[str\])$"
)
CODE_LIKE = re.compile(r"(environ|getenv|\(|\[|\{|\bself\.|\bargs\.|\bcfg\.|\bsettings\.)")


def _looks_real(value: str) -> bool:
    value = value.strip().strip("'\"")
    return bool(value) and not PLACEHOLDER.match(value) and not CODE_LIKE.search(value)


def scan_text(label: str, text: str) -> list[str]:
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if ALLOW_MARKER in line:
            continue
        for name, pattern in HARD_PATTERNS.items():
            if pattern.search(line):
                findings.append(f"{label}:{lineno}: {name}")
        for pattern, kind in ((ASSIGNMENT, "secret-looking assignment"), (URL_WITH_PASSWORD, "URL with password")):
            for match in pattern.finditer(line):
                if _looks_real(match.group("value")):
                    findings.append(f"{label}:{lineno}: {kind}")
    return findings


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def tracked_and_staged() -> list[str]:
    files = set(_git("ls-files").splitlines())
    files |= set(_git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines())
    return sorted(f for f in files if f)


def scan_paths(paths: list[str]) -> list[str]:
    findings: list[str] = []
    for raw in paths:
        p = Path(raw)
        candidates = [q for q in p.rglob("*") if q.is_file()] if p.is_dir() else [p]
        for f in candidates:
            rel = f.as_posix()
            if FORBIDDEN_NAMES.search(rel) and not ALLOWED_NAMES.search(rel):
                findings.append(f"{rel}: forbidden file type (credentials/keys must not be tracked)")
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue  # binary or unreadable: nothing textual to leak
            findings.extend(scan_text(rel, text))
    return findings


def scan_history() -> list[str]:
    findings: list[str] = []
    for name in _git("log", "--all", "--name-only", "--pretty=format:").splitlines():
        if name and FORBIDDEN_NAMES.search(name) and not ALLOWED_NAMES.search(name):
            findings.append(f"history: {name}: forbidden file was committed at some point")
    added = "\n".join(
        line[1:] for line in _git("log", "--all", "-p", "--no-color").splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    findings.extend(scan_text("history", added))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="files or folders to scan instead of the git index")
    parser.add_argument("--history", action="store_true", help="scan every commit in the repository")
    args = parser.parse_args()

    if args.history:
        findings, scope = scan_history(), "entire git history"
    elif args.paths:
        findings, scope = scan_paths(args.paths), ", ".join(args.paths)
    else:
        findings, scope = scan_paths(tracked_and_staged()), "tracked + staged files"

    if findings:
        print(f"SECRET SCAN FAILED ({scope}): {len(findings)} finding(s)")
        for item in findings:
            print("  -", item)
        return 1
    print(f"Secret scan clean ({scope}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
