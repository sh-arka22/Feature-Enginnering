"""Entry point: profile a PostgreSQL database read-only.

    python scripts/profile_db.py --env-file .env
    python scripts/profile_db.py --env-file .env --schemas sales,crm --redact

Writes outputs/profile_<db>_<timestamp>/profile.md and profile.json (gitignored). While it
runs, profile.partial.jsonl in the same folder grows by one line per finished table, so a crash
still leaves what was measured.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fe.profile_db import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
