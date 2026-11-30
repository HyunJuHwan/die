"""Fetch pinned assets (configs/assets.lock.json) into data/assets/ and verify SHA-256.

Usage: uv run python scripts/fetch_assets.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 50 * 1024 * 1024


def main() -> int:
    lock = json.loads((ROOT / "configs" / "assets.lock.json").read_text(encoding="utf-8"))
    bad = 0
    for a in lock["assets"]:
        dest = ROOT / "data" / "assets" / a["path"]
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == a["sha256"]:
            print(f"ok      {a['path']}")
            continue
        if a["bytes"] > MAX_BYTES:
            print(f"SKIP    {a['path']}: exceeds {MAX_BYTES} bytes, fetch manually")
            bad += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not a["url"].startswith("https://"):
            raise ValueError("only https URLs are allowed")
        with urllib.request.urlopen(a["url"], timeout=60) as r:  # noqa: S310 - https only
            data = r.read(MAX_BYTES + 1)
        if hashlib.sha256(data).hexdigest() != a["sha256"]:
            print(f"BADHASH {a['path']}")
            bad += 1
            continue
        dest.write_bytes(data)
        print(f"fetched {a['path']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
