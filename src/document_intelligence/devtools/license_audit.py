"""Scan installed Python distributions for license metadata and flag risky licenses.

Metadata is only a hint (it may be missing or wrong); the authoritative check is the
LICENSE file, recorded in docs/LICENSE_INVENTORY.md. Exit code 1 if anything is flagged
or unknown, so it can be used as a CI gate.

Usage: docintel license audit [--allow-unknown]  (or scripts/license_audit.py)
"""

from __future__ import annotations

import argparse
import re
import sys
from importlib import metadata
from typing import Any

RISKY = re.compile(
    r"\b(A?GPL|LGPL|SSPL|Affero|General Public|Non[- ]?Commercial|\bNC\b|CC[- ]BY[- ]NC|"
    r"Research[- ]Only|Commons Clause|BUSL|Business Source)",
    re.IGNORECASE,
)
# Known-acceptable exceptions with a recorded justification.
EXCEPTIONS: dict[str, str] = {}


def license_of(dist: metadata.Distribution) -> str:
    md: Any = dist.metadata
    expr = md.get("License-Expression")
    if expr:
        return str(expr).strip()
    classifiers = [c.split("::")[-1].strip() for c in md.get_all("Classifier") or []
                   if c.startswith("License ::")]
    if classifiers:
        return "; ".join(classifiers)
    lic = (md.get("License") or "").strip()
    return lic.splitlines()[0][:80] if lic else "UNKNOWN"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="docintel license audit")
    ap.add_argument("--allow-unknown", action="store_true")
    args = ap.parse_args(argv)

    rows: list[tuple[str, str, str, str]] = []
    for dist in sorted(metadata.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        name = dist.metadata["Name"] or "?"
        lic = license_of(dist)
        if name in EXCEPTIONS:
            status = "EXCEPTION"
        elif lic == "UNKNOWN":
            status = "UNKNOWN"
        elif RISKY.search(lic):
            status = "FLAG"
        else:
            status = "ok"
        rows.append((name, dist.version, lic, status))

    w = max(len(r[0]) for r in rows)
    for name, ver, lic, status in rows:
        print(f"{status:9} {name:<{w}} {ver:<12} {lic}")

    flagged = [r for r in rows if r[3] == "FLAG"]
    unknown = [r for r in rows if r[3] == "UNKNOWN"]
    print(f"\n{len(rows)} distributions, {len(flagged)} flagged, {len(unknown)} unknown")
    if flagged or (unknown and not args.allow_unknown):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
