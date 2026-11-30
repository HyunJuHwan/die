"""UDR JSON-Schema compatibility check (used by tests and the regression gate).

Breaking (requires MAJOR bump):
  * a property removed from a definition
  * a property newly required
  * a property's type/ref changed
  * an enum value removed
  * a definition removed
Additive (requires at least MINOR bump): new definitions, new optional properties, new
enum values.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"


@dataclass
class CompatReport:
    breaking: list[str] = field(default_factory=list)
    additive: list[str] = field(default_factory=list)

    @property
    def identical(self) -> bool:
        return not self.breaking and not self.additive


def _defs(schema: dict[str, Any]) -> dict[str, dict[str, Any]]:
    defs = dict(schema.get("$defs", {}))
    root = {k: v for k, v in schema.items() if k != "$defs"}
    defs["<root>"] = root
    return defs


def _type_sig(prop: dict[str, Any]) -> str:
    keep = {k: prop[k] for k in ("type", "$ref", "anyOf", "items", "allOf") if k in prop}
    return json.dumps(keep, sort_keys=True)


def compare(old: dict[str, Any], new: dict[str, Any]) -> CompatReport:
    rep = CompatReport()
    od, nd = _defs(old), _defs(new)
    for name, o in od.items():
        if name not in nd:
            rep.breaking.append(f"definition removed: {name}")
            continue
        n = nd[name]
        if "enum" in o:
            removed = set(o["enum"]) - set(n.get("enum", []))
            added = set(n.get("enum", [])) - set(o["enum"])
            if removed:
                rep.breaking.append(f"{name}: enum values removed {sorted(removed)}")
            if added:
                rep.additive.append(f"{name}: enum values added {sorted(added)}")
        op, np_ = o.get("properties", {}), n.get("properties", {})
        for p in op:
            if p not in np_:
                rep.breaking.append(f"{name}.{p}: removed")
            elif _type_sig(op[p]) != _type_sig(np_[p]):
                rep.breaking.append(f"{name}.{p}: type changed")
        for p in np_:
            if p not in op:
                rep.additive.append(f"{name}.{p}: added")
        newly_required = set(n.get("required", [])) - set(o.get("required", []))
        for p in sorted(newly_required):
            if p in op or p in np_:
                rep.breaking.append(f"{name}.{p}: now required")
    for name in nd:
        if name not in od:
            rep.additive.append(f"definition added: {name}")
    return rep


def parse_version(v: str) -> tuple[int, int, int]:
    a, b, c = v.split(".")
    return int(a), int(b), int(c)


def check_version_policy(old_version: str, new_version: str, rep: CompatReport) -> list[str]:
    """Return policy violations (empty = OK)."""
    ov, nv = parse_version(old_version), parse_version(new_version)
    problems = []
    if rep.breaking and nv[0] <= ov[0] and not (ov[0] == 0 and nv[1] > ov[1]):
        # 0.x: a MINOR bump is allowed to break (semver initial-development rule).
        problems.append(f"breaking changes require a MAJOR bump: {rep.breaking}")
    if rep.additive and nv <= ov:
        problems.append(f"additive changes require a version bump: {rep.additive[:5]}")
    return problems


def load_snapshot(version: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (SNAPSHOT_DIR / f"udr-{version}.schema.json").read_text(encoding="utf-8"))
    return data


def snapshot_versions() -> list[str]:
    vs = [p.name[len("udr-"):-len(".schema.json")] for p in SNAPSHOT_DIR.glob("udr-*.schema.json")]
    return sorted(vs, key=parse_version)
