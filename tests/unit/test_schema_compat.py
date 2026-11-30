"""Schema compatibility gate: current UDR schema must equal the snapshot of its version, and
each version must follow the version policy relative to the previous one."""

import copy
import itertools
import json

from document_intelligence.schemas import SCHEMA_VERSION, Document
from document_intelligence.schemas.compat import (
    check_version_policy,
    compare,
    load_snapshot,
    snapshot_versions,
)


def _current() -> dict[str, object]:
    return json.loads(json.dumps(Document.model_json_schema(), sort_keys=True))


def test_current_schema_matches_its_snapshot() -> None:
    snap = load_snapshot(SCHEMA_VERSION)
    rep = compare(snap, _current())
    assert rep.identical, (
        f"UDR schema changed without updating snapshot udr-{SCHEMA_VERSION}.schema.json. "
        f"Bump SCHEMA_VERSION and add a new snapshot. breaking={rep.breaking} "
        f"additive={rep.additive}"
    )


def test_version_history_follows_policy() -> None:
    vs = snapshot_versions()
    assert vs[-1] == SCHEMA_VERSION
    for old, new in itertools.pairwise(vs):
        rep = compare(load_snapshot(old), load_snapshot(new))
        assert check_version_policy(old, new, rep) == [], (old, new)


def test_compare_detects_breaking_changes() -> None:
    old = load_snapshot(SCHEMA_VERSION)
    new = copy.deepcopy(old)
    del new["$defs"]["Region"]["properties"]["bbox"]
    new["$defs"]["Page"]["required"].append("text_source")
    new["$defs"]["RegionType"]["enum"].remove("stamp")
    rep = compare(old, new)
    assert any("Region.bbox: removed" in b for b in rep.breaking)
    assert any("Page.text_source: now required" in b for b in rep.breaking)
    assert any("enum values removed" in b for b in rep.breaking)
    assert check_version_policy("1.0.0", "1.1.0", rep)  # violates policy
    assert not check_version_policy("1.0.0", "2.0.0", rep)
