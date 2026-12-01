"""Stage A independent review (round 1).

Items: C2: raw backup paths.

Reproduction tests written before the fixes (they failed on the reviewed code).
Temporary directories, fake systems and monkeypatched module paths only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _rb() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("raw_backup_r1",
                                                  ROOT / "scripts" / "raw_backup.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["raw_backup_r1"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("bad", ["../escaped.txt", "a/../../escaped.txt", "/abs/escaped.txt",
                                 "C:/escaped.txt", "a\\..\\..\\escaped.txt"])
def test_c2_backup_rejects_paths_outside_destination(tmp_path: Path, bad: str,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    for v in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(v, raising=False)
    rb = _rb()
    src = tmp_path / "raw"
    (src / "a").mkdir(parents=True)
    (tmp_path / "escaped.txt").write_text("x", encoding="utf-8")
    dest = tmp_path / "bk" / "d"
    man = {"entries": [{"path": bad, "bytes": 1, "sha256": "0" * 64}]}
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    rc = rb.main(["backup", "--manifest", str(mp), "--root", str(src), "--dest", str(dest)])
    assert rc == 2
    assert not (tmp_path / "bk" / "escaped.txt").exists()
    with pytest.raises(ValueError):
        rb.verify(man, dest)
