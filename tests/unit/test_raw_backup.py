"""scripts/raw_backup.py: hash manifest, verified copy, and refusal of unsafe destinations
(D8: raw predictions contain document text; they must never land in the repository or in a
synced folder). Uses temporary directories and fake OneDrive paths only."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("raw_backup", ROOT / "scripts" / "raw_backup.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["raw_backup"] = mod
    spec.loader.exec_module(mod)
    return mod


rb = _load()


def _tree(root: Path) -> None:
    (root / "run1").mkdir(parents=True)
    (root / "run1" / "pages.jsonl").write_text('{"t": "x"}\n', encoding="utf-8")
    (root / "a.log").write_bytes(b"\x00\x01")


@pytest.fixture
def no_onedrive_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(var, raising=False)


def test_manifest_backup_verify_roundtrip(tmp_path: Path, no_onedrive_env: None) -> None:
    src, dst = tmp_path / "raw", tmp_path / "backup"
    _tree(src)
    man = rb.build_manifest(src)
    assert man["files"] == 2
    assert [e["path"] for e in man["entries"]] == ["a.log", "run1/pages.jsonl"]
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    assert rb.main(["backup", "--manifest", str(mp), "--root", str(src), "--dest", str(dst)]) == 0
    assert rb.verify(man, dst)["ok"] == ["a.log", "run1/pages.jsonl"]


def test_verify_detects_changed_missing_extra(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    _tree(src)
    man = rb.build_manifest(src)
    (src / "a.log").write_bytes(b"\x00\x02")  # same size, different content
    (src / "run1" / "pages.jsonl").unlink()
    (src / "new.txt").write_text("n", encoding="utf-8")
    res = rb.verify(man, src)
    assert res["changed"] == ["a.log"]
    assert res["missing"] == ["run1/pages.jsonl"]
    assert res["extra"] == ["new.txt"]


@pytest.mark.parametrize("var", ["OneDrive", "OneDriveConsumer", "OneDriveCommercial"])
def test_backup_refuses_synced_folder_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               var: str) -> None:
    for v in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(v, raising=False)
    fake_sync = tmp_path / "SyncedRoot"  # name without "onedrive": only the env var marks it
    monkeypatch.setenv(var, str(fake_sync))
    src = tmp_path / "raw"
    _tree(src)
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(rb.build_manifest(src)), encoding="utf-8")
    dest = fake_sync / "backup"
    assert rb.main(["backup", "--manifest", str(mp), "--root", str(src),
                    "--dest", str(dest)]) == 2
    assert not dest.exists()  # nothing was copied


def test_backup_refuses_path_named_onedrive(tmp_path: Path, no_onedrive_env: None) -> None:
    assert rb._forbidden_dest(tmp_path / "OneDrive - Company" / "x") is not None


def test_backup_refuses_destination_inside_repo(no_onedrive_env: None) -> None:
    assert rb._forbidden_dest(ROOT / "evaluation" / "x") == "destination is inside the repository"


def test_backup_accepts_plain_local_dir(tmp_path: Path, no_onedrive_env: None) -> None:
    assert rb._forbidden_dest(tmp_path / "DIE-backup") is None
