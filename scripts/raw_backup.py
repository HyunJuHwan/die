"""Hash list + verified local backup of git-ignored raw benchmark results (D8, A-11).

    uv run python scripts/raw_backup.py manifest --out evaluation/reports/raw_manifests/<name>.json
    uv run python scripts/raw_backup.py backup --manifest <that json> --dest <dir outside repo>
    uv run python scripts/raw_backup.py verify --manifest <that json> --root <dir>

* ``manifest``: SHA-256 and size of every file under ``evaluation/reports/raw`` (or ``--root``),
  relative POSIX paths, sorted. The manifest is committed; the raw files are not.
* ``backup``: copies the listed files to ``--dest`` (refuses a destination inside the repo or
  inside a OneDrive folder: raw predictions contain document text), then re-hashes every copy.
* ``verify``: re-hashes a directory against a manifest (missing / changed / extra files).

Run with ``--prefix`` to restrict to a sub-tree (e.g. one new run). Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "evaluation" / "reports" / "raw"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root: Path, prefix: str | None = None) -> dict[str, object]:
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if prefix and not rel.startswith(prefix):
            continue
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    return {"root": root.relative_to(ROOT).as_posix() if root.is_relative_to(ROOT) else "<ext>",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "files": len(files), "bytes": sum(int(f["bytes"]) for f in files),  # type: ignore[call-overload]
            "entries": files}


def safe_target(base: Path, rel: str) -> Path:
    """``base / rel`` for a manifest path, refusing anything that could leave ``base``:
    absolute paths, drive letters / UNC, backslashes, ``..`` or empty components (review C2).
    The resolved target must lie under the resolved ``base``."""
    from pathlib import PurePosixPath, PureWindowsPath

    if not rel or "\\" in rel or ":" in rel or rel.startswith("/"):
        raise ValueError(f"unsafe manifest path {rel!r}")
    if PureWindowsPath(rel).drive or PureWindowsPath(rel).root:
        raise ValueError(f"unsafe manifest path {rel!r}")
    parts = PurePosixPath(rel).parts
    if any(x in ("", ".", "..") for x in parts) or rel != PurePosixPath(rel).as_posix():
        raise ValueError(f"unsafe manifest path {rel!r}")
    target = (base / Path(*parts)).resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError(f"manifest path {rel!r} resolves outside {base}")
    return target


def verify(manifest: dict[str, object], root: Path) -> dict[str, list[str]]:
    entries = manifest["entries"]
    assert isinstance(entries, list)  # noqa: S101
    want = {e["path"]: e for e in entries}
    for rel in want:  # validate every path before touching the file system
        safe_target(root, rel)
    res: dict[str, list[str]] = {"ok": [], "missing": [], "changed": [], "extra": []}
    for rel, e in want.items():
        p = safe_target(root, rel)
        if not p.is_file():
            res["missing"].append(rel)
        elif p.stat().st_size != e["bytes"] or sha256_file(p) != e["sha256"]:
            res["changed"].append(rel)
        else:
            res["ok"].append(rel)
    if root.is_dir():
        for p in root.rglob("*"):
            if p.is_file() and p.relative_to(root).as_posix() not in want:
                res["extra"].append(p.relative_to(root).as_posix())
    return res


def _forbidden_dest(dest: Path) -> str | None:
    d = dest.resolve()
    if d.is_relative_to(ROOT.resolve()):
        return "destination is inside the repository"
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        od = os.environ.get(var)
        if od and d.is_relative_to(Path(od).resolve()):
            return "destination is inside a OneDrive (synced) folder"
    if "onedrive" in str(d).lower():
        return "destination path looks like a synced folder"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--root", type=Path, default=RAW)
    m.add_argument("--prefix")
    m.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("backup")
    b.add_argument("--manifest", type=Path, required=True)
    b.add_argument("--root", type=Path, default=RAW)
    b.add_argument("--dest", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", type=Path, required=True)
    v.add_argument("--root", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "manifest":
        man = build_manifest(a.root, a.prefix)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"files": man["files"], "bytes": man["bytes"]}))
        return 0
    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    if a.cmd == "backup":
        why = _forbidden_dest(a.dest)
        if why:
            print(f"refused: {why}", file=sys.stderr)
            return 2
        try:
            pairs = [(safe_target(a.root, e["path"]), safe_target(a.dest, e["path"]))
                     for e in man["entries"]]
        except ValueError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        for src, dst in pairs:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        res = verify(man, a.dest)
    else:
        res = verify(man, a.root)
    summary = {k: len(v) for k, v in res.items()}
    print(json.dumps({"summary": summary, "missing": res["missing"][:20],
                      "changed": res["changed"][:20], "extra": res["extra"][:20]}))
    return 0 if not res["missing"] and not res["changed"] else 1


if __name__ == "__main__":
    sys.exit(main())
