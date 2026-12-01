"""Fetch pinned model files listed in configs/models/*.toml into models/<model_id>/.

* Only files at the pinned ``revision`` are fetched (HF ``resolve/<rev>`` or GitHub raw).
* Only ONNX / YAML / traineddata files are allowed (no pickle formats).
* SHA-256 and size are written to ``configs/models.lock.json``; on later runs the files are
  re-verified against the lock and a mismatch is an error (supply-chain check).

Usage:
    uv run python scripts/fetch_models.py ppocr.v5.mobile_det ppocr.v5.korean_mobile_rec
    uv run python scripts/fetch_models.py --verify            # verify everything in the lock
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
LOCK = ROOT / "configs" / "models.lock.json"
ALLOWED_SUFFIXES = {".onnx", ".yml", ".yaml", ".traineddata", ".json", ".txt"}
MAX_BYTES = 200 * 1024 * 1024  # larger models need explicit approval (CLAUDE.md rule 5)


def _records() -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for f in sorted((ROOT / "configs" / "models").glob("*.toml")):
        with f.open("rb") as fh:
            rec = tomllib.load(fh)
        out[str(rec["model_id"])] = rec
    return out


def _url(repo: str, revision: str, file: str) -> str:
    if repo.startswith("tesseract-ocr/"):
        return f"https://raw.githubusercontent.com/{repo}/{revision}/{file}"
    return f"https://huggingface.co/{repo}/resolve/{revision}/{file}"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_lock() -> dict[str, dict[str, dict[str, object]]]:
    if LOCK.is_file():
        data: dict[str, dict[str, dict[str, object]]] = json.loads(
            LOCK.read_text(encoding="utf-8"))["models"]
        return data
    return {}


def _save_lock(lock: dict[str, dict[str, dict[str, object]]]) -> None:
    payload = {"_comment": "SHA-256 of fetched model files (scripts/fetch_models.py). "
                           "Weights live in models/ (git-ignored).",
               "models": dict(sorted(lock.items()))}
    LOCK.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fetch(model_id: str, rec: dict[str, object], lock: dict[str, dict[str, dict[str, object]]]
          ) -> int:
    repo, rev = str(rec["source_repo"]), str(rec["revision"])
    files = [str(x) for x in rec.get("files", [])]  # type: ignore[attr-defined]
    entry = lock.setdefault(model_id, {})
    bad = 0
    for file in files:
        if Path(file).suffix not in ALLOWED_SUFFIXES:
            print(f"REFUSE  {model_id}/{file}: suffix not allowed")
            bad += 1
            continue
        dest = MODELS_DIR / model_id / file
        known = entry.get(file)
        if dest.is_file():
            digest = _sha256(dest)
            if known and known["sha256"] != digest:
                print(f"BADHASH {model_id}/{file}: differs from lock")
                bad += 1
            else:
                print(f"ok      {model_id}/{file}")
                entry[file] = {"sha256": digest, "bytes": dest.stat().st_size,
                               "revision": rev, "url": _url(repo, rev, file)}
            continue
        url = _url(repo, rev, file)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - https only
            data = r.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            print(f"SKIP    {model_id}/{file}: exceeds {MAX_BYTES} bytes")
            bad += 1
            continue
        digest = hashlib.sha256(data).hexdigest()
        if known and known["sha256"] != digest:
            print(f"BADHASH {model_id}/{file}: download differs from lock")
            bad += 1
            continue
        dest.write_bytes(data)
        entry[file] = {"sha256": digest, "bytes": len(data), "revision": rev, "url": url}
        print(f"fetched {model_id}/{file} ({len(data):,} bytes)")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_ids", nargs="*")
    ap.add_argument("--verify", action="store_true", help="verify files listed in the lock")
    args = ap.parse_args()
    lock = _load_lock()
    if args.verify:
        bad = 0
        for mid, files in lock.items():
            for file, meta in files.items():
                p = MODELS_DIR / mid / file
                ok = p.is_file() and _sha256(p) == meta["sha256"]
                bad += 0 if ok else 1
                print(f"{'ok     ' if ok else 'MISSING/BAD'} {mid}/{file}")
        return 1 if bad else 0
    recs = _records()
    bad = 0
    for mid in args.model_ids:
        if mid not in recs:
            print(f"unknown model id {mid}")
            bad += 1
            continue
        bad += fetch(mid, recs[mid], lock)
    _save_lock(lock)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
