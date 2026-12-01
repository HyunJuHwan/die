"""Fetch deterministic subsets of KDoc-OCRBench-V2 PDFs.

    uv run python scripts/fetch_kdoc_subset.py --per-category 12          # v0.1 legacy subset
    uv run python scripts/fetch_kdoc_subset.py --pool v02                 # v0.2 pool (D1)

* Revision pinned (evaluation/datasets/kdoc_ocrbench_v2/manifest.json).
* Only PDFs that have verified ``text_present`` tests are eligible.
* No hand picking: order = sha256 of a salted name (stable pseudo-random).

Legacy subset (v0.1): 12 per category, order within a category = sha256(filename); written to
``data/datasets/kdoc_ocrbench_v2/subset.json``.

v0.2 pool (owner decision D1, 2026-12-01; tuning + evaluation of the OCR pipeline only):

* Document groups = normalised ``source_url`` (licenses.csv; trailing ``#``/``/`` stripped,
  lower-cased). Every group that contains a legacy-subset PDF is excluded entirely, so no
  source document of the legacy 48 pages can enter a v0.2 role (leakage rule).
* One page per group (the one with the smallest ``sha256("v02-page:" + filename)``): more
  independent groups instead of more pages of the same document.
* Category of a group = category of its chosen page. Within a category groups are taken in
  ``sha256("v02-group:" + group)`` order up to ``V02_QUOTA`` (Notices has only 30 groups).
* Size guards: a single PDF > 20 MiB is skipped (recorded), the run aborts before the total
  passes ``--max-total-mb`` (budget, D3).
* Writes ``data/datasets/kdoc_ocrbench_v2/pool_v02.json``. Splitting the pool into
  Tuning / Calibration / Validation / Final Blind Test happens later, by document group and
  after the near-duplicate check (``evaluation/ocr_profiles.py``).

License: annotations CC BY 4.0 (c) ONTHEIT; PDFs are KOGL Type 1 or "no restriction"
public-sector documents (per-file in licenses.csv). No training, no redistribution.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data" / "datasets" / "kdoc_ocrbench_v2"
REPO = "ONTHEIT/KDoc-OCRBench-V2"
MAX_BYTES = 20 * 1024 * 1024
V02_QUOTA = {"Statistics": 50, "Reports": 50, "Manuals": 50, "Notices": 30}


from document_intelligence.evaluation.ocr_data import (  # noqa: E402 - one normaliser
    normalize_source_url as norm_source_url,
)


class HashMismatchError(RuntimeError):
    pass


def fetch_verified(name: str, rev: str, dest: Path, expected_sha256: str | None) -> str:
    """Download (or reuse) one PDF and verify it against the committed SHA-256 when one is
    known (review M8). Existing files are verified too; a mismatching download is never
    written. Returns "ok" (verified), "downloaded" (no expected hash yet) or "too_large"."""
    if dest.is_file():
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        if expected_sha256 and got != expected_sha256:
            raise HashMismatchError(f"existing file does not match the manifest: {dest.name}")
        return "ok" if expected_sha256 else "downloaded"
    data = _download(name, rev)
    if data is None:
        return "too_large"
    got = hashlib.sha256(data).hexdigest()
    if expected_sha256 and got != expected_sha256:
        raise HashMismatchError("downloaded bytes do not match the manifest SHA-256")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return "ok" if expected_sha256 else "downloaded"


def expected_hashes() -> dict[str, str]:
    """name -> SHA-256 from the committed manifests (legacy entries by file name, the v0.2
    pool by sha256(file name))."""
    out: dict[str, str] = {}
    man = json.loads((ROOT / "evaluation" / "datasets" / "kdoc_ocrbench_v2" /
                      "manifest.json").read_text(encoding="utf-8"))
    for e in man.get("entries", []):
        out[str(e["file"]).removeprefix("pdfs/")] = e["sha256"]
    pool = ROOT / "evaluation" / "profiles" / "kdoc_pool_v02.json"
    if pool.is_file():
        by_name_hash = {e["name_sha256"]: e["sha256"]
                        for e in json.loads(pool.read_text(encoding="utf-8"))["entries"]}
        out["__by_name_sha256__"] = json.dumps(by_name_hash)
    return out


def _expected_for(name: str, exp: dict[str, str]) -> str | None:
    if name in exp:
        return exp[name]
    by = json.loads(exp.get("__by_name_sha256__", "{}"))
    return by.get(_h(name))


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _load_meta() -> tuple[dict[str, int], dict[str, str], dict[str, dict[str, str]]]:
    tested: dict[str, int] = defaultdict(int)
    with (DS / "text_present.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            t = json.loads(line)
            if t.get("checked") == "verified":
                tested[t["pdf"]] += 1
    cats: dict[str, str] = {}
    with (DS / "categories.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            cats[c["pdf"]] = c["category"]
    lic: dict[str, dict[str, str]] = {}
    with (DS / "licenses.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lic[row["filename"]] = row
    return tested, cats, lic


def select_v02_pool(tested: dict[str, int], cats: dict[str, str],
                    lic: dict[str, dict[str, str]], legacy: set[str],
                    quota: dict[str, int] | None = None) -> list[str]:
    """Deterministic v0.2 selection (pure function, unit-tested)."""
    quota = quota or V02_QUOTA
    legacy_groups = {norm_source_url(lic[p]["source_url"]) for p in legacy}
    groups: dict[str, list[str]] = defaultdict(list)
    for p in cats:
        g = norm_source_url(lic.get(p, {}).get("source_url"))
        if tested.get(p, 0) > 0 and g and g not in legacy_groups:
            groups[g].append(p)
    by_cat: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for g, pdfs in groups.items():
        page = min(pdfs, key=lambda n: _h("v02-page:" + n))
        by_cat[cats[page]].append((g, page))
    chosen: list[str] = []
    for cat in sorted(quota):
        ordered = sorted(by_cat.get(cat, []), key=lambda gp: _h("v02-group:" + gp[0]))
        chosen += [page for _, page in ordered[: quota[cat]]]
    return chosen


def _download(name: str, rev: str) -> bytes | None:
    url = (f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/pdfs/"
           + urllib.parse.quote(name))
    with urllib.request.urlopen(url, timeout=120) as r:  # fixed https host
        data: bytes = r.read(MAX_BYTES + 1)
    return None if len(data) > MAX_BYTES else data


def _item(name: str, cat: str, tested: dict[str, int], lic: dict[str, dict[str, str]],
          dest: Path) -> dict[str, object]:
    row = lic.get(name, {})
    return {"pdf": name, "category": cat, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            "bytes": dest.stat().st_size, "tests": tested[name], "license": row.get("license"),
            "source_url": row.get("source_url"),
            "group": _h("kdoc-group:" + norm_source_url(row.get("source_url")))[:16],
            "attribution": row.get("attribution")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=12)
    ap.add_argument("--pool", choices=["v02"])
    ap.add_argument("--max-total-mb", type=float, default=150.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    manifest = json.loads((ROOT / "evaluation" / "datasets" / "kdoc_ocrbench_v2" /
                           "manifest.json").read_text(encoding="utf-8"))
    rev = manifest["source_revision"]
    tested, cats, lic = _load_meta()
    (DS / "pdfs").mkdir(parents=True, exist_ok=True)
    if args.pool == "v02":
        legacy = {i["pdf"] for i in json.loads((DS / "subset.json").read_text(
            encoding="utf-8"))["items"]}
        names = select_v02_pool(tested, cats, lic, legacy)
        if args.dry_run:
            print(json.dumps({"selected": len(names), "tests": sum(tested[n] for n in names)}))
            return 0
        chosen: list[dict[str, object]] = []
        skipped = 0
        downloaded = 0
        exp = expected_hashes()
        for name in names:
            dest = DS / "pdfs" / name
            existed = dest.is_file()
            if downloaded > args.max_total_mb * 1024 * 1024:
                print("abort: total size exceeds --max-total-mb", file=sys.stderr)
                return 3
            if fetch_verified(name, rev, dest, _expected_for(name, exp)) == "too_large":
                skipped += 1
                continue
            if not existed:
                downloaded += dest.stat().st_size
            chosen.append(_item(name, cats[name], tested, lic, dest))
        (DS / "pool_v02.json").write_text(json.dumps(
            {"revision": rev, "selection": "v02 (D1): 1 page per source_url group, legacy "
             "groups excluded, quota " + json.dumps(V02_QUOTA), "items": chosen},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"pdfs": len(chosen), "skipped_too_large": skipped,
                          "downloaded_bytes": downloaded,
                          "tests": sum(int(str(c["tests"])) for c in chosen),
                          "bytes": sum(int(str(c["bytes"])) for c in chosen)}))
        return 0
    by_cat: dict[str, list[str]] = defaultdict(list)
    for p, c in cats.items():
        if p in tested:
            by_cat[c].append(p)
    legacy_items = []
    exp = expected_hashes()
    for cat in sorted(by_cat):
        for name in sorted(by_cat[cat], key=lambda n: _h(n))[: args.per_category]:
            dest = DS / "pdfs" / name
            if fetch_verified(name, rev, dest, _expected_for(name, exp)) == "too_large":
                print(f"skip (too large): {cat}")
                continue
            it = _item(name, cat, tested, lic, dest)
            it.pop("group")
            legacy_items.append(it)
    (DS / "subset.json").write_text(json.dumps({"revision": rev, "items": legacy_items},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pdfs": len(legacy_items),
                      "tests": sum(int(str(c["tests"])) for c in legacy_items),
                      "bytes": sum(int(str(c["bytes"])) for c in legacy_items)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
