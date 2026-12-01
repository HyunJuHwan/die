"""Fetch a deterministic, category-stratified subset of KDoc-OCRBench-V2 PDFs.

    uv run python scripts/fetch_kdoc_subset.py --per-category 12

* Revision pinned (evaluation/datasets/kdoc_ocrbench_v2/manifest.json).
* Only PDFs that have verified ``text_present`` tests are eligible.
* Order within a category = sha256(filename) (stable pseudo-random, no hand picking).
* Writes data/datasets/kdoc_ocrbench_v2/pdfs/ and records name, sha256, license and
  attribution in data/datasets/kdoc_ocrbench_v2/subset.json (the dataset itself stays out of git;
  the hashes are copied into the manifest).

License: annotations CC BY 4.0 (c) ONTHEIT; PDFs are KOGL Type 1 or "no restriction"
public-sector documents (per-file in licenses.csv). Evaluation only, never training.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=12)
    args = ap.parse_args()
    manifest = json.loads((ROOT / "evaluation" / "datasets" / "kdoc_ocrbench_v2" /
                           "manifest.json").read_text(encoding="utf-8"))
    rev = manifest["source_revision"]
    tested: dict[str, int] = defaultdict(int)
    with (DS / "text_present.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            t = json.loads(line)
            if t.get("checked") == "verified":
                tested[t["pdf"]] += 1
    cats: dict[str, list[str]] = defaultdict(list)
    with (DS / "categories.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            if c["pdf"] in tested:
                cats[c["category"]].append(c["pdf"])
    lic: dict[str, dict[str, str]] = {}
    with (DS / "licenses.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lic[row["filename"]] = row
    (DS / "pdfs").mkdir(parents=True, exist_ok=True)
    chosen = []
    for cat in sorted(cats):
        names = sorted(cats[cat], key=lambda n: hashlib.sha256(n.encode("utf-8")).hexdigest())
        for name in names[: args.per_category]:
            dest = DS / "pdfs" / name
            if not dest.is_file():
                url = (f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/pdfs/"
                       + urllib.parse.quote(name))
                with urllib.request.urlopen(url, timeout=120) as r:
                    data = r.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    print(f"skip (too large): {cat}")
                    continue
                dest.write_bytes(data)
            sha = hashlib.sha256(dest.read_bytes()).hexdigest()
            row = lic.get(name, {})
            chosen.append({"pdf": name, "category": cat, "sha256": sha,
                           "bytes": dest.stat().st_size, "tests": tested[name],
                           "license": row.get("license"), "source_url": row.get("source_url"),
                           "attribution": row.get("attribution")})
    (DS / "subset.json").write_text(json.dumps({"revision": rev, "items": chosen},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pdfs": len(chosen), "tests": sum(c["tests"] for c in chosen),
                      "bytes": sum(c["bytes"] for c in chosen)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
