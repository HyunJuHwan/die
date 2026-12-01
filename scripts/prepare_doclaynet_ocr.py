"""Extract an English OCR evaluation subset from the DocLayNet v1.2 test shard.

Runs in the benchmark-only ``.venv-ref`` (needs pyarrow, which the product envs do not
ship):

    .venv-ref\\Scripts\\python -I scripts\\prepare_doclaynet_ocr.py

Input : data/datasets/doclaynet_v12_test/test-00004-of-00006.parquet (pinned revision, see
        evaluation/datasets/doclaynet_v12_test/manifest.json; CDLA-Permissive-1.0)
Output: data/datasets/ocr_eval/doclaynet_en_raw/<page_hash[:16]>.pdf  (single-page PDF)
        data/datasets/ocr_eval/doclaynet_en_raw/<page_hash[:16]>.json (text cells, metadata)

Selection is deterministic: collections that are English by construction are scanned in
``page_hash`` order; a page is kept if it has >= 10 text cells and an English stop-word share
>= 8 % of its words (rejects the German/Japanese/Chinese collections that share the shard).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARD = ROOT / "data" / "datasets" / "doclaynet_v12_test" / "test-00004-of-00006.parquet"
OUT = ROOT / "data" / "datasets" / "ocr_eval" / "doclaynet_en_raw"
QUOTA = {"manuals": 15, "patents_euv_sensitivity": 15, "patents_ep": 10}
EN_STOP = {"the", "of", "and", "to", "in", "a", "is", "for", "on", "with", "by", "be", "as",
           "or", "that", "this", "are", "an", "at", "from", "which", "it"}
WORD = re.compile(r"[A-Za-z]+")


def english_share(texts: list[str]) -> float:
    words = [w.lower() for t in texts for w in WORD.findall(t)]
    return sum(w in EN_STOP for w in words) / len(words) if words else 0.0


def main() -> int:
    import pyarrow.parquet as pq

    f = pq.ParquetFile(SHARD)
    meta = f.read(columns=["metadata"]).column("metadata").to_pylist()
    order = sorted(range(len(meta)), key=lambda i: meta[i]["page_hash"])
    rows_per_group = [f.metadata.row_group(g).num_rows for g in range(f.num_row_groups)]
    starts = [sum(rows_per_group[:g]) for g in range(len(rows_per_group))]

    def locate(i: int) -> tuple[int, int]:
        for g in range(len(starts) - 1, -1, -1):
            if i >= starts[g]:
                return g, i - starts[g]
        raise IndexError(i)

    OUT.mkdir(parents=True, exist_ok=True)
    taken = dict.fromkeys(QUOTA, 0)
    kept = 0
    cache: dict[int, object] = {}
    for i in order:
        m = meta[i]
        col = m["collection"]
        if col not in QUOTA or taken[col] >= QUOTA[col]:
            continue
        g, k = locate(i)
        if g not in cache:
            cache.clear()
            cache[g] = f.read_row_group(g, columns=["pdf_cells", "pdf", "metadata"])
        row = cache[g].slice(k, 1).to_pylist()[0]  # type: ignore[attr-defined]
        cells = [c for group in row["pdf_cells"] for c in group if c["text"].strip()]
        if len(cells) < 10 or english_share([c["text"] for c in cells]) < 0.08:
            continue
        pid = m["page_hash"][:16]
        (OUT / f"{pid}.pdf").write_bytes(row["pdf"])
        (OUT / f"{pid}.json").write_text(json.dumps({
            "id": pid, "metadata": m,
            "cells": [{"bbox_coco_xywh": c["bbox"], "text": c["text"]} for c in cells],
        }, ensure_ascii=False), encoding="utf-8")
        taken[col] += 1
        kept += 1
        if all(taken[c] >= q for c, q in QUOTA.items()):
            break
    print(json.dumps({"kept": kept, "per_collection": taken}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
