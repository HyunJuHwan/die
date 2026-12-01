"""EXP-002 step 1: review of automatically classified detection misses (before any tuning).

For a line-GT dataset (DocLayNet: PDF text cells merged into rectangles, not human-verified)
every GT line that no prediction matches at IoU 0.5 is put into one *mechanical* category from
geometry and text only:

=========================  ===============================================================
``inside_larger_pred``     a prediction covers >= 60 % of the GT box and the GT text occurs in
                           that prediction's text -> detected, but as part of a longer line
                           (GT granularity, not a miss)
``split_across_preds``     >= 2 predictions together cover >= 60 % of the GT box -> detected
                           as several pieces (merge rule / leader dots), text may be complete
``partial_overlap``        some prediction overlaps the GT box (IoU 0.1–0.5) -> box geometry
                           disagreement (tight GT vs unclipped prediction, short words)
``dotted_or_symbol``       GT text is mostly dots / symbols / single characters
``no_prediction``          nothing overlaps the GT box -> a real miss candidate
=========================  ===============================================================

A stratified sample (by GT box height) is printed for review and written, with page crops, to a
git-ignored review sheet so the owner can judge it. This module never decides "model error"
for a GT artefact; the categories are a triage, labelled as automatic.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.metrics.ocr import (
    GTLineBox,
    PredLineBox,
    _iou,
    match,
    norm_text,
)
from document_intelligence.evaluation.ocr_data import load_samples, sample_image_path

DOTS = re.compile(r"^[\s.·•…_\-–—=*:|]*$")


def _box(q: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in q]
    ys = [p[1] for p in q]
    return min(xs), min(ys), max(xs), max(ys)


def _cover(g: tuple[float, float, float, float], p: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(g[2], p[2]) - max(g[0], p[0]))
    iy = max(0.0, min(g[3], p[3]) - max(g[1], p[1]))
    area = max(1e-9, (g[2] - g[0]) * (g[3] - g[1]))
    return ix * iy / area


def categorize(gt: GTLineBox, preds: list[PredLineBox]) -> tuple[str, dict[str, Any]]:
    t = norm_text(gt.text)
    gb = _box(gt.quad)
    covers = [(_cover(gb, _box(p.quad)), p) for p in preds]
    covers = [c for c in covers if c[0] > 0.05]
    info = {"gt_h": gb[3] - gb[1], "gt_w": gb[2] - gb[0], "gt_len": len(t),
            "overlapping_preds": len(covers)}
    if DOTS.match(t) or len(t.replace(" ", "")) <= 1:
        return "dotted_or_symbol", info
    big = [p for c, p in covers if c >= 0.6]
    if any(t.replace(" ", "") in norm_text(p.text).replace(" ", "") for p in big):
        return "inside_larger_pred", info
    if len(covers) >= 2 and sum(c for c, _ in covers) >= 0.6:
        return "split_across_preds", info
    ious = [_iou(gt, p) for p in preds]
    if ious and max(ious) >= 0.1:
        info["best_iou"] = round(max(ious), 3)
        return "partial_overlap", info
    if covers:
        return "partial_overlap", info
    return "no_prediction", info


def review_missed(run_dir: Path, system: str, dataset: str = "doclaynet_en",
                  sample: int = 40, sheet_dir: Path | None = None) -> dict[str, Any]:
    rows = [json.loads(x) for x in (run_dir / "pages.jsonl").read_text(encoding="utf-8")
            .splitlines() if x.strip()]
    rows = [r for r in rows if r["system"] == system and r["dataset"] == dataset]
    samples = {s.id: s for s in load_samples(dataset)}
    cats: Counter[str] = Counter()
    by_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        s = samples[r["id"]]
        gt = [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True))
              for g in (s.gt_lines or []) if not g.get("ignore") and norm_text(g["text"])]
        pred = [PredLineBox(p["quad"], p["text"]) for p in r["pred"]]
        matched = {i for i, _, _ in match(gt, pred, 0.5)}
        for i, g in enumerate(gt):
            if i in matched:
                continue
            c, info = categorize(g, pred)
            cats[c] += 1
            band = ("<20px" if info["gt_h"] < 20 else "20-40px" if info["gt_h"] < 40
                    else ">=40px")
            by_h[band].append({"page": r["id"], "line": i, "category": c, "gt": g.text,
                               "quad": g.quad, **info})
    picked: list[dict[str, Any]] = []
    bands = sorted(by_h)
    for k in range(sample):
        band = bands[k % len(bands)] if bands else None
        if band and by_h[band]:
            lst = by_h[band]
            picked.append(lst[(k * 7919) % len(lst)])
    if sheet_dir is not None:
        _write_sheet(sheet_dir, dataset, picked, samples)
    total = sum(cats.values())
    return {"dataset": dataset, "system": system, "missed_lines": total,
            "categories": dict(cats.most_common()),
            "category_share": {k: v / total for k, v in cats.items()} if total else {},
            "by_height_band": {b: len(v) for b, v in sorted(by_h.items())},
            "sample": [{k: v for k, v in x.items() if k != "quad"} for x in picked]}


def _write_sheet(out: Path, dataset: str, picked: list[dict[str, Any]],
                 samples: dict[str, Any]) -> None:
    """Local, git-ignored review sheet: page crops around each sampled GT line."""
    from PIL import Image, ImageDraw

    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for n, x in enumerate(picked):
        s = samples[x["page"]]
        with Image.open(sample_image_path(s)) as im:
            x0, y0, x1, y1 = _box(x["quad"])
            pad = 40
            crop = im.convert("RGB").crop((max(0, x0 - pad), max(0, y0 - pad),
                                           x1 + pad, y1 + pad))
            d = ImageDraw.Draw(crop)
            d.rectangle((x0 - max(0, x0 - pad), y0 - max(0, y0 - pad),
                         x1 - max(0, x0 - pad), y1 - max(0, y0 - pad)), outline=(255, 0, 0))
            crop.save(out / f"{n:02d}.png")
        lines.append(f"{n:02d}\t{x['page']}\t{x['category']}\t{x['gt_h']:.0f}px\t"
                     f"{x['gt']!r}\thuman_label=")
    (out / f"review_{dataset}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
