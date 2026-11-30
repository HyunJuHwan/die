"""COCO-style detection mAP (bbox), implemented to match pycocotools' evaluation for
``iouType='bbox'``, area range 'all', ``maxDets=100``, no crowd annotations.

Parity with pycocotools is checked in tests (pycocotools is a dev-only dependency).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

Box = tuple[float, float, float, float]  # x0, y0, x1, y1

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
RECALL_THRESHOLDS = tuple(i / 100 for i in range(101))


@dataclass(frozen=True)
class GTBox:
    image_id: str
    category: str
    box: Box


@dataclass(frozen=True)
class DetBox:
    image_id: str
    category: str
    box: Box
    score: float


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class DetectionResult:
    map50: float
    map50_95: float
    per_category_ap50: dict[str, float]
    per_category_ap50_95: dict[str, float]
    precision50: float  # at score threshold 0 (all detections), micro over categories
    recall50: float
    n_gt: int
    n_det: int


def _match(dets: list[DetBox], gts: list[GTBox], t: float) -> list[bool]:
    """pycocotools evaluateImg matching for one (image, category) and IoU threshold."""
    matched = [False] * len(gts)
    out = []
    for d in dets:
        best_iou, m = min(t, 1 - 1e-10), -1
        for gi, g in enumerate(gts):
            if matched[gi]:
                continue
            v = iou(d.box, g.box)
            if v < best_iou:
                continue
            best_iou, m = v, gi
        if m >= 0:
            matched[m] = True
        out.append(m >= 0)
    return out


def _ap(scores_tp: list[tuple[float, bool]], n_gt: int) -> float:
    if n_gt == 0:
        return -1.0
    if not scores_tp:
        return 0.0
    tp = fp = 0
    rc: list[float] = []
    pr: list[float] = []
    for _, is_tp in scores_tp:  # already sorted by descending score (stable)
        tp += is_tp
        fp += not is_tp
        rc.append(tp / n_gt)
        pr.append(tp / (tp + fp))
    for i in range(len(pr) - 1, 0, -1):  # monotone non-increasing precision envelope
        if pr[i] > pr[i - 1]:
            pr[i - 1] = pr[i]
    q = []
    j = 0
    for r in RECALL_THRESHOLDS:  # searchsorted(rc, r, side='left')
        while j < len(rc) and rc[j] < r:
            j += 1
        q.append(pr[j] if j < len(rc) else 0.0)
    return sum(q) / len(q)


def evaluate_detections(gts: Sequence[GTBox], dets: Sequence[DetBox],
                        max_dets: int = 100) -> DetectionResult:
    by_gt: dict[tuple[str, str], list[GTBox]] = defaultdict(list)
    by_dt: dict[tuple[str, str], list[DetBox]] = defaultdict(list)
    for g in gts:
        by_gt[(g.image_id, g.category)].append(g)
    for d in dets:
        by_dt[(d.image_id, d.category)].append(d)
    images = sorted({g.image_id for g in gts} | {d.image_id for d in dets})
    cats = sorted({g.category for g in gts} | {d.category for d in dets})

    ap: dict[float, dict[str, float]] = {t: {} for t in IOU_THRESHOLDS}
    tp50 = fp50 = 0
    for c in cats:
        n_gt = sum(len(by_gt[(i, c)]) for i in images)
        for t in IOU_THRESHOLDS:
            pairs: list[tuple[float, bool]] = []
            for i in images:
                d_sorted = sorted(by_dt[(i, c)], key=lambda d: -d.score)[:max_dets]
                flags = _match(d_sorted, by_gt[(i, c)], t)
                pairs.extend((d.score, f) for d, f in zip(d_sorted, flags, strict=True))
                if t == 0.5:
                    tp50 += sum(flags)
                    fp50 += len(flags) - sum(flags)
            pairs.sort(key=lambda p: -p[0])  # stable (mergesort equivalent)
            ap[t][c] = _ap(pairs, n_gt)

    def mean_valid(vals: list[float]) -> float:
        v = [x for x in vals if x > -1]
        return sum(v) / len(v) if v else -1.0

    per50 = {c: ap[0.5][c] for c in cats if ap[0.5][c] > -1}
    per5095 = {c: mean_valid([ap[t][c] for t in IOU_THRESHOLDS]) for c in cats
               if ap[0.5][c] > -1}
    n_gt_total = len(gts)
    return DetectionResult(
        map50=mean_valid(list(ap[0.5].values())),
        map50_95=mean_valid([ap[t][c] for t in IOU_THRESHOLDS for c in cats]),
        per_category_ap50=per50, per_category_ap50_95=per5095,
        precision50=tp50 / (tp50 + fp50) if tp50 + fp50 else 0.0,
        recall50=tp50 / n_gt_total if n_gt_total else 0.0,
        n_gt=n_gt_total, n_det=len(dets),
    )
