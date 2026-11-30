"""Reading order, field extraction and aggregate statistics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from document_intelligence.evaluation.metrics.layout import Box, iou
from document_intelligence.evaluation.metrics.text import TextNormalization, levenshtein

# ------------------------------------------------------------- reading order


@dataclass(frozen=True)
class ReadingOrderResult:
    edit_score: float  # 1 - normalized edit distance over matched block sequence (1 = perfect)
    kendall_tau: float | None  # rank correlation of matched blocks; None if < 2 matched
    matched: int
    gt_blocks: int


def match_blocks(gt: Sequence[Box], pred: Sequence[Box], thr: float = 0.5) -> dict[int, int]:
    """Greedy one-to-one matching by IoU (highest first). Returns pred_index -> gt_index."""
    pairs = sorted(((iou(p, g), pi, gi) for pi, p in enumerate(pred) for gi, g in enumerate(gt)),
                   reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    out: dict[int, int] = {}
    for v, pi, gi in pairs:
        if v < thr:
            break
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        out[pi] = gi
    return out


def reading_order(gt_boxes: Sequence[Box], gt_order: Sequence[int], pred_boxes: Sequence[Box],
                  pred_order: Sequence[int], iou_thr: float = 0.5) -> ReadingOrderResult:
    """``*_order[i]`` is the reading-order rank of block i. Unmatched GT blocks count as
    missing in the edit distance (deletions), so the score cannot exceed coverage."""
    m = match_blocks(gt_boxes, pred_boxes, iou_thr)
    gt_seq = [gi for gi, _ in sorted(enumerate(gt_order), key=lambda x: x[1])]
    pred_seq = [m[pi] for pi, _ in sorted(enumerate(pred_order), key=lambda x: x[1]) if pi in m]
    ed = levenshtein(gt_seq, pred_seq)
    score = 1.0 - ed / max(len(gt_seq), 1)
    tau = kendall_tau([gt_order[g] for g in pred_seq]) if len(pred_seq) >= 2 else None
    return ReadingOrderResult(edit_score=max(0.0, score), kendall_tau=tau, matched=len(m),
                              gt_blocks=len(gt_seq))


def kendall_tau(ranks: Sequence[float]) -> float:
    """Tau-a of a sequence against its sorted order (1 = identical order)."""
    n = len(ranks)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = ranks[j] - ranks[i]
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    total = n * (n - 1) / 2
    return (conc - disc) / total if total else 1.0


# -------------------------------------------------------------- field extraction


@dataclass(frozen=True)
class FieldResult:
    exact_match: dict[str, bool]
    precision: float
    recall: float
    f1: float


def field_scores(gt: Mapping[str, str], pred: Mapping[str, str],
                 norm: TextNormalization | None = None) -> FieldResult:
    norm = norm or TextNormalization()
    em = {k: (k in pred and norm.apply(pred[k]) == norm.apply(v)) for k, v in gt.items()}
    tp = sum(em.values())
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gt) if gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return FieldResult(exact_match=em, precision=p, recall=r, f1=f1)


# ------------------------------------------------------------------- statistics


def percentile(values: Sequence[float], q: float) -> float:
    """Linear interpolation (numpy default 'linear'); q in [0, 100]."""
    if not values:
        return math.nan
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def latency_summary(ms: Sequence[float]) -> dict[str, float]:
    return {"n": float(len(ms)), "mean": sum(ms) / len(ms) if ms else math.nan,
            "p50": percentile(ms, 50), "p95": percentile(ms, 95), "p99": percentile(ms, 99)}
