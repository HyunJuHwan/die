"""OCR metrics: text detection P/R/Hmean, end-to-end line accuracy, order-independent CER,
bag-of-words F1 and KDoc/olmOCR-style "text present" checks.

All implemented here (no third-party metric code):

* Detection: one-to-one greedy matching by IoU (highest IoU first), a pair counts when
  IoU >= 0.5 (ICDAR 2015 convention). When the ground truth is axis-aligned (no polygon),
  predictions are compared through their axis-aligned envelope so that a tight rotated quad
  is not penalised for a GT format that cannot express rotation.
* End-to-end: a GT line is correct if it is matched *and* its normalised text equals the
  prediction (E2E P/R/Hmean, ICDAR "end-to-end" style without a lexicon).
* Line-aligned CER: ``(Σ ED(matched) + Σ|unmatched GT| + Σ|unmatched pred|) / Σ|GT|``.
  Independent of reading order, so multi-column pages are not double-penalised.
* Presence: minimum edit distance of the needle against *any substring* of the output
  (Sellers 1980 semi-global alignment) <= ``max_diffs``. olmOCR-bench uses rapidfuzz
  ``partial_ratio``; the semi-global distance is the exact version of the same idea.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from document_intelligence.evaluation.metrics.text import levenshtein
from document_intelligence.ocr.geometry import polygon_iou


def norm_text(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).split())


@dataclass
class GTLineBox:
    quad: list[list[float]]  # 4 points, page pixels
    text: str
    axis_aligned: bool = True
    ignore: bool = False  # "don't care" region (unreadable / excluded)


@dataclass
class PredLineBox:
    quad: list[list[float]]
    text: str
    score: float = 1.0
    text_greedy: str | None = None  # unbiased greedy text, raw (not normalised; approval §5)
    text_raw: str | None = None  # final decoder output before normalisation (approval §5)
    flags: list[str] | None = None  # EXP-011 retry / uncertain flags (None when there are none)


def _envelope(q: Sequence[Sequence[float]]) -> list[list[float]]:
    xs = [p[0] for p in q]
    ys = [p[1] for p in q]
    return [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]


def _iou(g: GTLineBox, p: PredLineBox) -> float:
    pq = _envelope(p.quad) if g.axis_aligned else p.quad
    gq = g.quad
    gx0 = min(x for x, _ in gq)
    gx1 = max(x for x, _ in gq)
    gy0 = min(y for _, y in gq)
    gy1 = max(y for _, y in gq)
    px0 = min(x for x, _ in pq)
    px1 = max(x for x, _ in pq)
    py0 = min(y for _, y in pq)
    py1 = max(y for _, y in pq)
    if px1 < gx0 or gx1 < px0 or py1 < gy0 or gy1 < py0:
        return 0.0
    if g.axis_aligned:
        ix = min(gx1, px1) - max(gx0, px0)
        iy = min(gy1, py1) - max(gy0, py0)
        inter = max(0.0, ix) * max(0.0, iy)
        union = (gx1 - gx0) * (gy1 - gy0) + (px1 - px0) * (py1 - py0) - inter
        return inter / union if union > 0 else 0.0
    return polygon_iou(gq, pq)


def match(gt: list[GTLineBox], pred: list[PredLineBox], iou_thresh: float = 0.5
          ) -> list[tuple[int, int, float]]:
    pairs = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            v = _iou(g, p)
            if v >= iou_thresh:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_g: set[int] = set()
    used_p: set[int] = set()
    out = []
    for v, i, j in pairs:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        out.append((i, j, v))
    return out


@dataclass
class PageOCRScores:
    n_gt: int
    n_pred: int
    det_tp: int
    e2e_tp: int
    matched_ed: int
    matched_ref_chars: int
    aligned_ed: int
    aligned_ref_chars: int
    bow_tp: int
    bow_ref: int
    bow_hyp: int
    extra: dict[str, Any] = field(default_factory=dict)


def _pred_area_covered(g: GTLineBox, p: PredLineBox) -> float:
    """|P ∩ G| / |P|: share of the prediction inside a (don't-care) GT region."""
    from document_intelligence.ocr.geometry import clip_convex, polygon_area

    pq = _envelope(p.quad) if g.axis_aligned else p.quad
    pa = polygon_area(pq)
    if pa <= 0:
        return 0.0
    inter = clip_convex(pq, g.quad)
    return (polygon_area(inter) if len(inter) >= 3 else 0.0) / pa


def score_page(gt: list[GTLineBox], pred: list[PredLineBox], iou_thresh: float = 0.5,
               dont_care_overlap: float = 0.5) -> PageOCRScores:
    """Score one page. "Don't care" (``ignore``) GT follows the ICDAR 2015 Robust Reading
    protocol: predictions are first matched one-to-one against the *valid* GT only; of the
    predictions left unmatched, those lying more than ``dont_care_overlap`` of their own area
    inside an ignored GT region are discarded (neither TP nor FP). An ignored GT therefore
    can never take a match away from a valid GT (review fix)."""
    gt_idx = [i for i, g in enumerate(gt) if not g.ignore]
    ign_idx = [i for i, g in enumerate(gt) if g.ignore]
    sub = match([gt[i] for i in gt_idx], pred, iou_thresh)
    pairs = [(gt_idx[k], j, v) for k, j, v in sub]
    matched_first = {j for _, j, _ in pairs}
    ignored_pred = {j for j in range(len(pred)) if j not in matched_first and any(
        _pred_area_covered(gt[i], pred[j]) > dont_care_overlap for i in ign_idx)}
    pred_idx = [j for j in range(len(pred)) if j not in ignored_pred]
    matched_g = {i for i, _, _ in pairs}
    matched_p = {j for _, j, _ in pairs}
    e2e = med = mref = 0
    for i, j, _ in pairs:
        r, h = norm_text(gt[i].text), norm_text(pred[j].text)
        e2e += int(r == h)
        med += levenshtein(list(r), list(h))
        mref += len(r)
    un_g = sum(len(norm_text(gt[i].text)) for i in gt_idx if i not in matched_g)
    un_p = sum(len(norm_text(pred[j].text)) for j in pred_idx if j not in matched_p)
    ref_total = sum(len(norm_text(gt[i].text)) for i in gt_idx)
    rw = Counter(w for i in gt_idx for w in norm_text(gt[i].text).split())
    hw = Counter(w for j in pred_idx for w in norm_text(pred[j].text).split())
    return PageOCRScores(
        n_gt=len(gt_idx), n_pred=len(pred_idx), det_tp=len(pairs), e2e_tp=e2e,
        matched_ed=med, matched_ref_chars=mref, aligned_ed=med + un_g + un_p,
        aligned_ref_chars=ref_total, bow_tp=sum((rw & hw).values()), bow_ref=sum(rw.values()),
        bow_hyp=sum(hw.values()))


def _prf(tp: int, n_pred: int, n_gt: int) -> dict[str, float | None]:
    p = tp / n_pred if n_pred else None
    r = tp / n_gt if n_gt else None
    h = (2 * p * r / (p + r)) if p is not None and r is not None and (p + r) > 0 else \
        (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "hmean": h}


def aggregate(scores: Sequence[PageOCRScores]) -> dict[str, Any]:
    """Micro-averaged over all lines/characters of the pages given."""
    s = {k: sum(getattr(x, k) for x in scores) for k in
         ("n_gt", "n_pred", "det_tp", "e2e_tp", "matched_ed", "matched_ref_chars",
          "aligned_ed", "aligned_ref_chars", "bow_tp", "bow_ref", "bow_hyp")}
    det = _prf(s["det_tp"], s["n_pred"], s["n_gt"])
    e2e = _prf(s["e2e_tp"], s["n_pred"], s["n_gt"])
    bow = _prf(s["bow_tp"], s["bow_hyp"], s["bow_ref"])
    aligned_cer = s["aligned_ed"] / s["aligned_ref_chars"] if s["aligned_ref_chars"] else None
    return {
        "pages": len(scores), "gt_lines": s["n_gt"], "pred_lines": s["n_pred"],
        "det": det, "e2e": e2e,
        "matched_cer": s["matched_ed"] / s["matched_ref_chars"] if s["matched_ref_chars"]
        else None,
        "aligned_cer": aligned_cer,
        "e2e_char_accuracy": (max(0.0, 1 - aligned_cer) if aligned_cer is not None else None),
        "bow": bow,
    }


# ------------------------------------------------------------------------ presence


def substring_edit_distance(needle: str, haystack: str) -> int:
    """min over substrings S of haystack of Levenshtein(needle, S) (semi-global DP, O(nm))."""
    n = len(needle)
    if n == 0:
        return 0
    prev = list(range(n + 1))  # column for haystack position 0: cost of deleting needle prefix
    best = prev[n]
    for ch in haystack:
        cur = [0] * (n + 1)  # free start anywhere in the haystack
        for i in range(1, n + 1):
            cost = 0 if needle[i - 1] == ch else 1
            cur[i] = min(prev[i - 1] + cost, prev[i] + 1, cur[i - 1] + 1)
        best = min(best, cur[n])
        prev = cur
    return best


def myers_substring_distance(needle: str, haystack: str) -> int:
    """Same value as :func:`substring_edit_distance`, bit-parallel (Myers 1999).

    The DP column for one haystack character is encoded as two bit vectors of vertical
    deltas (``Pv``: +1, ``Mv``: −1). One column update costs O(1) word operations on an
    ``m``-bit integer (Python ints are arbitrary precision), i.e. O(n·⌈m/w⌉) overall instead
    of O(n·m). Search variant: the top row is 0 everywhere (match may start anywhere), so the
    horizontal carry-in is 0.
    """
    m = len(needle)
    if m == 0:
        return 0
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    peq: dict[str, int] = {}
    for i, ch in enumerate(needle):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    pv, mv, score = mask, 0, m
    best = m
    for ch in haystack:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = ((((eq & pv) + pv) & mask) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = (ph << 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
        best = min(best, score)
    return best


def presence_pass(needle: str, output: str, max_diffs: int, case_sensitive: bool = True
                  ) -> tuple[bool, int]:
    a, b = norm_text(needle), norm_text(output)
    if not case_sensitive:
        a, b = a.casefold(), b.casefold()
    d = myers_substring_distance(a, b)
    return d <= max_diffs, d
