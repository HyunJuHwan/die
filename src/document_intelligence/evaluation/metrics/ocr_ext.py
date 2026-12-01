"""OCR evaluation protocol v0.2 extensions (A-3; owner approval §5).

Protocol v0.1 (``metrics.ocr``: det/E2E P/R/H at IoU 0.5, line-aligned CER with whitespace
collapsed, BoW F1, KDoc presence strict / whitespace-free) is unchanged and is always computed
first. Everything here is *additional*, recomputable from the same saved predictions, and
reported under a separate ``ext`` key so that a change of protocol can never be mistaken for
an algorithm improvement.

All quantities are stored as integer counts per page (numerator / denominator) so that pages
and document groups can be resampled (``evaluation.stats``).

Definitions (reference = GT line, hypothesis = matched prediction, both ``norm_text``):

* **Jamo CER**: line-aligned CER after Unicode NFD (Hangul syllable -> conjoining jamo). A
  wrong final consonant costs 1 instead of 1 syllable; unmatched lines cost their NFD length.
* **Whitespace-insensitive CER**: line-aligned CER with all whitespace removed on both sides.
* **Whitespace P/R/F1**: spaces are compared as *positions*, not counts. Both strings are
  reduced to their non-space characters plus the set of boundaries ``k`` (a space between
  non-space characters ``k`` and ``k+1``). The non-space sequences are aligned (Levenshtein
  backtrace); a hypothesis boundary after character ``j`` is mapped to the reference boundary
  after ``i`` when ``j`` is aligned to ``i`` (match or substitution) *and* ``j+1`` to ``i+1``.
  TP = mapped boundaries that exist in the reference; FP = other hypothesis boundaries;
  FN = reference boundaries not hit. Only matched lines contribute.
* **Character type error rate**: Levenshtein alignment of matched lines; each reference
  character's class (hangul / latin / digit / punct_symbol / space / other) gets an error on
  substitution or deletion; insertions are counted per class of the inserted character.
* **Numeric exact match**: numeric tokens (``\\d[\\d,.:/%-]*\\d|\\d``) of the reference line
  that appear unchanged in the matched hypothesis line (multiset); unmatched GT lines count
  as misses.
* **Line exact match**: ``e2e_tp / n_gt`` (and ``/ det_tp`` = conditional on detection).
* **Box IoU**: IoU of every matched pair (distribution).
* **KDoc numeric presence**: strict presence restricted to tests that contain a digit.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from document_intelligence.evaluation.metrics.ocr import (
    GTLineBox,
    PredLineBox,
    match,
    norm_text,
    presence_pass,
)
from document_intelligence.evaluation.metrics.text import levenshtein

PROTOCOL_VERSION = "ocr-eval-v0.2"
CHAR_CLASSES = ("hangul", "latin", "digit", "punct_symbol", "space", "other")
NUMERIC = re.compile(r"\d[\d,.:/%-]*\d|\d")


def char_class(c: str) -> str:
    if c == " ":
        return "space"
    o = ord(c)
    if 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
        return "hangul"
    if c.isascii() and c.isalpha():
        return "latin"
    if c.isdigit():
        return "digit"
    if unicodedata.category(c)[0] in "PS":
        return "punct_symbol"
    return "other"


def align_ops(ref: Sequence[str], hyp: Sequence[str]
              ) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment with backtrace: ``[(op, ref_index, hyp_index)]``, op in
    ``=``, ``S``, ``D``, ``I``. Ties prefer diagonal, then deletion (deterministic)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ri != hyp[j - 1]))
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, j - 1))
            j -= 1
    return ops[::-1]


def _strip_spaces(s: str) -> tuple[str, set[int]]:
    """Non-space characters and the boundaries k (space between char k and k+1)."""
    chars: list[str] = []
    bounds: set[int] = set()
    for ch in s:
        if ch.isspace():
            if chars:
                bounds.add(len(chars) - 1)
        else:
            chars.append(ch)
    bounds.discard(len(chars) - 1)  # trailing space is not a boundary
    return "".join(chars), bounds


def whitespace_counts(ref: str, hyp: str) -> tuple[int, int, int]:
    """(tp, fp, fn) of space positions, alignment based (see module doc)."""
    r, rb = _strip_spaces(ref)
    h, hb = _strip_spaces(hyp)
    if not hb:
        return 0, 0, len(rb)
    h2r: dict[int, int] = {}
    for op, i, j in align_ops(r, h):
        if op in "=S" and i is not None and j is not None:
            h2r[j] = i
    tp = 0
    for j in hb:
        i = h2r.get(j)
        if i is not None and h2r.get(j + 1) == i + 1 and i in rb:
            tp += 1
    return tp, len(hb) - tp, len(rb) - tp


def numeric_tokens(s: str) -> list[str]:
    return NUMERIC.findall(s)


def _class_errors(ref: str, hyp: str, err: Counter[str], tot: Counter[str]) -> None:
    for c in ref:
        tot[char_class(c)] += 1
    for op, i, j in align_ops(ref, hyp):
        if op in "SD" and i is not None:
            err[char_class(ref[i])] += 1
        elif op == "I" and j is not None:
            err["ins:" + char_class(hyp[j])] += 1


def line_ext_counts(gt: list[GTLineBox], pred: list[PredLineBox], iou_thresh: float = 0.5
                    ) -> dict[str, Any]:
    """Per-page integer counts for the v0.2 line-level extensions. Matching is the v0.1
    matching (same don't-care handling: ignored GT are removed before matching and predictions
    mostly inside them are dropped)."""
    from document_intelligence.evaluation.metrics.ocr import _pred_area_covered

    valid = [g for g in gt if not g.ignore]
    ign = [g for g in gt if g.ignore]
    pairs = match(valid, pred, iou_thresh)
    mp = {j for _, j, _ in pairs}
    preds_kept = [j for j in range(len(pred)) if j in mp or not any(
        _pred_area_covered(g, pred[j]) > 0.5 for g in ign)]
    un_p = [pred[j] for j in preds_kept if j not in mp]
    mg = {i for i, _, _ in pairs}
    out: dict[str, Any] = {"jamo_ed": 0, "jamo_ref": 0, "nows_ed": 0, "nows_ref": 0,
                           "ws_tp": 0, "ws_fp": 0, "ws_fn": 0, "num_ref": 0, "num_hit": 0,
                           "class_err": Counter(), "class_tot": Counter(), "ious": []}
    for i, j, v in pairs:
        r, h = norm_text(valid[i].text), norm_text(pred[j].text)
        rj, hj = unicodedata.normalize("NFD", r), unicodedata.normalize("NFD", h)
        out["jamo_ed"] += levenshtein(rj, hj)
        out["jamo_ref"] += len(rj)
        rn, hn = "".join(r.split()), "".join(h.split())
        out["nows_ed"] += levenshtein(rn, hn)
        out["nows_ref"] += len(rn)
        tp, fp, fn = whitespace_counts(r, h)
        out["ws_tp"] += tp
        out["ws_fp"] += fp
        out["ws_fn"] += fn
        rnum = Counter(numeric_tokens(r))
        out["num_ref"] += sum(rnum.values())
        out["num_hit"] += sum((rnum & Counter(numeric_tokens(h))).values())
        _class_errors(r, h, out["class_err"], out["class_tot"])
        out["ious"].append(round(v, 4))
    for i, g in enumerate(valid):
        if i in mg:
            continue
        r = norm_text(g.text)
        out["jamo_ed"] += len(unicodedata.normalize("NFD", r))
        out["jamo_ref"] += len(unicodedata.normalize("NFD", r))
        rn = "".join(r.split())
        out["nows_ed"] += len(rn)
        out["nows_ref"] += len(rn)
        out["num_ref"] += len(numeric_tokens(r))
        for c in r:
            out["class_tot"][char_class(c)] += 1
            out["class_err"][char_class(c)] += 1
    for p in un_p:
        h = norm_text(p.text)
        out["jamo_ed"] += len(unicodedata.normalize("NFD", h))
        out["nows_ed"] += len("".join(h.split()))
    out["class_err"] = dict(out["class_err"])
    out["class_tot"] = dict(out["class_tot"])
    return out


def presence_ext(presence: list[dict[str, Any]], hyp: str) -> dict[str, int]:
    """KDoc: strict and whitespace-free presence restricted to tests containing a digit."""
    num = [t for t in presence if any(c.isdigit() for c in str(t["text"]))]
    hyp_nows = "".join(hyp.split())
    return {
        "numeric_total": len(num),
        "numeric_passed": sum(presence_pass(t["text"], hyp, t["max_diffs"],
                                            t["case_sensitive"])[0] for t in num),
        "numeric_passed_no_ws": sum(presence_pass("".join(str(t["text"]).split()), hyp_nows,
                                                  t["max_diffs"], t["case_sensitive"])[0]
                                    for t in num)}


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def aggregate_ext(pages: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Micro-average of per-page ``line_ext_counts`` dicts (and the v0.1 ``lines`` counts
    for line exact match)."""
    s: Counter[str] = Counter()
    cerr: Counter[str] = Counter()
    ctot: Counter[str] = Counter()
    ious: list[float] = []
    n = 0
    for p in pages:
        n += 1
        for k in ("jamo_ed", "jamo_ref", "nows_ed", "nows_ref", "ws_tp", "ws_fp", "ws_fn",
                  "num_ref", "num_hit"):
            s[k] += int(p[k])
        cerr.update(p["class_err"])
        ctot.update(p["class_tot"])
        ious.extend(p["ious"])
    prec = _ratio(s["ws_tp"], s["ws_tp"] + s["ws_fp"])
    rec = _ratio(s["ws_tp"], s["ws_tp"] + s["ws_fn"])
    f1 = (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if prec is not None
                                                                 and rec is not None else None)
    q = sorted(ious)

    def pct(x: float) -> float | None:
        return q[min(len(q) - 1, int(x * (len(q) - 1) + 0.5))] if q else None

    return {"pages": n, "jamo_cer": _ratio(s["jamo_ed"], s["jamo_ref"]),
            "ws_insensitive_cer": _ratio(s["nows_ed"], s["nows_ref"]),
            "whitespace": {"precision": prec, "recall": rec, "f1": f1, "tp": s["ws_tp"],
                           "fp": s["ws_fp"], "fn": s["ws_fn"]},
            "numeric_exact_match": _ratio(s["num_hit"], s["num_ref"]),
            "numeric_tokens": s["num_ref"],
            "class_error_rate": {k: _ratio(cerr.get(k, 0), v) for k, v in sorted(ctot.items())},
            "class_chars": dict(sorted(ctot.items())),
            "insertions_by_class": {k: v for k, v in sorted(cerr.items()) if k.startswith("ins:")},
            "box_iou": {"n": len(q), "p05": pct(0.05), "p50": pct(0.5), "mean":
                        (sum(q) / len(q)) if q else None,
                        "share_ge_0_9": _ratio(sum(1 for x in q if x >= 0.9), len(q))}}


def correction_outcomes(before: Sequence[str], after: Sequence[str], gt: Sequence[str]
                        ) -> dict[str, int | float | None]:
    """False Correction Rate and friends for a change applied to aligned items (lines or
    tests): correct→wrong = false correction, wrong→correct = fixed. Text equality after
    ``norm_text``. FCR = false / originally correct; fix rate = fixed / originally wrong."""
    fixed = broke = changed = still_wrong = ok_kept = 0
    for b, a, g in zip(before, after, gt, strict=True):
        b_ok, a_ok = norm_text(b) == norm_text(g), norm_text(a) == norm_text(g)
        changed += int(norm_text(a) != norm_text(b))
        fixed += int(not b_ok and a_ok)
        broke += int(b_ok and not a_ok)
        still_wrong += int(not b_ok and not a_ok)
        ok_kept += int(b_ok and a_ok)
    n_ok = broke + ok_kept
    n_bad = fixed + still_wrong
    return {"n": len(gt), "changed": changed, "fixed": fixed, "false_corrections": broke,
            "false_correction_rate": _ratio(broke, n_ok), "fix_rate": _ratio(fixed, n_bad),
            "net_gain": fixed - broke}

