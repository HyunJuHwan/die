"""Error analysis for an ``ocr bench`` run (reads ``pages.jsonl``; no re-inference).

* KDoc presence failures are split into causes that are decidable from the data:
  ``uncoverable`` (the test text contains a character the recogniser's dictionary cannot
  emit — dictionary limit, not a recognition error), ``spacing_only`` (passes when all
  whitespace is ignored) and ``other``.
* For line-level sets: character confusion pairs from the alignment of matched lines,
  and error rates by character class (Hangul / Latin / digit / punctuation-symbol / space).
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.metrics.ocr import (
    GTLineBox,
    PredLineBox,
    match,
    norm_text,
    presence_pass,
)
from document_intelligence.evaluation.ocr_data import load_samples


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


def align_ops(ref: str, hyp: str) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment with backtrace: [(op, ref_char, hyp_char)], op in =,S,D,I."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def _rows(run_dir: Path, system: str) -> list[dict[str, Any]]:
    from document_intelligence.evaluation.ocr_profiles import drop_sealed_rows

    out = []
    with (run_dir / "pages.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["system"] == system:
                out.append(r)
    return drop_sealed_rows(out)[0]  # Final Blind rows are never analysed (review C1)


def analyze(run_dir: Path, system: str, charset_chars: set[str] | None = None
            ) -> dict[str, Any]:
    rows = _rows(run_dir, system)
    res: dict[str, Any] = {"system": system}
    # --- KDoc presence failure causes
    kd = {s.id: s for s in load_samples("kdoc_ko")} if any(
        r["dataset"] == "kdoc_ko" for r in rows) else {}
    cause: Counter[str] = Counter()
    missing_chars: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["dataset"] != "kdoc_ko":
            continue
        s = kd[r["id"]]
        hyp = "\n".join(p["text"] for p in r["pred"])
        for t in s.presence or []:
            ok, _ = presence_pass(t["text"], hyp, t["max_diffs"], t["case_sensitive"])
            if ok:
                cause["pass"] += 1
                continue
            text = norm_text(t["text"])
            miss = sorted({c for c in text if c != " " and charset_chars is not None
                           and c not in charset_chars
                           and not all(x in charset_chars
                                       for x in unicodedata.normalize("NFD", c))})
            if miss:
                cause["uncoverable"] += 1
                missing_chars.update(miss)
                continue
            ok2, _ = presence_pass("".join(text.split()), "".join(hyp.split()), t["max_diffs"],
                                   t["case_sensitive"])
            key = "spacing_only" if ok2 else "other"
            cause[key] += 1
            if len(examples[key]) < 8:
                examples[key].append(text)
    if cause:
        res["kdoc_presence_causes"] = dict(cause)
        res["kdoc_missing_dictionary_chars"] = missing_chars.most_common(20)
        res["kdoc_examples_other"] = examples["other"]
    # --- line-level confusion / class error rates
    by_ds: dict[str, Any] = {}
    for ds in ("smoke", "doclaynet_en"):
        samples = {s.id: s for s in load_samples(ds)} if any(r["dataset"] == ds
                                                              for r in rows) else {}
        if not samples:
            continue
        conf: Counter[tuple[str, str]] = Counter()
        cls_err: Counter[str] = Counter()
        cls_tot: Counter[str] = Counter()
        for r in rows:
            if r["dataset"] != ds:
                continue
            s = samples[r["id"]]
            gt = [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True))
                  for g in (s.gt_lines or [])]
            pred = [PredLineBox(p["quad"], p["text"]) for p in r["pred"]]
            for i, j, _ in match(gt, pred):
                for op, a, b in align_ops(norm_text(gt[i].text), norm_text(pred[j].text)):
                    if a is not None:
                        cls_tot[char_class(a)] += 1
                    if op == "S" and a is not None and b is not None:
                        conf[(a, b)] += 1
                        cls_err[char_class(a)] += 1
                    elif op == "D" and a is not None:
                        conf[(a, "∅")] += 1
                        cls_err[char_class(a)] += 1
                    elif op == "I" and b is not None:
                        conf[("∅", b)] += 1
                        cls_err["insertion:" + char_class(b)] += 1
        by_ds[ds] = {
            "top_confusions": [(f"{a}→{b}", n) for (a, b), n in conf.most_common(15)],
            "error_rate_by_class": {k: cls_err[k] / v for k, v in cls_tot.items() if v},
            "chars_by_class": dict(cls_tot),
            "insertions": {k: v for k, v in cls_err.items() if k.startswith("insertion:")},
        }
    res["line_level"] = by_ds
    return res


def det_at_iou(run_dir: Path, systems: list[str], iou: float = 0.3) -> dict[str, Any]:
    """Diagnostic detection P/R/H at a looser IoU from saved predictions (no re-inference).
    Separates "box drawn around the right text but sized differently from a tight GT box"
    (short words, table cells) from real misses. The primary metric stays IoU 0.5."""
    from document_intelligence.evaluation.metrics.ocr import aggregate, score_page

    out: dict[str, Any] = {}
    samples = {d: {s.id: s for s in load_samples(d)} for d in ("smoke", "doclaynet_en")}
    for sysname in systems:
        per: dict[str, list[Any]] = defaultdict(list)
        for r in _rows(run_dir, sysname):
            if r["dataset"] not in samples:
                continue
            s = samples[r["dataset"]][r["id"]]
            gt = [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True))
                  for g in (s.gt_lines or [])]
            pred = [PredLineBox(p["quad"], p["text"]) for p in r["pred"]]
            per[r["dataset"]].append(score_page(gt, pred, iou))
        out[sysname] = {d: aggregate(v)["det"] for d, v in per.items()}
    return out


def crop_boundary_disagreement(run_ours: Path, sys_ours: str, run_ref: Path, sys_ref: str,
                               examples: int = 8) -> dict[str, Any]:
    """Same weights, same page, boxes 1-2 px apart: how often does the recognised text
    differ, which side agrees with GT, and how far apart are the boxes (research candidate,
    no algorithm change in v0.1)."""
    import statistics

    ours = {(r["dataset"], r["id"]): r for r in _rows(run_ours, sys_ours)}
    out: dict[str, Any] = {}
    for ds in ("smoke", "doclaynet_en", "kdoc_ko"):
        samples = {s.id: s for s in load_samples(ds)}
        tot = same = 0
        who: Counter[str] = Counter()
        corner_same: list[float] = []
        corner_diff: list[float] = []
        ex: list[dict[str, Any]] = []
        for r in _rows(run_ref, sys_ref):
            if r["dataset"] != ds or (ds, r["id"]) not in ours:
                continue
            o = ours[(ds, r["id"])]
            ref_l = [GTLineBox(p["quad"], p["text"], axis_aligned=False) for p in r["pred"]]
            our_l = [PredLineBox(p["quad"], p["text"]) for p in o["pred"]]
            s = samples[r["id"]]
            gt = [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True))
                  for g in (s.gt_lines or [])]
            for i, j, _ in match(ref_l, our_l):
                tot += 1
                a, b = norm_text(ref_l[i].text), norm_text(our_l[j].text)
                qa, qb = ref_l[i].quad, our_l[j].quad
                corner = max(min(((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 for x2, y2 in qb)
                             for x1, y1 in qa)
                if a == b:
                    same += 1
                    corner_same.append(corner)
                    continue
                corner_diff.append(corner)
                verdict = "no_gt"
                if gt:
                    gm = match(gt, [PredLineBox(qb, b)])
                    if gm:
                        g = norm_text(gt[gm[0][0]].text)
                        verdict = ("ours_correct" if b == g else "ref_correct" if a == g
                                   else "both_wrong")
                who[verdict] += 1
                if len(ex) < examples:
                    ex.append({"page": r["id"], "official": a, "dococr": b,
                               "corner_px": round(corner, 2), "verdict": verdict})
        if tot:
            out[ds] = {"matched_lines": tot, "same_text": same, "agreement": same / tot,
                       "disagreement_verdicts": dict(who),
                       "corner_px_median_when_same": statistics.median(corner_same)
                       if corner_same else None,
                       "corner_px_median_when_different": statistics.median(corner_diff)
                       if corner_diff else None,
                       "examples": ex}
    return out
