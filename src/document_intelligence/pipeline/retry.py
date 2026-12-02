"""EXP-011: adaptive selective retry (pre-registered cbb740f).

Only lines whose **calibrated** confidence (EXP-010 E2E line calibrator, fitted without KDoc) is
below ``tau`` are re-read, lowest first, at most ``max_fraction`` of a page's lines, one round,
at most four candidates per line:

``beam``    prefix beam search (width 8) with the engine's space bias on the original crop
``pad2``    crop of the same box padded by 2 px (EXP-003 policy, here applied per line)
``pad1``    padded by 1 px
``rot180``  original crop rotated by 180 degrees

The best candidate (highest calibrated confidence) replaces the line only if it is non-empty,
reads a different text and beats the original by at least ``delta`` (an alternative with the
same text changes nothing). The original text, the variant and both confidences
are kept in ``OCRLine.corrections`` (CLAUDE.md rule 3); a line still below ``tau`` afterwards is
flagged ``uncertain`` (UDR status UNCERTAIN) with its text unchanged. Nothing else changes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VARIANTS = ("beam", "pad2", "pad1", "rot180")


@dataclass(frozen=True)
class RetryPolicy:
    a: float  # Platt calibrator on the mean char probability (EXP-010 recognition_line_e2e)
    b: float
    tau: float
    delta: float
    max_fraction: float = 0.30
    variants: tuple[str, ...] = VARIANTS
    source: str = ""

    @classmethod
    def from_config(cls, cfg: dict[str, Any], repo_root: Path) -> RetryPolicy:
        path = repo_root / str(cfg["calibrator"])
        d = json.loads(path.read_text(encoding="utf-8"))["recognition_line_e2e"]
        if d["feature"] != "mean" or d["calibrator"]["method"] != "platt":
            raise ValueError("EXP-011 expects the Platt / mean E2E line calibrator of EXP-010")
        variants = tuple(cfg.get("variants", VARIANTS))
        bad = set(variants) - set(VARIANTS)
        if bad or not variants or len(variants) > 4:
            raise ValueError(f"retry variants must be 1-4 of {VARIANTS}, got {variants}")
        return cls(a=float(d["calibrator"]["a"]), b=float(d["calibrator"]["b"]),
                   tau=float(cfg["tau"]), delta=float(cfg["delta"]),
                   max_fraction=float(cfg.get("max_fraction", 0.30)), variants=variants,
                   source=str(cfg["calibrator"]))

    def calibrated(self, char_probs: list[float]) -> float:
        if not char_probs:
            return 0.0
        m = min(max(sum(char_probs) / len(char_probs), 1e-6), 1 - 1e-6)
        z = self.a * math.log(m / (1 - m)) + self.b
        return 1 / (1 + math.exp(-max(-700.0, min(700.0, z))))


@dataclass
class RetryStats:
    lines: int = 0
    triggered: int = 0
    retried: int = 0
    replaced: int = 0
    uncertain: int = 0
    by_variant: dict[str, int] = field(default_factory=dict)


def select_lines(confs: list[float], tau: float, max_fraction: float) -> list[int]:
    """Indices to retry: calibrated confidence < tau, lowest first, at most
    ceil(max_fraction x lines)."""
    low = sorted((c, i) for i, c in enumerate(confs) if c < tau)
    cap = math.ceil(max_fraction * len(confs))
    return [i for _, i in low[:cap]]


def retry_page(engine: Any, img: Any, boxes: list[Any], lines: list[Any],
               policy: RetryPolicy) -> RetryStats:
    """Mutates ``lines`` (index-aligned with ``boxes``) in place."""
    import numpy as np

    from document_intelligence.adapters.ocr.ppocr_onnx import line_is_hangul
    from document_intelligence.ocr.crop import crop_quad
    from document_intelligence.ocr.crop_policy import CropPolicy
    from document_intelligence.ocr.ctc import DecodePolicy, decode_lines
    from document_intelligence.ocr.postprocess import normalize_text

    st = RetryStats(lines=len(lines))
    if not lines:
        return st
    confs = [policy.calibrated(ln.char_scores) for ln in lines]
    st.triggered = sum(c < policy.tau for c in confs)
    todo = select_lines(confs, policy.tau, policy.max_fraction)
    st.retried = len(todo)
    if not todo:
        return st
    rec = engine.recognizer
    charset = rec.charset
    h, w = img.shape[:2]
    # candidates: (line index, variant, raw text, char probs)
    cands: list[tuple[int, str, str, list[float]]] = []
    crop_jobs: list[tuple[int, str, Any]] = []
    for i in todo:
        quad = boxes[i].quad
        base = crop_quad(img, quad).image
        if "pad2" in policy.variants:
            crop_jobs.append((i, "pad2", crop_quad(img, CropPolicy(pad_x_px=2, pad_y_px=2)
                                                   .apply(quad, w, h)).image))
        if "pad1" in policy.variants:
            crop_jobs.append((i, "pad1", crop_quad(img, CropPolicy(pad_x_px=1, pad_y_px=1)
                                                   .apply(quad, w, h)).image))
        if "rot180" in policy.variants:
            crop_jobs.append((i, "rot180", np.ascontiguousarray(np.rot90(base, 2))))
        if "beam" in policy.variants and charset is not None:
            probs = rec.raw_probs([base])
            space = len(charset.tokens) - 1 if charset.has_space else None
            pol = rec.policy
            res = decode_lines(probs, DecodePolicy(mode="beam", beam_width=8,
                                                   space_bias_ko=pol.space_bias_ko,
                                                   space_bias_lat=pol.space_bias_lat),
                               space=space,
                               is_hangul=lambda idx: line_is_hangul(charset.tokens, idx))
            hyp = res.final[0]
            cands.append((i, "beam", charset.decode_indices(hyp.indices), list(hyp.char_probs)))
    if crop_jobs:
        out = rec.recognize([c for _, _, c in crop_jobs])
        for (i, v, _), hyp, raw in zip(crop_jobs, out.hypotheses, out.texts_raw, strict=True):
            cands.append((i, v, raw, list(hyp.char_probs)))
    for i in todo:
        ln = lines[i]
        before = confs[i]
        best = max(((policy.calibrated(p), v, raw, p) for j, v, raw, p in cands if j == i),
                   default=None, key=lambda t: t[0])
        ln.flags.append("retry_tried")
        after = before
        same = best is not None and normalize_text(best[2]) == ln.text
        if same:
            # an alternative that reads the same text is evidence for the original, not a
            # correction: the line (text and confidences) stays as it was
            ln.flags.append("retry_same_text")
        elif (best is not None and normalize_text(best[2])
                and best[0] - before >= policy.delta):
            c, v, raw, p = best
            ln.corrections.append({"field": "text", "original": ln.text_raw, "new": raw,
                                   "reason": f"selective_retry:{v}",
                                   "calibrated_before": before, "calibrated_after": c})
            ln.text_raw, ln.text, ln.char_scores = raw, normalize_text(raw), p
            ln.rec_score = sum(p) / len(p) if p else 0.0
            ln.rec_score_min = min(p) if p else 0.0
            ln.rec_score_geo = (math.exp(sum(math.log(max(x, 1e-12)) for x in p) / len(p))
                                if p else 0.0)
            ln.flags.append(f"retry_replaced:{v}")
            st.replaced += 1
            st.by_variant[v] = st.by_variant.get(v, 0) + 1
            after = c
        if after < policy.tau:
            ln.flags.append("uncertain")
            st.uncertain += 1
    return st
