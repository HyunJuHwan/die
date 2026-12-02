"""Recognition-only evaluation on ground-truth crops, with crop jitter (A-4; requirement §23).

    docintel ocr receval --profile legacy_full --device cuda --jitter 2

For every GT text line of a page (no detector involved) the line is cropped with DocOCR's own
``crop_quad`` and recognised; CER / Jamo CER / whitespace P/R/F1 / exact match are computed per
line. This separates recognition errors from detection errors.

GT kinds (reported separately, never merged into one number):

* ``smoke``: exact synthetic line quads (``exact_quad``).
* ``doclaynet_*``: PDF text cells merged into axis-aligned line rectangles — automatic, not
  human-verified (``auto_rect``); a "recognition error" here can be a GT boxing artefact.
* KDoc has no line boxes, so it is **not** evaluated here (and never reported as such).

Jitter (input of EXP-003): each GT quad is also cropped after moving it by
``(dx, dy) ∈ {-j..j}²`` and after growing/shrinking it by ``j`` px on every side. A line is
*unstable* when any variant's text differs from the unjittered text. The line (not the variant)
is the statistical unit: variants of one line are repeated measurements, and lines of one
document share a group for the bootstrap (approval §6).

Recognition runs with ``rec_batch_size`` (default 1) so that the batch composition — which
changes the padded width and can change the output (COMPETITIVE_RESEARCH §9.6) — does not mix
with the crop effect; the batch size is recorded.
"""

from __future__ import annotations

import json
import unicodedata
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import REPO_ROOT
from document_intelligence.evaluation.metrics.ocr import norm_text
from document_intelligence.evaluation.metrics.ocr_ext import whitespace_counts
from document_intelligence.evaluation.metrics.text import levenshtein
from document_intelligence.evaluation.ocr_data import OCRSample, sample_image_path

GT_KIND = {"smoke": "exact_quad", "doclaynet_en": "auto_rect", "doclaynet_en_v02": "auto_rect"}


def jitter_variants(j: int) -> list[tuple[str, float, float, float]]:
    """(name, dx, dy, grow) variants; grow > 0 expands the quad on every side."""
    out: list[tuple[str, float, float, float]] = []
    for dx in range(-j, j + 1):
        for dy in range(-j, j + 1):
            if dx or dy:
                out.append((f"t{dx:+d}{dy:+d}", float(dx), float(dy), 0.0))
    for g in range(1, j + 1):
        out.extend([(f"g+{g}", 0.0, 0.0, float(g)), (f"g-{g}", 0.0, 0.0, -float(g))])
    return out


def move_quad(quad: list[list[float]], dx: float, dy: float, grow: float) -> list[list[float]]:
    """Translate by (dx, dy) and push every corner ``grow`` px outwards along the quad's own
    axes (TL, TR, BR, BL order); exact for rectangles, a close approximation for skewed quads."""
    import numpy as np

    q = np.asarray(quad, dtype=np.float64).reshape(4, 2) + np.array([dx, dy])
    if grow:
        ux = q[1] - q[0]
        ux /= max(np.linalg.norm(ux), 1e-9)
        uy = q[3] - q[0]
        uy /= max(np.linalg.norm(uy), 1e-9)
        sign = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
        q = q + grow * (sign[:, :1] * ux + sign[:, 1:] * uy)
    out: list[list[float]] = q.tolist()
    return out


def _clip_ok(q: list[list[float]], w: int, h: int) -> bool:
    return all(-0.5 <= x <= w - 0.5 and -0.5 <= y <= h - 0.5 for x, y in q)


def line_scores(ref: str, hyp: str) -> dict[str, int]:
    r, h = norm_text(ref), norm_text(hyp)
    rj, hj = unicodedata.normalize("NFD", r), unicodedata.normalize("NFD", h)
    tp, fp, fn = whitespace_counts(r, h)
    return {"ed": levenshtein(r, h), "ref": len(r), "jamo_ed": levenshtein(rj, hj),
            "jamo_ref": len(rj), "ws_tp": tp, "ws_fp": fp, "ws_fn": fn, "exact": int(r == h)}


def evaluate(samples_by_ds: dict[str, list[OCRSample]], groups: dict[tuple[str, str], str], *,
             device: str = "cuda", jitter: int = 0, rec_batch_size: int = 1,
             out_root: Path | None = None, log: Any = print,
             config: dict[str, Any] | None = None, config_name: str | None = None) -> Path:
    """``config``: DocOCRConfig overrides (experiment configs). The crop policy is applied to
    every GT quad *after* jitter (the jitter models detector variation, the policy is what the
    pipeline would do with that box); the decoding policy is applied by the recogniser. The
    unbiased greedy text of the unjittered crop is stored as ``hyp_greedy``."""
    from PIL import Image

    from document_intelligence.evaluation.ocr_profiles import heldout_filter

    # Final Blind pages never enter a recognition-only analysis (review C1); validation pages
    # come only through the logged ``validation`` profile.
    samples_by_ds = {d: heldout_filter(d, ss, unseal_blind=None, purpose="profile")[0]
                     for d, ss in samples_by_ds.items()}

    from document_intelligence.ocr.crop import crop_quad
    from document_intelligence.ocr.postprocess import normalize_text
    from document_intelligence.ocr.preprocess import ensure_bgr_u8
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    cfg = dict(config or {})
    cfg.pop("_comment", None)
    cfg.pop("rec", None)
    eng = DocOCREngine(DocOCRConfig(device=device,  # type: ignore[arg-type]
                                    rec_batch_size=rec_batch_size, **cfg))
    eng.load()
    pol = eng.crop_policy
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out = (out_root or REPO_ROOT / "evaluation" / "reports" / "raw") / f"receval-{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    variants = jitter_variants(jitter)
    meta = {"run_id": run_id, "device": device, "jitter_px": jitter,
            "variants": [v[0] for v in variants], "rec_batch_size": rec_batch_size,
            "config_name": config_name, "config": cfg,
            "engine": eng.describe(), "gt_kind": {}, "skipped": defaultdict(int)}
    with (out / "lines.jsonl").open("w", encoding="utf-8") as fh:
        for ds, samples in samples_by_ds.items():
            if ds not in GT_KIND:
                meta["skipped"][f"{ds}: no line boxes"] += len(samples)  # type: ignore[index]
                continue
            meta["gt_kind"][ds] = GT_KIND[ds]  # type: ignore[index]
            for k, s in enumerate(samples):
                with Image.open(sample_image_path(s)) as im:
                    img = ensure_bgr_u8(im.convert("RGB"), input_order="RGB")
                h, w = img.shape[:2]
                lines = [g for g in (s.gt_lines or []) if not g.get("ignore") and
                         norm_text(g["text"])]
                quads: list[list[list[float]]] = []
                index: list[tuple[int, str]] = []
                for li, g in enumerate(lines):
                    quads.append(g["quad"])
                    index.append((li, "base"))
                    for name, dx, dy, gr in variants:
                        q = move_quad(g["quad"], dx, dy, gr)
                        if _clip_ok(q, w, h):
                            quads.append(q)
                            index.append((li, name))
                if pol.is_default:
                    crops = [crop_quad(img, q).image for q in quads]
                else:
                    crops = [crop_quad(img, pol.apply(q, w, h),
                                       interpolation=pol.warp_interp).image for q in quads]
                texts: list[str] = []
                greedy_texts: list[str] = []
                raw_texts: list[str] = []
                raw_greedy: list[str] = []
                if crops:
                    rec = eng.recognizer.recognize(crops)
                    raw_texts = list(rec.texts_raw)
                    raw_greedy = list(rec.texts_greedy or rec.texts_raw)
                    texts = [normalize_text(t) for t in raw_texts]
                    greedy_texts = [normalize_text(t) for t in raw_greedy]
                base_greedy: dict[int, str] = {}
                base_raw: dict[int, tuple[str, str]] = {}  # raw final, raw greedy (§5)
                for k, ((li, name), t) in enumerate(zip(index, greedy_texts, strict=True)):
                    if name == "base":
                        base_greedy[li] = t
                        base_raw[li] = (raw_texts[k], raw_greedy[k])
                per_line: dict[int, dict[str, str]] = defaultdict(dict)
                for (li, name), t in zip(index, texts, strict=True):
                    per_line[li][name] = t
                for li, g in enumerate(lines):
                    vs = per_line[li]
                    base = vs.get("base", "")
                    changed = [n for n, t in vs.items() if n != "base"
                               and norm_text(t) != norm_text(base)]
                    row = {"dataset": ds, "page": s.id, "line": li,
                           "group": groups.get((ds, s.id), f"page:{s.id}"),
                           "language": s.language, "kind": s.kind, "gt": g["text"],
                           "hyp": base, "hyp_greedy": base_greedy.get(li, base),
                           "hyp_raw": base_raw.get(li, ("", ""))[0],
                           "hyp_greedy_raw": base_raw.get(li, ("", ""))[1],
                           "greedy_exact": int(norm_text(base_greedy.get(li, base))
                                               == norm_text(g["text"])),
                           **line_scores(g["text"], base),
                           "variants": len(vs) - 1, "variants_changed": len(changed),
                           "unstable": int(bool(changed)),
                           "variant_exact": sum(norm_text(t) == norm_text(g["text"])
                                                for n, t in vs.items() if n != "base"),
                           "changed_variants": changed[:8]}
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                if (k + 1) % 10 == 0 or k + 1 == len(samples):
                    log(f"[receval] {ds}: {k + 1}/{len(samples)} pages")
    meta["skipped"] = dict(meta["skipped"])  # type: ignore[call-overload]
    (out / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                  encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summarize(out / "lines.jsonl"), indent=2,
                                                 ensure_ascii=False), encoding="utf-8")
    return out


def summarize(lines_file: Path) -> dict[str, Any]:
    from document_intelligence.evaluation.stats import group_bootstrap_ratio

    rows = [json.loads(x) for x in lines_file.read_text(encoding="utf-8").splitlines() if x]
    out: dict[str, Any] = {}
    keys: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        keys[r["dataset"]].append(r)
        keys[f"{r['dataset']}|{r['language']}"].append(r)
    for k, rs in sorted(keys.items()):
        g = [r["group"] for r in rs]
        cer = group_bootstrap_ratio(g, [r["ed"] for r in rs], [r["ref"] for r in rs],
                                    n_boot=2000)
        tp = sum(r["ws_tp"] for r in rs)
        fp = sum(r["ws_fp"] for r in rs)
        fn = sum(r["ws_fn"] for r in rs)
        p = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        res = {"lines": len(rs), "groups": len(set(g)), "cer": cer["estimate"],
               "cer_ci95": cer["ci"],
               "jamo_cer": (sum(r["jamo_ed"] for r in rs) / max(1, sum(r["jamo_ref"]
                                                                     for r in rs))),
               "line_exact": sum(r["exact"] for r in rs) / len(rs),
               "ws": {"precision": p, "recall": rc,
                      "f1": (2 * p * rc / (p + rc)) if p and rc else None}}
        jit = [r for r in rs if r["variants"]]
        if jit:
            un = group_bootstrap_ratio([r["group"] for r in jit], [r["unstable"] for r in jit],
                                       [1] * len(jit), n_boot=2000)
            res["jitter"] = {
                "lines": len(jit), "unstable_rate": un["estimate"], "unstable_ci95": un["ci"],
                "variant_change_rate": sum(r["variants_changed"] for r in jit)
                / max(1, sum(r["variants"] for r in jit)),
                "unstable_given_base_exact": _rate([r for r in jit if r["exact"]]),
                "unstable_given_base_wrong": _rate([r for r in jit if not r["exact"]]),
                "some_variant_exact_when_base_wrong": (
                    sum(1 for r in jit if not r["exact"] and r["variant_exact"])
                    / max(1, sum(1 for r in jit if not r["exact"])))}
        out[k] = res
    return out


def _rate(rs: list[dict[str, Any]]) -> float | None:
    return sum(r["unstable"] for r in rs) / len(rs) if rs else None
