"""OCR error distribution for DocOCR v0.2 Stage A (A-7; requirement §10, approval §5·§9).

Reads saved predictions of one system (``pages.jsonl`` of a run, no re-inference) and, when
given, a GT-crop ``receval`` run (crop-boundary instability). Everything decidable from the
data is classified automatically; what is not decidable is listed as such.

**KDoc presence failures** (unit = verified ``text_present`` test, page-level text). Mutually
exclusive causes in this priority order:

1. ``uncoverable`` — the test contains a character the recogniser's dictionary cannot emit
   (neither the character nor its NFD decomposition is in the charset): a vocabulary limit.
2. ``spacing_only`` — the test passes once *all* whitespace is removed from both the test and
   the OCR text. (This is the "띄어쓰기 54%" definition of v0.1: ``spacing_only / failures``.)
3. ``missing`` — best substring edit distance > 50 % of the test length: the text is
   essentially absent (detection miss, reading-order break, or a long misread).
4. ``other`` — a near match with character errors; sub-typed by the classes of the edited
   characters in the best alignment (hangul / jamo-near / latin / digit / punct_symbol).

**Line-level sets** (smoke exact quads, DocLayNet automatic rectangles): missing detection
(GT unmatched at IoU 0.5), false positive (prediction unmatched), incorrect polygon (matched
at IoU 0.3 but not 0.5), character substitution / insertion / deletion, Korean jamo error
(substituted syllables sharing >= 2 jamo), number error (numeric token changed), mixed-language
line error, truncation (deletion at the first/last character), adjacent contamination
(insertion at the first/last character), Unicode normalisation (equal after NFKC only),
whitespace (only spaces differ), small text (GT box height < 20 px at 200 DPI), rotated /
low-resolution text (smoke kinds).

**Not decidable here**: reading order (only page CER − aligned CER gap on smoke), incorrect CTC
decoding (needs logits; EXP-004 compares greedy and beam), crop boundary (needs ``receval``
jitter, reported when given).

**Image quality** per page: Laplacian variance (blur), RMS contrast, noise (MAD of a 3×3
high-pass), median GT/prediction line height. Failure rates per quartile decide whether
EXP-001 (adaptive preprocessing) runs (approval D13: low-quality quartile >= 2× top quartile).
"""

from __future__ import annotations

import json
import re
import statistics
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
from document_intelligence.evaluation.metrics.ocr_ext import (
    align_ops,
    char_class,
    numeric_tokens,
    whitespace_counts,
)
from document_intelligence.evaluation.ocr_data import OCRSample, load_samples, sample_image_path

SMALL_TEXT_PX = 20.0
HANGUL_BASE = 0xAC00


def _jamo(c: str) -> tuple[int, int, int] | None:
    o = ord(c) - HANGUL_BASE
    if not 0 <= o < 11172:
        return None
    return o // 588, (o % 588) // 28, o % 28


def jamo_near(a: str, b: str) -> bool:
    ja, jb = _jamo(a), _jamo(b)
    return ja is not None and jb is not None and sum(x == y for x, y in zip(ja, jb,
                                                                           strict=True)) >= 2


def best_substring_alignment(needle: str, hay: str) -> tuple[int, list[tuple[str, str | None,
                                                                              str | None]]]:
    """Semi-global alignment (free start/end in ``hay``) with backtrace."""
    n, m = len(needle), len(hay)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for i in range(1, n + 1):
        a = needle[i - 1]
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a != hay[j - 1]))
    j = min(range(m + 1), key=lambda k: d[n][k])
    best = d[n][j]
    i = n
    ops: list[tuple[str, str | None, str | None]] = []
    while i > 0:
        if j > 0 and d[i][j] == d[i - 1][j - 1] + (needle[i - 1] != hay[j - 1]):
            ops.append(("=" if needle[i - 1] == hay[j - 1] else "S", needle[i - 1], hay[j - 1]))
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", needle[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hay[j - 1]))
            j -= 1
    return best, ops[::-1]


def _uncoverable(text: str, charset: set[str] | None) -> list[str]:
    if charset is None:
        return []
    return sorted({c for c in text if not c.isspace() and c not in charset
                   and not all(x in charset for x in unicodedata.normalize("NFD", c))})


def kdoc_failures(rows: list[dict[str, Any]], samples: dict[str, OCRSample],
                  charset: set[str] | None) -> dict[str, Any]:
    cause: Counter[str] = Counter()
    by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    other_sub: Counter[str] = Counter()
    missing_chars: Counter[str] = Counter()
    missing_by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    only_vocab = 0
    numeric: Counter[str] = Counter()
    amount: Counter[str] = Counter()
    ws_dir: Counter[str] = Counter()
    per_test: list[dict[str, Any]] = []
    for r in rows:
        s = samples[r["id"]]
        hyp = "\n".join(p["text"] for p in r["pred"])
        hyp_n = norm_text(hyp)
        for t in s.presence or []:
            text = norm_text(t["text"])
            ok, dist = presence_pass(t["text"], hyp, t["max_diffs"], t["case_sensitive"])
            has_num = any(c.isdigit() for c in text)
            is_amount = bool(re.search(r"\d[\d,.]*\s*(원|%|천|만|억|백만|달러|명|건|개|년|월|일)",
                                       text))
            if has_num:
                numeric["total"] += 1
            if is_amount:
                amount["total"] += 1
            rec = {"page": r["id"], "test": t.get("id"), "category": s.kind, "ok": ok,
                   "dist": dist, "len": len(text)}
            if ok:
                cause["pass"] += 1
                by_cat[s.kind]["pass"] += 1
                per_test.append({**rec, "cause": "pass"})
                continue
            miss = _uncoverable(text, charset)
            if miss:
                c = "uncoverable"
                missing_chars.update(miss)
                missing_by_cat[s.kind].update(miss)
                # optimistic upper bound: the test would pass if every occurrence of an
                # uncoverable character were read correctly and caused one of the edits
                if dist - sum(1 for ch in text if ch in miss) <= t["max_diffs"]:
                    only_vocab += 1
            else:
                nows_ok, _ = presence_pass("".join(text.split()), "".join(hyp.split()),
                                           t["max_diffs"], t["case_sensitive"])
                if nows_ok:
                    c = "spacing_only"
                    _, ops = best_substring_alignment(text, hyp_n)
                    ws_dir["missing_space"] += sum(1 for o, a, _b in ops if o == "D" and a == " ")
                    ws_dir["extra_space"] += sum(1 for o, _a, b in ops if o == "I" and b == " ")
                    ws_dir["space_vs_char"] += sum(1 for o, a, b in ops if o == "S" and
                                                   (a == " " or b == " "))
                elif dist > 0.5 * max(1, len(text)):
                    c = "missing"
                else:
                    c = "other"
                    _, ops = best_substring_alignment(text, hyp_n)
                    kinds = set()
                    for o, a, b in ops:
                        if o == "S" and a and b:
                            kinds.add("jamo_near" if jamo_near(a, b) else char_class(a))
                        elif o == "D" and a:
                            kinds.add(f"del:{char_class(a)}")
                        elif o == "I" and b:
                            kinds.add(f"ins:{char_class(b)}")
                    for k in kinds:
                        other_sub[k] += 1
            cause[c] += 1
            by_cat[s.kind][c] += 1
            if has_num:
                numeric[c] += 1
            if is_amount:
                amount[c] += 1
            per_test.append({**rec, "cause": c})
    total = sum(cause.values())
    fails = total - cause["pass"]
    return {
        "tests": total, "passed": cause["pass"], "failed": fails,
        "causes": dict(cause),
        "cause_share_of_failures": {k: v / fails for k, v in cause.items() if k != "pass"}
        if fails else {},
        "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
        "other_subtypes_tests": dict(other_sub.most_common()),
        "whitespace_ops_in_spacing_only": dict(ws_dir),
        "vocabulary": {"missing_chars": missing_chars.most_common(),
                       "missing_chars_by_category": {k: v.most_common(10) for k, v in
                                                     sorted(missing_by_cat.items())},
                       "tests_failing_with_uncoverable": cause["uncoverable"],
                       "upper_bound_pass_rate_if_vocab_fixed":
                           (cause["pass"] + only_vocab) / total if total else None,
                       "tests_explained_by_vocab_only": only_vocab},
        "numeric_tests": dict(numeric), "amount_like_tests": dict(amount),
        "per_test": per_test,
    }


def line_level(rows: list[dict[str, Any]], samples: dict[str, OCRSample],
               unstable: dict[tuple[str, int], int] | None = None) -> dict[str, Any]:
    c: Counter[str] = Counter()
    by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    by_kind: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        s = samples[r["id"]]
        gt = [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True), g.get("ignore", False))
              for g in (s.gt_lines or [])]
        valid = [g for g in gt if not g.ignore and norm_text(g.text)]
        pred = [PredLineBox(p["quad"], p["text"]) for p in r["pred"]]
        m5 = match(valid, pred, 0.5)
        m3 = {i for i, _, _ in match(valid, pred, 0.3)}
        mg = {i for i, _, _ in m5}
        mp = {j for _, j, _ in m5}
        for i, g in enumerate(valid):
            ref = norm_text(g.text)
            h_px = max(y for _, y in g.quad) - min(y for _, y in g.quad)
            tags = set()
            if h_px < SMALL_TEXT_PX:
                tags.add("small_text")
            if any(char_class(ch) == "hangul" for ch in ref) and any(
                    char_class(ch) == "latin" for ch in ref):
                tags.add("mixed_language_line")
            for t in tags:
                c[f"lines:{t}"] += 1
            c["gt_lines"] += 1
            by_lang[s.language]["gt_lines"] += 1
            by_kind[s.kind]["gt_lines"] += 1
            if i not in mg:
                key = "incorrect_polygon" if i in m3 else "missing_detection"
                c[key] += 1
                by_lang[s.language][key] += 1
                by_kind[s.kind][key] += 1
                for t in tags:
                    c[f"{t}:{key}"] += 1
                continue
        for i, j, _ in m5:
            ref, hyp = norm_text(valid[i].text), norm_text(pred[j].text)
            if ref == hyp:
                c["exact"] += 1
                by_lang[s.language]["exact"] += 1
                by_kind[s.kind]["exact"] += 1
                continue
            c["wrong_text"] += 1
            by_lang[s.language]["wrong_text"] += 1
            by_kind[s.kind]["wrong_text"] += 1
            kinds = set()
            if "".join(ref.split()) == "".join(hyp.split()):
                kinds.add("whitespace_only")
            if unicodedata.normalize("NFKC", ref) == unicodedata.normalize("NFKC", hyp):
                kinds.add("unicode_normalization")
            ops = align_ops(ref, hyp)
            for k, (o, a, b) in enumerate(ops):
                ra = ref[a] if a is not None else None
                hb = hyp[b] if b is not None else None
                edge = k == 0 or k == len(ops) - 1
                if o == "S" and ra and hb:
                    kinds.add("substitution")
                    if jamo_near(ra, hb):
                        kinds.add("korean_jamo")
                elif o == "D":
                    kinds.add("deletion")
                    if edge:
                        kinds.add("truncation_edge")
                elif o == "I":
                    kinds.add("insertion")
                    if edge:
                        kinds.add("contamination_edge")
            if Counter(numeric_tokens(ref)) != Counter(numeric_tokens(hyp)):
                kinds.add("number")
            if any(char_class(ch) == "hangul" for ch in ref) and any(
                    char_class(ch) == "latin" for ch in ref):
                kinds.add("mixed_language")
            _tp, fp, fn = whitespace_counts(ref, hyp)
            if fp or fn:
                kinds.add("whitespace_any")
            if unstable is not None and unstable.get((r["id"], i)):
                kinds.add("crop_unstable")
            if s.kind in ("rotated_90", "skewed"):
                kinds.add(f"kind:{s.kind}")
            for k2 in kinds:
                c[f"err:{k2}"] += 1
                by_kind[s.kind][f"err:{k2}"] += 1
        c["false_positive"] += sum(1 for j in range(len(pred)) if j not in mp)
    return {"counts": dict(sorted(c.items())),
            "by_language": {k: dict(v) for k, v in sorted(by_lang.items())},
            "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())}}


def image_quality(s: OCRSample) -> dict[str, float]:
    import cv2
    import numpy as np

    img = cv2.imread(str(sample_image_path(s)), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {}
    f = img.astype(np.float32)
    lap = float(cv2.Laplacian(f, cv2.CV_32F).var())
    contrast = float(f.std())
    hp = f - cv2.blur(f, (3, 3))
    noise = float(np.median(np.abs(hp - np.median(hp))) * 1.4826)
    heights = [max(y for _, y in g["quad"]) - min(y for _, y in g["quad"])
               for g in (s.gt_lines or [])]
    return {"laplacian_var": lap, "rms_contrast": contrast, "noise_mad": noise,
            "median_gt_line_h": float(statistics.median(heights)) if heights else float("nan")}


def quality_quartiles(pages: list[dict[str, Any]], key: str, fail_key: str,
                      total_key: str) -> dict[str, Any]:
    vals = sorted(p[key] for p in pages if p.get(key) is not None)
    if len(vals) < 4:
        return {}
    qs = [vals[int(len(vals) * q)] for q in (0.25, 0.5, 0.75)]
    out = {}
    for name, lo, hi in (("q1_low", -1e18, qs[0]), ("q2", qs[0], qs[1]), ("q3", qs[1], qs[2]),
                         ("q4_high", qs[2], 1e18)):
        ps = [p for p in pages if (p.get(key) is not None and lo <= p[key] < hi)
              or (name == "q4_high" and p.get(key) == vals[-1])]
        f = sum(p[fail_key] for p in ps)
        t = sum(p[total_key] for p in ps)
        out[name] = {"pages": len(ps), "fail_rate": f / t if t else None}
    return {"cuts": qs, "quartiles": out}


def analyze_run(run_dir: Path, system: str, *, receval_dir: Path | None = None,
                charset: set[str] | None = None, quality: bool = True) -> dict[str, Any]:
    f = run_dir / "pages.v0.2.jsonl"
    if not f.is_file():
        f = run_dir / "pages.jsonl"
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    from document_intelligence.evaluation.ocr_profiles import drop_sealed_rows

    rows, sealed_dropped = drop_sealed_rows([r for r in rows if r["system"] == system])
    unstable: dict[str, dict[tuple[str, int], int]] = defaultdict(dict)
    if receval_dir is not None:
        for x in (receval_dir / "lines.jsonl").read_text(encoding="utf-8").splitlines():
            if x:
                rr = json.loads(x)
                unstable[rr["dataset"]][(rr["page"], rr["line"])] = rr["unstable"]
    out: dict[str, Any] = {"system": system, "run": run_dir.name, "source": f.name,
                           "sealed_rows_dropped": sealed_dropped, "datasets": {}}
    for ds in sorted({r["dataset"] for r in rows}):
        samples = {s.id: s for s in load_samples(ds)}
        rs = [r for r in rows if r["dataset"] == ds]
        res: dict[str, Any] = {"pages": len(rs)}
        if any(samples[r["id"]].presence for r in rs):
            res["kdoc"] = kdoc_failures(rs, samples, charset)
        if any(samples[r["id"]].gt_lines for r in rs):
            res["lines"] = line_level(rs, samples, unstable.get(ds) if receval_dir else None)
        if quality:
            pages = []
            for r in rs:
                s = samples[r["id"]]
                q = image_quality(s)
                m = r["metrics"]
                if "presence" in m:
                    q.update(fail=m["presence"]["total"] - m["presence"]["passed"],
                             total=m["presence"]["total"])
                elif "lines" in m:
                    q.update(fail=m["lines"]["aligned_ed"], total=m["lines"]["aligned_ref_chars"])
                pages.append({"id": r["id"], "kind": s.kind, **q})
            res["quality_pages"] = pages
            res["quality_by_quartile"] = {
                k: quality_quartiles(pages, k, "fail", "total")
                for k in ("laplacian_var", "rms_contrast", "noise_mad")}
        out["datasets"][ds] = res
    return out


def charset_of(model_dir: Path) -> set[str]:
    from document_intelligence.adapters.ocr.ppocr_onnx import load_yml

    chars = load_yml(model_dir / "inference.yml")["PostProcess"]["character_dict"]
    return {str(c) for c in chars} | {" "}
