"""EXP-010: confidence calibration — data collection, calibrators, metrics (R-017).

Units (kept separate, never mixed): recognition line level on GT crops, recognition character
level, detection box level, end-to-end line level, and a KDoc presence-test proxy (KDoc has no
line boxes). Owner decision 2026-12-01: KDoc never fits a calibrator; it only evaluates a fixed
one. Raw confidences are model-specific (CLAUDE.md rule 3: never compared across models).

Calibrators are small and dependency-free: Platt scaling (logistic regression on
``logit(score)``, 2 parameters, Newton steps) and isotonic regression (pool-adjacent-violators).
Document text is never logged; records keep texts only in memory / git-ignored raw files.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

EPS = 1e-6


# --------------------------------------------------------------------------- metrics


def _arr(x: Sequence[float]) -> Any:
    import numpy as np

    return np.asarray(x, dtype=np.float64)


def ece(conf: Sequence[float], correct: Sequence[float], bins: int = 15,
        equal_mass: bool = False) -> float:
    """Expected calibration error: sum_b |acc_b - conf_b| * n_b / n."""
    import numpy as np

    c, y = _arr(conf), _arr(correct)
    if len(c) == 0:
        return float("nan")
    if equal_mass:
        order = np.argsort(c, kind="stable")
        parts = np.array_split(order, min(bins, len(c)))
    else:
        idx = np.minimum((c * bins).astype(int), bins - 1)
        parts = [np.flatnonzero(idx == b) for b in range(bins)]
    return float(sum(abs(y[p].mean() - c[p].mean()) * len(p) for p in parts if len(p)) / len(c))


def reliability(conf: Sequence[float], correct: Sequence[float], bins: int = 15
                ) -> list[dict[str, float]]:
    import numpy as np

    c, y = _arr(conf), _arr(correct)
    idx = np.minimum((c * bins).astype(int), bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"lo": b / bins, "hi": (b + 1) / bins, "n": int(m.sum()),
                        "conf": float(c[m].mean()), "acc": float(y[m].mean())})
    return out


def brier(conf: Sequence[float], correct: Sequence[float]) -> float:
    c, y = _arr(conf), _arr(correct)
    return float(((c - y) ** 2).mean()) if len(c) else float("nan")


def auroc(score: Sequence[float], positive: Sequence[float]) -> float:
    """Probability that a random positive scores higher than a random negative (ties 1/2).
    With ``positive = correct`` this is the error-detection AUROC of the confidence."""
    import numpy as np

    s, y = _arr(score), _arr(positive).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):  # average ranks of ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def risk_coverage(conf: Sequence[float], correct: Sequence[float]) -> dict[str, Any]:
    """AURC (mean selective risk over coverage when keeping the most confident first) and the
    coverage reachable at 95 % / 98 % precision."""
    import numpy as np

    c, y = _arr(conf), _arr(correct)
    if len(c) == 0:
        return {"aurc": float("nan")}
    order = np.argsort(-c, kind="stable")
    cum_err = np.cumsum(1 - y[order])
    k = np.arange(1, len(c) + 1)
    risk = cum_err / k
    out: dict[str, Any] = {"aurc": float(risk.mean())}
    for p in (0.95, 0.98):
        ok = np.flatnonzero(risk <= 1 - p)
        out[f"coverage_at_{int(p * 100)}"] = float((int(ok[-1]) + 1) / len(c)) if len(ok) else 0.0
    return out


def summary(conf: Sequence[float], correct: Sequence[float]) -> dict[str, Any]:
    y = _arr(correct)
    return {"n": len(y), "accuracy": float(y.mean()) if len(y) else None,
            "mean_conf": float(_arr(conf).mean()) if len(y) else None,
            "ece": ece(conf, correct), "ece_mass": ece(conf, correct, equal_mass=True),
            "brier": brier(conf, correct), "auroc": auroc(conf, correct),
            **risk_coverage(conf, correct)}


# --------------------------------------------------------------------------- calibrators


@dataclass
class Platt:
    """``p = sigmoid(a * logit(x) + b)`` fitted by Newton-Raphson on the log loss."""

    a: float = 1.0
    b: float = 0.0
    method: str = "platt"

    def fit(self, x: Sequence[float], y: Sequence[float]) -> Platt:
        """Newton-Raphson with step halving on the log loss and Platt's smoothed targets
        ``t+ = (N+ + 1) / (N+ + 2)``, ``t- = 1 / (N- + 2)`` (Platt 1999; Lin, Lin & Weng 2007).
        The first version took undamped Newton steps and diverged (a ~ 5e10) on recogniser
        confidences concentrated near 1 (EXP-010 run 1; reproduction test)."""
        import numpy as np

        z = np.log(np.clip(_arr(x), EPS, 1 - EPS) / (1 - np.clip(_arr(x), EPS, 1 - EPS)))
        yv = _arr(y)
        n_pos, n_neg = float(yv.sum()), float(len(yv) - yv.sum())
        t = np.where(yv > 0.5, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

        def loss(w: Any) -> float:
            f = w[0] * z + w[1]
            # log(1 + e^f) - t f, computed stably
            return float((np.logaddexp(0.0, f) - t * f).sum())

        w = np.array([1.0, 0.0])
        cur = loss(w)
        for _ in range(200):
            p = 1 / (1 + np.exp(-np.clip(w[0] * z + w[1], -700, 700)))
            g = np.array([((p - t) * z).sum(), (p - t).sum()])
            r = p * (1 - p) + 1e-12
            h = np.array([[(r * z * z).sum(), (r * z).sum()], [(r * z).sum(), r.sum()]])
            step = np.linalg.solve(h + np.eye(2) * 1e-9, g)
            lam = 1.0
            while lam > 1e-10:
                cand = w - lam * step
                new = loss(cand)
                if new <= cur:
                    break
                lam /= 2
            else:
                break
            if abs(cur - new) < 1e-12 * max(1.0, abs(cur)):
                w, cur = cand, new
                break
            w, cur = cand, new
        self.a, self.b = float(w[0]), float(w[1])
        return self

    def predict(self, x: Sequence[float]) -> Any:
        import numpy as np

        c = np.clip(_arr(x), EPS, 1 - EPS)
        return 1 / (1 + np.exp(-np.clip(self.a * np.log(c / (1 - c)) + self.b, -700, 700)))

    def to_dict(self) -> dict[str, Any]:
        return {"method": "platt", "a": self.a, "b": self.b}


@dataclass
class Isotonic:
    """Non-decreasing step function fitted by pool-adjacent-violators; prediction interpolates
    linearly between block centres and is constant outside the fitted range."""

    xs: list[float] | None = None
    ys: list[float] | None = None
    method: str = "isotonic"

    def fit(self, x: Sequence[float], y: Sequence[float]) -> Isotonic:
        import numpy as np

        order = np.argsort(_arr(x), kind="stable")
        xv, yv = _arr(x)[order], _arr(y)[order]
        blocks: list[list[float]] = []  # [sum_y, count, sum_x]
        for xi, yi in zip(xv, yv, strict=True):
            blocks.append([yi, 1.0, xi])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
                s, n, sx = blocks.pop()
                blocks[-1][0] += s
                blocks[-1][1] += n
                blocks[-1][2] += sx
        self.xs = [b[2] / b[1] for b in blocks]
        self.ys = [b[0] / b[1] for b in blocks]
        return self

    def predict(self, x: Sequence[float]) -> Any:
        import numpy as np

        assert self.xs is not None and self.ys is not None  # noqa: S101 - fitted
        return np.interp(_arr(x), self.xs, self.ys)

    def to_dict(self) -> dict[str, Any]:
        return {"method": "isotonic", "xs": self.xs, "ys": self.ys}


def calibrator_from_dict(d: dict[str, Any]) -> Platt | Isotonic:
    if d["method"] == "platt":
        return Platt(a=d["a"], b=d["b"])
    return Isotonic(xs=list(d["xs"]), ys=list(d["ys"]))


METHODS: dict[str, Callable[[], Platt | Isotonic]] = {"platt": Platt, "isotonic": Isotonic}


def group_folds(groups: Sequence[str], k: int = 5, seed: int = 20261201) -> list[list[int]]:
    """Indices split into ``k`` folds by document group (deterministic)."""
    import random

    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)  # noqa: S311 - deterministic fold split, not security
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    folds: list[list[int]] = [[] for _ in range(k)]
    for i, g in enumerate(groups):
        folds[fold_of[g]].append(i)
    return folds


def select_calibrator(records: list[dict[str, Any]], features: Sequence[str],
                      methods: Sequence[str] = ("platt", "isotonic"), k: int = 5
                      ) -> dict[str, Any]:
    """Choose (feature, method) by k-fold document-group cross-validated Brier on the FIT set
    only (pre-registered); ties -> fewer parameters (Platt before isotonic)."""
    groups = [r["group"] for r in records]
    y = [float(r["correct"]) for r in records]
    folds = group_folds(groups, k)
    table: dict[str, float] = {}
    for f in features:
        x = [float(r[f]) for r in records]
        for m in methods:
            pred = [0.0] * len(x)
            for fold in folds:
                if not fold:
                    continue
                test = set(fold)
                tr = [i for i in range(len(x)) if i not in test]
                cal = METHODS[m]().fit([x[i] for i in tr], [y[i] for i in tr])
                p = cal.predict([x[i] for i in fold])
                for j, i in enumerate(fold):
                    pred[i] = float(p[j])
            table[f"{f}|{m}"] = brier(pred, y)
    order = {"platt": 0, "isotonic": 1}
    best = min(table, key=lambda key: (round(table[key], 6), order[key.split("|")[1]]))
    f, m = best.split("|")
    cal = METHODS[m]().fit([float(r[f]) for r in records], y)
    return {"feature": f, "method": m, "cv_brier": table, "calibrator": cal.to_dict()}


def group_bootstrap_diff(records: list[dict[str, Any]], stat: Callable[[list[dict[str, Any]]],
                         float], n: int = 10_000, seed: int = 20261201,
                         min_groups: int = 5) -> dict[str, Any]:
    """Bootstrap over document groups of ``stat(records)`` (e.g. ECE_raw - ECE_calibrated)."""
    import random

    by: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by.setdefault(r["group"], []).append(r)
    keys = sorted(by)
    point = stat(records)
    if len(keys) < min_groups:
        return {"point": point, "ci": [None, None], "groups": len(keys),
                "verdict": f"insufficient groups (n={len(keys)} < {min_groups})"}
    rng = random.Random(seed)  # noqa: S311 - deterministic bootstrap, not security
    vals = []
    for _ in range(n):
        sample = [r for g in (rng.choice(keys) for _ in keys) for r in by[g]]
        v = stat(sample)
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
    verdict = "improved" if lo > 0 else "worse" if hi < 0 else "inconclusive (CI includes 0)"
    return {"point": point, "ci": [lo, hi], "groups": len(keys), "verdict": verdict}


# --------------------------------------------------------------------------- collection


def _align_correct(hyp: str, ref: str) -> list[int]:
    """1 for every hyp character aligned to an equal ref character (Levenshtein alignment)."""
    n, m = len(hyp), len(ref)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]))
    out = [0] * n
    i, j = n, m
    while i > 0 and j > 0:
        if d[i][j] == d[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]):
            out[i - 1] = int(hyp[i - 1] == ref[j - 1])
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def _line_features(char_probs: Sequence[float]) -> dict[str, float]:
    if not char_probs:
        return {"mean": 0.0, "min": 0.0, "geo": 0.0}
    logs = [math.log(max(p, 1e-12)) for p in char_probs]
    return {"mean": sum(char_probs) / len(char_probs), "min": min(char_probs),
            "geo": math.exp(sum(logs) / len(logs))}


def collect_gtcrop(samples: list[Any], engine: Any, group_of: Callable[[Any], str]
                   ) -> list[dict[str, Any]]:
    """Recognition on GT line crops (default crop policy and batching), one record per line."""
    import unicodedata

    from document_intelligence.evaluation.metrics.ocr import norm_text
    from document_intelligence.evaluation.ocr_bench import _load_rgb
    from document_intelligence.ocr.crop import crop_quad
    from document_intelligence.ocr.preprocess import ensure_bgr_u8

    out: list[dict[str, Any]] = []
    for s in samples:
        lines = [g for g in (s.gt_lines or []) if not g.get("ignore") and norm_text(g["text"])]
        if not lines:
            continue
        img = ensure_bgr_u8(_load_rgb(s))
        crops = [crop_quad(img, g["quad"]).image for g in lines]
        rec = engine.recognizer.recognize(crops)
        grp = group_of(s)
        for i, (g, h, raw) in enumerate(zip(lines, rec.hypotheses, rec.texts_raw, strict=True)):
            ref = unicodedata.normalize("NFC", g["text"])
            hyp = unicodedata.normalize("NFC", raw)
            out.append({"dataset": s.dataset, "page": s.id, "line": i, "group": grp,
                        "language": s.language, "kind": s.kind,
                        "correct": int(norm_text(raw) == norm_text(g["text"])),
                        **_line_features(h.char_probs), "chars": len(h.char_probs),
                        "char_probs": list(map(float, h.char_probs)),
                        "char_correct": (_align_correct(hyp, ref)
                                         if len(hyp) == len(h.char_probs) else None)})
    return out


def collect_e2e(samples: list[Any], engine: Any, group_of: Callable[[Any], str]
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """End-to-end: detection records (det_score, matched at IoU 0.5) and recognition records
    for matched lines (final text == GT text)."""
    from document_intelligence.evaluation.metrics.ocr import (
        GTLineBox,
        PredLineBox,
        match,
        norm_text,
    )
    from document_intelligence.evaluation.ocr_bench import _load_rgb

    det: list[dict[str, Any]] = []
    rec: list[dict[str, Any]] = []
    for s in samples:
        gts = [g for g in (s.gt_lines or []) if not g.get("ignore") and norm_text(g["text"])]
        if not gts:
            continue
        res = engine.ocr_image(_load_rgb(s))
        gt = [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True)) for g in gts]
        pred = [PredLineBox(ln.quad.tolist(), ln.text) for ln in res.lines]
        pairs = {j: i for i, j, _ in match(gt, pred, 0.5)}
        grp = group_of(s)
        for j, ln in enumerate(res.lines):
            base = {"dataset": s.dataset, "page": s.id, "group": grp, "language": s.language}
            det.append({**base, "det_score": float(ln.det_score), "correct": int(j in pairs)})
            if j in pairs:
                ok = norm_text(ln.text) == norm_text(gts[pairs[j]]["text"])
                rec.append({**base, **_line_features(ln.char_scores), "correct": int(ok)})
    return det, rec


def collect_kdoc_tests(samples: list[Any], engine: Any, group_of: Callable[[Any], str]
                       ) -> list[dict[str, Any]]:
    """KDoc presence-test proxy: per test, the predicted line with the smallest substring edit
    distance (located if <= half the test length); label = the test passes on the page text
    exactly as the benchmark scores it."""
    from document_intelligence.evaluation.metrics.ocr import (
        myers_substring_distance,
        norm_text,
        presence_pass,
    )
    from document_intelligence.evaluation.ocr_bench import _load_rgb

    out: list[dict[str, Any]] = []
    for s in samples:
        if not s.presence:
            continue
        res = engine.ocr_image(_load_rgb(s))
        hyp = "\n".join(ln.text for ln in res.lines)
        grp = group_of(s)
        for t in s.presence:
            ok, _ = presence_pass(t["text"], hyp, t["max_diffs"], t["case_sensitive"])
            needle = norm_text(t["text"])
            best, bj = None, -1
            for j, ln in enumerate(res.lines):
                dist = myers_substring_distance(needle, norm_text(ln.text))
                if best is None or dist < best:
                    best, bj = dist, j
            located = best is not None and best <= max(1, len(needle)) / 2
            feats = _line_features(res.lines[bj].char_scores) if bj >= 0 else _line_features([])
            out.append({"dataset": s.dataset, "page": s.id, "group": grp, "correct": int(ok),
                        "located": int(located), "distance": best, **feats})
    return out
