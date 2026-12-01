"""Uncertainty for OCR comparisons: document-group bootstrap and minimum detectable effect.

Metrics are ratio estimators ``Σ num / Σ den`` over pages (CER = edits / reference chars,
presence pass rate = passed / tests, ...). Pages of one source document (and repeated
measurements of one line, e.g. crop jitter) are not independent, so the resampling unit is the
**document group** (KDoc ``source_url``, DocLayNet ``original_filename``, smoke ``doc_id``):

* :func:`group_bootstrap_ratio` — percentile CI of one system's ratio.
* :func:`paired_group_bootstrap` — two systems on the *same* pages; each bootstrap replicate
  draws groups with replacement and recomputes both ratios on the same draw, so the CI of the
  difference keeps the pairing (page difficulty cancels).
* :func:`mde_paired` — minimum detectable effect of the paired design at α (two-sided) and
  power, from the bootstrap standard error: ``(z_{1-α/2} + z_{power}) · SE`` (normal
  approximation; reported with the number of groups so a small-sample MDE is read as such).

Everything is deterministic given ``seed`` (recorded in the result). numpy only.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

DEFAULT_BOOT = 10_000
DEFAULT_SEED = 20261201
# Below this many document groups a percentile bootstrap CI (and an MDE from it) is not
# meaningful: with one group every replicate is identical, with 2-4 groups the replicate
# distribution has only a handful of distinct values. Results then carry the point estimate
# and ``insufficient_groups`` instead of a CI (review H5).
MIN_GROUPS = 5


def _group_sums(groups: Sequence[str], *cols: Sequence[float]) -> tuple[list[str], Any]:
    import numpy as np

    keys = sorted(set(groups))
    idx = {k: i for i, k in enumerate(keys)}
    out = np.zeros((len(cols), len(keys)), dtype=np.float64)
    for r, g in enumerate(groups):
        for c, col in enumerate(cols):
            out[c, idx[g]] += float(col[r])
    return keys, out


def _draws(n_groups: int, n_boot: int, seed: int) -> Any:
    """Bootstrap count matrix (n_boot × n_groups): how often each group is drawn."""
    import numpy as np

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_groups, size=(n_boot, n_groups))
    counts = np.zeros((n_boot, n_groups), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), n_groups)
    np.add.at(counts, (rows, picks.ravel()), 1.0)
    return counts


def group_bootstrap_ratio(groups: Sequence[str], num: Sequence[float], den: Sequence[float],
                          *, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED,
                          alpha: float = 0.05) -> dict[str, Any]:
    import numpy as np

    keys, s = _group_sums(groups, num, den)
    if not keys or s[1].sum() == 0:
        return {"estimate": None, "ci": [None, None], "groups": len(keys), "n_boot": n_boot,
                "seed": seed, "insufficient_groups": True}
    if len(keys) < MIN_GROUPS:
        return {"estimate": float(s[0].sum() / s[1].sum()), "ci": [None, None], "se": None,
                "groups": len(keys), "units": len(groups), "insufficient_groups": True,
                "min_groups": MIN_GROUPS}
    c = _draws(len(keys), n_boot, seed)
    n, d = c @ s[0], c @ s[1]
    reps = np.divide(n, d, out=np.full_like(n, np.nan), where=d > 0)
    reps = reps[~np.isnan(reps)]
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(s[0].sum() / s[1].sum()), "ci": [float(lo), float(hi)],
            "se": float(reps.std(ddof=1)), "groups": len(keys), "units": len(groups),
            "n_boot": n_boot, "seed": seed, "alpha": alpha, "insufficient_groups": False}


def paired_group_bootstrap(groups: Sequence[str], num_a: Sequence[float],
                           den_a: Sequence[float], num_b: Sequence[float],
                           den_b: Sequence[float], *, n_boot: int = DEFAULT_BOOT,
                           seed: int = DEFAULT_SEED, alpha: float = 0.05,
                           power: float = 0.8) -> dict[str, Any]:
    """CI of ``ratio_b − ratio_a`` on paired units grouped by document. ``p_le_0`` is the
    bootstrap share of replicates with difference <= 0 (a one-sided support measure, not a
    calibrated p-value)."""
    import numpy as np

    keys, s = _group_sums(groups, num_a, den_a, num_b, den_b)
    if not keys or s[1].sum() == 0 or s[3].sum() == 0:
        return {"diff": None, "ci": [None, None], "groups": len(keys), "mde": None,
                "insufficient_groups": True}
    if len(keys) < MIN_GROUPS:
        ra0, rb0 = s[0].sum() / s[1].sum(), s[2].sum() / s[3].sum()
        return {"a": float(ra0), "b": float(rb0), "diff": float(rb0 - ra0),
                "ci": [None, None], "se": None, "mde": None, "groups": len(keys),
                "units": len(groups), "insufficient_groups": True, "min_groups": MIN_GROUPS,
                "ci_excludes_0": False}
    c = _draws(len(keys), n_boot, seed)
    na, da, nb, db = (c @ s[k] for k in range(4))
    ok = (da > 0) & (db > 0)
    diff = nb[ok] / db[ok] - na[ok] / da[ok]
    lo, hi = np.quantile(diff, [alpha / 2, 1 - alpha / 2])
    ra, rb = s[0].sum() / s[1].sum(), s[2].sum() / s[3].sum()
    se = float(diff.std(ddof=1))
    return {"a": float(ra), "b": float(rb), "diff": float(rb - ra), "ci": [float(lo), float(hi)],
            "se": se, "p_le_0": float((diff <= 0).mean()), "p_ge_0": float((diff >= 0).mean()),
            "mde": mde_from_se(se, alpha, power), "groups": len(keys), "units": len(groups),
            "n_boot": n_boot, "seed": seed, "alpha": alpha, "power": power,
            "ci_excludes_0": bool(lo > 0 or hi < 0), "insufficient_groups": False}


def mde_from_se(se: float, alpha: float = 0.05, power: float = 0.8) -> float:
    nd = NormalDist()
    return (nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)) * se


def mde_paired(groups: Sequence[str], num_a: Sequence[float], den_a: Sequence[float],
               num_b: Sequence[float], den_b: Sequence[float], **kw: Any) -> float | None:
    r = paired_group_bootstrap(groups, num_a, den_a, num_b, den_b, **kw)
    return r.get("mde")


def cluster_sizes(groups: Sequence[str]) -> dict[str, Any]:
    from collections import Counter

    c = Counter(groups)
    v = sorted(c.values(), reverse=True)
    return {"groups": len(c), "units": len(groups), "largest_group": v[0] if v else 0,
            "largest_share": (v[0] / len(groups)) if groups else None}
