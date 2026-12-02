"""CTC decoding, implemented from the definitions in Graves et al. (2006).

Notation: the recogniser outputs ``y ∈ R^{T×C}``, a per-frame distribution over ``C``
classes (index 0 = blank). A *path* ``π ∈ {0..C-1}^T`` has probability ``∏_t y[t, π_t]``.
The collapse map ``B`` removes repeats, then blanks: ``B(a a – b – b) = "abb"``.
The probability of a label sequence ``l`` is the sum over all paths that collapse to it:
``p(l | y) = Σ_{π ∈ B^{-1}(l)} ∏_t y[t, π_t]``.

Provided here
* :func:`greedy_decode` — best *path* (argmax per frame, then ``B``). O(T·C). This is what
  PP-OCR uses. It is not the most likely *label sequence* in general.
* :func:`prefix_beam_search` — approximate best label sequence: keeps the ``beam`` most
  probable prefixes, each with separate "ends in blank" / "ends in non-blank" masses so that
  paths collapsing to the same prefix are merged (Hannun et al., 2014). Log-space.
* :func:`sequence_log_prob` — exact ``log p(l | y)`` with the CTC forward algorithm over the
  blank-extended label ``l' = (–, l1, –, l2, …, –)``. Used for confidence and in tests as
  the oracle that beam scores must match.

Confidence (docs/research/CTC_DECODING.md §4): PP-OCR reports the arithmetic mean of the
probability at the first frame of each emitted character. We return per-character
probabilities and several aggregates; raw scores are model-specific and are never compared
across models (CLAUDE.md rule 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    F32Array = NDArray[np.float32]
    F64Array = NDArray[np.float64]

NEG_INF = float("-inf")


@dataclass
class CTCHypothesis:
    indices: list[int]  # label indices (no blanks)
    char_probs: list[float]  # per emitted char: prob at its first frame (PP-OCR convention)
    char_max_probs: list[float]  # per emitted char: max prob over its frames
    char_frames: list[tuple[int, int]]  # [start, end) frame span of each char's run
    log_prob: float | None = None  # path log-prob (greedy) or label-sequence log-prob (beam)
    extras: dict[str, float] = field(default_factory=dict)

    @property
    def mean_conf(self) -> float:
        """PP-OCR compatible confidence: mean of first-frame probabilities (0 if empty)."""
        return float(sum(self.char_probs) / len(self.char_probs)) if self.char_probs else 0.0

    @property
    def min_conf(self) -> float:
        return float(min(self.char_probs)) if self.char_probs else 0.0

    @property
    def geo_mean_conf(self) -> float:
        if not self.char_probs:
            return 0.0
        return float(math.exp(sum(math.log(max(p, 1e-12)) for p in self.char_probs)
                              / len(self.char_probs)))


def _logsumexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def check_distribution(probs: F32Array, atol: float = 1e-3) -> bool:
    """True if each frame sums to 1 (softmax already applied inside the model)."""
    import numpy as np

    s = probs.sum(axis=-1)
    return bool(np.all(np.abs(s - 1.0) < atol))


def greedy_decode(probs: F32Array, blank: int = 0) -> list[CTCHypothesis]:
    """Best-path decoding for a batch ``N×T×C`` (or a single ``T×C``)."""
    import numpy as np

    p = probs[None] if probs.ndim == 2 else probs
    out: list[CTCHypothesis] = []
    if p.shape[1] == 0:  # zero frames (e.g. empty crop): the only path is empty
        return [CTCHypothesis([], [], [], [], 0.0) for _ in range(p.shape[0])]
    idx = p.argmax(axis=2)  # N×T
    mx = np.take_along_axis(p, idx[..., None], axis=2)[..., 0]  # N×T
    for n in range(p.shape[0]):
        out.append(_path_hypothesis(idx[n], mx[n], blank))
    return out


def _path_hypothesis(seq: object, prob: object, blank: int = 0) -> CTCHypothesis:
    """Collapse one best path (frame labels ``seq`` with their probabilities ``prob``)."""
    import numpy as np

    seq_a = np.asarray(seq)
    prob_a = np.asarray(prob)
    t_len = len(seq_a)
    # Run boundaries: a new run starts where the class changes.
    starts = np.flatnonzero(np.r_[True, seq_a[1:] != seq_a[:-1]])
    ends = np.r_[starts[1:], t_len]
    keep = seq_a[starts] != blank
    s_k, e_k = starts[keep], ends[keep]
    return CTCHypothesis(
        indices=[int(i) for i in seq_a[s_k]],
        char_probs=[float(prob_a[s]) for s in s_k],
        char_max_probs=[float(prob_a[s:e].max()) for s, e in zip(s_k, e_k, strict=True)],
        char_frames=[(int(s), int(e)) for s, e in zip(s_k, e_k, strict=True)],
        log_prob=float(np.log(np.maximum(prob_a, 1e-30)).sum()),
    )


def _space_bias_norm(probs: F32Array, space: int, e: float) -> F64Array:
    """Per-frame normaliser of the space-biased distribution, ``Z_t = Σ_c p_c + p_space (e^β−1)``
    (float64 accumulation). Shared by :func:`biased_greedy_line` and :func:`apply_space_bias` so
    both paths give bit-identical probabilities (review D8-1)."""
    import numpy as np

    z: F64Array = (probs.sum(axis=-1, dtype=np.float64)
                   + probs[..., space].astype(np.float64) * (e - 1.0))
    return z


def biased_greedy_line(probs: F32Array, space: int, beta: float, blank: int = 0
                       ) -> CTCHypothesis:
    """Greedy decoding of one line ``T×C`` under the space bias ``β`` (canonical definition,
    R-013 §5):

    * label of frame ``t`` = argmax over the unnormalised weights ``p_c · w_c`` with
      ``w_space = e^β`` and ``w_c = 1`` otherwise, compared exactly in float64, lowest class
      index on exact ties (numpy ``argmax`` convention). The normaliser is a common positive
      factor per frame and cannot change the order, so the label is decided before any
      rounding;
    * probability = ``float32(p_label · w_label / Z_t)``, ``Z_t`` from :func:`_space_bias_norm`.

    Only the space column is touched (no copy of the matrix): the best path changes only where
    the weighted space overtakes the best other class (β > 0) or where the space was best and
    another class reaches it (β < 0). The first version rounded a renormalised float32 matrix
    before the argmax; that creates ties the defined distribution does not have (review D8-1,
    quantified in R-013)."""
    import numpy as np

    if probs.shape[0] == 0:
        return CTCHypothesis([], [], [], [], 0.0)
    e = math.exp(beta)
    t = np.arange(probs.shape[0])
    idx = probs.argmax(axis=1)  # lowest index among exact float32 ties
    mx = probs[t, idx].astype(np.float64)
    ps = probs[:, space].astype(np.float64) * e
    is_sp = idx == space
    if beta > 0:
        # space overtakes the best class, or ties it and has the lower index
        take = (~is_sp) & ((ps > mx) | ((ps == mx) & (space < idx)))
        idx[take] = space
    elif beta < 0 and is_sp.any():
        rows = np.flatnonzero(is_sp)
        sub = probs[rows].copy()
        sub[:, space] = -1.0
        alt = sub.argmax(axis=1)  # best other class (lowest index among its ties)
        altv = sub[np.arange(len(rows)), alt].astype(np.float64)
        take = (altv > ps[rows]) | ((altv == ps[rows]) & (alt < space))
        idx[rows[take]] = alt[take]
    num = np.where(idx == space, ps, probs[t, idx].astype(np.float64))
    return _path_hypothesis(idx, (num / _space_bias_norm(probs, space, e)).astype(np.float32),
                            blank)


def sequence_log_prob(probs: F32Array, labels: list[int], blank: int = 0) -> float:
    """Exact ``log p(labels | probs)`` via the CTC forward (alpha) recursion.

    ``l'`` = blank-interleaved labels, length ``S = 2|l| + 1``.
    alpha[0, 0] = y[0, –], alpha[0, 1] = y[0, l1]
    alpha[t, s] = (alpha[t-1, s] + alpha[t-1, s-1] + [l'_s ≠ – and l'_s ≠ l'_{s-2}]·alpha[t-1, s-2])
                  · y[t, l'_s]
    p(l) = alpha[T-1, S-1] + alpha[T-1, S-2]
    """
    import numpy as np

    y = np.log(np.maximum(probs.astype(np.float64), 1e-300))
    t_len = y.shape[0]
    if t_len == 0:  # zero frames: p(empty) = 1, any non-empty label has probability 0
        return 0.0 if not labels else NEG_INF
    ext = [blank]
    for lab in labels:
        ext += [lab, blank]
    s_len = len(ext)
    if len(labels) > t_len:
        return NEG_INF
    alpha = np.full(s_len, NEG_INF)
    alpha[0] = y[0, ext[0]]
    if s_len > 1:
        alpha[1] = y[0, ext[1]]
    for t in range(1, t_len):
        new = np.full(s_len, NEG_INF)
        for s in range(s_len):
            a = alpha[s]
            if s >= 1:
                a = _logsumexp(a, alpha[s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                a = _logsumexp(a, alpha[s - 2])
            if a != NEG_INF:
                new[s] = a + y[t, ext[s]]
        alpha = new
    res = alpha[-1]
    if s_len > 1:
        res = _logsumexp(res, alpha[-2])
    return float(res)


def prefix_beam_search(probs: F32Array, beam: int = 8, blank: int = 0,
                       prune_log: float = math.log(1e-4), max_cands: int = 20
                       ) -> list[tuple[list[int], float]]:
    """CTC prefix beam search on one ``T×C`` matrix. Returns ``[(labels, log_p)]`` sorted by
    probability (best first). ``log_p`` approximates ``log p(labels|y)`` (exact when the
    beam never drops a path that contributes to the prefix).

    Per frame only classes with ``log y >= prune_log`` (at most ``max_cands`` + blank) are
    expanded; for a peaky CTC output this keeps the search ~O(T · beam · k).
    """
    import numpy as np

    y = np.log(np.maximum(probs.astype(np.float64), 1e-300))
    # prefix -> (log P_blank_end, log P_nonblank_end)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}
    for t in range(y.shape[0]):
        row = y[t]
        cands = np.flatnonzero(row >= prune_log)
        if len(cands) > max_cands:
            cands = cands[np.argsort(row[cands])[::-1][:max_cands]]
        nxt: dict[tuple[int, ...], list[float]] = {}

        def add(prefix: tuple[int, ...], pb: float, pnb: float,
                store: dict[tuple[int, ...], list[float]] = nxt) -> None:
            cur = store.setdefault(prefix, [NEG_INF, NEG_INF])
            cur[0] = _logsumexp(cur[0], pb)
            cur[1] = _logsumexp(cur[1], pnb)

        for prefix, (pb, pnb) in beams.items():
            total = _logsumexp(pb, pnb)
            # 1) emit blank: prefix unchanged, now ends in blank
            add(prefix, total + float(row[blank]), NEG_INF)
            last = prefix[-1] if prefix else None
            for cand in cands:
                k = int(cand)
                if k == blank:
                    continue
                lp = float(row[k])
                if k == last:
                    # 2a) repeat without blank in between collapses: prefix unchanged
                    add(prefix, NEG_INF, pnb + lp)
                    # 2b) after a blank, the same char starts a new symbol
                    add((*prefix, k), NEG_INF, pb + lp)
                else:
                    add((*prefix, k), NEG_INF, total + lp)
        ranked = sorted(nxt.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]),
                        reverse=True)[:beam]
        beams = {k: (v[0], v[1]) for k, v in ranked}
    final = sorted(((list(k), _logsumexp(*v)) for k, v in beams.items()),
                   key=lambda kv: kv[1], reverse=True)
    return final


def beam_decode(probs: F32Array, beam: int = 8, blank: int = 0) -> list[CTCHypothesis]:
    """Batch wrapper returning :class:`CTCHypothesis` objects.

    Character frame spans and probabilities for the beam result are recovered from the best
    path *constrained* to the chosen labels: we use the greedy alignment when the label
    sequences agree, otherwise a Viterbi forced alignment.
    """
    p = probs[None] if probs.ndim == 2 else probs
    greedy = greedy_decode(p, blank)
    out: list[CTCHypothesis] = []
    for n in range(p.shape[0]):
        res = prefix_beam_search(p[n], beam=beam, blank=blank)
        labels, lp = res[0] if res else ([], NEG_INF)
        g = greedy[n]
        if labels == g.indices:
            hyp = CTCHypothesis(g.indices, g.char_probs, g.char_max_probs, g.char_frames, lp)
        else:
            spans = forced_alignment(p[n], labels, blank)
            probs_first = [float(p[n][s, lab]) for (s, _), lab in zip(spans, labels, strict=True)]
            probs_max = [float(p[n][s:e, lab].max()) for (s, e), lab in
                         zip(spans, labels, strict=True)]
            hyp = CTCHypothesis(labels, probs_first, probs_max, spans, lp)
        hyp.extras["greedy_agrees"] = float(labels == g.indices)
        out.append(hyp)
    return out


def forced_alignment(probs: F32Array, labels: list[int], blank: int = 0
                     ) -> list[tuple[int, int]]:
    """Viterbi best path constrained to collapse to ``labels``; returns per-label frame spans."""
    import numpy as np

    y = np.log(np.maximum(probs.astype(np.float64), 1e-300))
    t_len = y.shape[0]
    ext = [blank]
    for lab in labels:
        ext += [lab, blank]
    s_len = len(ext)
    if not labels or t_len == 0 or len(labels) > t_len:
        return []  # nothing to align (or no frames to align to)
    delta = np.full((t_len, s_len), NEG_INF)
    back = np.zeros((t_len, s_len), dtype=np.int64)
    delta[0, 0] = y[0, ext[0]]
    delta[0, 1] = y[0, ext[1]]
    for t in range(1, t_len):
        for s in range(s_len):
            best, arg = delta[t - 1, s], s
            if s >= 1 and delta[t - 1, s - 1] > best:
                best, arg = delta[t - 1, s - 1], s - 1
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] and \
                    delta[t - 1, s - 2] > best:
                best, arg = delta[t - 1, s - 2], s - 2
            if best != NEG_INF:
                delta[t, s] = best + y[t, ext[s]]
                back[t, s] = arg
    st: int = s_len - 1 if delta[-1, s_len - 1] >= delta[-1, s_len - 2] else s_len - 2
    states = [st]
    for t in range(t_len - 1, 0, -1):
        st = int(back[t, st])
        states.append(st)
    states.reverse()
    spans: list[list[int]] = [[-1, -1] for _ in labels]
    for t, st in enumerate(states):
        if st % 2 == 1:
            k = st // 2
            if spans[k][0] < 0:
                spans[k][0] = t
            spans[k][1] = t + 1
    return [(a, b) for a, b in spans]


# ------------------------------------------------------------------ decoding policy (EXP-004)


@dataclass(frozen=True)
class DecodePolicy:
    """How a batch of CTC outputs is decoded (EXP-004).

    * ``mode``: ``greedy`` (default, PP-OCR), ``beam`` (prefix beam search for every line) or
      ``selective`` (greedy first; prefix beam only for lines that look uncertain: minimum
      first-frame character probability < ``sel_tau``, or a frame whose two best classes are
      the space and another class within ``sel_margin`` — a space/character near-tie).
    * ``space_bias_ko`` / ``space_bias_lat``: an additive offset on the **log-probability** of
      the space class, then each frame is renormalised (the recogniser outputs softmax
      probabilities, so this is ``p'_space ∝ e^β · p_space``). The offset is chosen per line
      from the *unbiased* greedy text: ``_ko`` when it contains Hangul, ``_lat`` otherwise.
      β > 0 makes spaces more likely, β < 0 less likely; β = 0 changes nothing.

    The unbiased greedy result is always kept (``DecodeResult.greedy``) so the raw recogniser
    output is never overwritten (approval §5: raw greedy / final / normalised text).
    """

    mode: str = "greedy"  # greedy | beam | selective
    beam_width: int = 8
    sel_tau: float = 0.0
    sel_margin: float = 0.0
    space_bias_ko: float = 0.0
    space_bias_lat: float = 0.0

    @property
    def biased(self) -> bool:
        return bool(self.space_bias_ko or self.space_bias_lat)


@dataclass
class DecodeResult:
    final: list[CTCHypothesis]
    greedy: list[CTCHypothesis]  # unbiased best path (raw recogniser output)
    beam_lines: int = 0  # lines decoded with prefix beam search
    biased_lines: int = 0  # lines whose probabilities were space-biased


def apply_space_bias(probs: F32Array, space: int, beta: float) -> F32Array:
    """Materialised space-biased distribution ``p_c · w_c / Z_t`` (float32), used as the input
    of prefix beam search and of the near-tie check. Same ``Z_t`` as the greedy fast path.
    Greedy decoding must use :func:`biased_greedy_line` (labels are decided before rounding)."""
    import numpy as np

    e = math.exp(beta)
    p = probs.astype(np.float64, copy=True)
    p[..., space] *= e
    p /= _space_bias_norm(probs, space, e)[..., None]
    return p.astype(np.float32)


def space_near_tie(probs: F32Array, space: int, margin: float, blank: int = 0) -> bool:
    """True if some frame has the space class and the best **non-blank, non-space** class
    within ``margin`` of each other (pre-registered: "the best non-blank and the space class
    are within margin m"). The blank is excluded: a blank/space pair is not a space/character
    near-tie (review D8-4). Note: in blank-dominated frames both values can be small, so a
    small gap there also counts — this follows the registered wording literally."""
    import numpy as np

    if margin <= 0 or probs.shape[0] == 0 or probs.shape[1] < 3:
        return False
    lo, hi = sorted((blank, space))
    parts = [probs[:, :lo], probs[:, lo + 1:hi], probs[:, hi + 1:]]
    other = np.full(probs.shape[0], -1.0, dtype=np.float64)
    for q in parts:
        if q.shape[1]:
            other = np.maximum(other, q.max(axis=1).astype(np.float64))
    gap = np.abs(probs[:, space].astype(np.float64) - other)
    return bool(np.any(gap < margin))


def decode_lines(probs: F32Array, policy: DecodePolicy, *, space: int | None,
                 is_hangul: object, blank: int = 0) -> DecodeResult:
    """Decode a batch ``N×T×C`` under ``policy``. ``is_hangul(indices) -> bool`` decides the
    script of a line from its greedy labels (callable supplied by the recogniser, which knows
    the dictionary). The default policy returns exactly :func:`greedy_decode`'s result."""
    p = probs[None] if probs.ndim == 2 else probs
    greedy = greedy_decode(p, blank)
    if policy.mode == "greedy" and not policy.biased:
        return DecodeResult(final=greedy, greedy=greedy)
    if policy.mode == "beam" and not policy.biased:
        return DecodeResult(final=beam_decode(p, beam=policy.beam_width, blank=blank),
                            greedy=greedy, beam_lines=p.shape[0])
    final: list[CTCHypothesis] = []
    beams = biased = 0
    for n in range(p.shape[0]):
        pn = p[n]
        g = greedy[n]
        beta = 0.0
        if policy.biased and space is not None:
            beta = policy.space_bias_ko if is_hangul(g.indices) else policy.space_bias_lat  # type: ignore[operator]
            biased += int(bool(beta))
        near_tie = False
        if policy.mode == "selective" and policy.sel_margin > 0 and space is not None:
            near_tie = space_near_tie(apply_space_bias(pn, space, beta) if beta else pn, space,
                                      policy.sel_margin, blank)
        use_beam = policy.mode == "beam" or (policy.mode == "selective" and (
            (bool(g.char_probs) and min(g.char_probs) < policy.sel_tau) or near_tie))
        if use_beam:
            pb = apply_space_bias(pn, space, beta) if beta and space is not None else pn
            final.append(beam_decode(pb[None], beam=policy.beam_width, blank=blank)[0])
            beams += 1
        elif beta and space is not None:
            final.append(biased_greedy_line(pn, space, beta, blank))
        else:
            final.append(g)
    return DecodeResult(final=final, greedy=greedy, beam_lines=beams, biased_lines=biased)


# --------------------------------------------------------------------------- reduced output
# EXP-007 (C): the recogniser can return per-frame summaries instead of the T x C softmax
# (derived ONNX, adapters/ocr/rec_reduced.py). Greedy-only path (approval §8): prefix beam,
# selective beam, confidence calibration and debug / parity need the full distribution.


@dataclass
class ReducedFrames:
    """Per-frame summaries of a batch ``N x T`` of CTC softmax outputs.

    ``top_idx`` / ``top_val``: argmax class and its probability; ``alt_idx`` / ``alt_val``: best
    class other than the space (blank allowed) and its probability; ``p_space``: probability of
    the space; ``row_sum``: sum over all classes (float64 accumulation)."""

    top_idx: object
    top_val: object
    alt_idx: object
    alt_val: object
    p_space: object
    row_sum: object

    @classmethod
    def from_probs(cls, probs: F32Array, space: int) -> ReducedFrames:
        """Reference reduction on the host (tests / parity): what the derived graph computes."""
        import numpy as np

        p = probs[None] if probs.ndim == 2 else probs
        top = p.argmax(axis=2)
        masked = p.copy()
        masked[..., space] = -1.0
        alt = masked.argmax(axis=2)
        return cls(top_idx=top, top_val=np.take_along_axis(p, top[..., None], 2)[..., 0],
                   alt_idx=alt, alt_val=np.take_along_axis(p, alt[..., None], 2)[..., 0],
                   p_space=p[..., space].copy(), row_sum=p.sum(axis=2, dtype=np.float64))


def _reduced_line(r: ReducedFrames, n: int, space: int, beta: float, blank: int
                  ) -> CTCHypothesis:
    """Space-biased greedy of line ``n`` from the summaries — the same rules as
    :func:`biased_greedy_line` (labels from exact float64 comparisons, lowest index on ties)."""
    import numpy as np

    idx = np.asarray(r.top_idx)[n].astype(np.int64, copy=True)
    if idx.shape[0] == 0:
        return CTCHypothesis([], [], [], [], 0.0)
    mx = np.asarray(r.top_val)[n].astype(np.float64)
    if not beta:
        return _path_hypothesis(idx, np.asarray(r.top_val)[n], blank)
    e = math.exp(beta)
    ps = np.asarray(r.p_space)[n].astype(np.float64) * e
    alt = np.asarray(r.alt_idx)[n].astype(np.int64)
    altv = np.asarray(r.alt_val)[n].astype(np.float64)
    is_sp = idx == space
    if beta > 0:
        take = (~is_sp) & ((ps > mx) | ((ps == mx) & (space < idx)))
        idx[take] = space
    else:
        take = is_sp & ((altv > ps) | ((altv == ps) & (alt < space)))
        idx[take] = alt[take]
    # probability of the chosen class: p_space * e^beta, the alternative, or the top value
    orig = np.where(idx == np.asarray(r.top_idx)[n], mx, altv)
    num = np.where(idx == space, ps, orig)
    z = (np.asarray(r.row_sum)[n].astype(np.float64)
         + np.asarray(r.p_space)[n].astype(np.float64) * (e - 1.0))
    return _path_hypothesis(idx, (num / z).astype(np.float32), blank)


def decode_reduced_lines(r: ReducedFrames, policy: DecodePolicy, *, space: int | None,
                         is_hangul: object, blank: int = 0) -> DecodeResult:
    """Greedy (optionally space-biased) decoding from :class:`ReducedFrames`. Gives exactly
    :func:`decode_lines`'s result for a greedy policy when the summaries are exact (tested);
    any other mode needs the full distribution and is refused."""
    import numpy as np

    if policy.mode != "greedy":
        raise ValueError(f"reduced recogniser output supports greedy decoding only, not "
                         f"{policy.mode!r} (prefix / selective beam need the full distribution)")
    top = np.asarray(r.top_idx)
    greedy = [_path_hypothesis(top[n], np.asarray(r.top_val)[n], blank)
              for n in range(top.shape[0])]
    if not policy.biased or space is None:
        return DecodeResult(final=greedy, greedy=greedy)
    final: list[CTCHypothesis] = []
    biased = 0
    for n, g in enumerate(greedy):
        beta = policy.space_bias_ko if is_hangul(g.indices) else policy.space_bias_lat  # type: ignore[operator]
        if beta:
            biased += 1
            final.append(_reduced_line(r, n, space, beta, blank))
        else:
            final.append(g)
    return DecodeResult(final=final, greedy=greedy, biased_lines=biased)
