"""Text recognition metrics: CER, WER, exact match.

Normalization is explicit and recorded with the result, because CER for Korean differs
substantially between syllable level (NFC, default) and jamo level (NFD).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Unit = Literal["syllable", "jamo"]


@dataclass(frozen=True)
class TextNormalization:
    unicode_form: Literal["NFC", "NFKC", "NFD", "none"] = "NFC"
    collapse_whitespace: bool = True
    casefold: bool = False

    def apply(self, s: str) -> str:
        if self.unicode_form != "none":
            s = unicodedata.normalize(self.unicode_form, s)
        if self.collapse_whitespace:
            s = re.sub(r"\s+", " ", s).strip()
        if self.casefold:
            s = s.casefold()
        return s


def levenshtein(a: Sequence[object], b: Sequence[object]) -> int:
    """Edit distance (insert/delete/substitute = 1). O(len(a)*len(b)) time, O(len(b)) memory."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass(frozen=True)
class RateResult:
    errors: int
    reference_length: int

    @property
    def rate(self) -> float:
        if self.reference_length == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return self.errors / self.reference_length


def cer(
    reference: str,
    hypothesis: str,
    norm: TextNormalization | None = None,
    unit: Unit = "syllable",
) -> RateResult:
    norm = norm or TextNormalization()
    r, h = norm.apply(reference), norm.apply(hypothesis)
    if unit == "jamo":
        r, h = unicodedata.normalize("NFD", r), unicodedata.normalize("NFD", h)
    return RateResult(levenshtein(r, h), len(r))


def wer(reference: str, hypothesis: str, norm: TextNormalization | None = None) -> RateResult:
    norm = norm or TextNormalization()
    r, h = norm.apply(reference).split(), norm.apply(hypothesis).split()
    return RateResult(levenshtein(r, h), len(r))


def exact_match(reference: str, hypothesis: str, norm: TextNormalization | None = None) -> bool:
    norm = norm or TextNormalization()
    return norm.apply(reference) == norm.apply(hypothesis)


def corpus_rate(results: Sequence[RateResult]) -> float:
    """Micro-averaged rate over a corpus (sum errors / sum reference lengths).

    Failed documents must be included by the caller as full-deletion results
    (errors = reference_length), never dropped.
    """
    total_ref = sum(r.reference_length for r in results)
    total_err = sum(r.errors for r in results)
    if total_ref == 0:
        return 0.0 if total_err == 0 else float("inf")
    return total_err / total_ref
