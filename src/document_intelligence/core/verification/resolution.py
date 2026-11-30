"""Verification integrity: classify failures and resolve re-processing results.

Principles (Phase 0 correction 2.6):
* A failed check is not automatically a recognition error. If every value involved came
  from a trustworthy native text layer, the *document* is inconsistent.
* We never change values to make arithmetic work.
* A re-processed value replaces the original only if it is grounded (evidence ids) AND
  demonstrably better by a measurable criterion. Otherwise both are kept and the element is
  UNCERTAIN.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from document_intelligence.schemas.udr import (
    Candidate,
    Correction,
    ElementStatus,
    FindingCategory,
    TextOrigin,
    ValidationResult,
    ValidationStatus,
)


def classify_failure(result: ValidationResult, origins: Iterable[TextOrigin],
                     structural: bool = False) -> ValidationResult:
    """Attach a FindingCategory to a failed/uncertain validation result (returns a copy)."""
    if result.status == ValidationStatus.PASSED:
        return result.model_copy(update={"category": None})
    origins = list(origins)
    if result.status == ValidationStatus.UNCERTAIN:
        cat = FindingCategory.UNCERTAIN
    elif structural:
        cat = FindingCategory.STRUCTURAL_ERROR
    elif origins and all(o == TextOrigin.NATIVE_LAYER for o in origins):
        # Values were read verbatim from the PDF text layer: the source itself disagrees.
        cat = FindingCategory.SOURCE_INCONSISTENCY
    else:
        # Recognized text is involved, but the document could still be wrong: we cannot tell.
        cat = FindingCategory.UNCERTAIN
    return result.model_copy(update={"category": cat})


@dataclass(frozen=True)
class Resolution:
    status: ElementStatus
    value: Any  # value to expose (always the original unless an accepted correction)
    correction: Correction | None
    candidates: tuple[Candidate, ...]


def resolve_retry(
    *,
    target_id: str,
    field: str,
    original: Any,
    original_score: float | None,
    candidate: Candidate,
    candidate_score: float | None,
    validator: str,
    min_improvement: float = 0.0,
    candidate_passes_validation: bool = False,
) -> Resolution:
    """Decide whether a re-processed candidate replaces the original.

    ``*_score`` must be a measurable quality signal comparable between the two (e.g. the
    same validator's residual, or calibrated confidence from one calibration). Raw scores
    from different models are not comparable: pass ``None`` in that case.
    """
    grounded = bool(candidate.evidence_ids)
    improved = (
        original_score is not None
        and candidate_score is not None
        and candidate_score - original_score > min_improvement
    )
    if grounded and candidate_passes_validation and improved:
        corr = Correction(
            target_id=target_id, field=field, original=original, corrected=candidate.value,
            reason=f"candidate from {candidate.producer} passes {validator} and improves "
                   f"score {original_score} -> {candidate_score}",
            validator=validator, step_id=candidate.step_id,
            evidence_ids=list(candidate.evidence_ids), accepted=True,
        )
        return Resolution(ElementStatus.OK, candidate.value, corr, (candidate,))
    why = []
    if not grounded:
        why.append("candidate not grounded to source regions")
    if not candidate_passes_validation:
        why.append("candidate does not pass validation")
    if not improved:
        why.append("improvement not demonstrable")
    corr = Correction(
        target_id=target_id, field=field, original=original, corrected=candidate.value,
        reason="rejected: " + "; ".join(why), validator=validator, step_id=candidate.step_id,
        evidence_ids=list(candidate.evidence_ids), accepted=False,
    )
    return Resolution(ElementStatus.UNCERTAIN, original, corr, (candidate,))


def keep_all_candidates(candidates: Sequence[Candidate]) -> ElementStatus:
    """Disagreeing candidates without ground truth -> UNCERTAIN (agreement != accuracy)."""
    values = {repr(c.value) for c in candidates}
    return ElementStatus.OK if len(values) <= 1 else ElementStatus.UNCERTAIN
