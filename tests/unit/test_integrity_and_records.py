import pytest
from pydantic import ValidationError

from document_intelligence.core.verification.numeric import check_sum
from document_intelligence.core.verification.resolution import (
    classify_failure,
    keep_all_candidates,
    resolve_retry,
)
from document_intelligence.evaluation.records import (
    RegionEvalRecord,
    assign_split,
    derive_router_labels,
)
from document_intelligence.schemas.udr import (
    Candidate,
    Correction,
    ElementStatus,
    FindingCategory,
    TextOrigin,
)

ITEMS = [("a", "10,000원"), ("b", "2,500원")]


def test_sum_failure_from_native_layer_is_source_inconsistency() -> None:
    res = check_sum(ITEMS, ("t", "13,000원"), decimal_sep=".")
    c = classify_failure(res, [TextOrigin.NATIVE_LAYER] * 3)
    assert c.category == FindingCategory.SOURCE_INCONSISTENCY
    c2 = classify_failure(res, [TextOrigin.OCR, TextOrigin.NATIVE_LAYER])
    assert c2.category == FindingCategory.UNCERTAIN  # can't blame OCR without evidence
    ok = check_sum(ITEMS, ("t", "12,500원"), decimal_sep=".")
    assert classify_failure(ok, [TextOrigin.OCR]).category is None


def test_accepted_correction_requires_evidence() -> None:
    with pytest.raises(ValidationError):
        Correction(target_id="x", field="text", original="a", corrected="b", reason="r",
                   accepted=True)


def _cand(evidence: list[str]) -> Candidate:
    return Candidate(target_id="s1", field="text", value="12,500", producer="vlm",
                     evidence_ids=evidence)


def test_resolve_retry_keeps_original_unless_proven() -> None:
    r = resolve_retry(target_id="s1", field="text", original="12,800", original_score=None,
                      candidate=_cand(["r1"]), candidate_score=None, validator="sum",
                      candidate_passes_validation=True)
    assert r.status == ElementStatus.UNCERTAIN and r.value == "12,800"
    assert r.correction is not None and not r.correction.accepted
    assert "improvement not demonstrable" in r.correction.reason
    ungrounded = resolve_retry(target_id="s1", field="text", original="12,800",
                               original_score=0.2, candidate=_cand([]), candidate_score=0.9,
                               validator="sum", candidate_passes_validation=True)
    assert ungrounded.status == ElementStatus.UNCERTAIN


def test_resolve_retry_accepts_grounded_improvement() -> None:
    r = resolve_retry(target_id="s1", field="text", original="12,800", original_score=0.2,
                      candidate=_cand(["r1"]), candidate_score=0.9, validator="sum",
                      candidate_passes_validation=True)
    assert r.status == ElementStatus.OK and r.value == "12,500"
    assert r.correction is not None and r.correction.accepted
    assert r.correction.original == "12,800"  # original preserved


def test_disagreeing_candidates_are_uncertain() -> None:
    a = Candidate(target_id="x", field="t", value="A", producer="m1")
    b = Candidate(target_id="x", field="t", value="B", producer="m2")
    assert keep_all_candidates([a, b]) == ElementStatus.UNCERTAIN
    assert keep_all_candidates([a, a]) == ElementStatus.OK


def _r(model: str, cer: float | None, lat: float, gt: str | None = "gt",
       split: str = "routing_train", fail: str = "ok") -> RegionEvalRecord:
    return RegionEvalRecord(
        document_id="d1", page_id=0, region_id="r1", split=split,  # type: ignore[arg-type]
        model_id=model, ground_truth=gt, latency_ms=lat, failure_status=fail,  # type: ignore[arg-type]
        quality_metrics={} if cer is None else {"cer": cer},
    )


def test_router_label_cheapest_meeting_quality() -> None:
    labels = derive_router_labels([_r("vlm", 0.01, 900), _r("ocr", 0.03, 40),
                                   _r("bad", 0.30, 5), _r("crash", 0.0, 1, fail="error")])
    assert len(labels) == 1 and labels[0].best_model_id == "ocr"


def test_router_label_requires_ground_truth_and_excludes_final_eval() -> None:
    assert derive_router_labels([_r("a", 0.0, 1, gt=None), _r("b", 0.0, 2, gt=None)]) == []
    assert derive_router_labels([_r("a", 0.0, 1, split="final_eval")]) == []
    none = derive_router_labels([_r("a", 0.5, 1)])
    assert none[0].best_model_id is None


def test_assign_split_is_document_level_and_deterministic() -> None:
    assert assign_split("doc-x") == assign_split("doc-x")
    splits = {assign_split(f"doc-{i}") for i in range(200)}
    assert splits == {"final_eval", "routing_val", "routing_train"}
