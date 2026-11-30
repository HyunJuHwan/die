from datetime import date
from pathlib import Path

import pytest

from document_intelligence.core.interfaces import AdapterRegistry, LicenseGateError, ModelSlot
from document_intelligence.core.model_registry import (
    Approval,
    ApprovalStatus,
    Capability,
    CommercialCondition,
    CommercialStatus,
    DeploymentProfile,
    LicenseEvidence,
    LicenseRecord,
    ModelCatalog,
    ModelRecord,
    RiskAssessment,
    evaluate_gate,
    verify_artifacts,
)
from document_intelligence.schemas.udr import RuntimeInfo

P, B = DeploymentProfile.PRODUCT, DeploymentProfile.BENCHMARK
EV = [LicenseEvidence(component="weights", url="https://x", quote="Apache-2.0",
                      retrieved_at=date(2026, 11, 30))]


def make(status: CommercialStatus = CommercialStatus.ALLOWED, **lic: object) -> ModelRecord:
    base: dict[str, object] = dict(
        commercial_status=status, evidence=EV, verified_revision="abc",
        allowed_profiles=[P, B], artifact_hashes={"m.onnx": "0" * 64},
        risk=RiskAssessment(license_verification="verified", project_policy="compliant"),
    )
    base.update(lic)
    return ModelRecord(
        model_id="m", display_name="m", revision="abc", files=["m.onnx"],
        capability=Capability(tasks=["text_recognition"]),
        license=LicenseRecord.model_validate(base),
    )


def test_allowed_verified_passes_product() -> None:
    d = evaluate_gate(make(), P)
    assert d.allowed, d.reasons
    assert any("provenance" in w for w in d.warnings)  # undisclosed data = warning only


def test_conditional_needs_conditions_and_approval() -> None:
    cond = [CommercialCondition(id="attribution", description="credit X")]
    r = make(CommercialStatus.CONDITIONAL, commercial_conditions=cond)
    d = evaluate_gate(r, P)
    assert not d.allowed
    assert any("conditions not satisfied" in x for x in d.reasons)
    assert any("approval" in x for x in d.reasons)
    ok = make(
        CommercialStatus.CONDITIONAL,
        commercial_conditions=[CommercialCondition(id="attribution", description="credit X",
                                                   satisfied=True, evidence="NOTICE")],
        approval=Approval(status=ApprovalStatus.APPROVED, approved_by="owner",
                          approved_at=date(2026, 11, 30), profiles=[P]),
    )
    assert evaluate_gate(ok, P).allowed


def test_partial_verification_blocks_product_not_benchmark() -> None:
    r = make(risk=RiskAssessment(license_verification="partial"))
    assert not evaluate_gate(r, P).allowed
    assert evaluate_gate(r, B).allowed


def test_missing_evidence_or_revision_blocks_everywhere() -> None:
    assert not evaluate_gate(make(evidence=[]), B).allowed
    assert not evaluate_gate(make(verified_revision="other"), B).allowed


def test_review_excluded_never_usable() -> None:
    for st in (CommercialStatus.REVIEW, CommercialStatus.EXCLUDED):
        assert not evaluate_gate(make(st), B).allowed
        assert not evaluate_gate(make(st), P).allowed


def test_benchmark_only_respects_permitted_scope() -> None:
    r = make(CommercialStatus.BENCHMARK_ONLY, permitted_uses=["academic_eval"])
    assert not evaluate_gate(r, P).allowed
    assert not evaluate_gate(r, B, use="internal_benchmark").allowed
    assert evaluate_gate(r, B, use="academic_eval").allowed


def test_explicit_restriction_blocks_product() -> None:
    r = make(risk=RiskAssessment(license_verification="verified",
                                 explicit_restriction="present"))
    assert not evaluate_gate(r, P).allowed


def test_verify_artifacts(tmp_path: Path) -> None:
    import hashlib

    (tmp_path / "m.onnx").write_bytes(b"abc")
    good = make(artifact_hashes={"m.onnx": hashlib.sha256(b"abc").hexdigest()})
    assert verify_artifacts(good, tmp_path) == []
    assert verify_artifacts(make(), tmp_path) == ["hash mismatch m.onnx"]
    assert verify_artifacts(make(artifact_hashes={"x": "0"}), tmp_path) == ["missing x"]


class _Fake:
    def __init__(self, record: ModelRecord) -> None:
        self.record = record
        self.loads = 0
        self._loaded = False

    def load(self) -> None:
        self.loads += 1
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def runtime(self) -> RuntimeInfo | None:
        return None


def test_registry_raises_with_reasons() -> None:
    reg = AdapterRegistry(P)
    with pytest.raises(LicenseGateError) as ei:
        reg.register("x", _Fake(make(risk=RiskAssessment(license_verification="partial"))))
    assert "partial" in str(ei.value)
    reg.register("ok", _Fake(make()))
    assert reg.names() == ["ok"]


def test_model_slot_keeps_one_loaded() -> None:
    a, b = _Fake(make()), _Fake(make())
    slot = ModelSlot()
    slot.acquire(a)
    slot.acquire(a)
    assert a.loads == 1
    slot.acquire(b)
    assert not a.is_loaded and b.is_loaded and slot.loaded == [b]
    slot.release_all()
    assert not b.is_loaded


def test_validated_languages_must_be_supported() -> None:
    with pytest.raises(ValueError):
        Capability(tasks=["text_recognition"], supported_languages=["en"],
                   validated_languages={"ko": "run-1"})


def test_repo_model_catalog_loads_and_has_no_product_ready_partial() -> None:
    root = Path(__file__).resolve().parents[2] / "configs" / "models"
    cat = ModelCatalog.from_dir(root)
    assert len(cat.all()) >= 5
    for r in cat.all():
        if r.license.risk.license_verification != "verified":
            assert not evaluate_gate(r, P).allowed, r.model_id
        # no validated language may be claimed without a benchmark run reference
        for lang, ref in r.capability.validated_languages.items():
            assert ref, (r.model_id, lang)
