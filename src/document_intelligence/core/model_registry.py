"""Model records: license evidence, approval, capabilities, and the license gate.

Records are data (``configs/models/*.toml``), loaded with the stdlib ``tomllib``. This module
imports no ML runtime.

Gate rules (ADR-0003, revised by ADR-0008):

* ``review`` / ``excluded``: never usable.
* product profile:
    - ``allowed``: license verified (code AND weights AND base model), evidence present,
      revision pinned, artifact hash recorded, no explicit restriction, 'product' in
      allowed_profiles.
    - ``conditional``: all of the above, plus every commercial condition satisfied AND an
      approval record with status ``approved`` covering the product profile.
    - ``benchmark_only``: never.
* benchmark profile: status in {allowed, conditional, benchmark_only}, evidence present,
  revision pinned, 'benchmark' in allowed_profiles, and — for benchmark_only — the requested
  use must be listed in ``permitted_uses`` (the license's evaluation scope).

Undisclosed training data is tracked as a separate risk and produces a warning; it does not
by itself block use.
"""

from __future__ import annotations

import hashlib
import tomllib
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from document_intelligence.schemas.udr import RegionType


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class CommercialStatus(StrEnum):
    ALLOWED = "allowed"
    CONDITIONAL = "conditional"
    BENCHMARK_ONLY = "benchmark_only"
    REVIEW = "review"
    EXCLUDED = "excluded"


class DeploymentProfile(StrEnum):
    PRODUCT = "product"
    BENCHMARK = "benchmark"


class ApprovalStatus(StrEnum):
    NONE = "none"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class LicenseEvidence(_M):
    component: Literal["code", "weights", "base_model", "dataset", "runtime", "other"]
    url: str
    quote: str  # verbatim license line / tag
    retrieved_at: date


class CommercialCondition(_M):
    id: str
    description: str
    satisfied: bool = False
    evidence: str | None = None


class Approval(_M):
    status: ApprovalStatus = ApprovalStatus.NONE
    approved_by: str | None = None
    approved_at: date | None = None
    profiles: list[DeploymentProfile] = Field(default_factory=list)
    note: str = ""


class RiskAssessment(_M):
    """Risk dimensions kept separate on purpose."""

    explicit_restriction: Literal["none", "present"] = "none"
    license_verification: Literal["verified", "partial", "unverified"] = "unverified"
    data_provenance: Literal["disclosed", "undisclosed", "problematic"] = "undisclosed"
    patent_third_party: Literal["none_known", "unknown", "identified"] = "unknown"
    project_policy: Literal["compliant", "needs_review", "non_compliant"] = "needs_review"
    notes: str = ""


class LicenseRecord(_M):
    code_license: str | None = None
    weights_license: str | None = None
    base_model: str | None = None
    base_model_license: str | None = None
    dataset_provenance_status: Literal["disclosed", "undisclosed", "problematic"] = "undisclosed"
    verified_revision: str | None = None
    source_url: str | None = None
    verified_at: date | None = None
    evidence: list[LicenseEvidence] = Field(default_factory=list)
    commercial_status: CommercialStatus = CommercialStatus.REVIEW
    commercial_conditions: list[CommercialCondition] = Field(default_factory=list)
    approval: Approval = Field(default_factory=Approval)
    allowed_profiles: list[DeploymentProfile] = Field(default_factory=list)
    permitted_uses: list[str] = Field(default_factory=list)  # e.g. "internal_benchmark"
    artifact_hashes: dict[str, str] = Field(default_factory=dict)  # relpath -> sha256
    risk: RiskAssessment = Field(default_factory=RiskAssessment)

    @property
    def conditions_satisfied(self) -> bool:
        return all(c.satisfied for c in self.commercial_conditions)


class Capability(_M):
    """What a model claims to support vs what we have validated ourselves."""

    tasks: list[Literal["text_detection", "text_recognition", "layout", "table", "formula",
                        "e2e_parse", "vlm", "classification", "native_text"]]
    supported_languages: list[str] = Field(default_factory=list)  # BCP-47, vendor claim
    supported_scripts: list[str] = Field(default_factory=list)  # ISO 15924, vendor claim
    multilingual: bool = False  # one model handles several scripts in the same input
    # language -> evidence reference (benchmark run id). Only filled after measurement.
    validated_languages: dict[str, str] = Field(default_factory=dict)
    supported_region_types: list[RegionType] = Field(default_factory=list)
    input_constraints: dict[str, float | int | str] = Field(default_factory=dict)
    runtime_requirements: dict[str, str] = Field(default_factory=dict)
    # Measured resources: device -> {"peak_vram_mb": .., "peak_ram_mb": ..}; empty = unmeasured
    measured_resources: dict[str, dict[str, float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validated_subset(self) -> Capability:
        unsupported = set(self.validated_languages) - set(self.supported_languages)
        if unsupported and self.supported_languages:
            raise ValueError(f"validated languages not in supported list: {sorted(unsupported)}")
        return self


class ModelRecord(_M):
    model_id: str  # internal id, e.g. "ppocr.v5.korean_mobile_rec"
    display_name: str
    source_repo: str | None = None  # e.g. HF repo id
    revision: str | None = None  # pinned commit
    files: list[str] = Field(default_factory=list)  # relative to the model store dir
    capability: Capability
    license: LicenseRecord
    notes: str = ""


# ----------------------------------------------------------------------- gate


class GateDecision(_M):
    allowed: bool
    profile: DeploymentProfile
    reasons: list[str] = Field(default_factory=list)  # why blocked
    warnings: list[str] = Field(default_factory=list)


def evaluate_gate(
    record: ModelRecord, profile: DeploymentProfile, use: str = "internal_benchmark"
) -> GateDecision:
    lic = record.license
    reasons: list[str] = []
    warnings: list[str] = []
    st = lic.commercial_status

    if st in (CommercialStatus.REVIEW, CommercialStatus.EXCLUDED):
        reasons.append(f"status '{st}' is never usable")
    if profile not in lic.allowed_profiles:
        reasons.append(f"profile '{profile}' not in allowed_profiles")
    if not lic.evidence:
        reasons.append("no license evidence recorded")
    if not (record.revision and lic.verified_revision):
        reasons.append("revision not pinned/verified")
    elif record.revision != lic.verified_revision:
        reasons.append("pinned revision differs from license-verified revision")

    if profile == DeploymentProfile.PRODUCT:
        if st == CommercialStatus.BENCHMARK_ONLY:
            reasons.append("benchmark_only models cannot be used in product")
        if lic.risk.license_verification != "verified":
            reasons.append(f"license verification is '{lic.risk.license_verification}'")
        if lic.risk.explicit_restriction != "none":
            reasons.append("explicit license restriction present")
        if record.files and not lic.artifact_hashes:
            reasons.append("artifact hashes not recorded")
        if st == CommercialStatus.CONDITIONAL:
            if not lic.conditions_satisfied:
                open_ = [c.id for c in lic.commercial_conditions if not c.satisfied]
                reasons.append(f"commercial conditions not satisfied: {open_}")
            if not (lic.approval.status == ApprovalStatus.APPROVED
                    and DeploymentProfile.PRODUCT in lic.approval.profiles):
                reasons.append("no product approval record")
    elif st == CommercialStatus.BENCHMARK_ONLY and use not in lic.permitted_uses:
        reasons.append(f"use '{use}' not within the license's permitted evaluation scope")

    if lic.dataset_provenance_status == "undisclosed":
        warnings.append("training data provenance undisclosed (tracked risk, not a block)")
    if lic.risk.patent_third_party != "none_known":
        warnings.append(f"patent/third-party risk: {lic.risk.patent_third_party}")
    return GateDecision(allowed=not reasons, profile=profile, reasons=reasons, warnings=warnings)


def verify_artifacts(record: ModelRecord, store_dir: Path) -> list[str]:
    """Return a list of problems (missing files / hash mismatches). Empty = OK."""
    problems: list[str] = []
    for rel, expected in record.license.artifact_hashes.items():
        p = store_dir / rel
        if not p.is_file():
            problems.append(f"missing {rel}")
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            problems.append(f"hash mismatch {rel}")
    return problems


# ------------------------------------------------------------------- catalog


class ModelCatalog:
    """In-memory catalog of ModelRecords with capability queries."""

    def __init__(self, records: list[ModelRecord] | None = None) -> None:
        self._records: dict[str, ModelRecord] = {}
        for r in records or []:
            self.add(r)

    def add(self, record: ModelRecord) -> None:
        if record.model_id in self._records:
            raise ValueError(f"duplicate model_id {record.model_id}")
        self._records[record.model_id] = record

    def get(self, model_id: str) -> ModelRecord:
        return self._records[model_id]

    def all(self) -> list[ModelRecord]:
        return [self._records[k] for k in sorted(self._records)]

    def find(
        self,
        *,
        task: str,
        scripts: set[str] | None = None,
        language: str | None = None,
        profile: DeploymentProfile | None = None,
        use: str = "internal_benchmark",
    ) -> list[ModelRecord]:
        """Models for ``task`` covering all ``scripts`` (and ``language`` if given),
        usable under ``profile``. Validated languages rank first, then multilingual."""
        out: list[ModelRecord] = []
        for r in self._records.values():
            cap = r.capability
            if task not in cap.tasks:
                continue
            if scripts and not scripts <= set(cap.supported_scripts):
                continue
            if language and cap.supported_languages and language not in cap.supported_languages:
                continue
            if profile and not evaluate_gate(r, profile, use).allowed:
                continue
            out.append(r)

        def rank(r: ModelRecord) -> tuple[int, int, str]:
            validated = language is not None and language in r.capability.validated_languages
            return (0 if validated else 1, 0 if r.capability.multilingual else 1, r.model_id)

        return sorted(out, key=rank)

    @classmethod
    def from_dir(cls, path: Path) -> ModelCatalog:
        recs = []
        for f in sorted(path.glob("*.toml")):
            with f.open("rb") as fh:
                recs.append(ModelRecord.model_validate(tomllib.load(fh)))
        return cls(recs)
