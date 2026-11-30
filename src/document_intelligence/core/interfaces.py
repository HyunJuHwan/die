"""Adapter interfaces and model-license gating.

Core code depends only on these Protocols and on UDR types. Concrete adapters live in
``document_intelligence.adapters.*`` and convert third-party outputs into UDR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from document_intelligence.schemas import Region, ValidationResult
from document_intelligence.schemas.udr import Document


class CommercialStatus(StrEnum):
    """License classification (see docs/LICENSE_POLICY.md)."""

    ALLOWED = "allowed"  # permissive code AND weights AND base model
    CONDITIONAL = "conditional"  # allowed with obligations (e.g. CC BY 4.0 attribution)
    BENCHMARK_ONLY = "benchmark_only"  # may be run for comparison, never shipped
    REVIEW = "review"  # unclear; neither shipped nor benchmarked until resolved
    EXCLUDED = "excluded"


class DeploymentProfile(StrEnum):
    PRODUCT = "product"
    BENCHMARK = "benchmark"


_PROFILE_ALLOWED: dict[DeploymentProfile, frozenset[CommercialStatus]] = {
    DeploymentProfile.PRODUCT: frozenset({CommercialStatus.ALLOWED, CommercialStatus.CONDITIONAL}),
    DeploymentProfile.BENCHMARK: frozenset(
        {CommercialStatus.ALLOWED, CommercialStatus.CONDITIONAL, CommercialStatus.BENCHMARK_ONLY}
    ),
}


@dataclass(frozen=True)
class ModelCard:
    """Minimal, independently-verified license/provenance record for a model."""

    model_id: str
    version: str
    code_license: str
    weights_license: str
    commercial_status: CommercialStatus
    base_model: str | None = None
    base_model_license: str | None = None
    source_url: str | None = None
    verified_on: str | None = None  # ISO date of last license verification
    notes: str = ""


@dataclass
class PageInput:
    """One page handed to adapters.

    ``image`` is adapter-runtime specific (e.g. an RGB numpy array). Core code treats it
    as opaque; adapters must document what they accept.
    """

    page_index: int
    width_px: int
    height_px: int
    width_pt: float
    height_pt: float
    image: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ModelAdapter(Protocol):
    card: ModelCard

    def load(self) -> None:
        """Load weights lazily. Must be idempotent."""

    def unload(self) -> None: ...

    @property
    def is_loaded(self) -> bool: ...


@runtime_checkable
class LayoutDetector(ModelAdapter, Protocol):
    def detect(self, page: PageInput) -> list[Region]: ...


@runtime_checkable
class TextRecognizer(ModelAdapter, Protocol):
    def recognize(self, page: PageInput, regions: list[Region]) -> list[Region]:
        """Return regions with ``spans`` filled. Must not drop regions silently: a region
        that cannot be recognized is returned with ``status=failed``."""


@runtime_checkable
class Verifier(Protocol):
    name: str

    def verify(self, document: Document) -> list[ValidationResult]: ...


class LicenseGateError(RuntimeError):
    pass


class AdapterRegistry:
    """Registry that enforces the product/benchmark separation at registration time."""

    def __init__(self, profile: DeploymentProfile) -> None:
        self.profile = profile
        self._adapters: dict[str, ModelAdapter] = {}

    def register(self, name: str, adapter: ModelAdapter) -> None:
        status = adapter.card.commercial_status
        if status not in _PROFILE_ALLOWED[self.profile]:
            raise LicenseGateError(
                f"adapter '{name}' ({adapter.card.model_id}) has status '{status}' "
                f"which is not allowed in profile '{self.profile}'"
            )
        if name in self._adapters:
            raise ValueError(f"adapter '{name}' already registered")
        self._adapters[name] = adapter

    def get(self, name: str) -> ModelAdapter:
        return self._adapters[name]

    def names(self) -> list[str]:
        return sorted(self._adapters)

    def cards(self) -> list[ModelCard]:
        return [a.card for a in self._adapters.values()]
