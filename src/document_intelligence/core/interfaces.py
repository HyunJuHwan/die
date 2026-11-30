"""Adapter interfaces and the license-gated adapter registry.

Core code depends only on these Protocols and on UDR types. Concrete adapters live in
``document_intelligence.adapters.*`` and convert third-party outputs into UDR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from document_intelligence.core.model_registry import (
    CommercialStatus,
    DeploymentProfile,
    GateDecision,
    ModelRecord,
    evaluate_gate,
)
from document_intelligence.schemas import Region, ValidationResult
from document_intelligence.schemas.udr import Document, RuntimeInfo

__all__ = [
    "AdapterRegistry",
    "CommercialStatus",
    "DeploymentProfile",
    "LayoutDetector",
    "LicenseGateError",
    "ModelAdapter",
    "PageInput",
    "TextRecognizer",
    "Verifier",
]


@dataclass
class PageInput:
    """One page handed to adapters.

    ``image`` is adapter-runtime specific (e.g. a PIL image). Core code treats it as opaque.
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
    record: ModelRecord

    def load(self) -> None:
        """Load weights lazily. Must be idempotent."""

    def unload(self) -> None: ...

    @property
    def is_loaded(self) -> bool: ...

    @property
    def runtime(self) -> RuntimeInfo | None:
        """What actually executes (after load); None before load."""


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
    def __init__(self, name: str, decision: GateDecision) -> None:
        super().__init__(f"adapter '{name}' blocked for profile '{decision.profile}': "
                         + "; ".join(decision.reasons))
        self.decision = decision


class AdapterRegistry:
    """Registry enforcing the license gate at registration time (ADR-0003/0008)."""

    def __init__(self, profile: DeploymentProfile, use: str = "internal_benchmark") -> None:
        self.profile = profile
        self.use = use
        self._adapters: dict[str, ModelAdapter] = {}
        self.decisions: dict[str, GateDecision] = {}

    def register(self, name: str, adapter: ModelAdapter) -> GateDecision:
        decision = evaluate_gate(adapter.record, self.profile, self.use)
        if not decision.allowed:
            raise LicenseGateError(name, decision)
        if name in self._adapters:
            raise ValueError(f"adapter '{name}' already registered")
        self._adapters[name] = adapter
        self.decisions[name] = decision
        return decision

    def get(self, name: str) -> ModelAdapter:
        return self._adapters[name]

    def names(self) -> list[str]:
        return sorted(self._adapters)


class ModelSlot:
    """Keeps at most ``max_loaded`` adapters loaded (default 1, ADR-0002/0007).

    Loading a new adapter unloads the least-recently used one first.
    """

    def __init__(self, max_loaded: int = 1) -> None:
        if max_loaded < 1:
            raise ValueError("max_loaded must be >= 1")
        self.max_loaded = max_loaded
        self._lru: list[ModelAdapter] = []

    def acquire(self, adapter: ModelAdapter) -> ModelAdapter:
        if adapter in self._lru:
            self._lru.remove(adapter)
        else:
            while len(self._lru) >= self.max_loaded:
                self._lru.pop(0).unload()
            adapter.load()
        self._lru.append(adapter)
        return adapter

    def release_all(self) -> None:
        while self._lru:
            self._lru.pop().unload()

    @property
    def loaded(self) -> list[ModelAdapter]:
        return list(self._lru)
