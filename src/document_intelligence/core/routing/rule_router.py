"""Rule-based Adaptive Model Router (Phase 0/2 baseline).

The router decides, per region, which processing route to use. Every decision carries a
``rule_id`` and a human-readable ``reason`` so it can be written to the ProcessingTrace
and later used as training data for the learned DocRouter.

Thresholds here are placeholders until calibrated on the evaluation set; they are NOT
tuned values (see docs/ARCHITECTURE.md §Router).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from document_intelligence.schemas import RegionType


class Route(StrEnum):
    NATIVE = "native"  # use PDF text layer
    FAST_OCR = "fast_ocr"
    TABLE_MODEL = "table_model"
    FORMULA_MODEL = "formula_model"
    VLM = "vlm"
    SKIP = "skip"  # e.g. decorative figure, no text expected
    UNCERTAIN = "uncertain"  # budget exhausted; return as uncertain, don't guess


@dataclass(frozen=True)
class RegionFeatures:
    region_type: RegionType
    has_native_text: bool = False
    native_text_reliable: bool = False  # e.g. text layer passes encoding/overlap checks
    image_quality: float | None = None  # [0,1], higher is better; None = unknown
    ocr_confidence: float | None = None  # calibrated [0,1] from a previous pass, if any
    script: str | None = None  # ISO 15924
    layout_complexity: float | None = None  # [0,1]


@dataclass(frozen=True)
class RoutingContext:
    available_routes: frozenset[Route] = frozenset(Route)
    attempt: int = 0  # 0 = first pass, n = n-th retry
    previous_route: Route | None = None
    remaining_budget_ms: float | None = None


@dataclass(frozen=True)
class RouterConfig:
    max_retries: int = 2
    low_quality_threshold: float = 0.4
    low_ocr_confidence_threshold: float = 0.6
    high_complexity_threshold: float = 0.7
    # Escalation order used when a route fails verification.
    escalation: tuple[Route, ...] = (Route.NATIVE, Route.FAST_OCR, Route.VLM)
    fast_ocr_scripts: frozenset[str] | None = None  # None = assume all supported


@dataclass(frozen=True)
class RoutingDecision:
    route: Route
    rule_id: str
    reason: str
    fallbacks: tuple[Route, ...] = field(default_factory=tuple)


class RuleRouter:
    name = "core.routing.rule_router"

    def __init__(self, config: RouterConfig | None = None) -> None:
        self.config = config or RouterConfig()

    def route(self, f: RegionFeatures, ctx: RoutingContext | None = None) -> RoutingDecision:
        ctx = ctx or RoutingContext()
        if ctx.attempt > 0:
            return self._retry(f, ctx)
        d = self._first_pass(f)
        return self._ensure_available(d, ctx)

    # ------------------------------------------------------------------ internals

    def _first_pass(self, f: RegionFeatures) -> RoutingDecision:
        c = self.config
        if f.region_type in (RegionType.FIGURE,) and not f.has_native_text:
            return RoutingDecision(Route.SKIP, "R00", "figure without text layer; no OCR")
        if f.has_native_text and f.native_text_reliable and f.region_type not in (
            RegionType.TABLE,
            RegionType.FORMULA,
        ):
            return RoutingDecision(
                Route.NATIVE, "R01", "reliable native text layer", (Route.FAST_OCR, Route.VLM)
            )
        if f.region_type == RegionType.TABLE:
            return RoutingDecision(
                Route.TABLE_MODEL, "R02", "table region -> specialized model", (Route.VLM,)
            )
        if f.region_type == RegionType.FORMULA:
            return RoutingDecision(
                Route.FORMULA_MODEL, "R03", "formula region -> specialized model", (Route.VLM,)
            )
        if f.region_type == RegionType.CHART:
            return RoutingDecision(Route.VLM, "R04", "chart requires visual reasoning")
        if c.fast_ocr_scripts is not None and f.script and f.script not in c.fast_ocr_scripts:
            return RoutingDecision(Route.VLM, "R05", f"script '{f.script}' unsupported by fast OCR")
        if f.image_quality is not None and f.image_quality < c.low_quality_threshold:
            return RoutingDecision(
                Route.VLM, "R06", f"low image quality ({f.image_quality:.2f})", (Route.FAST_OCR,)
            )
        if (
            f.layout_complexity is not None
            and f.layout_complexity >= c.high_complexity_threshold
        ):
            return RoutingDecision(
                Route.VLM, "R07", f"high layout complexity ({f.layout_complexity:.2f})",
                (Route.FAST_OCR,),
            )
        return RoutingDecision(Route.FAST_OCR, "R10", "default text region", (Route.VLM,))

    def _retry(self, f: RegionFeatures, ctx: RoutingContext) -> RoutingDecision:
        c = self.config
        if ctx.attempt > c.max_retries:
            return RoutingDecision(
                Route.UNCERTAIN, "X01", f"retry limit {c.max_retries} exceeded"
            )
        if ctx.remaining_budget_ms is not None and ctx.remaining_budget_ms <= 0:
            return RoutingDecision(Route.UNCERTAIN, "X02", "processing budget exhausted")
        prev = ctx.previous_route
        ladder = [r for r in c.escalation if r in ctx.available_routes]
        if prev in ladder:
            nxt = ladder[ladder.index(prev) + 1 :]
        elif prev in (Route.TABLE_MODEL, Route.FORMULA_MODEL):
            nxt = [r for r in ladder if r == Route.VLM]
        else:
            nxt = [r for r in ladder if r != prev and r != Route.NATIVE]
        if not nxt:
            return RoutingDecision(
                Route.UNCERTAIN, "X03", f"no escalation route after '{prev}'"
            )
        return RoutingDecision(nxt[0], "X10", f"escalate from '{prev}' (attempt {ctx.attempt})")

    def _ensure_available(self, d: RoutingDecision, ctx: RoutingContext) -> RoutingDecision:
        if d.route in ctx.available_routes or d.route in (Route.SKIP, Route.UNCERTAIN):
            return d
        for fb in d.fallbacks:
            if fb in ctx.available_routes:
                return RoutingDecision(
                    fb, d.rule_id + "-fb", f"{d.reason}; '{d.route}' unavailable -> '{fb}'"
                )
        return RoutingDecision(
            Route.UNCERTAIN, d.rule_id + "-na", f"{d.reason}; no available route"
        )
