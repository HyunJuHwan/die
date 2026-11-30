from document_intelligence.core.routing.rule_router import (
    RegionFeatures,
    Route,
    RouterConfig,
    RoutingContext,
    RuleRouter,
)
from document_intelligence.schemas import RegionType

R = RuleRouter()


def test_reliable_native_text_goes_native() -> None:
    d = R.route(RegionFeatures(RegionType.PARAGRAPH, has_native_text=True,
                               native_text_reliable=True))
    assert d.route == Route.NATIVE and d.rule_id == "R01"


def test_native_text_not_used_for_tables() -> None:
    d = R.route(RegionFeatures(RegionType.TABLE, has_native_text=True, native_text_reliable=True))
    assert d.route == Route.TABLE_MODEL


def test_low_quality_goes_vlm_and_default_fast_ocr() -> None:
    assert R.route(RegionFeatures(RegionType.PARAGRAPH, image_quality=0.1)).route == Route.VLM
    assert R.route(RegionFeatures(RegionType.PARAGRAPH, image_quality=0.9)).route == Route.FAST_OCR


def test_unsupported_script_goes_vlm() -> None:
    r = RuleRouter(RouterConfig(fast_ocr_scripts=frozenset({"Hang", "Latn"})))
    assert r.route(RegionFeatures(RegionType.PARAGRAPH, script="Arab")).route == Route.VLM
    assert r.route(RegionFeatures(RegionType.PARAGRAPH, script="Hang")).route == Route.FAST_OCR


def test_unavailable_route_falls_back_or_uncertain() -> None:
    ctx = RoutingContext(available_routes=frozenset({Route.FAST_OCR}))
    d = R.route(RegionFeatures(RegionType.PARAGRAPH, image_quality=0.1), ctx)
    assert d.route == Route.FAST_OCR and d.rule_id.endswith("-fb")
    ctx2 = RoutingContext(available_routes=frozenset({Route.NATIVE}))
    assert R.route(RegionFeatures(RegionType.CHART), ctx2).route == Route.UNCERTAIN


def test_retry_escalates_then_stops_at_limit() -> None:
    f = RegionFeatures(RegionType.PARAGRAPH)
    d1 = R.route(f, RoutingContext(attempt=1, previous_route=Route.FAST_OCR))
    assert d1.route == Route.VLM
    d2 = R.route(f, RoutingContext(attempt=2, previous_route=Route.VLM))
    assert d2.route == Route.UNCERTAIN  # nothing above VLM
    d3 = R.route(f, RoutingContext(attempt=3, previous_route=Route.NATIVE))
    assert d3.route == Route.UNCERTAIN and d3.rule_id == "X01"


def test_retry_respects_budget() -> None:
    d = R.route(RegionFeatures(RegionType.PARAGRAPH),
                RoutingContext(attempt=1, previous_route=Route.NATIVE, remaining_budget_ms=0))
    assert d.route == Route.UNCERTAIN and d.rule_id == "X02"


def test_table_retry_escalates_to_vlm() -> None:
    d = R.route(RegionFeatures(RegionType.TABLE),
                RoutingContext(attempt=1, previous_route=Route.TABLE_MODEL))
    assert d.route == Route.VLM


def test_every_decision_has_reason() -> None:
    for t in RegionType:
        d = R.route(RegionFeatures(t))
        assert d.reason and d.rule_id
