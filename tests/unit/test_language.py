from datetime import date

import pytest

from document_intelligence.core.language.infer import infer_languages
from document_intelligence.core.language.registry import scripts_for_languages
from document_intelligence.core.language.script import detect_scripts, dominant_direction
from document_intelligence.core.model_registry import (
    Capability,
    DeploymentProfile,
    LicenseEvidence,
    LicenseRecord,
    ModelCatalog,
    ModelRecord,
)
from document_intelligence.core.routing.language_router import LanguageRouter
from document_intelligence.schemas.udr import TextDirection


def test_detect_scripts_mixed_ko_en() -> None:
    s = detect_scripts("총 금액 Total 12,000원")
    by = {e.script: e.proportion for e in s}
    assert set(by) == {"Hang", "Latn"}
    # 4 Hangul syllables (총 금 액 원) vs 5 Latin letters (Total); digits/punct not counted
    assert by["Hang"] == pytest.approx(4 / 9, abs=1e-3)
    assert by["Latn"] == pytest.approx(5 / 9, abs=1e-3)
    assert s[0].script == "Latn"


def test_detect_scripts_other_scripts_and_direction() -> None:
    assert detect_scripts("こんにちは世界")[0].script == "Hira"
    ar = detect_scripts("مرحبا بالعالم")
    assert ar[0].script == "Arab" and dominant_direction(ar) == TextDirection.RTL
    assert detect_scripts("12,345.00 - ()") == []


def test_infer_languages_not_overconfident() -> None:
    langs = infer_languages(detect_scripts("Hello world"))
    assert [(x.language, x.script) for x in langs] == [("und", "Latn")]
    hinted = infer_languages(detect_scripts("Hello world"), hints=["ko", "en"])
    assert [(x.language, x.source) for x in hinted] == [("en", "declared")]
    zh = {x.language for x in infer_languages(detect_scripts("中华人民共和国"))}
    assert zh == {"zh", "ja", "ko"}  # Hani alone is ambiguous
    ja = {x.language for x in infer_languages(detect_scripts("東京へ行きます"))}
    assert ja == {"ja"}
    ko = {x.language for x in infer_languages(detect_scripts("대한民國 헌법"))}
    assert ko == {"ko"}


def test_scripts_for_languages() -> None:
    assert scripts_for_languages(["ko", "en"]) == {"Hang", "Hani", "Latn"}
    with pytest.raises(KeyError):
        scripts_for_languages(["xx"])


def _rec(mid: str, scripts: list[str], langs: list[str], multi: bool = False,
         validated: dict[str, str] | None = None) -> ModelRecord:
    return ModelRecord(
        model_id=mid, display_name=mid, revision="r",
        capability=Capability(tasks=["text_recognition"], supported_scripts=scripts,
                              supported_languages=langs, multilingual=multi,
                              validated_languages=validated or {}),
        license=LicenseRecord(
            commercial_status="allowed", verified_revision="r",
            allowed_profiles=[DeploymentProfile.BENCHMARK],
            evidence=[LicenseEvidence(component="weights", url="u", quote="q",
                                      retrieved_at=date(2026, 11, 30))]),
    )


CAT = ModelCatalog([
    _rec("ko_rec", ["Hang", "Latn"], ["ko", "en"], multi=True),
    _rec("en_rec", ["Latn"], ["en"], validated={"en": "run-1"}),
    _rec("cjk_rec", ["Hani", "Latn", "Hira", "Kana"], ["zh", "ja", "en"], multi=True),
])
R = LanguageRouter(CAT, DeploymentProfile.BENCHMARK)


def test_router_english_does_not_default_to_korean() -> None:
    sc = detect_scripts("Invoice total amount due")
    plan = R.plan(sc, infer_languages(sc, hints=["en"]))
    assert plan.strategy == "script_specific" and plan.model_ids == ("en_rec",)


def test_router_korean_and_mixed() -> None:
    assert R.plan(detect_scripts("대한민국 정부 문서")).model_ids == ("ko_rec",)
    mixed = R.plan(detect_scripts("총 금액 Total amount"))
    assert mixed.strategy == "multilingual" and mixed.model_ids == ("ko_rec",)


def test_router_multi_candidate_when_no_single_model() -> None:
    plan = R.plan(detect_scripts("한국어 日本語のテキスト"))
    assert plan.strategy == "multi_candidate"
    assert set(plan.model_ids) == {"ko_rec", "cjk_rec"}


def test_router_hints_before_recognition_and_none() -> None:
    plan = R.plan([], hints=["ja"])
    assert plan.model_ids == ("cjk_rec",)
    assert R.plan(detect_scripts("مرحبا")).strategy == "none"
    unknown = R.plan([])
    assert unknown.strategy == "multilingual"  # no evidence -> multilingual model, not ko
