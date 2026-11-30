"""Language routing: which recognition model(s) can read this region's text.

Independent of the model router (which decides the *kind* of processing: native / fast OCR /
table / VLM). The pipeline composes the two: ``route`` x ``language plan``.

Strategies:
* ``script_specific`` - one dominant script known; prefer models validated for the language.
* ``multilingual``    - several scripts (or unknown); one model covering all of them.
* ``multi_candidate`` - no single model covers all scripts; run per-script candidates and
                         let verification pick (never silently drop a script).
* ``none``            - no usable model; region is returned UNCERTAIN.

No language-specific model is a global default: Korean models are chosen only when Hangul is
detected or hinted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from document_intelligence.core.language.registry import scripts_for_languages
from document_intelligence.core.model_registry import DeploymentProfile, ModelCatalog
from document_intelligence.schemas.udr import LanguageEvidence, ScriptEvidence

Strategy = Literal["script_specific", "multilingual", "multi_candidate", "none"]


@dataclass(frozen=True)
class LanguagePlan:
    strategy: Strategy
    model_ids: tuple[str, ...]
    scripts: frozenset[str]
    reason: str
    per_script: dict[str, tuple[str, ...]] = field(default_factory=dict)


class LanguageRouter:
    name = "core.routing.language_router"

    def __init__(
        self,
        catalog: ModelCatalog,
        profile: DeploymentProfile,
        task: str = "text_recognition",
        dominant_threshold: float = 0.9,
        min_script_share: float = 0.02,
    ) -> None:
        self.catalog = catalog
        self.profile = profile
        self.task = task
        self.dominant_threshold = dominant_threshold
        self.min_script_share = min_script_share

    def plan(
        self,
        scripts: list[ScriptEvidence],
        languages: list[LanguageEvidence] | None = None,
        hints: list[str] | None = None,
    ) -> LanguagePlan:
        sig = [s for s in scripts if (s.proportion or 0) >= self.min_script_share]
        if sig:
            wanted = frozenset(s.script for s in sig)
            basis = "detected scripts"
        elif hints:
            wanted = frozenset(scripts_for_languages(hints))
            basis = f"caller hints {hints} (scripts not yet observed)"
        else:
            # Nothing known before recognition: require a multilingual model.
            ms = [r.model_id for r in self.catalog.find(task=self.task, profile=self.profile)
                  if r.capability.multilingual]
            if ms:
                return LanguagePlan("multilingual", tuple(ms[:1]), frozenset(),
                                    "no script evidence or hints; multilingual model")
            return LanguagePlan("none", (), frozenset(), "no script evidence and no "
                                "multilingual model available")

        lang = None
        if sig and (sig[0].proportion or 0) >= self.dominant_threshold and languages:
            cands = [lv.language for lv in languages if lv.script == sig[0].script]
            lang = cands[0] if len(cands) == 1 and cands[0] != "und" else None

        # 1) dominant single script
        if len(wanted) == 1 or (sig and (sig[0].proportion or 0) >= self.dominant_threshold
                                and len(sig) == 1):
            found = self.catalog.find(task=self.task, scripts=set(wanted), language=lang,
                                      profile=self.profile)
            if found:
                return LanguagePlan("script_specific", (found[0].model_id,), wanted,
                                    f"{basis}: {sorted(wanted)}; language={lang or 'und'}")

        # 2) one model covering all scripts
        cover = self.catalog.find(task=self.task, scripts=set(wanted), profile=self.profile)
        if cover:
            return LanguagePlan("multilingual", (cover[0].model_id,), wanted,
                                f"{basis}: {sorted(wanted)} covered by one model")

        # 3) per-script candidates
        per: dict[str, tuple[str, ...]] = {}
        for sc in sorted(wanted):
            found_sc = self.catalog.find(task=self.task, scripts={sc}, profile=self.profile)
            per[sc] = tuple(m.model_id for m in found_sc[:1])
        missing = [sc for sc, ms in per.items() if not ms]
        ids = tuple(dict.fromkeys(m for ms in per.values() for m in ms))
        if not ids:
            return LanguagePlan("none", (), wanted, f"no model for scripts {sorted(wanted)}")
        reason = f"{basis}: no single model covers {sorted(wanted)}"
        if missing:
            reason += f"; scripts without model: {missing} (results UNCERTAIN there)"
        return LanguagePlan("multi_candidate", ids, wanted, reason, per)
