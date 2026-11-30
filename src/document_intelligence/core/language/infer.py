"""Language inference from script evidence (+ optional caller hints).

Script and language are different: ``Hani`` alone may be zh or ja; ``Latn`` may be any of
hundreds of languages. When the mapping is ambiguous we return several candidates (or
``und``) instead of guessing. A statistical/ML language detector can implement
``LanguageDetector`` later without changing callers.
"""

from __future__ import annotations

from typing import Protocol

from document_intelligence.schemas.udr import EvidenceSource, LanguageEvidence, ScriptEvidence

# Scripts that identify (almost) one language on their own.
_SCRIPT_TO_LANGUAGE = {"Hang": "ko", "Hira": "ja", "Kana": "ja", "Thai": "th", "Grek": "el",
                       "Hebr": "he"}
# Scripts shared by several languages: candidates only.
_SHARED_SCRIPT_CANDIDATES = {"Hani": ["zh", "ja", "ko"], "Arab": ["ar", "fa", "ur"],
                             "Cyrl": ["ru", "uk", "bg", "sr"], "Deva": ["hi", "mr", "ne"]}


class LanguageDetector(Protocol):
    def detect(self, text: str, scripts: list[ScriptEvidence],
               hints: list[str] | None = None) -> list[LanguageEvidence]: ...


def _hint_for_script(hints: list[str], script: str) -> list[str]:
    from document_intelligence.core.language.registry import LANGUAGE_SCRIPTS

    return [h for h in hints if script in LANGUAGE_SCRIPTS.get(h.split("-")[0], ())]


def infer_languages(
    scripts: list[ScriptEvidence],
    hints: list[str] | None = None,
    min_proportion: float = 0.05,
) -> list[LanguageEvidence]:
    """Return language candidates, one or more per significant script.

    * Japanese kana present => Hani in the same text is attributed to ja.
    * Caller hints (e.g. ["ko","en"]) narrow shared scripts; hints are marked ``declared``.
    * Otherwise ``und`` with the script is returned rather than a guess.
    """
    hints = hints or []
    present = {s.script for s in scripts if (s.proportion or 0) >= min_proportion}
    out: list[LanguageEvidence] = []
    seen: set[tuple[str, str]] = set()

    def add(lang: str, script: str, source: EvidenceSource) -> None:
        if (lang, script) not in seen:
            seen.add((lang, script))
            out.append(LanguageEvidence(language=lang, script=script, source=source))

    for s in scripts:
        if s.script not in present:
            continue
        sc = s.script
        if sc in _SCRIPT_TO_LANGUAGE:
            add(_SCRIPT_TO_LANGUAGE[sc], sc, "inferred_from_script")
        elif sc == "Hani" and ({"Hira", "Kana"} & present):
            add("ja", sc, "inferred_from_script")
        elif sc == "Hani" and "Hang" in present:
            add("ko", sc, "inferred_from_script")  # Hanja within Korean text
        else:
            hinted = _hint_for_script(hints, sc)
            if hinted:
                for h in hinted:
                    add(h, sc, "declared")
            elif sc in _SHARED_SCRIPT_CANDIDATES:
                for cand in _SHARED_SCRIPT_CANDIDATES[sc]:
                    add(cand, sc, "inferred_from_script")
            else:
                add("und", sc, "inferred_from_script")
    return out
