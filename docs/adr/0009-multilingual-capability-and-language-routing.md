# ADR-0009: Multilingual-first — script/language separation, capability registry, language routing

- Status: Accepted
- Date: 2026-11-30

## Context

The engine is multilingual. Korean and English are only the first languages we evaluate, so no language-specific model may become the global default.

## Decision

1. **Script and language are separate concepts.**
   - Scripts use ISO 15924 codes and come from `core/language/script.py`, which detects them from Unicode ranges in text that has already been recognized.
   - Languages use BCP-47 codes and come from `core/language/infer.py`.
   - When the mapping is ambiguous, inference returns several candidates or `und` instead of guessing. For example, Hani alone yields {zh, ja, ko} and Latin alone yields `und`, unless the caller supplied hints.
   - Caller hints are recorded with `source="declared"`.
2. **UDR v0.2.0 carries both at every level.**
   - Document, Page and Region each have `scripts[]` (`ScriptEvidence`: script, proportion, source) and `languages[]` (`LanguageEvidence`: language, script, confidence, source).
   - Region also has `direction`.
   - TextContent keeps `language`, `script` and `direction`.
   - Vertical text (`ttb`) can be represented, but code points alone cannot reveal it, so detecting it needs visual evidence.
3. **The Capability Registry** (`Capability` in `ModelRecord`) has these fields:
   - `tasks`
   - `supported_languages`, `supported_scripts`: the vendor's claims
   - `validated_languages`: language → benchmark run id, filled in only after we measure it
   - `multilingual`
   - `supported_region_types`, `input_constraints`, `runtime_requirements`
   - `measured_resources`
   - We keep "supported" and "validated" strictly apart. A test enforces that every validated language has a run reference.
4. **Language routing** (`core/routing/language_router.py`) is independent of model routing (`rule_router.py`, which decides between native, fast OCR, table and VLM). It uses four strategies:

   | Strategy | Used when |
   |---|---|
   | `script_specific` | One dominant script is known. Models validated for that language rank first |
   | `multilingual` | One model covers every script observed or hinted |
   | `multi_candidate` | Per-script candidates are run, and scripts with no model are reported |
   | `none` | Nothing fits, and the region becomes UNCERTAIN |

   If nothing is known before recognition (no evidence and no hints), only multilingual models are considered.
5. **PP-OCRv6 stays in the catalog** as a candidate for Latin and CJK scripts. It is never selected for Hangul.

## Consequences

- Adding a language is a data change. It means adding entries to `LANGUAGE_SCRIPTS` and to the model capabilities, with no core code changes.
- Phase 1 validates ko and en only. ja and zh remain "supported, not validated".
