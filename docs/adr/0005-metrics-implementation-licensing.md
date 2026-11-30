# ADR-0005: Implement evaluation metrics in-house or from permissive code only

- Status: Accepted (Phase 0) · Date: 2026-11-27

## Context

The reference TEDS implementation (PubTabNet, Apache-2.0) imports the PyPI package `distance`, which is GPL. Our evaluation harness ships with the SDK, so it must stay permissive.

## Decision

- **CER, WER and EM:** implemented in-house (done). They report both syllable-level (NFC) and jamo-level (NFD) CER for Korean, and the normalization used is recorded with each result.
- **TEDS:** re-implemented with `apted` (MIT) for tree edit distance and `rapidfuzz` (MIT) for cell text distance. It is validated against published reference values before use.
- **GriTS:** vendored from microsoft/table-transformer (MIT, archived), with the copyright notice kept.
- **Detection mAP:** `faster-coco-eval` (Apache-2.0), with `pycocotools` (BSD) as the fallback.

## Consequences

The re-implemented metrics need parity tests against the reference outputs, which are run locally and not shipped.
