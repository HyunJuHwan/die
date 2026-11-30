# ADR-0008: License gate v2 — evidence, approvals, separated risks

- Status: Accepted
- Date: 2026-11-30
- Revises: ADR-0003

## Context

The Phase 0 review found a gap: in the v1 gate, a model marked CONDITIONAL could be registered under the product profile without any proof that its conditions were met.

## Decision

`core/model_registry.py` now holds each model as a `ModelRecord`, stored as data in `configs/models/*.toml`. A record contains:

- `LicenseRecord`, with these fields:
  - `code_license`, `weights_license`
  - `base_model`, `base_model_license`
  - `dataset_provenance_status`, `verified_revision`, `source_url`, `verified_at`
  - `evidence[]`: the URL and the quoted license line
  - `commercial_conditions[]`, each with a `satisfied` flag and its evidence
  - `approval`: status, approver, date and profiles
  - `allowed_profiles`, `permitted_uses`, `artifact_hashes`
- `RiskAssessment`, which records five risks as separate dimensions:
  - explicit restriction
  - license verification: verified, partial or unverified
  - data provenance
  - patent and third-party rights
  - project policy
- `Capability`: see ADR-0009.

`evaluate_gate(record, profile, use)` applies these rules:

| Profile | Requirements |
|---|---|
| any | Status is not review or excluded; the profile is in `allowed_profiles`; evidence exists; the pinned revision matches `verified_revision` |
| product | All of the above, plus: verification is `verified`, there is no explicit restriction, artifact hashes are recorded, and status is not benchmark_only. For **conditional**, every condition must be satisfied **and** there must be an `approved` approval that covers product |
| benchmark | All of the above. For **benchmark_only**, the requested use must appear in `permitted_uses`, which is the evaluation scope the license allows |

Undisclosed training data produces a warning, not a block. We track it as its own risk.

Physical separation of product and benchmark code:

- `scripts/check_wheel.py` builds the product wheel and fails if any of these is true:
  - a file outside `document_intelligence/` is included
  - a weight or document artifact is included
  - there is a core `Requires-Dist` beyond {pydantic, pypdfium2, pillow}
  - an excluded package appears anywhere in the dependencies
- Benchmark-only third-party systems will live in `benchmarks/third_party/<name>/`, each with its own environment. That directory is excluded from the wheel and from ruff.
- An import-boundary test forbids the package from importing `benchmarks`.

## Re-review of Phase 0 verdicts

The Phase 0 doc marked some models ALLOW even though part of their evidence was missing. These are now **partial** (product-blocked, benchmark-allowed) or **REVIEW**. The changes are in MODEL_COMPARISON.md §6.

## Consequences

- As of 2026-11-30, every Paddle ONNX model and Docling heron is product-blocked until a LICENSE file or other primary evidence is obtained. Their HF repos have card metadata only.
- Only `pdfium.native_text` passes the product gate today. Tesseract will also pass once its artifact hashes are recorded.
