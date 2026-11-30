# ADR-0001: Python, uv, and package layout

- Status: Accepted (Phase 0) · Date: 2026-11-27

## Context

- The core engine needs reproducible environments and must type-check cleanly.
- It should have minimal runtime dependencies.
- The heavy ML stacks (torch, onnxruntime, transformers) differ by platform.

## Decision

- **Python `>=3.11`, developed on 3.13.**
  - Every Phase-1 candidate runtime publishes cp313 Windows wheels: torch 2.15, onnxruntime 1.32, openvino 2026.4, transformers 5.x.
- **uv** (MIT/Apache-2.0) is the package manager. It gives us `uv.lock` for reproducibility and dependency groups for dev tooling.
- **hatchling** is the build backend. Code uses the `src/` layout, under the package name `document_intelligence`.
- The core has one runtime dependency: `pydantic>=2.9,<3`. Model stacks live in optional extras, one per adapter family.
- Evaluation **metric code** lives in `src/document_intelligence/evaluation/` so it can be imported and tested.
  - The top-level `evaluation/` directory holds only dataset manifests and reports.
  - This deviates from spec §11 on purpose, to avoid a second importable root.
- Tooling: Ruff (lint, including the bandit `S` rules), mypy `--strict` with the pydantic plugin, and pytest.

## Consequences

- Benchmark-only third-party systems run in separate environments and are not extras of this package.
- Python 3.11 (CI matrix in Phase 1) will catch any 3.13-only syntax.
