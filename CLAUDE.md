# CLAUDE.md — Document Intelligence Engine

Instructions for Claude Code. Read these first. Full context lives in `docs/` (start with docs/ARCHITECTURE.md and docs/ROADMAP.md).

## Project in one paragraph

This is a long-term personal R&D project: a multilingual (ko/en first) Document Intelligence Engine. It is a core engine, CLI, model adapters and an evaluation harness, written in Python, with a C++ native runtime planned. It is not a wrapper around one OCR tool or LLM API.

It has four goals (ADR-0011):
1. Build OCR/AI core engineering skill.
2. Develop our own algorithms and models.
3. Contribute to open source.
4. Keep commercialization possible.

The project license and how much is published are **undecided**, so do not label anything "proprietary" or "open source".

Priority order:
1. OCR algorithms
2. CV models
3. Training
4. Inference optimization
5. C++ core
6. Document structure
7. Evaluation
8. SDK

There is no web UI or service work.

Current phase: Phase 1. Milestones 1–3 done (checkpoint docs/CHECKPOINT_PHASE1_M3.md). Milestone 4 in progress: DocOCR v0.1 (PP-OCRv5 ONNX OCR core) done and its baseline frozen (docs/CHECKPOINT_DOCOCR_V01.md, ADR-0012); layout adapters are next. Download budget and status: docs/DOWNLOAD_LEDGER.md.

## Commands

```powershell
$env:Path = "$env:APPDATA\Python\Python313\Scripts;$env:Path"   # uv on PATH (Windows)
uv sync                                   # core env .venv (Py 3.13)
$env:UV_PROJECT_ENVIRONMENT=".venv-ml"; uv sync --python 3.12 --extra ml   # ML env (ADR-0007)
uv run pytest          # must pass before reporting success (both envs)
uv run ruff check .
uv run mypy            # strict
uv run docintel license audit
uv run python scripts/check_wheel.py      # product wheel isolation
.venv-ml\Scripts\docintel doctor          # real GPU smoke tests
uv run python scripts/fetch_assets.py; uv run docintel dataset build-smoke
.venv-ml\Scripts\docintel benchmark run --systems native --split all; ... benchmark report
```

## Hard rules

1. **License first.**
   - Every new dependency, model, weight file or dataset needs a row in docs/LICENSE_INVENTORY.md, added in the same change.
   - Check code, weights, base model and data independently.
   - If a license is unclear, mark it `review` and do not use it.
   - Never add anything AGPL, GPL, SSPL, NC or research-only to product code.
   - Specifically excluded: PyMuPDF, pdf2image/Poppler, Ghostscript, ultralytics and any model that needs it, DEIMv2, `rfdetr[plus]`, and the `distance` package.
2. **Core stays clean.**
   - `document_intelligence.core` and `schemas` must not import adapters or any ML runtime (torch, onnxruntime, paddle, transformers, cv2).
   - Adapters convert external output to UDR.
3. **No guessing.**
   - If a value can't be confirmed, set it to `ElementStatus.UNCERTAIN` or `ValidationStatus.UNCERTAIN`.
   - Keep the original value in a `Correction` whenever something is changed.
   - Never compare raw confidences across different models.
4. **Honest reporting.**
   - Never present mock or placeholder output as model performance.
   - Never claim tests pass without running them.
   - Label measured numbers and targets separately.
   - Label vendor benchmark numbers as vendor-reported.
5. **Ask first** before any of the following:
   - downloading large models (more than about 1 GB) or datasets
   - anything that costs GPU or cloud money
   - sending any document to an external service
   - installing system-level software
6. **Security.**
   - Treat input files as untrusted (docs/SECURITY.md).
   - No pickle loading: prefer safetensors/ONNX, and use `torch.load(weights_only=True)`.
   - `trust_remote_code` only at a reviewed, pinned revision.
   - Never log document text or file paths.
7. **Research documentation is part of done.** A core algorithm feature needs all three of these:
   - the implementation and its tests
   - measured results
   - a note in `docs/research/` that follows `TEMPLATE.md`

   Record failures and limits. Do not copy code from GPL or AGPL implementations; reading them to understand them is allowed. Any MIT, BSD or Apache code that is borrowed needs its source recorded.
8. **Never commit** model weights, documents, datasets, `.env` or keys (`.gitignore` covers these; keep it that way).

## Conventions

- Python ≥3.11 (dev on 3.13), full type hints, mypy strict, Ruff (line length 100).
- Small, testable modules. Use dependency injection through Protocols in `core/interfaces.py`. Load models lazily.
- Every adapter has a `ModelCard`. Register adapters through `AdapterRegistry` with the right profile.
- Record significant decisions as ADRs in `docs/adr/NNNN-title.md`. If you change a large existing file, record why in the PR or commit message.
- Docs are written in Korean, with technical terms in English. Code and comments are in English.
- Git (docs/DEVELOPMENT.md §6): stage only the files you changed (never `git add -A`, `git add .` or `git commit -a`) and read `git diff --cached` before committing. Commit messages are Korean: `<영역> · <영역>: <무엇을 — 왜 · 세부>`. Do not add `Co-Authored-By:` lines to commit messages. The author and committer is always `HyunJuHwan <120611756+HyunJuHwan@users.noreply.github.com>` (set in the repo-local git config); never a work or personal email. Commit or push only when the user asks.

## Environment facts (measured 2026-11-27, RAM/storage corrected 2026-11-30)

- Windows 11, i7-14700F (20 cores / 28 threads), 32 GB RAM (31.8 GB usable; the earlier 15.8 GB figure was wrong), RTX 3050 8 GB, 932 GB storage. This is **not** the M5/48 GB machine the original spec assumed (ADR-0002).
- No vLLM on Windows. Do not plan on PaddlePaddle for Windows (v3.4.0 was its last Windows release). Use ONNX Runtime first.

## Subagents

Role definitions are in `.claude/agents/`. AGENTS.md says how work is split between them. Parallel agents must not edit the same files.
