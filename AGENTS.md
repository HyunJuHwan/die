# AGENTS.md — Agent roles and work split

This file is for any coding agent, including Claude Code subagents (`.claude/agents/*.md`) and other tools. Project rules are in CLAUDE.md, and those rules apply to every agent.

## What is actually configured

Only the agents below exist, in `.claude/agents/`. Claude Code supports project subagents, skills, hooks and permissions, but **no hooks or skills are configured yet**. They will be added once a repeated need shows up.

| Agent file | Role | May edit | Must not edit |
|---|---|---|---|
| `research.md` | Model, paper and competitor research from official sources, plus license verification of code, weights, base model and data | `docs/RESEARCH.md`, `docs/MODEL_COMPARISON.md`, `docs/LICENSE_INVENTORY.md` | `src/`, `tests/` |
| `evaluation.md` | Metrics, benchmark harness, regression gate, result analysis | `src/document_intelligence/evaluation/`, `evaluation/`, `tests/**/test_metrics*`, `docs/BENCHMARK.md` | core, adapters |
| `reviewer.md` | Code review, architecture-rule checks, license and security review, re-running tests | nothing (read-only report) | everything |

Implementation and architecture work stays in the main session. They touch shared interfaces such as UDR and `core/interfaces.py`, and changes there must be made in one place.

## Parallel work rules

- Before you start, write down which files or directories you own. Two agents must never edit the same file.
- UDR (`schemas/udr.py`) and `core/interfaces.py` have a single writer at a time, which is the main session.
- Research output must cite a URL and the date checked for each claim. If a claim can't be verified, write "확인 불가". Never fill gaps from memory.
- Algorithm work also produces a research note in `docs/research/` (principle, alternatives, hypothesis, environment, results, failures). See ADR-0011.
- Before reporting done, an agent runs `uv run pytest`, `uv run ruff check .` and `uv run mypy`, and reports the actual output.
