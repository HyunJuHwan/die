# Document Intelligence Engine

Multilingual (Korean/English first) Document Intelligence Engine. It is built only on
commercially licensable open-source components, and it is a core engine plus SDK, not a
wrapper around a single OCR tool or LLM API.

> **Status: Phase 0 (research and foundation).** No model adapters exist yet, so the engine
> cannot parse documents. What exists today:
> - the UDR schema (Pydantic)
> - adapter interfaces and a license gate
> - a rule-based router
> - input guards
> - verification primitives
> - JSON/Markdown/Text exporters
> - text metrics (CER/WER)
> - a minimal CLI

## Quick start (development)

```powershell
python -m pip install --user uv        # once
uv sync                                # creates .venv with dev tools
uv run pytest                          # unit tests
uv run ruff check . ; uv run mypy      # lint / type-check
uv run docintel version
uv run docintel schema --out udr.schema.json
uv run docintel inspect some.pdf       # size / signature / sha256 guard
uv run docintel eval-text --ref ref.txt --hyp hyp.txt
```

## Documentation

| Doc | Purpose |
|---|---|
| [docs/PRD.md](docs/PRD.md) | Product requirements & scope |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, module boundaries, router |
| [docs/UDR_SCHEMA.md](docs/UDR_SCHEMA.md) | Universal Document Representation |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Research findings (2026-11-27) |
| [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md) | Candidate models, licenses, verdicts |
| [docs/LICENSE_POLICY.md](docs/LICENSE_POLICY.md) | License rules |
| [docs/LICENSE_INVENTORY.md](docs/LICENSE_INVENTORY.md) | Every dependency/model/dataset and status |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | Evaluation harness, metrics, datasets, regression gate |
| [docs/SECURITY.md](docs/SECURITY.md) | Threat model for untrusted documents |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Environment, tooling, conventions |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Phases & Phase 1 work breakdown |
| [docs/adr/](docs/adr/) | Architecture Decision Records |

## License

Proprietary. Third-party components are tracked in
[docs/LICENSE_INVENTORY.md](docs/LICENSE_INVENTORY.md).
