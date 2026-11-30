# Document Intelligence Engine

Multilingual (Korean/English first) Document Intelligence Engine: a long-term R&D project in
OCR core algorithms, document AI models and native inference. It depends only on
permissively licensed components, and it is a core engine plus SDK, not a wrapper around a
single OCR tool or LLM API. See ADR-0011 for the project's goals.

> **Status: Phase 1, Milestones 1–3 done** (see `docs/CHECKPOINT_PHASE1_M3.md`).
> - Works today: PDF and image input with security guards, Page Analyzer with the native PDF fast
>   path, UDR 0.2.0, the license gate v2 with its capability registry, language routing, the
>   benchmark harness (with a synthetic smoke set), the regression gate, and a GPU runtime doctor.
> - Not yet integrated: OCR, layout and VLM adapters (Milestones 4–5). Scanned pages are marked
>   `vision_pending`, and their content is not guessed.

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
uv run docintel parse some.pdf --format markdown --languages ko,en
uv run docintel models list ; uv run docintel license audit
```

ML environment and benchmarking: see docs/DEVELOPMENT.md §5.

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
| [docs/DOWNLOAD_LEDGER.md](docs/DOWNLOAD_LEDGER.md) | Download budget tracking |
| [docs/research/](docs/research/) | Research notes and learning documents (template + index) |
| [docs/adr/](docs/adr/) | Architecture Decision Records |

## License

**Not yet licensed.** The project license and what will be published have not been decided
(ADR-0011). Until then, no rights are granted. Third-party components are tracked in
[docs/LICENSE_INVENTORY.md](docs/LICENSE_INVENTORY.md).
