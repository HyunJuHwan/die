# Changelog

All notable changes to the Document Intelligence Engine. Dates are UTC. Versions follow the
package version in `pyproject.toml`. Tags `v0.2.0-rc1` and `v0.2.0` are pushed with owner approval (Item #16).

## [0.2.0] — 2026-12-03 — DocOCR v0.2

Final release of DocOCR v0.2 (owner approval, Item #16). **Identical to 0.2.0rc1 except the
version metadata**: no engine, default-setting or model change since the freeze `02fd392`
(`config_sha256` CPU `c49a5fcf…` / CUDA `13274c7b…` unchanged). Changes since rc1: RC review
(Codex, no Critical/High) documentation fixes `d688d7f`, version 0.2.0rc1 -> 0.2.0. Release
notes: `docs/RELEASE_NOTES_DOCOCR_V0.2.0.md`; final report: `docs/DOCOCR_V02_FINAL_REPORT.md`.

## [0.2.0rc1] — 2026-12-03 — DocOCR v0.2 Release Candidate 1

DocOCR v0.2 "Adaptive OCR Research & Optimization". Defaults frozen at `02fd392`
(`docs/DOCOCR_V02_FREEZE.md`). Final report: `docs/DOCOCR_V02_FINAL_REPORT.md`; release notes:
`docs/RELEASE_NOTES_DOCOCR_V0.2.0-rc1.md`.

### Changed (default behaviour)
- **Korean-line whitespace bias in CTC greedy decoding** (EXP-004 V2′, ADR-0014): a log-prob
  offset β = +2.0 on the space class for lines whose unbiased greedy text contains Hangul; Latin
  lines are decoded exactly as in v0.1. KDoc validation strict presence 0.393 → 0.518
  (+12.46pt [+7.29, +18.15]); English unchanged. The v0.1 behaviour is
  `experiments/EXP-004*/configs/v01_greedy.json`.
- `config_sha256` of the default changes accordingly (prediction caches never serve v0.1
  predictions to the new default).

### Added (off by default, experiment paths)
- Recognition crop policy (EXP-003), selective / full prefix beam with space bias (EXP-004),
  two-pass detection (EXP-009), CUDA EP option overrides, reduced recogniser output path
  (EXP-007), derived precision variants FP16 / INT8 (EXP-008), recognition width bucketing
  (EXP-005/006), confidence calibration tooling (EXP-010), selective retry with UDR corrections
  and UNCERTAIN status (EXP-011). All excluded from `config_sha256` at their default values.
- Evaluation protocol v0.2 (ADR-0013): five data roles with a sealed Final Blind Test,
  document-group bootstrap and MDE, prediction cache, resume, measurement lock, GT-crop
  recognition evaluation, crop-parity / Golden Artifact tool, experiment registry with
  pre-registration.
- Raw text provenance: `text_raw`, `text_greedy` kept unnormalised next to the evaluation text.

### Fixed
- Stage A review (Codex): blind-seal bypass, raw-backup path validation, resume integrity,
  compare input identity, small-sample statistics, lock races, URL normalisation, downloader
  hash check, git-failure dirty detection, rescoring mismatch.
- Stage B review (Codex): canonical space-biased greedy definition and tie handling, β
  selection cohort, jamo-aware Hangul detection, unnormalised raw greedy text, near-tie trigger
  without the blank, cache hits keeping raw fields.
- EXP-010: Platt fitter divergence (Newton with step halving + target smoothing).

### Not adopted (recorded with reasons)
- EXP-003 crop policies, EXP-009 adaptive resolution, EXP-002 DB grid, EXP-007 CUDA options /
  reduced output (Optional: CPU 12 threads on this PC), EXP-008 FP16 / INT8, EXP-005/006,
  EXP-010 calibrated confidence in the output (Optional), EXP-011 retry. See
  `docs/research/OCR_EXPERIMENT_REPORT.md`.

## [0.1.0] — 2026-11-30 — DocOCR v0.1

- Independent PP-OCRv5 ONNX OCR core (ADR-0012), baseline vs official PaddleOCR / RapidOCR /
  Tesseract (`docs/research/OCR_BASELINE_REPORT.md`, `docs/CHECKPOINT_DOCOCR_V01.md`).
