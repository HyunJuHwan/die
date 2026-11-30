# ADR-0006: Initial model candidates (provisional, pre-measurement)

- Status: **Proposed**. It needs user approval and Phase 1 measurement.
- Date: 2026-11-27

## Decision (provisional)

See MODEL_COMPARISON.md §5. Summary:

| Area | Candidates |
|---|---|
| PDF | pypdfium2 and pypdf |
| Fast OCR | PP-OCRv5 det + `korean_PP-OCRv5_mobile_rec` (ONNX), with Tesseract `kor` as the second baseline |
| Layout | Docling heron (ONNX) vs PP-DocLayout (ONNX) |
| Tables | SLANeXt vs TableFormer |
| Local VLM | PaddleOCR-VL 0.9B. Alternatives: Qwen3-VL-2B/4B, Qwen3.5-2B/4B, Gemma 4 E4B |
| Server VLM | Qwen3.5-27B / Qwen3-VL-32B. KETI HAECHI-27B only after its training-data provenance is confirmed |
| End-to-end comparators | Docling, PP-StructureV3, PaddleOCR-VL. MinerU and Marker are benchmark-only |

## Excluded (reasons recorded)

| Candidate | Reason |
|---|---|
| DEIMv2 | non-commercial since 2026-08-24 |
| DocLayout-YOLO and ultralytics-family models | AGPL |
| PP-OCRv6 for Korean | no Korean support |
| Qwen2.5-VL-3B | Qwen Research License |
| HunyuanOCR | Korea excluded from territory |
| Chandra | non-compete clause |
| EXAONE 4.5 | NC |
| Kanana | restrictions on on-prem/API resale and on weight modification |
| LayoutLMv3 | CC BY-NC-SA |
| PyMuPDF, Ghostscript | AGPL |
| pdf2image | Poppler is GPL |

## Revisit when

- Phase 1 baseline results are available.
- Any candidate's license changes. Licenses are re-checked quarterly, per LICENSE_POLICY §4.
