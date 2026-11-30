# ADR-0010: PDF Fast Path via Page Analyzer

- Status: Accepted
- Date: 2026-11-30

## Context

Running layout detection and vision models on every page wastes compute on native PDFs. On the other hand, a text layer is not trustworthy just because it exists. It may be a prior OCR layer (invisible text), it may have broken ToUnicode maps, or its glyph order may be scrambled.

## Decision

`core/ingest/page_analyzer.py` is pure logic. It works on `PageFeatures` that the PDFium adapter extracts and produces three independent outputs:

- `text_source`: native / ocr_layer / image_only / mixed / empty
- `layout_complexity`: 0..1, from column count, ruling lines, image area and line count
- `route`:

  | Route | Meaning |
  |---|---|
  | `native_fast_path` | Trusted text, simple layout. No rendering and no OCR |
  | `native_plus_layout` | Trusted text, complex layout. Layout detection runs, but the native text is kept |
  | `hybrid` | Native text for text regions, vision for image regions |
  | `vision` | The page needs OCR or a VLM |
  | `empty` | Nothing to process |

The native text layer is trusted only if all of the following hold:

- Invisible text is below 80%. Above that, we treat it as a prior OCR layer, record it as a candidate, and do not trust it.
- Unicode errors are at most 2%. Errors include unmapped glyphs, U+FFFD, private-use code points and control characters.
- Backward order violations on the same baseline are at most 10%.

Two more cases are flagged rather than rejected:

- Duplicated glyphs, from fake bold or overprinting.
- Visible text drawn over images.

These thresholds are initial and untuned. They live in `AnalyzerConfig` and will be calibrated on the tuning set.

Coordinates:

- PDFium character boxes are mapped to the displayed page with `FPDF_PageToDevice`. We checked it against rendered ink for rotations of 0/90/180/270 and it agreed within ±1 px.
- Glyph fragments that PDFium splits are merged back into lines when they sit on the same baseline and run forward.
- The line band height is used, so small glyphs such as `,` do not break a line.

`pipeline/native.py` builds the UDR:

- Pages on the native routes get regions from the text layer, with `origin=native_layer`.
- Pages that need a component that is not yet configured are marked `pending` (`layout_pending` / `vision_pending`). Their trace step has `outcome="skipped"`, and nothing is invented for them.
- `PdfKind` (document level) is derived from the page `text_source` values. It does not replace them.
- Parsing of untrusted input can run in a spawned subprocess with a timeout (`runtime/isolation.py`).

## Consequences

- Multi-column and table pages need the Milestone 4 layout adapter before they get correct structure and reading order.
- Memory limits per process on Windows (Job Objects) are not implemented yet, as recorded in SECURITY.md.
