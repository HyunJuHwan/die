# ADR-0004: UDR coordinate system and Pydantic v2

- Status: Accepted (Phase 0) · Date: 2026-11-27

## Context

Each kind of model reports coordinates in its own space:

- Detectors use render pixels at a chosen DPI.
- PDF parsers use points with a bottom-left origin.
- VLMs often use a 0–1000 grid.

We need one canonical space.

## Decision

- **Coordinate space:**
  - `BoundingBox` uses normalized page coordinates in [0, 1].
  - The origin is top-left, x points right, y points down.
  - An optional 4-point polygon covers rotated text.
- **Physical page size** is stored once per page in PDF points (`width_pt`, `height_pt`).
- **Conversion is the adapter's job.** Adapters convert into this space, using helpers such as `BoundingBox.from_absolute`, which clamps to the page.
- **Pydantic v2** models are used with `extra="forbid"` and `validate_assignment=True`. The JSON Schema is generated from code, so there is a single source of truth.

## Alternatives considered

- **Absolute points:** DPI-independent, but awkward for image inputs that have no physical size.
- **Pixels at a canonical DPI:** lossy, and it ties the schema to rendering.

## Consequences

- For image inputs, a default of 72 dpi is assumed to derive the physical size. `Page.image_quality` and the provenance record the true DPI.
- Precision on very large drawings is still to be validated (UDR_SCHEMA §5).
