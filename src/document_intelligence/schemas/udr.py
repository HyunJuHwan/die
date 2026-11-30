"""Universal Document Representation (UDR).

Every adapter (native parser, OCR, layout model, VLM) converts its native output into
these types. Core modules never consume model-specific structures.

Design decisions (see docs/UDR_SCHEMA.md and docs/adr/0004-udr-coordinate-system.md):

* Coordinates are page-relative and normalized to [0, 1], origin top-left, x to the right,
  y downward. Physical page size is stored once on ``Page`` so absolute units can be
  recovered. This keeps boxes independent of render DPI and of the producing model.
* Raw text and normalized text are stored separately. Nothing in UDR is ever translated.
* ``Confidence`` keeps the producer and the meaning of the score. Raw scores from
  different models are NOT comparable; only ``kind == "calibrated"`` values may be
  compared across producers.
* Every derived object keeps ``Provenance`` so results can be traced back to a model,
  a version and a processing step.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.1.0"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- enums


class RegionType(StrEnum):
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    LIST_ITEM = "list_item"
    TABLE = "table"
    FIGURE = "figure"
    CHART = "chart"
    FORMULA = "formula"
    CAPTION = "caption"
    HEADER = "header"
    FOOTER = "footer"
    FOOTNOTE = "footnote"
    SIGNATURE = "signature"
    STAMP = "stamp"
    CHECKBOX = "checkbox"
    PAGE_NUMBER = "page_number"
    KEY_VALUE = "key_value"
    UNKNOWN = "unknown"


class PdfKind(StrEnum):
    NATIVE_TEXT = "native_text"
    SCANNED = "scanned"
    HYBRID = "hybrid"
    IMAGE_HEAVY = "image_heavy"
    COMPLEX_LAYOUT = "complex_layout"
    NOT_PDF = "not_pdf"
    UNKNOWN = "unknown"


class ElementStatus(StrEnum):
    """Lifecycle state of an extracted element."""

    OK = "ok"
    UNCERTAIN = "uncertain"  # could not be confirmed; never silently guessed
    FAILED = "failed"


class ValidationStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    SKIPPED = "skipped"


class TextDirection(StrEnum):
    LTR = "ltr"
    RTL = "rtl"
    TTB = "ttb"  # vertical, top-to-bottom


class RelationType(StrEnum):
    READING_ORDER_NEXT = "reading_order_next"
    PARENT_OF = "parent_of"
    CAPTION_OF = "caption_of"
    FOOTNOTE_OF = "footnote_of"
    CONTINUES = "continues"  # e.g. cross-page table continuation
    KEY_VALUE = "key_value"
    REFERS_TO = "refers_to"


# ------------------------------------------------------------------ primitives


class BoundingBox(_Model):
    """Axis-aligned box in normalized page coordinates ([0,1], origin top-left)."""

    x0: float = Field(ge=0.0, le=1.0)
    y0: float = Field(ge=0.0, le=1.0)
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    # Optional quadrilateral for rotated/perspective text: 4 (x, y) points, clockwise
    # from top-left, same normalized space.
    polygon: list[tuple[float, float]] | None = None

    @model_validator(mode="after")
    def _check_order(self) -> BoundingBox:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("BoundingBox requires x0<=x1 and y0<=y1")
        if self.polygon is not None:
            if len(self.polygon) != 4:
                raise ValueError("polygon must have exactly 4 points")
            for x, y in self.polygon:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError("polygon points must be normalized to [0,1]")
        return self

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: BoundingBox) -> float:
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    @classmethod
    def from_absolute(
        cls, x0: float, y0: float, x1: float, y1: float, page_width: float, page_height: float
    ) -> BoundingBox:
        """Build from absolute coordinates (any unit) given the page size in that unit.

        Values are clamped to the page; boxes partially outside the page are common
        in detector output.
        """
        if page_width <= 0 or page_height <= 0:
            raise ValueError("page size must be positive")

        def _c(v: float) -> float:
            return min(1.0, max(0.0, v))

        return cls(
            x0=_c(x0 / page_width),
            y0=_c(y0 / page_height),
            x1=_c(x1 / page_width),
            y1=_c(y1 / page_height),
        )


class Confidence(_Model):
    """A score together with what it means.

    ``kind``:
      * ``model_raw``  - the producer's own score (softmax prob, detector score...).
        Not comparable across producers.
      * ``calibrated`` - mapped to an empirical probability of being correct by a
        calibration model fitted on a held-out set (``calibration_id`` required).
      * ``heuristic``  - rule-derived score.
      * ``agreement``  - cross-model agreement ratio.
    """

    value: float | None = Field(default=None, ge=0.0, le=1.0)
    kind: Literal["model_raw", "calibrated", "heuristic", "agreement"] = "model_raw"
    producer: str
    calibration_id: str | None = None

    @model_validator(mode="after")
    def _check_calibration(self) -> Confidence:
        if self.kind == "calibrated" and not self.calibration_id:
            raise ValueError("calibrated confidence requires calibration_id")
        return self


class Provenance(_Model):
    """Which component produced this element, and from what."""

    producer: str  # e.g. "adapter.ocr.paddleocr", "core.reconstruction.reading_order"
    producer_version: str | None = None
    model_id: str | None = None  # e.g. HF repo id or internal model registry id
    model_version: str | None = None  # revision / commit / checksum
    step_id: str | None = None  # ProcessingTrace step that produced it
    derived_from: list[str] = Field(default_factory=list)  # ids of source elements


class TextContent(_Model):
    """Text with raw and normalized forms kept apart. Never translated."""

    raw: str
    normalized: str | None = None  # e.g. NFC + whitespace normalization
    language: str | None = None  # BCP-47, e.g. "ko", "en", "ja"
    script: str | None = None  # ISO 15924, e.g. "Hang", "Latn", "Hani"
    direction: TextDirection = TextDirection.LTR


# ----------------------------------------------------------------- elements


class TextSpan(_Model):
    id: str
    text: TextContent
    bbox: BoundingBox | None = None
    confidence: Confidence | None = None
    provenance: Provenance


class Region(_Model):
    id: str
    page_index: int = Field(ge=0)
    type: RegionType
    bbox: BoundingBox
    confidence: Confidence | None = None
    spans: list[TextSpan] = Field(default_factory=list)
    language: str | None = None
    reading_order: int | None = Field(default=None, ge=0)
    heading_level: int | None = Field(default=None, ge=1, le=9)
    status: ElementStatus = ElementStatus.OK
    provenance: Provenance

    @property
    def text(self) -> str:
        return "\n".join(s.text.raw for s in self.spans)


class TableCell(_Model):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)
    is_header: bool = False
    text: TextContent
    bbox: BoundingBox | None = None
    confidence: Confidence | None = None
    status: ElementStatus = ElementStatus.OK


class Table(_Model):
    id: str
    region_id: str
    page_index: int = Field(ge=0)
    n_rows: int = Field(ge=0)
    n_cols: int = Field(ge=0)
    cells: list[TableCell] = Field(default_factory=list)
    status: ElementStatus = ElementStatus.OK
    provenance: Provenance

    @model_validator(mode="after")
    def _check_cells(self) -> Table:
        for c in self.cells:
            if c.row + c.row_span > self.n_rows or c.col + c.col_span > self.n_cols:
                raise ValueError(
                    f"cell ({c.row},{c.col}) span exceeds table size {self.n_rows}x{self.n_cols}"
                )
        return self


class Figure(_Model):
    id: str
    region_id: str
    page_index: int = Field(ge=0)
    kind: Literal["image", "chart", "diagram", "photo", "unknown"] = "unknown"
    caption_region_id: str | None = None
    description: TextContent | None = None  # model-generated; must be marked via provenance
    provenance: Provenance


class Formula(_Model):
    id: str
    region_id: str
    page_index: int = Field(ge=0)
    latex: str | None = None
    inline: bool = False
    confidence: Confidence | None = None
    provenance: Provenance


class SemanticField(_Model):
    """Key-value / entity extracted from the document (e.g. invoice total)."""

    id: str
    key: str
    value: TextContent
    value_type: Literal["string", "number", "date", "currency", "boolean", "unknown"] = "unknown"
    normalized_value: str | float | bool | None = None
    source_ids: list[str] = Field(default_factory=list)  # spans/regions/cells grounding it
    confidence: Confidence | None = None
    status: ElementStatus = ElementStatus.OK
    provenance: Provenance


class Relationship(_Model):
    source_id: str
    target_id: str
    type: RelationType
    confidence: Confidence | None = None
    provenance: Provenance


class ValidationResult(_Model):
    validator: str
    target_ids: list[str]
    status: ValidationStatus
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class Correction(_Model):
    """A change made by the verification engine. Original is always preserved."""

    target_id: str
    field: str
    original: Any
    corrected: Any
    reason: str
    validator: str | None = None
    step_id: str | None = None


class TraceStep(_Model):
    step_id: str
    component: str  # e.g. "core.routing.rule_router"
    action: str  # e.g. "route", "ocr", "verify", "retry"
    target_ids: list[str] = Field(default_factory=list)
    attempt: int = Field(default=0, ge=0)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_ms: float | None = Field(default=None, ge=0)
    decision: str | None = None
    reason: str | None = None
    model_id: str | None = None
    outcome: Literal["ok", "error", "skipped", "uncertain"] = "ok"
    details: dict[str, Any] = Field(default_factory=dict)


class ProcessingTrace(_Model):
    run_id: str
    engine_version: str
    config_hash: str | None = None
    hardware: dict[str, str] = Field(default_factory=dict)
    steps: list[TraceStep] = Field(default_factory=list)


# ----------------------------------------------------------- page & document


class Page(_Model):
    index: int = Field(ge=0)
    width_pt: float = Field(gt=0)  # physical size in PDF points (1/72 inch)
    height_pt: float = Field(gt=0)
    rotation: Literal[0, 90, 180, 270] = 0
    has_text_layer: bool | None = None
    image_quality: dict[str, float] = Field(default_factory=dict)  # e.g. blur, contrast
    regions: list[Region] = Field(default_factory=list)


class SourceInfo(_Model):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: str
    size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=0)
    pdf_kind: PdfKind = PdfKind.UNKNOWN
    # The file name is optional and must not contain a path (privacy; see SECURITY.md).
    filename: str | None = Field(default=None, pattern=r"^[^/\\]*$")


class Document(_Model):
    schema_version: str = SCHEMA_VERSION
    id: str
    source: SourceInfo
    pages: list[Page] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    figures: list[Figure] = Field(default_factory=list)
    formulas: list[Formula] = Field(default_factory=list)
    fields: list[SemanticField] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    validations: list[ValidationResult] = Field(default_factory=list)
    corrections: list[Correction] = Field(default_factory=list)
    trace: ProcessingTrace | None = None

    @model_validator(mode="after")
    def _check_integrity(self) -> Document:
        for i, p in enumerate(self.pages):
            if p.index != i:
                raise ValueError(f"page index mismatch at position {i}: {p.index}")
            for r in p.regions:
                if r.page_index != p.index:
                    raise ValueError(f"region {r.id} page_index != page {p.index}")
        ids = [r.id for r in self.iter_regions()]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate region ids")
        region_ids = set(ids)
        for coll in (self.tables, self.figures, self.formulas):
            for el in coll:
                if el.region_id not in region_ids:
                    raise ValueError(f"{el.id} references unknown region {el.region_id}")
        return self

    # Convenience accessors (read-only views).
    def iter_regions(self) -> Iterator[Region]:
        for p in self.pages:
            yield from p.regions

    def get_regions(self, type_: RegionType | None = None) -> list[Region]:
        return [r for r in self.iter_regions() if type_ is None or r.type == type_]

    def get_tables(self) -> list[Table]:
        return list(self.tables)

    def get_processing_trace(self) -> ProcessingTrace | None:
        return self.trace
