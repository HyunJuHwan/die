"""Ground-truth schema for evaluation datasets (synthetic and converted public sets).

Coordinates follow UDR: normalized [0,1], origin top-left of the *displayed* page.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from document_intelligence.schemas.udr import BoundingBox, RegionType


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GTLine(_M):
    text: str
    bbox: BoundingBox


class GTBlock(_M):
    id: str
    type: RegionType
    bbox: BoundingBox
    text: str = ""
    reading_order: int | None = None  # None = excluded from reading order (header/footer)
    language: str | None = None
    lines: list[GTLine] = Field(default_factory=list)
    in_image: bool = False  # text exists only as pixels (needs OCR even in a native PDF)


class GTCell(_M):
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    text: str = ""
    is_header: bool = False


class GTTable(_M):
    block_id: str
    n_rows: int
    n_cols: int
    cells: list[GTCell]


class GTPage(_M):
    index: int
    width_pt: float
    height_pt: float
    blocks: list[GTBlock] = Field(default_factory=list)
    tables: list[GTTable] = Field(default_factory=list)

    def reading_order_text(self) -> str:
        ordered = sorted((b for b in self.blocks if b.reading_order is not None),
                         key=lambda b: b.reading_order or 0)
        return "\n".join(b.text for b in ordered if b.text)


class GTDocument(_M):
    doc_id: str
    kind: str
    languages: list[str]
    synthetic: bool
    generator: str | None = None
    seed: int | None = None
    split: Literal["tuning", "eval", "calibration"]  # calibration: EXP-010 smoke_calib
    pages: list[GTPage]
    fields: dict[str, str] = Field(default_factory=dict)
    source_inconsistent: bool = False  # the document itself contains a deliberate error
    notes: str = ""
