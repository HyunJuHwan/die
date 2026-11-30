import json

import pytest
from pydantic import ValidationError

from document_intelligence.schemas import (
    SCHEMA_VERSION,
    BoundingBox,
    Confidence,
    Document,
    Page,
    Provenance,
    Region,
    RegionType,
    SourceInfo,
    Table,
    TableCell,
    TextContent,
    TextSpan,
)

PROV = Provenance(producer="test")
SHA = "0" * 64


def _region(rid: str, page: int = 0, text: str = "안녕 Hello") -> Region:
    return Region(
        id=rid,
        page_index=page,
        type=RegionType.PARAGRAPH,
        bbox=BoundingBox(x0=0.1, y0=0.1, x1=0.5, y1=0.2),
        spans=[
            TextSpan(id=f"{rid}-s0", text=TextContent(raw=text, language="ko"), provenance=PROV)
        ],
        provenance=PROV,
    )


def _doc(**kw: object) -> Document:
    return Document(
        id="d1",
        source=SourceInfo(sha256=SHA, media_type="application/pdf", size_bytes=10, page_count=1),
        pages=[Page(index=0, width_pt=595, height_pt=842, regions=[_region("r1")])],
        **kw,  # type: ignore[arg-type]
    )


def test_bbox_rejects_inverted_and_out_of_range() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x0=0.5, y0=0.1, x1=0.4, y1=0.2)
    with pytest.raises(ValidationError):
        BoundingBox(x0=0.0, y0=0.0, x1=1.2, y1=0.5)


def test_bbox_from_absolute_clamps_and_iou() -> None:
    b = BoundingBox.from_absolute(-10, 0, 300, 421, page_width=595, page_height=842)
    assert b.x0 == 0.0 and b.y1 == pytest.approx(0.5)
    assert b.iou(b) == pytest.approx(1.0)
    other = BoundingBox(x0=0.9, y0=0.9, x1=1.0, y1=1.0)
    assert b.iou(other) == 0.0


def test_calibrated_confidence_requires_calibration_id() -> None:
    with pytest.raises(ValidationError):
        Confidence(value=0.9, kind="calibrated", producer="m")
    Confidence(value=0.9, kind="calibrated", producer="m", calibration_id="cal-v1")


def test_document_roundtrip_preserves_korean_text() -> None:
    d = _doc()
    data = d.model_dump_json()
    assert "안녕" in data  # not escaped away
    d2 = Document.model_validate_json(data)
    assert d2 == d
    assert d2.schema_version == SCHEMA_VERSION
    assert json.loads(data)["pages"][0]["regions"][0]["spans"][0]["text"]["raw"] == "안녕 Hello"


def test_document_rejects_duplicate_region_ids_and_dangling_refs() -> None:
    with pytest.raises(ValidationError):
        Document(
            id="d",
            source=SourceInfo(sha256=SHA, media_type="image/png", size_bytes=1, page_count=1),
            pages=[Page(index=0, width_pt=1, height_pt=1, regions=[_region("a"), _region("a")])],
        )
    with pytest.raises(ValidationError):
        _doc(tables=[Table(id="t", region_id="missing", page_index=0, n_rows=0, n_cols=0,
                           provenance=PROV)])


def test_region_page_index_must_match_page() -> None:
    with pytest.raises(ValidationError):
        Document(
            id="d",
            source=SourceInfo(sha256=SHA, media_type="image/png", size_bytes=1, page_count=1),
            pages=[Page(index=0, width_pt=1, height_pt=1, regions=[_region("a", page=3)])],
        )


def test_table_cell_span_must_fit() -> None:
    with pytest.raises(ValidationError):
        Table(id="t", region_id="r", page_index=0, n_rows=1, n_cols=1, provenance=PROV,
              cells=[TableCell(row=0, col=0, col_span=2, text=TextContent(raw="x"))])


def test_filename_must_not_contain_path() -> None:
    with pytest.raises(ValidationError):
        SourceInfo(sha256=SHA, media_type="image/png", size_bytes=1, page_count=1,
                   filename="C:\\Users\\x\\secret.pdf")


def test_json_schema_generation() -> None:
    schema = Document.model_json_schema()
    assert "BoundingBox" in schema["$defs"]
