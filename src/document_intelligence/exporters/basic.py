"""UDR exporters: JSON, Markdown, plain text.

Exporters only read UDR. Elements with status ``uncertain``/``failed`` are marked rather
than hidden or rewritten.
"""

from __future__ import annotations

import html

from document_intelligence.core.verification.table import check_table_structure
from document_intelligence.schemas import (
    Document,
    ElementStatus,
    Region,
    RegionType,
    Table,
    ValidationStatus,
)

_SKIP_IN_BODY = {RegionType.HEADER, RegionType.FOOTER, RegionType.PAGE_NUMBER}


def to_json(doc: Document, indent: int | None = 2) -> str:
    return doc.model_dump_json(indent=indent)


def _ordered(regions: list[Region]) -> list[Region]:
    # Regions without reading_order keep detector order, after ordered ones.
    with_order = sorted((r for r in regions if r.reading_order is not None),
                        key=lambda r: r.reading_order or 0)
    return with_order + [r for r in regions if r.reading_order is None]


def _mark(status: ElementStatus) -> str:
    return "" if status == ElementStatus.OK else f" <!-- status: {status.value} -->"


def table_to_markdown(t: Table) -> str:
    has_spans = any(c.row_span > 1 or c.col_span > 1 for c in t.cells)
    valid = check_table_structure(t).status == ValidationStatus.PASSED
    if has_spans or not valid or t.n_rows == 0:
        return table_to_html(t)
    grid = [[""] * t.n_cols for _ in range(t.n_rows)]
    for c in t.cells:
        grid[c.row][c.col] = c.text.raw.replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(grid[0]) + " |", "|" + "---|" * t.n_cols]
    lines += ["| " + " | ".join(row) + " |" for row in grid[1:]]
    return "\n".join(lines)


def table_to_html(t: Table) -> str:
    rows: dict[int, list[str]] = {}
    for c in sorted(t.cells, key=lambda c: (c.row, c.col)):
        tag = "th" if c.is_header else "td"
        attrs = ""
        if c.row_span > 1:
            attrs += f' rowspan="{c.row_span}"'
        if c.col_span > 1:
            attrs += f' colspan="{c.col_span}"'
        rows.setdefault(c.row, []).append(f"<{tag}{attrs}>{html.escape(c.text.raw)}</{tag}>")
    body = "".join(f"<tr>{''.join(rows.get(r, []))}</tr>" for r in range(t.n_rows))
    return f"<table>{body}</table>"


def to_markdown(doc: Document) -> str:
    tables_by_region = {t.region_id: t for t in doc.tables}
    out: list[str] = []
    for page in doc.pages:
        for r in _ordered(page.regions):
            if r.type in _SKIP_IN_BODY:
                continue
            mark = _mark(r.status)
            if r.type == RegionType.TABLE and r.id in tables_by_region:
                out.append(table_to_markdown(tables_by_region[r.id]) + mark)
            elif r.type == RegionType.TITLE:
                out.append(f"# {r.text}{mark}")
            elif r.type == RegionType.HEADING:
                level = min(6, (r.heading_level or 1) + 1)
                out.append(f"{'#' * level} {r.text}{mark}")
            elif r.type in (RegionType.LIST_ITEM,):
                out.append(f"- {r.text}{mark}")
            elif r.type == RegionType.FORMULA:
                out.append(f"$$\n{r.text}\n$${mark}")
            elif r.text:
                out.append(r.text + mark)
    return "\n\n".join(out) + ("\n" if out else "")


def to_text(doc: Document) -> str:
    parts: list[str] = []
    for page in doc.pages:
        parts.extend(r.text for r in _ordered(page.regions) if r.text)
    return "\n\n".join(parts)
