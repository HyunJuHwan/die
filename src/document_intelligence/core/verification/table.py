"""Table structure validation: every grid slot covered exactly once."""

from __future__ import annotations

from document_intelligence.schemas import Table, ValidationResult, ValidationStatus


def table_occupancy(table: Table) -> list[list[int]]:
    grid = [[0] * table.n_cols for _ in range(table.n_rows)]
    for c in table.cells:
        for r in range(c.row, c.row + c.row_span):
            for k in range(c.col, c.col + c.col_span):
                grid[r][k] += 1
    return grid


def check_table_structure(table: Table) -> ValidationResult:
    grid = table_occupancy(table)
    overlaps = [(r, k) for r, row in enumerate(grid) for k, v in enumerate(row) if v > 1]
    holes = [(r, k) for r, row in enumerate(grid) for k, v in enumerate(row) if v == 0]
    ok = not overlaps and not holes
    return ValidationResult(
        validator="verification.table.structure",
        target_ids=[table.id],
        status=ValidationStatus.PASSED if ok else ValidationStatus.FAILED,
        message="grid fully and uniquely covered" if ok else "grid has overlaps or holes",
        details={"overlaps": overlaps[:50], "holes": holes[:50]},
    )
