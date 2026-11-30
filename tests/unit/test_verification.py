from decimal import Decimal

import pytest

from document_intelligence.core.verification.numeric import (
    AmbiguousNumberError,
    check_sum,
    parse_amount,
)
from document_intelligence.core.verification.table import check_table_structure
from document_intelligence.schemas import (
    Provenance,
    Table,
    TableCell,
    TextContent,
    ValidationStatus,
)


@pytest.mark.parametrize(
    ("text", "sep", "expected"),
    [
        ("12,000원", ".", Decimal("12000")),
        ("₩1,234,567", None, Decimal("1234567")),
        ("$1,234.50", None, Decimal("1234.50")),
        ("1.234,50 €", None, Decimal("1234.50")),
        ("(500)", None, Decimal("-500")),
        ("１２３", None, Decimal("123")),  # fullwidth digits via NFKC
        ("12.5", None, Decimal("12.5")),
    ],
)
def test_parse_amount(text: str, sep: str | None, expected: Decimal) -> None:
    assert parse_amount(text, sep) == expected


@pytest.mark.parametrize("text", ["1,234", "1.234", "12,5"])
def test_parse_amount_ambiguous_without_locale(text: str) -> None:
    with pytest.raises(AmbiguousNumberError):
        parse_amount(text)


def test_check_sum_pass_fail_uncertain() -> None:
    items = [("a", "10,000원"), ("b", "2,500원")]
    assert check_sum(items, ("t", "12,500원"), decimal_sep=".").status == ValidationStatus.PASSED
    res = check_sum(items, ("t", "13,000원"), decimal_sep=".")
    assert res.status == ValidationStatus.FAILED and res.details["difference"] == "-500"
    unc = check_sum([("a", "1,000"), ("b", "??")], ("t", "1,000"))
    assert unc.status == ValidationStatus.UNCERTAIN
    assert set(unc.details["unparsed_ids"]) == {"a", "b", "t"}


def _cell(r: int, c: int, rs: int = 1, cs: int = 1) -> TableCell:
    return TableCell(row=r, col=c, row_span=rs, col_span=cs, text=TextContent(raw=f"{r}{c}"))


def test_table_structure() -> None:
    p = Provenance(producer="t")
    ok = Table(id="t", region_id="r", page_index=0, n_rows=2, n_cols=2, provenance=p,
               cells=[_cell(0, 0, cs=2), _cell(1, 0), _cell(1, 1)])
    assert check_table_structure(ok).status == ValidationStatus.PASSED
    bad = Table(id="t", region_id="r", page_index=0, n_rows=2, n_cols=2, provenance=p,
                cells=[_cell(0, 0, cs=2), _cell(0, 1), _cell(1, 0)])
    res = check_table_structure(bad)
    assert res.status == ValidationStatus.FAILED
    assert res.details["overlaps"] == [(0, 1)] and res.details["holes"] == [(1, 1)]
