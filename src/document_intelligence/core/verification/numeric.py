"""Numeric verification primitives.

Rule: if a value cannot be parsed unambiguously, the result is UNCERTAIN, never a guess.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from document_intelligence.schemas import ValidationResult, ValidationStatus

_CURRENCY = re.compile(r"[₩$€£¥]|원|KRW|USD|EUR|JPY|\s")
_GROUPED_DOT_DECIMAL = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")  # 1,234.56
_GROUPED_COMMA_DECIMAL = re.compile(r"^-?\d{1,3}(\.\d{3})+(,\d+)?$")  # 1.234,56
_PLAIN = re.compile(r"^-?\d+([.,]\d+)?$")


class AmbiguousNumberError(ValueError):
    pass


def parse_amount(text: str, decimal_sep: str | None = None) -> Decimal:
    """Parse a monetary/number string.

    ``decimal_sep`` ("." or ",") resolves locale ambiguity; when None, strings such as
    "1,234" (thousands or decimal?) raise ``AmbiguousNumberError``.
    """
    s = unicodedata.normalize("NFKC", text).strip()
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    s = _CURRENCY.sub("", s).replace("−", "-")
    if negative and not s.startswith("-"):
        s = "-" + s
    if not s:
        raise ValueError(f"no number in {text!r}")

    if decimal_sep == ".":
        s = s.replace(",", "")
    elif decimal_sep == ",":
        s = s.replace(".", "").replace(",", ".")
    elif _GROUPED_DOT_DECIMAL.match(s):
        # Exactly one group like "1,234" is ambiguous in a ","-decimal locale.
        if s.count(",") == 1 and "." not in s:
            raise AmbiguousNumberError(f"ambiguous separator in {text!r}")
        s = s.replace(",", "")
    elif _GROUPED_COMMA_DECIMAL.match(s):
        if s.count(".") == 1 and "," not in s:
            raise AmbiguousNumberError(f"ambiguous separator in {text!r}")
        s = s.replace(".", "").replace(",", ".")
    elif _PLAIN.match(s):
        if "," in s:
            raise AmbiguousNumberError(f"ambiguous separator in {text!r}")
    else:
        raise ValueError(f"not a number: {text!r}")
    try:
        return Decimal(s)
    except InvalidOperation as e:  # pragma: no cover - guarded by regexes
        raise ValueError(f"not a number: {text!r}") from e


def check_sum(
    items: Sequence[tuple[str, str]],
    total: tuple[str, str],
    *,
    tolerance: Decimal = Decimal("0"),
    decimal_sep: str | None = None,
    validator: str = "verification.numeric.sum",
) -> ValidationResult:
    """Check that item amounts sum to the total.

    ``items`` and ``total`` are ``(element_id, raw_text)`` pairs so results stay grounded
    to their source elements.
    """
    target_ids = [i for i, _ in items] + [total[0]]
    unparsed: list[str] = []
    values: list[Decimal] = []
    for eid, raw in items:
        try:
            values.append(parse_amount(raw, decimal_sep))
        except ValueError:
            unparsed.append(eid)
    try:
        total_v = parse_amount(total[1], decimal_sep)
    except ValueError:
        unparsed.append(total[0])
        total_v = None

    if unparsed or total_v is None:
        return ValidationResult(
            validator=validator,
            target_ids=target_ids,
            status=ValidationStatus.UNCERTAIN,
            message="could not parse all amounts unambiguously",
            details={"unparsed_ids": unparsed},
        )
    s = sum(values, Decimal("0"))
    diff = s - total_v
    ok = abs(diff) <= tolerance
    return ValidationResult(
        validator=validator,
        target_ids=target_ids,
        status=ValidationStatus.PASSED if ok else ValidationStatus.FAILED,
        message="sum matches total" if ok else "sum does not match total",
        details={"sum": str(s), "total": str(total_v), "difference": str(diff)},
    )
