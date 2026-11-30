"""Script detection from Unicode code points (ISO 15924).

This works only on text that already exists (native text layer, OCR/VLM output). For
images before recognition, script must come from hints or a visual detector (future).
Common characters (digits, punctuation, spaces) are not counted.
"""

from __future__ import annotations

import unicodedata
from collections import Counter

from document_intelligence.schemas.udr import ScriptEvidence, TextDirection

# (start, end, script) — non-overlapping; sorted below (script_of relies on order).
_RANGES_UNSORTED: tuple[tuple[int, int, str], ...] = (
    (0x0041, 0x024F, "Latn"), (0x1E00, 0x1EFF, "Latn"), (0xFF21, 0xFF5A, "Latn"),
    (0x0370, 0x03FF, "Grek"),
    (0x0400, 0x052F, "Cyrl"),
    (0x0590, 0x05FF, "Hebr"),
    (0x0600, 0x06FF, "Arab"), (0x0750, 0x077F, "Arab"), (0x08A0, 0x08FF, "Arab"),
    (0xFB50, 0xFDFF, "Arab"), (0xFE70, 0xFEFF, "Arab"),
    (0x0900, 0x097F, "Deva"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x1100, 0x11FF, "Hang"), (0x3130, 0x318F, "Hang"), (0xA960, 0xA97F, "Hang"),
    (0xAC00, 0xD7AF, "Hang"), (0xD7B0, 0xD7FF, "Hang"), (0xFFA0, 0xFFDC, "Hang"),
    (0x3040, 0x309F, "Hira"),
    (0x30A0, 0x30FF, "Kana"), (0x31F0, 0x31FF, "Kana"), (0xFF66, 0xFF9F, "Kana"),
    (0x3400, 0x4DBF, "Hani"), (0x4E00, 0x9FFF, "Hani"), (0xF900, 0xFAFF, "Hani"),
    (0x20000, 0x2FA1F, "Hani"),
)
_RANGES = tuple(sorted(_RANGES_UNSORTED))

RTL_SCRIPTS = frozenset({"Arab", "Hebr", "Syrc", "Thaa"})


def script_of(ch: str) -> str | None:
    cp = ord(ch)
    for lo, hi, sc in _RANGES:
        if lo <= cp <= hi:
            # Latin range includes non-letters (e.g. ×, ÷); count letters only.
            if sc == "Latn" and not unicodedata.category(ch).startswith("L"):
                return None
            return sc
        if cp < lo:
            break
    return None


def detect_scripts(text: str, min_proportion: float = 0.0) -> list[ScriptEvidence]:
    """Return scripts sorted by share of script-bearing characters (desc)."""
    counts: Counter[str] = Counter()
    for ch in unicodedata.normalize("NFC", text):
        sc = script_of(ch)
        if sc:
            counts[sc] += 1
    total = sum(counts.values())
    if total == 0:
        return []
    return [
        ScriptEvidence(script=sc, proportion=round(n / total, 4), source="unicode_ranges")
        for sc, n in counts.most_common()
        if n / total >= min_proportion
    ]


def dominant_direction(scripts: list[ScriptEvidence]) -> TextDirection | None:
    """Base direction from the dominant script. Vertical text cannot be inferred from
    code points; it requires layout/visual evidence."""
    if not scripts:
        return None
    return TextDirection.RTL if scripts[0].script in RTL_SCRIPTS else TextDirection.LTR
