"""Character dictionary management for sequence-recognition heads.

A CTC head with ``C`` output classes uses the layout (PP-OCR ``CTCLabelDecode``):

    index 0            -> blank (CTC "no character")
    index 1 .. N       -> dictionary characters in file order
    index N + 1        -> " " (space), when ``use_space_char`` is true

so ``C = N + 1 + use_space_char``. :meth:`Charset.check_classes` verifies this against
the model's actual output dimension; a mismatch means the dictionary and the weights do not
belong together (silent garbage otherwise), so it is an error, not a warning.
"""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass, field

BLANK = "<blank>"


# Hangul code point ranges (Unicode): syllables, conjoining jamo, compatibility jamo, jamo
# extended A/B, halfwidth jamo. The Korean PP-OCRv5 dictionary contains 238 conjoining and 94
# compatibility jamo besides the 11,172 syllables, so a syllable-only test misses lines that the
# model emits as jamo (review D8-3).
HANGUL_RANGES: tuple[tuple[int, int], ...] = (
    (0xAC00, 0xD7A3),  # Hangul Syllables
    (0x1100, 0x11FF),  # Hangul Jamo (conjoining)
    (0x3130, 0x318F),  # Hangul Compatibility Jamo
    (0xA960, 0xA97F),  # Hangul Jamo Extended-A
    (0xD7B0, 0xD7FF),  # Hangul Jamo Extended-B
    (0xFFA0, 0xFFDC),  # Halfwidth Hangul jamo
)


def is_hangul_char(ch: str) -> bool:
    o = ord(ch)
    return any(a <= o <= b for a, b in HANGUL_RANGES)


def contains_hangul(text: str) -> bool:
    """True if ``text`` has at least one Hangul syllable or jamo (any of :data:`HANGUL_RANGES`)."""
    return any(is_hangul_char(c) for c in text)


class CharsetMismatchError(ValueError):
    pass


@dataclass(frozen=True)
class Charset:
    tokens: tuple[str, ...]  # index -> token; tokens[0] is the blank
    blank_index: int = 0
    has_space: bool = True
    source: str = ""
    _index: dict[str, int] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def for_ctc(cls, chars: list[str], *, use_space_char: bool = True,
                source: str = "") -> Charset:
        seen: set[str] = set()
        for i, c in enumerate(chars):
            if not isinstance(c, str) or c == "":
                raise ValueError(f"dictionary entry {i} is not a non-empty string")
            if c in seen:
                raise ValueError(f"duplicate dictionary entry at {i}")
            seen.add(c)
        tokens = (BLANK, *chars, *((" ",) if use_space_char else ()))
        cs = cls(tokens=tokens, blank_index=0, has_space=use_space_char, source=source)
        cs._index.update({t: i for i, t in enumerate(tokens)})
        return cs

    @property
    def num_classes(self) -> int:
        return len(self.tokens)

    def check_classes(self, model_classes: int) -> None:
        if model_classes != self.num_classes:
            raise CharsetMismatchError(
                f"model has {model_classes} output classes but the dictionary implies "
                f"{self.num_classes} (blank + {self.num_classes - 1 - self.has_space} chars"
                f"{' + space' if self.has_space else ''})")

    def decode_indices(self, indices: list[int]) -> str:
        return "".join(self.tokens[i] for i in indices if i != self.blank_index)

    def encode(self, text: str) -> list[int]:
        """Text -> label indices (for tests / forced-alignment scoring). Unknown -> KeyError."""
        return [self._index[c] for c in text]

    def covers(self, text: str) -> tuple[bool, list[str]]:
        """Whether every character of ``text`` (NFC) is in the dictionary.

        Hangul syllables missing from the dictionary are also accepted if their NFD jamo
        sequence is fully covered (the model can emit conjoining jamo that NFC re-composes).
        """
        missing: list[str] = []
        for ch in unicodedata.normalize("NFC", text):
            if ch in self._index:
                continue
            decomposed = unicodedata.normalize("NFD", ch)
            if len(decomposed) > 1 and all(d in self._index for d in decomposed):
                continue
            missing.append(ch)
        return (not missing, missing)

    def fingerprint(self) -> str:
        return hashlib.sha256("\n".join(self.tokens).encode("utf-8")).hexdigest()[:16]

    def stats(self) -> dict[str, int]:
        chars = [t for t in self.tokens[1:]]
        return {
            "classes": self.num_classes,
            "hangul_syllables": sum(1 for c in chars
                                    if len(c) == 1 and 0xAC00 <= ord(c) <= 0xD7A3),
            "hangul_conjoining_jamo": sum(1 for c in chars
                                          if len(c) == 1 and 0x1100 <= ord(c) <= 0x11FF),
            "hangul_compat_jamo": sum(1 for c in chars
                                      if len(c) == 1 and 0x3130 <= ord(c) <= 0x318F),
            "latin_letters": sum(1 for c in chars if len(c) == 1 and c.isascii() and c.isalpha()),
            "digits": sum(1 for c in chars if len(c) == 1 and c.isdigit() and c.isascii()),
            "non_nfc": sum(1 for c in chars if unicodedata.normalize("NFC", c) != c),
        }
