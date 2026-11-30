"""Static language -> script(s) table (BCP-47 primary subtag -> ISO 15924).

Used to translate caller language hints into scripts for model selection. Extending to a
new language is a data change only.
"""

from __future__ import annotations

LANGUAGE_SCRIPTS: dict[str, tuple[str, ...]] = {
    "ko": ("Hang", "Hani"),
    "en": ("Latn",), "de": ("Latn",), "fr": ("Latn",), "es": ("Latn",), "it": ("Latn",),
    "pt": ("Latn",), "nl": ("Latn",), "vi": ("Latn",), "id": ("Latn",), "tr": ("Latn",),
    "pl": ("Latn",),
    "ja": ("Hira", "Kana", "Hani"),
    "zh": ("Hani",),
    "ru": ("Cyrl",), "uk": ("Cyrl",),
    "ar": ("Arab",), "fa": ("Arab",), "ur": ("Arab",),
    "he": ("Hebr",),
    "hi": ("Deva",), "mr": ("Deva",),
    "th": ("Thai",),
    "el": ("Grek",),
}


def scripts_for_languages(languages: list[str]) -> set[str]:
    out: set[str] = set()
    for lang in languages:
        base = lang.split("-")[0].lower()
        if base not in LANGUAGE_SCRIPTS:
            raise KeyError(f"unknown language '{lang}'; add it to LANGUAGE_SCRIPTS")
        out.update(LANGUAGE_SCRIPTS[base])
    return out
