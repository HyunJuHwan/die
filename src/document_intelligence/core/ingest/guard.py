"""Input guard: treat every file as untrusted.

Checks performed before any parser touches the file:
  * file size limit
  * media-type detection from magic bytes (extension is ignored)
  * streaming SHA-256 (used as document identity; no path is stored)

Page-count, decompression-bomb (pixel count) and per-page timeouts are enforced in the
format-specific loaders (Phase 1) using the limits defined here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

_MB = 1024 * 1024


@dataclass(frozen=True)
class IngestLimits:
    max_file_bytes: int = 200 * _MB
    max_pages: int = 2000
    max_image_pixels: int = 180_000_000  # per page/image, decompression-bomb guard
    page_timeout_s: float = 120.0


@dataclass(frozen=True)
class IngestedFile:
    path: Path
    media_type: str
    size_bytes: int
    sha256: str


class UnsupportedInputError(ValueError):
    pass


class InputTooLargeError(ValueError):
    pass


_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
    (b"II+\x00", "image/tiff"),  # BigTIFF
    (b"MM\x00+", "image/tiff"),
)


def sniff_media_type(head: bytes) -> str | None:
    for sig, mt in _SIGNATURES:
        if head.startswith(sig):
            return mt
    # PDF spec allows the header within the first 1024 bytes.
    if b"%PDF-" in head[:1024]:
        return "application/pdf"
    return None


def inspect_file(path: str | Path, limits: IngestLimits | None = None) -> IngestedFile:
    limits = limits or IngestLimits()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    size = p.stat().st_size
    if size > limits.max_file_bytes:
        raise InputTooLargeError(f"file is {size} bytes; limit {limits.max_file_bytes}")
    if size == 0:
        raise UnsupportedInputError("empty file")

    h = hashlib.sha256()
    with p.open("rb") as fh:
        head = fh.read(1024)
        h.update(head)
        for chunk in iter(lambda: fh.read(1 * _MB), b""):
            h.update(chunk)

    media_type = sniff_media_type(head)
    if media_type is None:
        raise UnsupportedInputError("unrecognized file signature")
    return IngestedFile(path=p, media_type=media_type, size_bytes=size, sha256=h.hexdigest())
