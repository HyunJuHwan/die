"""Image loader (PNG / JPEG / TIFF incl. multi-page) with decompression-bomb guards."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageSequence

from document_intelligence.core.ingest.guard import IngestLimits, InputTooLargeError

DEFAULT_DPI = 72.0  # ADR-0004: assumed when the file has no resolution metadata


@dataclass
class LoadedImage:
    page_index: int
    image: Any  # PIL.Image (RGB)
    width_px: int
    height_px: int
    dpi: float
    dpi_assumed: bool
    exif_rotated: bool

    @property
    def width_pt(self) -> float:
        return self.width_px * 72.0 / self.dpi

    @property
    def height_pt(self) -> float:
        return self.height_px * 72.0 / self.dpi


def iter_images(path: str | Path, limits: IngestLimits | None = None) -> Iterator[LoadedImage]:
    limits = limits or IngestLimits()
    # Pillow raises DecompressionBombError above 2x this value and warns above it; we check
    # the header size ourselves before decoding any pixel data.
    Image.MAX_IMAGE_PIXELS = limits.max_image_pixels
    with warnings.catch_warnings():
        # We enforce our own pixel limit below; Pillow's warning is redundant here.
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        try:
            im = Image.open(path)
        except Image.DecompressionBombError as e:
            raise InputTooLargeError(str(e)) from e
    with im:
        frames = getattr(im, "n_frames", 1)
        if frames > limits.max_pages:
            raise InputTooLargeError(f"{frames} frames > limit {limits.max_pages}")
        for idx, frame in enumerate(ImageSequence.Iterator(im)):
            w, h = frame.size
            if w * h > limits.max_image_pixels:
                raise InputTooLargeError(f"frame {idx}: {w}x{h} px > {limits.max_image_pixels}")
            dpi_info = frame.info.get("dpi")
            dpi = float(dpi_info[0]) if dpi_info and dpi_info[0] and dpi_info[0] > 1 else None
            transposed = ImageOps.exif_transpose(frame)
            rotated = transposed is not None and transposed.size != frame.size
            rgb = (transposed if transposed is not None else frame).convert("RGB")
            yield LoadedImage(
                page_index=idx, image=rgb, width_px=rgb.width, height_px=rgb.height,
                dpi=dpi or DEFAULT_DPI, dpi_assumed=dpi is None, exif_rotated=rotated,
            )
