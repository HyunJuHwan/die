"""Tesseract 5 baseline (B1) through its command-line program.

* Binary: ``DOCINTEL_TESSERACT`` env var, else ``tesseract`` on PATH, else the UB Mannheim
  default ``C:\\Program Files\\Tesseract-OCR\\tesseract.exe``. Only a subprocess call; no
  Tesseract code or DLL is linked into this package.
* Language data: ``tessdata_best`` kor/eng pinned in ``configs/models/tesseract_best.toml``
  and fetched into ``models/tesseract.v5.best`` (``--tessdata-dir``), not the installer's
  ``tessdata``.
* Output: TSV (``-c tessedit_create_tsv=1``), word rows grouped into lines by
  (block, paragraph, line). Confidence = mean word confidence / 100 (Tesseract's own scale;
  never compared numerically with PP-OCR scores).

The image is written to a private temporary PNG and deleted afterwards. Tesseract does its
own layout analysis (``--psm 3``), so detection and recognition cannot be timed separately;
only the end-to-end wall time is reported.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from document_intelligence.ocr.postprocess import OCRLine, normalize_text

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    U8Array = NDArray[np.uint8]

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
DEFAULT_TESSDATA = REPO_ROOT / "models" / "tesseract.v5.best"


class TesseractUnavailableError(RuntimeError):
    pass


def find_tesseract() -> Path:
    env = os.environ.get("DOCINTEL_TESSERACT")
    if env and Path(env).is_file():
        return Path(env)
    which = shutil.which("tesseract")
    if which:
        return Path(which)
    if DEFAULT_EXE.is_file():
        return DEFAULT_EXE
    raise TesseractUnavailableError("tesseract executable not found (set DOCINTEL_TESSERACT)")


@dataclass
class TesseractResult:
    width: int
    height: int
    lines: list[OCRLine]
    timings_ms: dict[str, float]

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines if ln.text)


class TesseractOCR:
    def __init__(self, languages: str = "kor+eng", *, psm: int = 3, oem: int = 1,
                 tessdata_dir: Path = DEFAULT_TESSDATA, threads: int | None = None,
                 timeout_s: float = 300.0) -> None:
        self.languages = languages
        self.psm, self.oem = psm, oem
        self.tessdata_dir = tessdata_dir
        self.threads = threads
        self.timeout_s = timeout_s
        self.exe: Path | None = None
        self.version: str | None = None

    def load(self) -> None:
        if self.exe is not None:
            return
        self.exe = find_tesseract()
        for lang in self.languages.split("+"):
            if not (self.tessdata_dir / f"{lang}.traineddata").is_file():
                raise TesseractUnavailableError(f"missing {lang}.traineddata; run "
                                                "scripts/fetch_models.py tesseract.v5.best")
        r = subprocess.run([str(self.exe), "--version"], capture_output=True, text=True,  # noqa: S603
                           timeout=30, check=False)
        self.version = (r.stdout or r.stderr).splitlines()[0].strip() if (r.stdout or r.stderr) \
            else None

    def describe(self) -> dict[str, Any]:
        return {"engine": "tesseract", "version": self.version, "languages": self.languages,
                "psm": self.psm, "oem": self.oem, "tessdata": "tessdata_best (pinned)"}

    def ocr_image(self, image: object) -> TesseractResult:
        from PIL import Image

        from document_intelligence.ocr.preprocess import bgr_to_rgb, ensure_bgr_u8

        self.load()
        assert self.exe is not None  # noqa: S101 - set by load()
        bgr = ensure_bgr_u8(image)
        h, w = bgr.shape[:2]
        env = dict(os.environ)
        if self.threads:
            env["OMP_THREAD_LIMIT"] = str(self.threads)
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="docintel-tess-") as td:
            p = Path(td) / "page.png"
            Image.fromarray(bgr_to_rgb(bgr)).save(p, dpi=(200, 200))
            t1 = time.perf_counter()
            r = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [str(self.exe), str(p), "stdout", "--tessdata-dir", str(self.tessdata_dir),
                 "-l", self.languages, "--psm", str(self.psm), "--oem", str(self.oem),
                 "-c", "tessedit_create_tsv=1"],
                capture_output=True, timeout=self.timeout_s, check=False, env=env)
            t2 = time.perf_counter()
        if r.returncode != 0:
            raise RuntimeError(f"tesseract exited with {r.returncode}")
        lines = parse_tsv(r.stdout.decode("utf-8", errors="replace"), self.languages)
        t3 = time.perf_counter()
        return TesseractResult(w, h, lines, {"write_png": (t1 - t0) * 1e3,
                                             "tesseract_process": (t2 - t1) * 1e3,
                                             "postprocess": (t3 - t2) * 1e3,
                                             "total": (t3 - t0) * 1e3})


def parse_tsv(tsv: str, model_tag: str = "tesseract") -> list[OCRLine]:
    import numpy as np

    groups: dict[tuple[int, int, int, int], list[dict[str, str]]] = {}
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row.get("level") != "5" or not (row.get("text") or "").strip():
            continue
        key = (int(row["page_num"]), int(row["block_num"]), int(row["par_num"]),
               int(row["line_num"]))
        groups.setdefault(key, []).append(row)
    lines: list[OCRLine] = []
    for key in sorted(groups):
        words = groups[key]
        x0 = min(int(w["left"]) for w in words)
        y0 = min(int(w["top"]) for w in words)
        x1 = max(int(w["left"]) + int(w["width"]) for w in words)
        y1 = max(int(w["top"]) + int(w["height"]) for w in words)
        confs = [float(w["conf"]) / 100 for w in words if float(w["conf"]) >= 0]
        raw = " ".join(w["text"] for w in words)
        conf = sum(confs) / len(confs) if confs else 0.0
        lines.append(OCRLine(
            quad=np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64),
            text_raw=raw, text=normalize_text(raw), det_score=1.0, rec_score=conf,
            char_scores=confs, language_model=f"tesseract:{model_tag}"))
    return lines
