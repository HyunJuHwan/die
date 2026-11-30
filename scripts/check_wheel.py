"""Build the product wheel and verify it contains no restricted code or dependencies.

Checks:
  * no files outside ``document_intelligence/`` (e.g. ``benchmarks/``, ``tests/``)
  * no model weights / documents bundled
  * ``Requires-Dist`` (non-extra) contains only allowed core dependencies
  * no excluded package anywhere in Requires-Dist (incl. extras)

Usage: uv run python scripts/check_wheel.py
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_ALLOWED = {"pydantic", "pypdfium2", "pillow"}
EXCLUDED = {"pymupdf", "fitz", "pdf2image", "ghostscript", "ultralytics", "distance",
            "doclayout-yolo", "rfdetr-plus"}
FORBIDDEN_SUFFIXES = (".onnx", ".safetensors", ".pt", ".pth", ".bin", ".gguf", ".pdparams",
                      ".pdiparams", ".pdf", ".tif", ".tiff", ".traineddata", ".ttf")


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["uv", "build", "--wheel", "--out-dir", td, str(ROOT)], check=True,
                       capture_output=True)
        wheel = next(Path(td).glob("*.whl"))
        problems: list[str] = []
        with zipfile.ZipFile(wheel) as z:
            names = z.namelist()
            meta_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
            meta = z.read(meta_name).decode()
        for n in names:
            top = n.split("/")[0]
            if not (top == "document_intelligence" or top.endswith(".dist-info")):
                problems.append(f"unexpected path in wheel: {n}")
            if n.lower().endswith(FORBIDDEN_SUFFIXES):
                problems.append(f"forbidden artifact in wheel: {n}")
        for line in meta.splitlines():
            if not line.startswith("Requires-Dist:"):
                continue
            spec = line.split(":", 1)[1].strip()
            name = re.split(r"[ ;<>=!~\[]", spec, maxsplit=1)[0].lower()
            if name in EXCLUDED:
                problems.append(f"excluded dependency: {spec}")
            if "extra ==" not in spec and name not in CORE_ALLOWED:
                problems.append(f"unexpected core dependency: {spec}")
        print(f"wheel: {wheel.name} ({len(names)} files)")
        for p in problems:
            print("PROBLEM:", p)
        print("OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
