"""Enforce docs/ARCHITECTURE.md §2 import boundaries.

* core/ and schemas/ never import adapters, runtime/ or any ML/imaging runtime.
* runtime/ may import ML runtimes, but only lazily (inside functions), so importing the
  package never requires torch/onnxruntime.
* The product package never imports benchmark-only third-party code.
"""

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2] / "src" / "document_intelligence"
ML_RUNTIMES = {
    "torch", "onnxruntime", "onnx", "paddle", "paddleocr", "paddlex", "transformers", "cv2",
    "openvino", "tensorrt", "vllm", "numpy",
}
NEVER = {"ultralytics", "fitz", "pymupdf", "pdf2image", "ghostscript", "distance", "benchmarks"}
CORE_FORBIDDEN_THIRD_PARTY = ML_RUNTIMES | {"pypdfium2", "PIL", "reportlab"}


def _imports(path: Path, top_level_only: bool = False) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("sub", ["core", "schemas"])
def test_core_and_schemas_are_clean(sub: str) -> None:
    violations: list[str] = []
    for f in (PKG / sub).rglob("*.py"):
        for mod in _imports(f):
            top = mod.split(".")[0]
            rel = f.relative_to(PKG)
            if top in CORE_FORBIDDEN_THIRD_PARTY:
                violations.append(f"{rel} imports {mod}")
            if mod.startswith(("document_intelligence.adapters", "document_intelligence.runtime",
                               "document_intelligence.cli", "document_intelligence.evaluation")):
                violations.append(f"{rel} imports {mod}")
            if sub == "schemas" and mod.startswith("document_intelligence.") and not \
                    mod.startswith("document_intelligence.schemas"):
                violations.append(f"{rel} imports {mod}")
    assert not violations, "\n".join(violations)


def test_ml_runtimes_imported_lazily_everywhere() -> None:
    violations = []
    for f in PKG.rglob("*.py"):
        for mod in _imports(f, top_level_only=True):
            if mod.split(".")[0] in ML_RUNTIMES:
                violations.append(f"{f.relative_to(PKG)} imports {mod} at module level")
    assert not violations, "\n".join(violations)


def test_never_imported_anywhere() -> None:
    violations = []
    for f in PKG.rglob("*.py"):
        for mod in _imports(f):
            if mod.split(".")[0] in NEVER:
                violations.append(f"{f.relative_to(PKG)} imports {mod}")
    assert not violations, "\n".join(violations)


INFERENCE_RUNTIMES = {"torch", "onnxruntime", "onnx", "paddle", "paddleocr", "paddlex",
                      "transformers", "openvino", "tensorrt", "vllm", "pytesseract"}


def test_ocr_algorithms_are_model_and_runtime_independent() -> None:
    """ocr/ (ARCHITECTURE §7 `ocr-algorithms`): array algorithms only. It may use numpy/cv2
    (lazily), never an inference runtime, and depends on no project layer except schemas."""
    violations: list[str] = []
    for f in (PKG / "ocr").rglob("*.py"):
        for mod in _imports(f):
            rel = f.relative_to(PKG)
            if mod.split(".")[0] in INFERENCE_RUNTIMES:
                violations.append(f"{rel} imports {mod}")
            if mod.startswith("document_intelligence.") and not mod.startswith(
                    ("document_intelligence.ocr", "document_intelligence.schemas")):
                violations.append(f"{rel} imports {mod}")
    assert not violations, "\n".join(violations)
