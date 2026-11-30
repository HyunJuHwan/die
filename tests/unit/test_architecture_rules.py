"""Enforce docs/ARCHITECTURE.md §2: core/schemas never import adapters or ML runtimes."""

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2] / "src" / "document_intelligence"
FORBIDDEN_THIRD_PARTY = {
    "torch", "onnxruntime", "paddle", "paddleocr", "paddlex", "transformers", "cv2",
    "openvino", "tensorrt", "vllm", "ultralytics", "fitz", "pymupdf",
}
RESTRICTED = ["core", "schemas"]


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("sub", RESTRICTED)
def test_restricted_layers_have_clean_imports(sub: str) -> None:
    violations: list[str] = []
    for f in (PKG / sub).rglob("*.py"):
        for mod in _imports(f):
            top = mod.split(".")[0]
            if top in FORBIDDEN_THIRD_PARTY:
                violations.append(f"{f.relative_to(PKG)} imports {mod}")
            if mod.startswith("document_intelligence.adapters"):
                violations.append(f"{f.relative_to(PKG)} imports {mod}")
            if sub == "schemas" and mod.startswith("document_intelligence.") and not \
                    mod.startswith("document_intelligence.schemas"):
                violations.append(f"{f.relative_to(PKG)} imports {mod}")
    assert not violations, "\n".join(violations)
