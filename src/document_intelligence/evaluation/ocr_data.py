"""OCR evaluation sets: render pages to PNG once, store line-level ground truth as JSONL.

Datasets (data in ``data/datasets/ocr_eval/<name>/``, git-ignored; only code is committed):

``smoke``      synthetic docintel-synth/0.1 pages (24 docs; ko / en / ko+en mixed). Exact line
               boxes and reading-order text. **SYNTHETIC** — functional check, not real-world
               performance.
``doclaynet_en`` 40 English pages (manuals / EUV patents / EP patents) of the DocLayNet v1.2
               test shard 4 (CDLA-Permissive-1.0). GT = PDF text cells merged into lines.
               Real born-digital documents.
``kdoc_ko``    48 Korean public-sector single-page PDFs of KDoc-OCRBench-V2 (12 per category).
               GT = 274 human-verified ``text_present`` tests (no line boxes, no full text).
               Real documents.

Every page is rendered with PDFium at the same DPI (default 200) so the three sets are
processed under identical input conditions by every system.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import DATA_DIR, REPO_ROOT

OCR_EVAL_DIR = DATA_DIR / "ocr_eval"
HANGUL = re.compile(r"[가-힣]")
LATIN = re.compile(r"[A-Za-z]")


@dataclass
class OCRSample:
    id: str
    dataset: str
    image: str  # path relative to the dataset dir
    width: int
    height: int
    dpi: float
    language: str  # ko | en | mixed
    kind: str
    synthetic: bool
    gt_lines: list[dict[str, Any]] | None = None  # {quad, text, axis_aligned, ignore}
    gt_text: str | None = None  # reading-order text (only when reliable)
    presence: list[dict[str, Any]] | None = None  # {text, max_diffs, case_sensitive, id}
    source_sha256: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def load_samples(name: str, root: Path = OCR_EVAL_DIR) -> list[OCRSample]:
    path = root / name / "samples.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"OCR eval set '{name}' not built; run `docintel ocr dataset "
                                f"build --name {name}`")
    with path.open(encoding="utf-8") as fh:
        return [OCRSample(**json.loads(line)) for line in fh if line.strip()]


def sample_image_path(s: OCRSample, root: Path = OCR_EVAL_DIR) -> Path:
    return root / s.dataset / s.image


def _write(name: str, samples: list[OCRSample], root: Path) -> Path:
    out = root / name / "samples.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    return out


def _render_pdf(path: Path, dpi: float) -> list[tuple[Any, tuple[float, float]]]:
    from document_intelligence.adapters.native.pdfium_reader import open_pdf, render_page

    out = []
    with open_pdf(path) as pdf:
        for i in range(len(pdf)):
            page = pdf[i]
            w, h = page.get_size()
            img, eff = render_page(page, dpi)
            if abs(eff - dpi) > 1e-6:
                raise ValueError("page exceeded the pixel limit; DPI was lowered")
            out.append((img, (float(w), float(h))))
    return out


def _lang_group(langs: list[str]) -> str:
    s = set(langs)
    if s == {"ko"}:
        return "ko"
    if s == {"en"}:
        return "en"
    return "mixed"


def _rect_quad(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# ----------------------------------------------------------------------------- smoke


def build_smoke(dpi: float = 200.0, root: Path = OCR_EVAL_DIR, name: str = "smoke") -> Path:
    from document_intelligence.evaluation.groundtruth import GTDocument

    src = DATA_DIR / name
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for gt_path in sorted(src.glob("*.gt.json")):
        gt = GTDocument.model_validate_json(gt_path.read_text(encoding="utf-8"))
        pdf = src / f"{gt.doc_id}.pdf"
        sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
        for pi, (img, _) in enumerate(_render_pdf(pdf, dpi)):
            gp = gt.pages[pi]
            w, h = img.size
            lines = []
            for b in gp.blocks:
                for ln in b.lines:
                    bb = ln.bbox
                    quad = ([[x * w, y * h] for x, y in bb.polygon] if bb.polygon else
                            _rect_quad(bb.x0 * w, bb.y0 * h, bb.x1 * w, bb.y1 * h))
                    lines.append({"quad": quad, "text": ln.text,
                                  "axis_aligned": bb.polygon is None, "ignore": False})
            sid = f"{gt.doc_id}#p{pi}"
            img_name = f"{gt.doc_id}-p{pi}.png"
            img.save(out_dir / img_name)
            samples.append(OCRSample(
                id=sid, dataset=name, image=img_name, width=w, height=h, dpi=dpi,
                language=_lang_group(gt.languages), kind=gt.kind, synthetic=True,
                gt_lines=lines, gt_text=gp.reading_order_text(), source_sha256=sha,
                meta={"split": gt.split, "generator": gt.generator}))
    return _write(name, samples, root)


# ------------------------------------------------------------------------- doclaynet


def merge_cells_into_lines(cells: list[dict[str, Any]], gap_factor: float = 1.0
                           ) -> list[dict[str, Any]]:
    """Merge PDF text cells that sit on the same baseline row and are separated by a gap
    smaller than ``gap_factor`` × line height (cells are often word groups; detectors emit
    lines). Returns ``[{x0, y0, x1, y1, text}]``.

    PDFs often draw the same string several times at (almost) the same place (fake bold,
    shadows); DocLayNet keeps every copy as a cell. Copies with identical text and IoU > 0.5
    are dropped first, otherwise the GT line would read "Name Name".
    """
    uniq: list[dict[str, Any]] = []
    for c in cells:
        dup = False
        for u in uniq:
            if u["text"] != c["text"]:
                continue
            ix = min(u["x1"], c["x1"]) - max(u["x0"], c["x0"])
            iy = min(u["y1"], c["y1"]) - max(u["y0"], c["y0"])
            inter = max(0.0, ix) * max(0.0, iy)
            area = ((u["x1"] - u["x0"]) * (u["y1"] - u["y0"])
                    + (c["x1"] - c["x0"]) * (c["y1"] - c["y0"]) - inter)
            if area > 0 and inter / area > 0.5:
                dup = True
                break
        if not dup:
            uniq.append(c)
    items = sorted(uniq, key=lambda c: (c["y0"] + c["y1"]) / 2)
    rows: list[list[dict[str, Any]]] = []
    for c in items:
        for row in rows:
            ry0 = min(r["y0"] for r in row)
            ry1 = max(r["y1"] for r in row)
            inter = min(c["y1"], ry1) - max(c["y0"], ry0)
            if inter >= 0.5 * min(c["y1"] - c["y0"], ry1 - ry0):
                row.append(c)
                break
        else:
            rows.append([c])
    lines = []
    for row in rows:
        row.sort(key=lambda c: c["x0"])
        cur = dict(row[0])
        for c in row[1:]:
            hgt = max(cur["y1"] - cur["y0"], c["y1"] - c["y0"])
            if c["x0"] - cur["x1"] <= gap_factor * hgt:
                cur = {"x0": cur["x0"], "y0": min(cur["y0"], c["y0"]), "x1": max(cur["x1"],
                       c["x1"]), "y1": max(cur["y1"], c["y1"]),
                       "text": cur["text"] + " " + c["text"]}
            else:
                lines.append(cur)
                cur = dict(c)
        lines.append(cur)
    return lines


def build_doclaynet(dpi: float = 200.0, root: Path = OCR_EVAL_DIR, *,
                    name: str = "doclaynet_en", raw_name: str = "doclaynet_en_raw",
                    with_group: bool = False) -> Path:
    """``with_group`` (v0.2 sets only, so the legacy ``samples.jsonl`` stays byte-identical
    when rebuilt) adds ``meta.group`` = sha256 of the source document's ``original_filename``
    (16 hex; the file name itself is never stored)."""
    raw = root / raw_name
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for jp in sorted(raw.glob("*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        pdf = raw / f"{d['id']}.pdf"
        (img, _), = _render_pdf(pdf, dpi)
        w, h = img.size
        m = d["metadata"]
        # DocLayNet COCO image = the page stretched to coco_width × coco_height (verified
        # against the PDF text layer), so pixel = coco * (W / coco_w, H / coco_h).
        sx, sy = w / m["coco_width"], h / m["coco_height"]
        cells = [{"x0": c["bbox_coco_xywh"][0] * sx, "y0": c["bbox_coco_xywh"][1] * sy,
                  "x1": (c["bbox_coco_xywh"][0] + c["bbox_coco_xywh"][2]) * sx,
                  "y1": (c["bbox_coco_xywh"][1] + c["bbox_coco_xywh"][3]) * sy,
                  "text": " ".join(c["text"].split())} for c in d["cells"]]
        lines = merge_cells_into_lines(cells)
        img_name = f"{d['id']}.png"
        img.save(out_dir / img_name)
        meta = {"page_hash": m["page_hash"], "doc_category": m["doc_category"],
                "cells": len(cells), "merge_gap_factor": 1.0}
        if with_group:
            meta["group"] = doc_group_key("doclaynet", m["original_filename"])
            meta["collection"] = m["collection"]
        samples.append(OCRSample(
            id=d["id"], dataset=name, image=img_name, width=w, height=h, dpi=dpi,
            language="en", kind=m["collection"], synthetic=False,
            gt_lines=[{"quad": _rect_quad(ln["x0"], ln["y0"], ln["x1"], ln["y1"]),
                       "text": ln["text"], "axis_aligned": True, "ignore": False}
                      for ln in lines],
            gt_text=None, source_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
            meta=meta))
    return _write(name, samples, root)


# ------------------------------------------------------------------------------ kdoc


def build_kdoc(dpi: float = 200.0, root: Path = OCR_EVAL_DIR, *, name: str = "kdoc_ko",
               subset_file: str = "subset.json", id_prefix: str = "kdoc",
               with_group: bool = False) -> Path:
    """``with_group`` (v0.2 sets only): ``meta.group`` = hashed normalised ``source_url``
    (the document group used for leakage-free splits and group bootstrap)."""
    ds = DATA_DIR / "kdoc_ocrbench_v2"
    subset = json.loads((ds / subset_file).read_text(encoding="utf-8"))
    tests: dict[str, list[dict[str, Any]]] = {}
    with (ds / "text_present.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            t = json.loads(line)
            if t.get("checked") == "verified":
                tests.setdefault(t["pdf"], []).append(t)
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for k, item in enumerate(subset["items"]):
        pdf = ds / "pdfs" / item["pdf"]
        pages = _render_pdf(pdf, dpi)
        img, _ = pages[0]
        w, h = img.size
        sid = f"{id_prefix}{k:03d}"
        img_name = f"{sid}.png"  # never the original file name (privacy: no paths in logs)
        img.save(out_dir / img_name)
        pres = [{"id": t["id"], "text": t["text"], "max_diffs": int(t.get("max_diffs", 0)),
                 "case_sensitive": bool(t.get("case_sensitive", True))}
                for t in tests.get(item["pdf"], []) if int(t.get("page", 1)) == 1]
        txt = " ".join(p["text"] for p in pres)
        hangul, latin = len(HANGUL.findall(txt)), len(LATIN.findall(txt))
        meta: dict[str, Any] = {"license": item["license"], "pdf_pages": len(pages),
                                "latin_share_in_tests": latin / max(1, hangul + latin)}
        if with_group:
            meta["group"] = doc_group_key("kdoc", item["source_url"])
        samples.append(OCRSample(
            id=sid, dataset=name, image=img_name, width=w, height=h, dpi=dpi, language="ko",
            kind=item["category"], synthetic=False, presence=pres,
            source_sha256=item["sha256"], meta=meta))
    return _write(name, samples, root)


def normalize_source_url(u: str | None) -> str:
    """Canonical form of a KDoc ``source_url`` for document grouping (review M7): surrounding
    whitespace removed, scheme http/https unified, host and path lower-cased, trailing ``/``
    removed, fragment dropped, query parameters sorted (and lower-cased). Merging variants is
    the safe direction for leakage. Identical to the v0.1 rule (``rstrip('#/')`` + lower) for
    every URL in the dataset (checked 849/849, 2026-12-01)."""
    from urllib.parse import parse_qsl, urlencode, urlsplit

    s = (u or "").strip()
    if not s:
        return ""
    parts = urlsplit(s)
    scheme = parts.scheme.lower()
    if scheme in ("http", "https"):
        scheme = "https"
    path = parts.path.rstrip("/").lower()
    query = urlencode(sorted(parse_qsl(parts.query.lower(), keep_blank_values=True)))
    out = f"{scheme}://{parts.netloc.lower()}{path}" if scheme else path
    return out + (f"?{query}" if query else "")


def doc_group_key(source: str, key: str | None) -> str:
    """Hashed document-group key (16 hex). ``kdoc``: :func:`normalize_source_url`;
    ``doclaynet``: ``original_filename``; ``smoke``: ``doc_id``. Only the hash is ever stored
    (no file names or URLs in manifests/logs)."""
    k = (key or "").strip()
    if source == "kdoc":
        k = normalize_source_url(k)
    return hashlib.sha256(f"{source}-group:{k}".encode()).hexdigest()[:16]


def _build_kdoc_v02(dpi: float = 200.0, root: Path = OCR_EVAL_DIR) -> Path:
    return build_kdoc(dpi, root, name="kdoc_ko_v02", subset_file="pool_v02.json",
                      id_prefix="kdv2-", with_group=True)


def _build_doclaynet_v02(dpi: float = 200.0, root: Path = OCR_EVAL_DIR) -> Path:
    return build_doclaynet(dpi, root, name="doclaynet_en_v02", raw_name="doclaynet_en_v02_raw",
                           with_group=True)


def _build_smoke_calib(dpi: float = 200.0, root: Path = OCR_EVAL_DIR) -> Path:
    """EXP-010 calibration-fit pages: synthetic seeds 2-5 (``docintel dataset build-smoke
    --calib``); never part of the v0.2 split roles, never KDoc."""
    return build_smoke(dpi, root, name="smoke_calib")


BUILDERS = {"smoke": build_smoke, "smoke_calib": _build_smoke_calib,
            "doclaynet_en": build_doclaynet, "kdoc_ko": build_kdoc,
            "kdoc_ko_v02": _build_kdoc_v02, "doclaynet_en_v02": _build_doclaynet_v02}


def dataset_card(name: str) -> dict[str, Any]:
    samples = load_samples(name)
    return {"name": name, "pages": len(samples),
            "languages": sorted({s.language for s in samples}),
            "synthetic": any(s.synthetic for s in samples),
            "gt_lines": sum(len(s.gt_lines or []) for s in samples),
            "presence_tests": sum(len(s.presence or []) for s in samples),
            "repo_root": str(REPO_ROOT.name)}
