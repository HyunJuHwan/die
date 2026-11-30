"""Benchmark harness: run systems on a dataset manifest, compute task metrics, save results.

Rules (docs/BENCHMARK.md):
* Only tasks a system declares are scored; text-only systems are never ranked against
  structure systems on one combined number.
* Failed documents are kept: text metrics count full deletion (errors = reference length),
  structure metrics score 0, and failure rate is reported.
* Cold start = fresh spawned process (import + load + first document), measured separately
  from warm latency (repeats in the same process after one warm-up).
* Every run records git commit/dirty state, packages, hardware and system/model versions.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from document_intelligence import __version__
from document_intelligence.evaluation.datasets import (
    DATA_DIR,
    REPO_ROOT,
    DatasetManifest,
    ManifestEntry,
    load_gt,
    load_manifest,
)
from document_intelligence.evaluation.groundtruth import GTDocument
from document_intelligence.evaluation.metrics.layout import DetBox, GTBox, evaluate_detections
from document_intelligence.evaluation.metrics.structure import latency_summary, reading_order
from document_intelligence.evaluation.metrics.teds import table_tree, teds
from document_intelligence.evaluation.metrics.text import RateResult, cer, corpus_rate, wer
from document_intelligence.evaluation.resources import ResourceMonitor
from document_intelligence.schemas.udr import Document, RegionType

TASKS = ("text", "layout", "reading_order", "table", "fields")
_EXCLUDED_FROM_TEXT = {RegionType.HEADER, RegionType.FOOTER, RegionType.PAGE_NUMBER}

# Coarse layout classes so different label sets can be compared (mapping is versioned here).
LAYOUT_CLASS: dict[RegionType, str] = {
    RegionType.TITLE: "title", RegionType.HEADING: "title",
    RegionType.PARAGRAPH: "text", RegionType.LIST: "text", RegionType.LIST_ITEM: "text",
    RegionType.CAPTION: "text", RegionType.FOOTNOTE: "text", RegionType.KEY_VALUE: "text",
    RegionType.TABLE: "table", RegionType.FIGURE: "figure", RegionType.CHART: "figure",
    RegionType.FORMULA: "formula", RegionType.HEADER: "furniture",
    RegionType.FOOTER: "furniture", RegionType.PAGE_NUMBER: "furniture",
}
LAYOUT_MAPPING_VERSION = "coarse-v1"


class BenchmarkSystem(Protocol):
    name: str
    tasks: frozenset[str]

    def describe(self) -> dict[str, Any]: ...

    def load(self) -> None: ...

    def run(self, path: Path) -> Document: ...


class NativeSystem:
    """B0: PDF text layer only (Page Analyzer + native fast path). No OCR, no layout model."""

    name = "native"
    tasks = frozenset({"text", "reading_order"})

    def __init__(self, languages: list[str] | None = None) -> None:
        self.languages = languages

    def describe(self) -> dict[str, Any]:
        from importlib.metadata import version

        return {"system": "B0 native", "model_ids": ["pdfium.native_text"],
                "pypdfium2": version("pypdfium2"), "device": "cpu",
                "note": "pages routed to vision produce no text (no OCR adapter)"}

    def load(self) -> None:
        from document_intelligence.pipeline import native  # noqa: F401  (import cost)

    def run(self, path: Path) -> Document:
        from document_intelligence.pipeline.native import parse_native

        return parse_native(path, languages=self.languages)


SYSTEMS: dict[str, Callable[[], BenchmarkSystem]] = {"native": NativeSystem}


def register_system(name: str, factory: Callable[[], BenchmarkSystem]) -> None:
    SYSTEMS[name] = factory


# ----------------------------------------------------------------- metadata


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,  # noqa: S603,S607
                           timeout=10, check=False)
        return r.stdout.strip() if r.returncode == 0 else None
    except OSError:
        return None


def environment_metadata() -> dict[str, Any]:
    from document_intelligence.runtime.doctor import check_nvidia, check_python

    py = check_python()
    nv = check_nvidia()
    return {
        "engine_version": __version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": py.data.get("packages", {}),
        "gpu": nv.data if nv.status in ("ok", "warn") else {"status": nv.status,
                                                          "detail": nv.detail},
    }


# ------------------------------------------------------------------ scoring


def predicted_text(doc: Document) -> str:
    parts: list[str] = []
    for p in doc.pages:
        regs = [r for r in p.regions if r.type not in _EXCLUDED_FROM_TEXT]
        regs.sort(key=lambda r: (r.reading_order is None, r.reading_order or 0))
        parts.extend(r.text for r in regs if r.text)
    return "\n".join(parts)


def gt_text(gt: GTDocument) -> str:
    return "\n".join(p.reading_order_text() for p in gt.pages)


def _box(b: Any) -> tuple[float, float, float, float]:
    return (b.x0, b.y0, b.x1, b.y1)


@dataclass
class DocScore:
    doc_id: str
    kind: str | None
    languages: list[str]
    pages: int
    status: str  # ok | error
    error: str | None
    latency_ms: list[float]
    peak_rss_mb: float | None
    peak_vram_delta_mb: float | None
    vram_method: str | None
    text: dict[str, float] | None = None
    reading_order: dict[str, float | None] | None = None
    table: dict[str, float] | None = None
    pending: list[str] | None = None


def score_document(gt: GTDocument, doc: Document | None, tasks: frozenset[str],
                   dets: list[DetBox], gts: list[GTBox]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ref = gt_text(gt)
    if "text" in tasks:
        hyp = predicted_text(doc) if doc else ""
        c = cer(ref, hyp)
        cj = cer(ref, hyp, unit="jamo")
        w = wer(ref, hyp)
        out["text"] = {"cer": c.rate, "cer_errors": c.errors, "cer_ref": c.reference_length,
                       "cer_jamo": cj.rate, "wer": w.rate, "wer_errors": w.errors,
                       "wer_ref": w.reference_length}
    for pi, gp in enumerate(gt.pages):
        img = f"{gt.doc_id}#p{pi}"
        for b in gp.blocks:
            gts.append(GTBox(img, LAYOUT_CLASS.get(b.type, "other"), _box(b.bbox)))
        if doc and "layout" in tasks and pi < len(doc.pages):
            for r in doc.pages[pi].regions:
                score = r.confidence.value if r.confidence and r.confidence.value is not None \
                    else 1.0
                dets.append(DetBox(img, LAYOUT_CLASS.get(r.type, "other"), _box(r.bbox), score))
    if "reading_order" in tasks:
        eds, taus, matched, total = [], [], 0, 0
        for pi, gp in enumerate(gt.pages):
            gblocks = [b for b in gp.blocks if b.reading_order is not None]
            regs = [r for r in doc.pages[pi].regions if r.reading_order is not None] \
                if doc and pi < len(doc.pages) else []
            ro = reading_order([_box(b.bbox) for b in gblocks],
                               [b.reading_order or 0 for b in gblocks],
                               [_box(r.bbox) for r in regs], [r.reading_order or 0 for r in regs])
            eds.append(ro.edit_score)
            if ro.kendall_tau is not None:
                taus.append(ro.kendall_tau)
            matched += ro.matched
            total += ro.gt_blocks
        out["reading_order"] = {"edit_score": sum(eds) / len(eds) if eds else 0.0,
                                "kendall_tau": sum(taus) / len(taus) if taus else None,
                                "block_match_rate": matched / total if total else 0.0}
    if "table" in tasks:
        scores, scores_s = [], []
        for pi, gp in enumerate(gt.pages):
            for t in gp.tables:
                gb = next(b for b in gp.blocks if b.id == t.block_id)
                gtree = table_tree(t.n_rows, [(c.row, c.col, c.row_span, c.col_span, c.text)
                                              for c in t.cells])
                best = None
                if doc and pi < len(doc.pages):
                    from document_intelligence.evaluation.metrics.layout import iou

                    cands = [pt for pt in doc.tables if pt.page_index == pi]
                    regmap = {r.id: r for r in doc.pages[pi].regions}
                    cands = [pt for pt in cands if pt.region_id in regmap and iou(
                        _box(regmap[pt.region_id].bbox), _box(gb.bbox)) >= 0.5]
                    best = cands[0] if cands else None
                if best is None:
                    scores.append(0.0)
                    scores_s.append(0.0)
                    continue
                ptree = table_tree(best.n_rows, [(c.row, c.col, c.row_span, c.col_span,
                                                  c.text.raw) for c in best.cells])
                scores.append(teds(gtree, ptree))
                scores_s.append(teds(gtree, ptree, structure_only=True))
        if scores:
            out["table"] = {"teds": sum(scores) / len(scores),
                            "teds_s": sum(scores_s) / len(scores_s), "n_tables": len(scores)}
    return out


# --------------------------------------------------------------------- runner


def _cold_start(system_name: str, path: str) -> float:
    """Executed in a spawned process: import + construct + load + first document."""
    t0 = time.perf_counter()
    sysm = SYSTEMS[system_name]()
    sysm.load()
    sysm.run(Path(path))
    return (time.perf_counter() - t0) * 1000


def run_benchmark(dataset: str, system_names: Sequence[str], *, split: str | None = "eval",
                  repeat: int = 3, out_root: Path | None = None, data_dir: Path | None = None,
                  cold_start: bool = True, measure_vram: bool = True,
                  manifest_dir: Path | None = None) -> Path:
    from document_intelligence.runtime.isolation import run_isolated

    manifest: DatasetManifest = (load_manifest(dataset, manifest_dir) if manifest_dir
                                 else load_manifest(dataset))
    data_dir = data_dir or DATA_DIR / dataset
    entries: list[ManifestEntry] = manifest.split(split) if split else manifest.entries
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out = (out_root or REPO_ROOT / "evaluation" / "reports" / "raw") / run_id
    out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "run_id": run_id, "dataset": dataset, "dataset_version": manifest.version,
        "synthetic": manifest.synthetic, "split": split, "n_docs": len(entries),
        "repeat": repeat, "layout_mapping": LAYOUT_MAPPING_VERSION,
        "environment": environment_metadata(), "systems": {},
        "started_at": datetime.now(UTC).isoformat(),
    }
    summary: dict[str, Any] = {"run_id": run_id, "dataset": dataset,
                               "synthetic": manifest.synthetic, "systems": {}}
    with (out / "docs.jsonl").open("w", encoding="utf-8") as fh:
        for sname in system_names:
            system = SYSTEMS[sname]()
            meta["systems"][sname] = {"tasks": sorted(system.tasks), **system.describe()}
            cold_ms = None
            if cold_start and entries:
                try:
                    cold_ms = run_isolated(_cold_start, sname, str(data_dir / entries[0].file),
                                           timeout=600)
                except Exception as cold_err:  # recorded, not hidden
                    meta["systems"][sname]["cold_start_error"] = str(cold_err)
            t_load = time.perf_counter()
            system.load()
            load_ms = (time.perf_counter() - t_load) * 1000
            dets: list[DetBox] = []
            gts: list[GTBox] = []
            scores: list[DocScore] = []
            t_all = time.perf_counter()
            for e in entries:
                gt = load_gt(manifest, e, data_dir)
                if gt is None:
                    continue
                lat: list[float] = []
                doc: Document | None = None
                err = None
                peak_rss = peak_vram = None
                vram_method = None
                try:
                    system.run(data_dir / e.file)  # warm-up (not timed)
                    for _ in range(repeat):
                        with ResourceMonitor(vram=measure_vram) as mon:
                            doc = system.run(data_dir / e.file)
                        if mon.report is None:
                            raise RuntimeError("resource monitor produced no report")
                        lat.append(mon.report.wall_ms)
                        peak_rss = max(peak_rss or 0, mon.report.peak_rss_mb or 0)
                        if mon.report.peak_vram_delta_mb is not None:
                            peak_vram = max(peak_vram or 0, mon.report.peak_vram_delta_mb)
                            vram_method = mon.report.vram_method
                except Exception as ex:
                    err = f"{type(ex).__name__}: {ex}"
                    doc = None
                    (out / f"error-{sname}-{e.doc_id}.txt").write_text(traceback.format_exc(),
                                                                       encoding="utf-8")
                metrics = score_document(gt, doc, system.tasks, dets, gts)
                pending = sorted({x for p in doc.pages for x in p.analysis.get("pending", [])}) \
                    if doc else None
                ds = DocScore(doc_id=e.doc_id, kind=e.kind, languages=e.languages,
                              pages=len(gt.pages), status="error" if err else "ok", error=err,
                              latency_ms=lat, peak_rss_mb=peak_rss, peak_vram_delta_mb=peak_vram,
                              vram_method=vram_method, pending=pending, **metrics)
                scores.append(ds)
                fh.write(json.dumps({"system": sname, **ds.__dict__}, ensure_ascii=False) + "\n")
            wall = (time.perf_counter() - t_all) * 1000
            summary["systems"][sname] = summarize(scores, system.tasks, dets, gts, cold_ms,
                                                  load_ms, wall, repeat)
    meta["finished_at"] = datetime.now(UTC).isoformat()
    (out / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                  encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    return out


def _text_group(scores: list[DocScore]) -> dict[str, float]:
    c = [RateResult(int(s.text["cer_errors"]), int(s.text["cer_ref"])) for s in scores if s.text]
    w = [RateResult(int(s.text["wer_errors"]), int(s.text["wer_ref"])) for s in scores if s.text]
    return {"cer": corpus_rate(c), "wer": corpus_rate(w), "n_docs": float(len(c))}


def summarize(scores: list[DocScore], tasks: frozenset[str], dets: list[DetBox],
              gts: list[GTBox], cold_ms: float | None, load_ms: float, wall_ms: float,
              repeat: int) -> dict[str, Any]:
    n = len(scores)
    failed = sum(1 for s in scores if s.status != "ok")
    lat = [min(s.latency_ms) for s in scores if s.latency_ms]  # per-doc best of repeats
    lat_all = [x for s in scores for x in s.latency_ms]
    pages = sum(s.pages for s in scores)
    res: dict[str, Any] = {
        "tasks": sorted(tasks), "n_docs": n, "failed": failed,
        "failure_rate": failed / n if n else 0.0,
        "performance": {
            "cold_start_ms": cold_ms, "model_load_ms": load_ms,
            "warm_latency_ms_per_doc": latency_summary(lat_all),
            "pages_per_second": pages * repeat / (sum(lat_all) / 1000) if lat_all else None,
            "end_to_end_wall_ms": wall_ms,
            "peak_rss_mb": max((s.peak_rss_mb or 0 for s in scores), default=None),
            "peak_vram_delta_mb": max((s.peak_vram_delta_mb for s in scores
                                       if s.peak_vram_delta_mb is not None), default=None),
            "vram_method": next((s.vram_method for s in scores if s.vram_method), None),
            "best_of_repeats_p50_ms": latency_summary(lat)["p50"] if lat else None,
        },
        "pending_components": sorted({p for s in scores for p in (s.pending or [])}),
    }
    if "text" in tasks:
        by_kind: dict[str, list[DocScore]] = defaultdict(list)
        by_lang: dict[str, list[DocScore]] = defaultdict(list)
        for s in scores:
            by_kind[s.kind or "?"].append(s)
            by_lang["+".join(s.languages)].append(s)
        res["text"] = {"overall": _text_group(scores),
                       "by_kind": {k: _text_group(v) for k, v in sorted(by_kind.items())},
                       "by_language": {k: _text_group(v) for k, v in sorted(by_lang.items())}}
    if "layout" in tasks:
        d = evaluate_detections(gts, dets)
        res["layout"] = {"map50": d.map50, "map50_95": d.map50_95,
                         "precision50": d.precision50, "recall50": d.recall50,
                         "per_class_ap50": d.per_category_ap50,
                         "mapping": LAYOUT_MAPPING_VERSION}
    if "reading_order" in tasks:
        ro = [s.reading_order for s in scores if s.reading_order]
        eds = [r.get("edit_score") or 0.0 for r in ro]
        taus = [t for r in ro if (t := r.get("kendall_tau")) is not None]
        bmr = [r.get("block_match_rate") or 0.0 for r in ro]
        res["reading_order"] = {
            "edit_score": sum(eds) / len(eds) if eds else 0.0,
            "kendall_tau": sum(taus) / len(taus) if taus else None,
            "block_match_rate": sum(bmr) / len(bmr) if bmr else 0.0,
        }
    if "table" in tasks:
        tb = [s.table for s in scores if s.table]
        res["table"] = {"teds": sum(t["teds"] for t in tb) / len(tb) if tb else 0.0,
                        "teds_s": sum(t["teds_s"] for t in tb) / len(tb) if tb else 0.0,
                        "n_docs_with_tables": len(tb)}
    return res
