"""OCR benchmark: same rendered pages, several OCR systems, accuracy + latency + resources.

Systems (``SYSTEMS``):

=====================  ==================================================================
``dococr-cpu``         DocOCR (this repo) PP-OCRv5 mobile det + korean rec, ORT CPU EP
``dococr-cuda``        same weights, ORT CUDA EP (strict: CPU fallback is an error)
``dococr-en-cpu/cuda`` same detector + en_PP-OCRv5 rec (Latin only; English sets only)
``paddleocr-ref-cpu``  official PaddleOCR 3.x pipeline, same model names, Paddle Inference
                       CPU (oneDNN off, see run_ref.py), run in ``.venv-ref`` subprocess
``tesseract-psm3/6``   Tesseract 5 CLI, tessdata_best kor+eng, auto / single-block layout
=====================  ==================================================================

Rules: accuracy is reported per dataset × language group and never merged into one score
across systems with different capabilities; synthetic sets are labelled; latency is wall
time after one un-timed warm-up page, ``repeat`` runs per page; resource numbers carry their
measurement method.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from document_intelligence.evaluation import resources as _resources_mod
from document_intelligence.evaluation.datasets import REPO_ROOT
from document_intelligence.evaluation.metrics.ocr import (
    GTLineBox,
    PageOCRScores,
    PredLineBox,
    aggregate,
    presence_pass,
    score_page,
)
from document_intelligence.evaluation.metrics.text import cer, wer
from document_intelligence.evaluation.ocr_data import (
    OCR_EVAL_DIR,
    OCRSample,
    load_samples,
    sample_image_path,
)
from document_intelligence.evaluation.resources import ResourceMonitor

REF_PY = REPO_ROOT / ".venv-ref" / "Scripts" / "python.exe"
REF_GPU_PY = REPO_ROOT / ".venv-ref-gpu" / "Scripts" / "python.exe"
REF_SCRIPT = REPO_ROOT / "benchmarks" / "third_party" / "paddleocr_ref" / "run_ref.py"


@dataclass
class PageRun:
    lines: list[PredLineBox]
    latency_ms: list[float]
    stages_ms: dict[str, float] = field(default_factory=dict)  # median over repeats


class OCRSystem(Protocol):
    name: str
    languages: frozenset[str]  # language groups the system is meant for

    def load(self) -> float: ...  # returns load ms

    def describe(self) -> dict[str, Any]: ...

    def run_pages(self, samples: list[OCRSample], repeat: int) -> dict[str, PageRun]: ...


def _load_rgb(s: OCRSample) -> Any:
    from PIL import Image

    with Image.open(sample_image_path(s)) as im:
        return im.convert("RGB")


class DocOCRSystem:
    def __init__(self, name: str, device: str, rec: str = "ko", **cfg: Any) -> None:
        from document_intelligence.pipeline.dococr import REC_MODELS, DocOCRConfig, DocOCREngine

        self.name = name
        self.languages = frozenset({"ko", "en", "mixed"} if rec == "ko" else {"en"})
        self.engine = DocOCREngine(DocOCRConfig(device=device,  # type: ignore[arg-type]
                                                rec_model_id=REC_MODELS[rec], **cfg))

    def load(self) -> float:
        return sum(self.engine.load().values())

    def describe(self) -> dict[str, Any]:
        return {"system": "DocOCR", **self.engine.describe()}

    def run_pages(self, samples: list[OCRSample], repeat: int) -> dict[str, PageRun]:
        out: dict[str, PageRun] = {}
        if samples:
            self.engine.ocr_image(_load_rgb(samples[0]))  # warm-up (CUDA kernels, arenas)
        for s in samples:
            img = _load_rgb(s)
            lat: list[float] = []
            stages: dict[str, list[float]] = defaultdict(list)
            res = None
            for _ in range(repeat):
                t0 = time.perf_counter()
                res = self.engine.ocr_image(img)
                lat.append((time.perf_counter() - t0) * 1e3)
                for k, v in res.timings_ms.items():
                    stages[k].append(v)
            assert res is not None  # noqa: S101 - repeat >= 1
            out[s.id] = PageRun(
                lines=[PredLineBox(ln.quad.tolist(), ln.text, ln.rec_score) for ln in res.lines],
                latency_ms=lat, stages_ms={k: statistics.median(v) for k, v in stages.items()})
        return out


class TesseractSystem:
    def __init__(self, name: str, psm: int) -> None:
        from document_intelligence.adapters.ocr.tesseract_cli import TesseractOCR

        self.name = name
        self.languages = frozenset({"ko", "en", "mixed"})
        self.tess = TesseractOCR("kor+eng", psm=psm)

    def load(self) -> float:
        t0 = time.perf_counter()
        self.tess.load()
        return (time.perf_counter() - t0) * 1e3

    def describe(self) -> dict[str, Any]:
        return self.tess.describe()

    def run_pages(self, samples: list[OCRSample], repeat: int) -> dict[str, PageRun]:
        out: dict[str, PageRun] = {}
        if samples:
            self.tess.ocr_image(_load_rgb(samples[0]))
        for s in samples:
            img = _load_rgb(s)
            lat = []
            res = None
            for _ in range(repeat):
                t0 = time.perf_counter()
                res = self.tess.ocr_image(img)
                lat.append((time.perf_counter() - t0) * 1e3)
            assert res is not None  # noqa: S101
            out[s.id] = PageRun([PredLineBox(ln.quad.tolist(), ln.text, ln.rec_score)
                                 for ln in res.lines], lat, {"total": statistics.median(lat)})
        return out


class PaddleRefSystem:
    """Official pipeline in the ``.venv-ref`` interpreter (one subprocess per dataset)."""

    def __init__(self, name: str, rec: str = "korean_PP-OCRv5_mobile_rec",
                 device: str = "cpu") -> None:
        self.name = name
        self.rec = rec
        self.device = device
        self.py = REF_GPU_PY if device.startswith("gpu") else REF_PY
        self.languages = frozenset({"ko", "en", "mixed"} if rec.startswith("korean")
                                   else {"en"})
        self.meta: dict[str, Any] = {}

    def load(self) -> float:
        if not self.py.is_file():
            raise FileNotFoundError(f"{self.py.parent.parent.name} is not set up (see "
                                    "docs/research/OCR_BASELINE_REPORT.md §2)")
        return 0.0  # measured inside the subprocess, reported in describe()

    def describe(self) -> dict[str, Any]:
        return {"system": "PaddleOCR (official)", "rec": self.rec, **self.meta}

    def run_pages(self, samples: list[OCRSample], repeat: int) -> dict[str, PageRun]:
        with tempfile.TemporaryDirectory(prefix="docintel-ref-") as td:
            lst = Path(td) / "images.json"
            out = Path(td) / "out.jsonl"
            lst.write_text(json.dumps([{"id": s.id, "path": str(sample_image_path(s))}
                                       for s in samples]), encoding="utf-8")
            r = subprocess.run(  # noqa: S603 - fixed interpreter + script, no shell
                [str(self.py), "-I", str(REF_SCRIPT), "pipeline", "--images", str(lst),
                 "--out", str(out), "--rec", self.rec, "--repeat", str(repeat),
                 "--device", self.device],
                capture_output=True, timeout=7200, check=False)
            if r.returncode != 0:
                tail = r.stderr.decode("utf-8", "replace")[-2000:]
                raise RuntimeError(f"reference pipeline failed: {tail}")
            res: dict[str, PageRun] = {}
            with out.open(encoding="utf-8") as fh:
                for line in fh:
                    d = json.loads(line)
                    if "meta" in d:
                        self.meta = d["meta"]
                        continue
                    if "gpu_memory" in d:
                        self.meta["gpu_memory"] = d["gpu_memory"]
                        continue
                    res[d["id"]] = PageRun(
                        [PredLineBox(q, t, sc) for q, t, sc in
                         zip(d["polys"], d["texts"], d["scores"], strict=True)],
                        d["latency_ms"], {"total": statistics.median(d["latency_ms"])})
            return res


RAPID_PY = REPO_ROOT / ".venv-rapid" / "Scripts" / "python.exe"
RAPID_SCRIPT = REPO_ROOT / "benchmarks" / "third_party" / "rapidocr_ref" / "run_rapid.py"


def write_rec_keys(model_dir: Path, out: Path) -> Path:
    """Dictionary file for RapidOCR, extracted from the *same* inference.yml DocOCR uses."""
    from document_intelligence.adapters.ocr.ppocr_onnx import load_yml

    chars = [str(c) for c in load_yml(model_dir / "inference.yml")["PostProcess"]
             ["character_dict"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(chars) + "\n", encoding="utf-8")
    return out


class RapidOCRSystem:
    """RapidOCR 3.x (``.venv-rapid``) with DocOCR's ONNX files, dictionary and parameters."""

    def __init__(self, name: str, rec_model: str = "ppocr.v5.korean_mobile_rec") -> None:
        self.name = name
        self.rec_model = rec_model
        self.languages = frozenset({"ko", "en", "mixed"} if "korean" in rec_model else {"en"})
        self.meta: dict[str, Any] = {}

    def load(self) -> float:
        if not RAPID_PY.is_file():
            raise FileNotFoundError(".venv-rapid is not set up")
        return 0.0

    def describe(self) -> dict[str, Any]:
        return {"system": "RapidOCR (same weights/dict/params)", "det": "ppocr.v5.mobile_det",
                "rec": self.rec_model, **self.meta}

    def run_pages(self, samples: list[OCRSample], repeat: int) -> dict[str, PageRun]:
        models = REPO_ROOT / "models"
        with tempfile.TemporaryDirectory(prefix="docintel-rapid-") as td:
            keys = write_rec_keys(models / self.rec_model, Path(td) / "keys.txt")
            lst = Path(td) / "images.json"
            out = Path(td) / "out.jsonl"
            lst.write_text(json.dumps([{"id": s.id, "path": str(sample_image_path(s))}
                                       for s in samples]), encoding="utf-8")
            r = subprocess.run(  # noqa: S603 - fixed interpreter + script, no shell
                [str(RAPID_PY), "-I", str(RAPID_SCRIPT), "--images", str(lst), "--out",
                 str(out), "--det", str(models / "ppocr.v5.mobile_det" / "inference.onnx"),
                 "--rec", str(models / self.rec_model / "inference.onnx"), "--keys",
                 str(keys), "--repeat", str(repeat)],
                capture_output=True, timeout=7200, check=False)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.decode("utf-8", "replace")[-2000:])
            res: dict[str, PageRun] = {}
            with out.open(encoding="utf-8") as fh:
                for line in fh:
                    d = json.loads(line)
                    if "meta" in d:
                        self.meta = d["meta"]
                        continue
                    el = d.get("elapse_s") or []
                    stages = {"total": statistics.median(d["latency_ms"])}
                    if len(el) == 3:  # RapidOCR's own det / cls / rec timers (last repeat)
                        stages.update({"det_total": el[0] * 1e3, "rec_total": el[2] * 1e3})
                    res[d["id"]] = PageRun(
                        [PredLineBox(q, t, sc) for q, t, sc in
                         zip(d["polys"], d["texts"], d["scores"], strict=True)],
                        d["latency_ms"], stages)
            return res


SYSTEMS: dict[str, Callable[[], OCRSystem]] = {
    "rapidocr-cpu": lambda: RapidOCRSystem("rapidocr-cpu"),
    "rapidocr-en-cpu": lambda: RapidOCRSystem("rapidocr-en-cpu", "ppocr.v5.en_mobile_rec"),
    "dococr-cpu": lambda: DocOCRSystem("dococr-cpu", "cpu"),
    "dococr-cuda": lambda: DocOCRSystem("dococr-cuda", "cuda"),
    "dococr-en-cpu": lambda: DocOCRSystem("dococr-en-cpu", "cpu", rec="en"),
    "dococr-en-cuda": lambda: DocOCRSystem("dococr-en-cuda", "cuda", rec="en"),
    # ablations (same weights): decoder, detector input size, CPU threads, CUDA TF32
    "dococr-cpu-t8": lambda: DocOCRSystem("dococr-cpu-t8", "cpu", intra_op_threads=8),
    "dococr-cuda-tf32": lambda: DocOCRSystem("dococr-cuda-tf32", "cuda", cuda_tf32=True),
    "dococr-cuda-beam": lambda: DocOCRSystem("dococr-cuda-beam", "cuda", decoder="beam"),
    "dococr-cuda-max960": lambda: DocOCRSystem("dococr-cuda-max960", "cuda",
                                               det_limit_type="max", det_limit_side_len=960),
    "paddleocr-ref-cpu": lambda: PaddleRefSystem("paddleocr-ref-cpu"),
    "paddleocr-ref-en-cpu": lambda: PaddleRefSystem("paddleocr-ref-en-cpu",
                                                    rec="en_PP-OCRv5_mobile_rec"),
    "paddleocr-ref-gpu": lambda: PaddleRefSystem("paddleocr-ref-gpu", device="gpu:0"),
    "paddleocr-ref-en-gpu": lambda: PaddleRefSystem("paddleocr-ref-en-gpu",
                                                    rec="en_PP-OCRv5_mobile_rec",
                                                    device="gpu:0"),
    "tesseract-psm3": lambda: TesseractSystem("tesseract-psm3", 3),
    "tesseract-psm6": lambda: TesseractSystem("tesseract-psm6", 6),
}


# ----------------------------------------------------------------------------- scoring


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def score_sample(s: OCRSample, run: PageRun) -> dict[str, Any]:
    out: dict[str, Any] = {}
    hyp = "\n".join(ln.text for ln in run.lines)
    if s.gt_lines is not None:
        gt = [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True), g.get("ignore", False))
              for g in s.gt_lines]
        sc = score_page(gt, run.lines)
        out["lines"] = vars(sc)
    if s.gt_text is not None:
        c, w = cer(s.gt_text, hyp), wer(s.gt_text, hyp)
        out["page_text"] = {"cer_errors": c.errors, "cer_ref": c.reference_length,
                            "wer_errors": w.errors, "wer_ref": w.reference_length}
    if s.presence is not None:
        res = [presence_pass(t["text"], hyp, t["max_diffs"], t["case_sensitive"])
               for t in s.presence]
        # Diagnostic variant: all whitespace removed on both sides. The gap between the two
        # rates is the share of tests failed *only* because of spacing errors.
        hyp_nows = "".join(hyp.split())
        res_nows = [presence_pass("".join(t["text"].split()), hyp_nows, t["max_diffs"],
                                  t["case_sensitive"]) for t in s.presence]
        out["presence"] = {"passed": sum(ok for ok, _ in res), "total": len(res),
                           "passed_no_ws": sum(ok for ok, _ in res_nows),
                           "distances": [d for _, d in res]}
    return out


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    res: dict[str, Any] = {"pages": len(rows)}
    line_scores = [PageOCRScores(**r["metrics"]["lines"]) for r in rows
                   if "lines" in r["metrics"]]
    if line_scores:
        res.update(aggregate(line_scores))
    pt = [r["metrics"]["page_text"] for r in rows if "page_text" in r["metrics"]]
    if pt:
        res["page_cer"] = sum(x["cer_errors"] for x in pt) / max(1, sum(x["cer_ref"] for x in pt))
        res["page_wer"] = sum(x["wer_errors"] for x in pt) / max(1, sum(x["wer_ref"] for x in pt))
    pr = [r["metrics"]["presence"] for r in rows if "presence" in r["metrics"]]
    if pr:
        tot = sum(x["total"] for x in pr)
        res["presence_pass_rate"] = sum(x["passed"] for x in pr) / tot if tot else None
        res["presence_pass_rate_no_ws"] = (sum(x.get("passed_no_ws", 0) for x in pr) / tot
                                           if tot else None)
        res["presence_tests"] = tot
    lat = [min(r["latency_ms"]) for r in rows if r["latency_ms"]]
    all_lat = [x for r in rows for x in r["latency_ms"]]
    stages: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for k, v in r["stages_ms"].items():
            stages[k].append(v)
    res["latency_ms"] = {"p50": _pct(all_lat, 0.5), "p95": _pct(all_lat, 0.95),
                         "mean": statistics.fmean(all_lat) if all_lat else None,
                         "best_of_repeats_p50": _pct(lat, 0.5), "n": len(all_lat)}
    res["stages_ms"] = {k: {"p50": _pct(v, 0.5), "p95": _pct(v, 0.95),
                            "mean": statistics.fmean(v)} for k, v in sorted(stages.items())}
    med = [statistics.median(r["latency_ms"]) for r in rows if r["latency_ms"]]
    res["throughput_pages_per_s"] = len(med) / (sum(med) / 1e3) if med else None
    return res


def summarize_dataset(expected: list[OCRSample], rows: list[dict[str, Any]]
                      ) -> dict[str, Any]:
    """Summary for one system × dataset with sample completeness: pages that produced no
    result (failure, missing output) are reported, never silently dropped."""
    def complete(exp: list[OCRSample], got: list[dict[str, Any]]) -> dict[str, Any]:
        done = {r["id"] for r in got}
        return {"pages_expected": len(exp), "pages_processed": len(done),
                "missing_ids": [s.id for s in exp if s.id not in done]}

    by_lang: dict[str, list[OCRSample]] = defaultdict(list)
    for s in expected:
        by_lang[s.language].append(s)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r["language"])].append(r)
    return {"all": {**summarize_group(rows), **complete(expected, rows)},
            "by_language": {k: {**summarize_group(groups[k]), **complete(v, groups[k])}
                            for k, v in sorted(by_lang.items())}}


def _resources(mon: ResourceMonitor) -> dict[str, Any]:
    rep = mon.report
    if rep is None:
        return {}
    return {"wall_ms": rep.wall_ms, "peak_rss_mb": rep.peak_rss_mb,
            "rss_start_mb": rep.rss_start_mb,
            "peak_children_rss_mb": rep.extra.get("peak_children_rss_mb"),
            "peak_vram_delta_mb": rep.peak_vram_delta_mb,
            "peak_vram_device_mb": rep.extra.get("peak_vram_device_mb"),
            "vram_baseline_mb": rep.extra.get("vram_baseline_mb"),
            "vram_method": rep.vram_method,
            "vram_baseline": ("device_used_before_system_load"
                              if rep.vram_method else None)}


def run_ocr_benchmark(datasets: list[str], systems: list[str], *, repeat: int = 3,
                      limit: int | None = None, out_root: Path | None = None,
                      log: Callable[[str], None] = print) -> Path:
    from document_intelligence.evaluation.benchmark import environment_metadata

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out = (out_root or REPO_ROOT / "evaluation" / "reports" / "raw") / f"ocr-{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"run_id": run_id, "kind": "ocr", "repeat": repeat,
                            "datasets": {}, "systems": {}, "environment": environment_metadata(),
                            "started_at": datetime.now(UTC).isoformat()}
    data = {d: load_samples(d)[:limit] if limit else load_samples(d) for d in datasets}
    for d, ss in data.items():
        meta["datasets"][d] = {"pages": len(ss), "synthetic": any(s.synthetic for s in ss),
                               "languages": sorted({s.language for s in ss}),
                               "dpi": sorted({s.dpi for s in ss})}
    summary: dict[str, Any] = {"run_id": run_id, "results": {}}
    with (out / "pages.jsonl").open("w", encoding="utf-8") as fh:
        for sname in systems:
            # VRAM baseline = device usage before this system constructs/loads anything.
            # In-process systems (DocOCR) load before the per-dataset window, subprocess
            # systems (official PaddleOCR, RapidOCR) load inside it; measuring both from this
            # pre-load value makes their peaks comparable (both include model load).
            vram_pre = _resources_mod._nvml_used()  # same probe as ResourceMonitor
            system = SYSTEMS[sname]()
            try:
                with ResourceMonitor(children=True, vram_baseline_bytes=vram_pre) as lmon:
                    load_ms = system.load()
            except Exception as e:  # recorded, the run continues with other systems
                meta["systems"][sname] = {"error": f"{type(e).__name__}: {e}"}
                log(f"[{sname}] unavailable: {e}")
                continue
            sys_meta: dict[str, Any] = {"load_ms": load_ms, "resources": {},
                                        "load_resources": _resources(lmon)}
            for dname, samples in data.items():
                todo = [s for s in samples if s.language in system.languages]
                if not todo:
                    continue
                log(f"[{sname}] {dname}: {len(todo)} pages")
                runs: dict[str, PageRun] = {}
                mon = ResourceMonitor(children=True, vram_baseline_bytes=vram_pre)
                try:
                    with mon:
                        runs = system.run_pages(todo, repeat)
                except Exception as e:  # one failing system/dataset must not stop the run
                    sys_meta.setdefault("errors", {})[dname] = f"{type(e).__name__}: {e}"
                    log(f"[{sname}] {dname} failed: {type(e).__name__}: {e}")
                sys_meta["resources"][dname] = _resources(mon)
                rows = []
                for s in todo:
                    run = runs.get(s.id)
                    if run is None:
                        continue
                    row = {"system": sname, "dataset": dname, "id": s.id,
                           "language": s.language, "kind": s.kind,
                           "latency_ms": run.latency_ms, "stages_ms": run.stages_ms,
                           "metrics": score_sample(s, run),
                           "pred": [{"quad": ln.quad, "text": ln.text, "score": ln.score}
                                    for ln in run.lines]}
                    rows.append(row)
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                summary["results"].setdefault(sname, {})[dname] = summarize_dataset(todo, rows)
            sys_meta.update(system.describe())
            meta["systems"][sname] = sys_meta
            del system
    meta["finished_at"] = datetime.now(UTC).isoformat()
    (out / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                  encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    return out


def rescore_run(run_dir: Path, reason: str) -> dict[str, Any]:
    """Recompute metrics and summaries of a finished run from its saved predictions
    (``pages.jsonl`` ``pred``); no model is executed. Originals are kept as
    ``*.pre-rescore.*`` once. Used when a metric definition is corrected."""
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (run_dir / "pages.jsonl").read_text(encoding="utf-8").splitlines() if line]
    for name in ("pages.jsonl", "summary.json", "run.json"):
        backup = run_dir / name.replace(".", ".pre-rescore.", 1)
        if not backup.exists():
            backup.write_bytes((run_dir / name).read_bytes())
    samples = {d: {s.id: s for s in load_samples(d)} for d in run["datasets"]}
    changed = 0
    for r in rows:
        s = samples[r["dataset"]][r["id"]]
        pr = PageRun([PredLineBox(p["quad"], p["text"], p["score"]) for p in r["pred"]],
                     r["latency_ms"], r["stages_ms"])
        new = score_sample(s, pr)
        changed += int(new != r["metrics"])
        r["metrics"] = new
    summary: dict[str, Any] = {"run_id": run["run_id"], "results": {}}
    for sname, smeta in run["systems"].items():
        if "error" in smeta:
            continue
        langs = SYSTEMS[sname]().languages
        for dname in run["datasets"]:
            expected = [s for s in samples[dname].values() if s.language in langs]
            got = [r for r in rows if r["system"] == sname and r["dataset"] == dname]
            if expected:
                summary["results"].setdefault(sname, {})[dname] = summarize_dataset(expected,
                                                                                    got)
    with (run_dir / "pages.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    info = {"at": datetime.now(UTC).isoformat(), "reason": reason, "rows": len(rows),
            "rows_with_changed_metrics": changed}
    run.setdefault("rescored", []).append(info)
    (run_dir / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False,
                                                 default=str), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI glue
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="smoke,doclaynet_en,kdoc_ko")
    ap.add_argument("--systems", default="dococr-cpu,dococr-cuda")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    out = run_ocr_benchmark(a.datasets.split(","), a.systems.split(","), repeat=a.repeat,
                            limit=a.limit)
    print(out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

__all__ = ["OCR_EVAL_DIR", "SYSTEMS", "run_ocr_benchmark"]
