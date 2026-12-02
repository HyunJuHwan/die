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
        self.config_file: str | None = None
        self.languages = frozenset({"ko", "en", "mixed"} if rec == "ko" else {"en"})
        self.engine = DocOCREngine(DocOCRConfig(device=device,  # type: ignore[arg-type]
                                                rec_model_id=REC_MODELS[rec], **cfg))

    def load(self) -> float:
        return sum(self.engine.load().values())

    def describe(self) -> dict[str, Any]:
        d = {"system": "DocOCR", **self.engine.describe()}
        if self.config_file:
            d["config_file"] = self.config_file
        return d

    def run_pages(self, samples: list[OCRSample], repeat: int,
                  on_page: Callable[[OCRSample, PageRun], None] | None = None
                  ) -> dict[str, PageRun]:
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
                # text: evaluation-normalised final text (unchanged since v0.1); text_raw /
                # text_greedy: raw final and raw unbiased greedy, never normalised (approval §5)
                lines=[PredLineBox(ln.quad.tolist(), ln.text, ln.rec_score,
                                   text_greedy=ln.text_greedy, text_raw=ln.text_raw,
                                   flags=[f for f in ln.flags
                                          if f.startswith(("retry", "uncertain"))] or None)
                       for ln in res.lines],
                latency_ms=lat, stages_ms={k: statistics.median(v) for k, v in stages.items()})
            if on_page is not None:
                on_page(s, out[s.id])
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


EXPERIMENTS_DIR = REPO_ROOT / "experiments"


def load_experiment_config(ref: str) -> dict[str, Any]:
    """``<EXP-id>/<config>`` -> the JSON overrides in ``experiments/<EXP-id>*/configs/``."""
    exp, cfg_name = ref.split("/", 1)
    dirs = sorted(p for p in EXPERIMENTS_DIR.glob(f"{exp}-*") if p.is_dir())
    if len(dirs) != 1:
        raise KeyError(f"experiment {exp!r} not found (or ambiguous) under experiments/")
    cfg: dict[str, Any] = json.loads((dirs[0] / "configs" / f"{cfg_name}.json")
                                     .read_text(encoding="utf-8"))
    return cfg


def resolve_system(name: str) -> OCRSystem:
    """``SYSTEMS`` entry, or ``dococr-<cpu|cuda>@<EXP-id>/<config>``: a DocOCR system whose
    ``DocOCRConfig`` overrides come from ``experiments/<EXP-id>*/configs/<config>.json`` (the
    experiment registry, A-6), so experiments never need a code change in ``SYSTEMS``."""
    if name in SYSTEMS:
        return SYSTEMS[name]()
    base, sep, ref = name.partition("@")
    if not sep or base not in ("dococr-cpu", "dococr-cuda") or "/" not in ref:
        raise KeyError(f"unknown system {name!r}")
    exp, cfg_name = ref.split("/", 1)
    dirs = sorted(p for p in EXPERIMENTS_DIR.glob(f"{exp}-*") if p.is_dir())
    if len(dirs) != 1:
        raise KeyError(f"experiment {exp!r} not found (or ambiguous) under experiments/")
    cfg_path = dirs[0] / "configs" / f"{cfg_name}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rec = cfg.pop("rec", "ko")
    cfg.pop("_comment", None)
    sysobj = DocOCRSystem(name, "cuda" if base.endswith("cuda") else "cpu", rec=rec, **cfg)
    sysobj.config_file = cfg_path.relative_to(REPO_ROOT).as_posix()
    return sysobj


def system_languages(name: str) -> frozenset[str]:
    if name in SYSTEMS or "@" not in name:
        return SYSTEMS[name]().languages
    return resolve_system(name).languages


# ----------------------------------------------------------------------------- scoring


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def score_sample(s: OCRSample, run: PageRun, protocol: str = "v0.1") -> dict[str, Any]:
    """Metrics of one page. ``protocol="v0.1"`` reproduces the v0.1 numbers exactly;
    ``"v0.2"`` returns the same v0.1 keys plus an ``ext`` block (metrics.ocr_ext), so old and
    new protocols can be computed from the same saved predictions."""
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
    if protocol == "v0.2":
        from document_intelligence.evaluation.metrics.ocr_ext import (
            PROTOCOL_VERSION,
            line_ext_counts,
            presence_ext,
        )

        ext: dict[str, Any] = {"protocol": PROTOCOL_VERSION}
        if s.gt_lines is not None:
            ext["lines"] = line_ext_counts(
                [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True),
                           g.get("ignore", False)) for g in s.gt_lines], run.lines)
        if s.presence is not None:
            ext["presence"] = presence_ext(s.presence, hyp)
            # per-test outcome (strict, no-ws) in test order: needed for paired statistics
            ext["presence"]["tests"] = [[int(a[0]), int(b[0])] for a, b in zip(
                res, res_nows, strict=True)]
        out["ext"] = ext
    elif protocol != "v0.1":
        raise ValueError(f"unknown evaluation protocol {protocol}")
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
    ext_lines = [r["metrics"]["ext"]["lines"] for r in rows
                 if "lines" in r["metrics"].get("ext", {})]
    if ext_lines:
        from document_intelligence.evaluation.metrics.ocr_ext import aggregate_ext

        e = aggregate_ext(ext_lines)
        n_gt = sum(x.n_gt for x in line_scores)
        e2e = sum(x.e2e_tp for x in line_scores)
        det = sum(x.det_tp for x in line_scores)
        e["line_exact_match"] = e2e / n_gt if n_gt else None
        e["line_exact_match_given_detected"] = e2e / det if det else None
        res["ext"] = e
    ext_pr = [r["metrics"]["ext"]["presence"] for r in rows
              if "presence" in r["metrics"].get("ext", {})]
    if ext_pr:
        nt = sum(x["numeric_total"] for x in ext_pr)
        res.setdefault("ext", {})["presence_numeric"] = {
            "tests": nt,
            "pass_rate": sum(x["numeric_passed"] for x in ext_pr) / nt if nt else None,
            "pass_rate_no_ws": sum(x["numeric_passed_no_ws"] for x in ext_pr) / nt if nt
            else None}
    lat = [min(r["latency_ms"]) for r in rows if r["latency_ms"] and not r.get("cached")]
    timed = [r for r in rows if not r.get("cached")]
    all_lat = [x for r in timed for x in r["latency_ms"]]
    stages: dict[str, list[float]] = defaultdict(list)
    for r in timed:
        for k, v in r["stages_ms"].items():
            stages[k].append(v)
    res["latency_ms"] = {"p50": _pct(all_lat, 0.5), "p95": _pct(all_lat, 0.95),
                         "mean": statistics.fmean(all_lat) if all_lat else None,
                         "best_of_repeats_p50": _pct(lat, 0.5), "n": len(all_lat)}
    res["stages_ms"] = {k: {"p50": _pct(v, 0.5), "p95": _pct(v, 0.95),
                            "mean": statistics.fmean(v)} for k, v in sorted(stages.items())}
    res["latency_rows"] = {"timed": len(timed), "cached_excluded": len(rows) - len(timed),
                           "segments": sorted({int(r.get("segment", 0)) for r in timed})}
    med = [statistics.median(r["latency_ms"]) for r in timed if r["latency_ms"]]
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


def _engine_code() -> dict[str, Any]:
    import hashlib

    from document_intelligence.evaluation.baseline_meta import ENGINE_PATHS, _run

    diff = _run("git", "diff", "HEAD", "--", *ENGINE_PATHS) or ""
    return {"engine_commit": _run("git", "log", "-1", "--format=%H", "--", *ENGINE_PATHS),
            "engine_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None}


def _env_fingerprint(meta: dict[str, Any]) -> str:
    import hashlib

    bm = meta.get("baseline_meta", {})
    env = {"hardware": bm.get("hardware"), "git": (bm.get("git") or {}).get("harness_commit"),
           "packages": (meta.get("environment") or {}).get("packages")}
    return hashlib.sha256(json.dumps(env, sort_keys=True, default=str).encode()).hexdigest()


def _write_json(p: Path, obj: Any) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str),
                   encoding="utf-8")
    tmp.replace(p)


class ResumeMismatchError(RuntimeError):
    """A resume would mix measurements that are not the same experiment."""


class RescoreMismatchError(RuntimeError):
    """Re-scoring changed stored v0.1 numbers: the data or metric code differs."""


SYSTEM_IDENTITY_KEYS = ("system", "det_model", "rec_model", "rec", "det", "det_revision",
                        "rec_revision", "model_files", "dictionary", "det_ep", "rec_ep",
                        "precision", "config_sha256", "config_file", "device")


def _data_identity(data: dict[str, list[OCRSample]], prof_meta: dict[str, Any] | None
                   ) -> dict[str, Any]:
    return {"profile": ({"name": prof_meta["name"], "sha256": prof_meta["sha256"]}
                        if prof_meta else None),
            "datasets": {d: [s.id for s in ss] for d, ss in sorted(data.items())}}


def _check_resume(meta: dict[str, Any], *, protocol: str, repeat: int,
                  identity: dict[str, Any], systems: list[str]) -> None:
    problems = []
    if meta.get("protocol") != protocol:
        problems.append(f"protocol {meta.get('protocol')} != {protocol}")
    if meta.get("repeat") != repeat:
        problems.append(f"repeat {meta.get('repeat')} != {repeat}")
    if meta.get("data_identity") is None:
        problems.append("data identity not recorded (run made before resume checks)")
    elif meta["data_identity"] != identity:
        problems.append("data (profile / page list) differs from the first segment")
    requested = set(meta.get("systems_requested") or meta.get("systems") or [])
    extra = sorted(set(systems) - requested)
    if extra:
        problems.append(f"systems not in the original run: {extra}")
    if problems:
        raise ResumeMismatchError("refusing to resume: " + "; ".join(problems))


def _identity_diff(prev: dict[str, Any], cur: dict[str, Any]) -> list[str]:
    return [k for k in SYSTEM_IDENTITY_KEYS if k in prev and k in cur and prev[k] != cur[k]]


def run_ocr_benchmark(datasets: list[str], systems: list[str], *, repeat: int = 3,
                      limit: int | None = None, out_root: Path | None = None,
                      log: Callable[[str], None] = print, profile: str | None = None,
                      protocol: str = "v0.2", use_cache: bool = False,
                      resume: Path | None = None, purpose: str | None = None,
                      unseal_blind: str | None = None, lock: bool = True) -> Path:
    """Run systems × datasets (or a fixed profile), score, summarise.

    * ``profile``: page list from ``evaluation/profiles/<name>.json`` (hash-verified).
      ``blind`` needs ``unseal_blind`` (reason); ``validation``/``blind`` runs need ``purpose``
      and are appended to ``experiments/heldout_access.jsonl``.
    * ``datasets`` (no profile): whole datasets by name. Pages whose split role is sealed
      (Final Blind) are dropped unless ``unseal_blind`` is given, validation pages unless a
      ``purpose`` is given; inclusions are logged, exclusions recorded in run.json.
    * Every page row is appended to ``pages.jsonl`` as soon as it is scored (checkpoint).
      ``resume=<run dir>`` reads the run state **under the measurement lock**, refuses to
      continue when protocol, repeat, page list, the system set or any system's identity
      (models, dictionary, EP, precision, config) differ from the first segment, and skips
      rows already there. Rows carry their ``segment``; segments from different environments
      are never merged into one latency result.
    * ``use_cache``: DocOCR pages are served from the prediction cache when the key matches;
      such rows are ``cached`` and excluded from latency (accuracy only).
    * ``lock``: hold the measurement lock (no concurrent benchmark / profiling run).
    """
    from contextlib import AbstractContextManager, nullcontext

    from document_intelligence.evaluation import measure_lock as _ml
    from document_intelligence.evaluation import ocr_profiles as op
    from document_intelligence.evaluation.baseline_meta import (
        missing_baseline_items,
        run_baseline_meta,
    )
    from document_intelligence.evaluation.benchmark import environment_metadata
    from document_intelligence.evaluation.cache import (
        PredictionCache,
        fingerprint_sha256,
        page_key,
        system_fingerprint,
    )

    prof_meta: dict[str, Any] | None = None
    heldout_excluded: dict[str, dict[str, int]] = {}
    heldout_included: dict[str, list[str]] = {}
    if profile:
        if profile in op.SEALED_PROFILES and not unseal_blind:
            raise PermissionError(f"profile {profile!r} is sealed (Final Blind Test); pass "
                                  "an unseal reason only after all defaults are frozen")
        if profile in op.LOGGED_PROFILES and not purpose:
            raise ValueError(f"profile {profile!r} requires a purpose (access is logged)")
        data = op.load_profile(profile)
        prof_meta = {"name": profile, "sha256": op.profile_sha256(profile),
                     "pages": sum(len(v) for v in data.values()),
                     "unseal_reason": unseal_blind}
        if limit:
            data = {d: ss[:limit] for d, ss in data.items()}
    else:
        data = {}
        for d in datasets:
            kept, excl, incl = op.heldout_filter(d, load_samples(d), unseal_blind=unseal_blind,
                                                 purpose=purpose)
            if excl:
                heldout_excluded[d] = excl
                log(f"[{d}] held-out pages excluded: {excl}")
            if incl:
                heldout_included[d] = incl
            data[d] = kept[:limit] if limit else kept
    identity = _data_identity(data, prof_meta)
    if resume is not None:
        out = resume
        run_id = json.loads((out / "run.json").read_text(encoding="utf-8"))["run_id"]
    else:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        out = (out_root or REPO_ROOT / "evaluation" / "reports" / "raw") / f"ocr-{run_id}"
        out.mkdir(parents=True, exist_ok=True)
    lock_ctx: AbstractContextManager[Any] = (_ml.measurement_lock(f"ocr bench {run_id}")
                                             if lock else nullcontext())
    with lock_ctx:
        done: set[tuple[str, str, str]] = set()
        if resume is not None:
            # state is read under the lock: another writer cannot add rows after this point
            meta: dict[str, Any] = json.loads((out / "run.json").read_text(encoding="utf-8"))
            _check_resume(meta, protocol=protocol, repeat=repeat, identity=identity,
                          systems=systems)
            pages_file = out / "pages.jsonl"
            if pages_file.is_file():
                with pages_file.open(encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            r = json.loads(line)
                            done.add((r["system"], r["dataset"], r["id"]))
            _preflight_systems(meta, systems)
            segment = len(meta.get("segments", []))
        else:
            meta = {"run_id": run_id, "kind": "ocr", "repeat": repeat, "datasets": {},
                    "systems": {}, "protocol": protocol, "segments": [],
                    "systems_requested": list(systems), "data_identity": identity,
                    "started_at": datetime.now(UTC).isoformat()}
            segment = 0
        meta["environment"] = environment_metadata()
        # Baseline metadata is recorded per segment; the top-level block stays the one of
        # segment 0 (a resume must never overwrite how the first segment was measured).
        seg_meta = run_baseline_meta(list(data), protocol, repeat, prof_meta)
        meta.setdefault("baseline_meta", seg_meta)
        env_fp = _env_fingerprint({"baseline_meta": seg_meta,
                                   "environment": meta["environment"]})
        seg: dict[str, Any] = {"segment": segment, "started_at": datetime.now(UTC).isoformat(),
                               "env_sha256": env_fp, "baseline_meta": seg_meta,
                               "skipped_done_rows": len(done), "use_cache": use_cache,
                               "heldout_excluded": heldout_excluded,
                               "heldout_included": heldout_included, "status": "running"}
        meta.setdefault("segments", []).append(seg)
        if heldout_excluded:
            meta["heldout_excluded"] = heldout_excluded
        for d, ss in data.items():
            meta["datasets"][d] = {"pages": len(ss), "synthetic": any(s.synthetic for s in ss),
                                   "languages": sorted({s.language for s in ss}),
                                   "dpi": sorted({s.dpi for s in ss})}
        if profile in op.LOGGED_PROFILES and purpose:
            op.log_heldout_access(profile, run_id, purpose, systems)
        for d, roles in heldout_included.items():
            op.log_dataset_access(d, roles, run_id, purpose or str(unseal_blind), systems)
        cache = PredictionCache()
        code = _engine_code()
        _write_json(out / "run.json", meta)
        with (out / "pages.jsonl").open("a", encoding="utf-8") as fh:
            for sname in systems:
                _run_system(sname, data, done, meta, fh, out, run_id, repeat, segment,
                            protocol, use_cache, cache, code, log, page_key,
                            fingerprint_sha256, system_fingerprint)
        seg["status"] = "finished"
        seg["finished_at"] = datetime.now(UTC).isoformat()
        seg["cache"] = {"hits": cache.hits, "misses": cache.misses}
        meta["finished_at"] = seg["finished_at"]
        meta["baseline_missing"] = missing_baseline_items(meta)
        meta["baseline_eligible_all_segments"] = all(
            (x.get("baseline_meta") or {}).get("git", {}).get("baseline_eligible", False)
            for x in meta["segments"])
        meta["latency_comparable_across_segments"] = len(
            {x["env_sha256"] for x in meta["segments"]}) == 1
        _write_json(out / "run.json", meta)
        _write_json(out / "summary.json", summarize_run(out, meta))
    return out


def _preflight_systems(meta: dict[str, Any], systems: list[str]) -> None:
    """Before a resumed segment writes anything: every system that already ran must still be
    the same system (models, dictionary, EP, precision, full config)."""
    for sname in systems:
        prev = meta.get("systems", {}).get(sname)
        if not prev or "error" in prev:
            continue
        system = resolve_system(sname)
        system.load()
        diff = _identity_diff(prev, system.describe())
        del system
        if diff:
            raise ResumeMismatchError(f"refusing to resume: system {sname} changed "
                                      f"({', '.join(diff)})")


def _lines_from_pred(pred: list[dict[str, Any]]) -> list[PredLineBox]:
    """Rebuild prediction lines from stored ``pred`` rows (prediction cache), keeping the raw
    text fields when they were stored (approval §5; Item #16 re-check: a cache hit used to drop
    ``text_greedy`` / ``text_raw``)."""
    return [PredLineBox(p["quad"], p["text"], p["score"], text_greedy=p.get("text_greedy"),
                        text_raw=p.get("text_raw"), flags=p.get("flags")) for p in pred]


def _run_system(sname: str, data: dict[str, list[OCRSample]], done: set[tuple[str, str, str]],
                meta: dict[str, Any], fh: Any, out: Path, run_id: str, repeat: int,
                segment: int, protocol: str, use_cache: bool, cache: Any,
                code: dict[str, Any], log: Callable[[str], None], page_key: Any,
                fingerprint_sha256: Any, system_fingerprint: Any) -> None:
    from document_intelligence.evaluation import ocr_profiles as op

    seg_key = str(segment)
    # VRAM baseline = device usage before this system constructs/loads anything (in-process
    # and subprocess systems are then comparable: both peaks include model load).
    vram_pre = _resources_mod._nvml_used()
    try:
        system = resolve_system(sname)
        with ResourceMonitor(children=True, vram_baseline_bytes=vram_pre) as lmon:
            load_ms = system.load()
    except Exception as e:  # recorded, the run continues with other systems
        prev_meta = meta["systems"].get(sname) or {}
        prev_meta.setdefault("errors_by_segment", {})[seg_key] = {
            "load": f"{type(e).__name__}: {e}"}
        if segment == 0:
            prev_meta["error"] = f"{type(e).__name__}: {e}"
        meta["systems"][sname] = prev_meta
        log(f"[{sname}] unavailable: {e}")
        return
    sys_meta: dict[str, Any] = meta["systems"].get(sname) or {}
    first = "describe_by_segment" not in sys_meta
    sys_meta.setdefault("load_by_segment", {})[seg_key] = {
        "load_ms": load_ms, "load_resources": _resources(lmon)}
    # top-level fields describe the first segment that ran this system; later segments are
    # kept per segment only (review H3: never overwrite how an earlier segment was measured)
    sys_meta.setdefault("load_ms", load_ms)
    sys_meta.setdefault("load_resources", _resources(lmon))
    sys_meta.setdefault("resources", {})
    seg_res = sys_meta.setdefault("resources_by_segment", {}).setdefault(seg_key, {})
    desc = system.describe()
    fp_sha = None
    if isinstance(system, DocOCRSystem):
        try:
            fp = system_fingerprint(desc, meta["environment"].get("packages", {}), code)
            fp_sha = fingerprint_sha256(fp)
            sys_meta.setdefault("cache_fingerprint", {"sha256": fp_sha, **fp})
        except ValueError as e:
            sys_meta.setdefault("cache_fingerprint", {"error": str(e)})
    for dname, samples in data.items():
        todo = [s for s in samples if s.language in system.languages
                and (sname, dname, s.id) not in done]
        if not todo:
            continue
        img_sha = {s.id: (op.file_sha256(sample_image_path(s))
                          if sample_image_path(s).is_file() else "") for s in todo}
        gt_sha = {s.id: op.gt_sha256(s) for s in todo}
        cached_rows: dict[str, dict[str, Any]] = {}
        if use_cache and fp_sha:
            for s in todo:
                if not img_sha[s.id]:
                    continue
                hit = cache.get(page_key(fp_sha, img_sha[s.id]))
                if hit is not None:
                    cached_rows[s.id] = hit
        to_run = [s for s in todo if s.id not in cached_rows]
        log(f"[{sname}] {dname}: {len(to_run)} pages to run, {len(cached_rows)} from cache")
        count = [0]

        def emit(s: OCRSample, run: PageRun, cached: bool, _d: str = dname,
                 _n: int = len(todo), _img: dict[str, str] = img_sha,
                 _gt: dict[str, str] = gt_sha, _cnt: list[int] = count) -> None:
            row = {"system": sname, "dataset": _d, "id": s.id, "language": s.language,
                   "kind": s.kind, "segment": segment, "cached": cached,
                   "image_sha256": _img[s.id], "gt_sha256": _gt[s.id],
                   "latency_ms": [] if cached else run.latency_ms,
                   "stages_ms": {} if cached else run.stages_ms,
                   "metrics": score_sample(s, run, protocol),
                   "pred": [{"quad": ln.quad, "text": ln.text, "score": ln.score,
                             **({"text_greedy": ln.text_greedy}
                                if ln.text_greedy is not None else {}),
                             **({"text_raw": ln.text_raw} if ln.text_raw is not None else {}),
                             **({"flags": ln.flags} if ln.flags else {})}
                            for ln in run.lines]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if fp_sha and not cached and _img[s.id]:
                cache.put(page_key(fp_sha, _img[s.id]), row["pred"],
                          {"system": sname, "run_id": run_id})
            _cnt[0] += 1
            if _cnt[0] % 10 == 0 or _cnt[0] == _n:
                log(f"[{sname}] {_d}: {_cnt[0]}/{_n}")

        for s in todo:
            if s.id in cached_rows:
                emit(s, PageRun(_lines_from_pred(cached_rows[s.id]["pred"]), []), True)
        mon = ResourceMonitor(children=True, vram_baseline_bytes=vram_pre)
        try:
            with mon:
                if to_run and isinstance(system, DocOCRSystem):
                    system.run_pages(to_run, repeat, on_page=lambda s_, r_: emit(s_, r_, False))
                elif to_run:
                    runs = system.run_pages(to_run, repeat)
                    for s in to_run:
                        if s.id in runs:
                            emit(s, runs[s.id], False)
        except Exception as e:  # one failing system/dataset must not stop the run
            sys_meta.setdefault("errors_by_segment", {}).setdefault(seg_key, {})[dname] = \
                f"{type(e).__name__}: {e}"
            if segment == 0:
                sys_meta.setdefault("errors", {})[dname] = f"{type(e).__name__}: {e}"
            log(f"[{sname}] {dname} failed: {type(e).__name__}: {e}")
        if to_run:
            res = {**_resources(mon), "segment": segment, "pages_timed": len(to_run)}
            seg_res[dname] = res
            sys_meta["resources"].setdefault(dname, res)
    # describe() again after running: subprocess systems (official PaddleOCR, RapidOCR) only
    # learn their versions / device / GPU memory from the child process output
    after = system.describe()
    sys_meta.setdefault("describe_by_segment", {})[seg_key] = after
    if first:
        sys_meta.update(after)
    meta["systems"][sname] = sys_meta
    _write_json(out / "run.json", meta)
    del system


def _segment_aware(res: dict[str, Any], got: list[dict[str, Any]], comparable: bool
                   ) -> dict[str, Any]:
    """Segments recorded in different environments are never merged into one timing result
    (approval §11): latency, stage times and throughput are then reported per segment only."""
    if comparable:
        return res
    for blk in [res["all"], *res["by_language"].values()]:
        blk["latency_ms"] = {"note": "segments recorded in different environments; see "
                                     "latency_by_segment"}
        blk["stages_ms"] = {}
        blk["throughput_pages_per_s"] = None
    res["latency_by_segment"] = {}
    for k in sorted({r.get("segment", 0) for r in got}):
        g = summarize_group([r for r in got if r.get("segment", 0) == k])
        res["latency_by_segment"][str(k)] = {
            "latency_ms": g["latency_ms"], "stages_ms": g["stages_ms"],
            "throughput_pages_per_s": g["throughput_pages_per_s"]}
    return res


def _run_samples(meta: dict[str, Any]) -> dict[str, list[OCRSample]]:
    from document_intelligence.evaluation import ocr_profiles as op

    prof = (meta.get("baseline_meta") or {}).get("profile")
    if prof:
        return op.load_profile(prof["name"], verify=False)
    ident = meta.get("data_identity")
    out: dict[str, list[OCRSample]] = {}
    for d in meta["datasets"]:
        ss = load_samples(d)
        if ident and d in ident.get("datasets", {}):
            keep = set(ident["datasets"][d])
            ss = [s for s in ss if s.id in keep]
        out[d] = ss
    return out


def _build_summary(meta: dict[str, Any], rows: list[dict[str, Any]],
                   data: dict[str, list[OCRSample]]) -> dict[str, Any]:
    comparable = meta.get("latency_comparable_across_segments", True)
    results: dict[str, Any] = {}
    for sname, smeta in meta["systems"].items():
        if "error" in smeta and "describe_by_segment" not in smeta:
            continue
        langs = system_languages(sname)
        for dname, ss in data.items():
            expected = [s for s in ss if s.language in langs]
            got = [r for r in rows if r["system"] == sname and r["dataset"] == dname]
            if not expected:
                continue
            results.setdefault(sname, {})[dname] = _segment_aware(
                summarize_dataset(expected, got), got, comparable)
    return results


def summarize_run(out: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Summary from ``pages.jsonl`` (all segments). Timing of segments recorded in different
    environments is reported per segment only."""
    rows = [json.loads(line) for line in
            (out / "pages.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    prof = (meta.get("baseline_meta") or {}).get("profile")
    return {"run_id": meta["run_id"], "protocol": meta.get("protocol"), "profile": prof,
            "results": _build_summary(meta, rows, _run_samples(meta))}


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
    summary: dict[str, Any] = {"run_id": run["run_id"],
                               "results": _build_summary(run, rows, _run_samples(run))}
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


def rescore_protocol(run_dir: Path, protocol: str = "v0.2", out_dir: Path | None = None,
                     *, allow_mismatch: bool = False) -> dict[str, Any]:
    """Score a finished run's saved predictions under ``protocol`` **without touching the
    original files**: writes ``pages.<protocol>.jsonl`` and ``summary.<protocol>.json`` (to
    ``out_dir`` or next to the run). The v0.1 keys of every page must equal the stored ones;
    otherwise nothing is written and :class:`RescoreMismatchError` names the rows (a mismatch
    means the GT or metric code changed, so the protocols would not be comparable).
    ``allow_mismatch`` writes anyway and records the rows."""
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (run_dir / "pages.jsonl").read_text(encoding="utf-8").splitlines() if line]
    samples = {d: {s.id: s for s in load_samples(d)} for d in run["datasets"]}
    out_rows = []
    mismatched: list[list[str]] = []
    for r in rows:
        s = samples[r["dataset"]][r["id"]]
        pr = PageRun([PredLineBox(p["quad"], p["text"], p["score"]) for p in r["pred"]],
                     r["latency_ms"], r["stages_ms"])
        new = score_sample(s, pr, protocol=protocol)
        base = {k: v for k, v in new.items() if k != "ext"}
        stored = {k: v for k, v in r["metrics"].items() if k != "ext"}  # v0.2 runs carry ext
        if base != stored:
            mismatched.append([r["system"], r["dataset"], r["id"]])
        out_rows.append({**r, "metrics": new})
    if mismatched and not allow_mismatch:
        raise RescoreMismatchError(f"{len(mismatched)} row(s) changed their v0.1 metrics, "
                                   f"e.g. {mismatched[:3]}; nothing written")
    summary: dict[str, Any] = {"run_id": run["run_id"], "protocol": protocol,
                               "v01_key_mismatches": len(mismatched), "mismatched": mismatched,
                               "results": _build_summary(run, out_rows, _run_samples(run))}
    dst = out_dir or run_dir
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / f"pages.{protocol}.jsonl").open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (dst / f"summary.{protocol}.json").write_text(json.dumps(summary, indent=2,
                                                             ensure_ascii=False),
                                                  encoding="utf-8")
    return {"rows": len(out_rows), "v01_key_mismatches": len(mismatched),
            "mismatched": mismatched}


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
