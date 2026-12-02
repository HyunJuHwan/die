"""DocOCR v0.1: page image -> text lines -> UDR, with per-stage timings.

    image (BGR uint8)
      ├─ detection: resize(÷32) → normalise → ONNX DB → prob map → DB post-process → quads
      ├─ crop: perspective rectification per quad, 90° rotation for tall crops
      ├─ recognition: ratio-sorted batches → resize(h=48) / pad → ONNX CTC → decode
      └─ post: Unicode NFC, duplicate suppression, reading order → OCRLine[] → UDR Regions

Each stage is timed separately (``PageOCRResult.timings_ms``) so profiling never has to guess
where time goes (docs/research/ONNX_RUNTIME.md). Nothing here imports PaddleOCR.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from document_intelligence import __version__
from document_intelligence.ocr.crop_policy import CropPolicy
from document_intelligence.ocr.ctc import DecodePolicy
from document_intelligence.ocr.detection import DBParams, DBStats, filter_degenerate
from document_intelligence.ocr.postprocess import (
    OCRLine,
    normalize_text,
    sort_reading_order,
    suppress_duplicates,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer
    from document_intelligence.ocr.crop import TextCrop
    from document_intelligence.ocr.preprocess import ImageTransform
    from document_intelligence.schemas.udr import Document, RuntimeInfo

    U8Array = NDArray[np.uint8]
    F32Array = NDArray[np.float32]

STAGES = ("load_image", "det_preprocess", "det_infer", "det_postprocess", "crop",
          "rec_preprocess", "rec_infer", "rec_decode", "retry", "postprocess")

REC_MODELS: dict[str, str] = {
    # language/script hint -> recogniser model id (extension point: add a row + a toml card)
    "ko": "ppocr.v5.korean_mobile_rec",  # Hangul + Latin + digits + symbols
    "en": "ppocr.v5.en_mobile_rec",  # Latin only
}


@dataclass
class DocOCRConfig:
    device: Literal["cpu", "cuda"] = "cpu"
    det_model_id: str = "ppocr.v5.mobile_det"
    rec_model_id: str = REC_MODELS["ko"]
    det_limit_side_len: int = 64  # PaddleX OCR pipeline default (limit_type "min")
    det_limit_type: Literal["max", "min", "resize_long"] = "min"
    det_max_side_limit: int = 4000
    db: DBParams | None = None  # None -> thresholds from inference.yml
    rec_batch_size: int = 6
    rec_sort_by_ratio: bool = True
    # EXP-005/006: round each rec batch width up to a multiple of this many px (0 = off)
    rec_width_bucket: int = 0
    decoder: Literal["greedy", "beam", "selective"] = "greedy"
    beam_width: int = 8
    # EXP-004 decoding policy (ocr.ctc.DecodePolicy). Default since v0.2-B (ADR-0014, EXP-004
    # V2' adopted 2026-12-02): space bias +2.0 on lines whose unbiased greedy text contains
    # Hangul; Latin lines are not corrected (beta_lat 0, English effect Inconclusive). The v0.1
    # behaviour is space_bias_ko=0.0 (experiments/EXP-004*/configs/v01_greedy.json).
    sel_tau: float = 0.0
    sel_margin: float = 0.0
    space_bias_ko: float = 2.0
    space_bias_lat: float = 0.0
    # EXP-003 recognition crop policy (ocr.crop_policy.CropPolicy); None = v0.1 behaviour
    crop_policy: CropPolicy | None = None
    # EXP-009 two-pass detection: {"first_limit_type": "max", "first_limit": 960,
    # "h_small": 20, "min_boxes": 1}; None = single pass at det_limit_*
    det_two_pass: dict[str, Any] | None = None
    # EXP-007: extra CUDA EP provider options (merged over {"use_tf32": ...}); None = ORT
    # defaults (cudnn_conv_algo_search EXHAUSTIVE, max workspace, kNextPowerOfTwo arena)
    cuda_ep_options: dict[str, Any] | None = None
    # EXP-007 (C): "reduced" = derived recogniser returning per-frame summaries instead of the
    # full softmax (greedy-only fast path; adapters/ocr/rec_reduced.py); "full" = original
    rec_output: Literal["full", "reduced"] = "full"
    # EXP-008: derived precision variants per model, e.g. {"det": "fp16", "rec": "fp16"} or
    # {"rec": "int8_dyn"} (adapters/ocr/model_variants.py); None = original FP32 files
    model_variant: dict[str, str] | None = None
    # EXP-011 selective retry: {"calibrator": "<repo path to EXP-010 calibrators.json>", "tau",
    # "delta", "max_fraction", "variants"}; None = off (pipeline/retry.py)
    retry: dict[str, Any] | None = None
    rec_score_thresh: float = 0.0  # lines below are kept but flagged, never silently dropped
    dedupe: bool = True
    intra_op_threads: int | None = None
    # TF32 off by default: measured 2-5 % slower on RTX 3050 but CUDA output then matches CPU
    # (prob-map max diff 0.35 -> 1.3e-3, identical boxes); docs/research/ONNX_RUNTIME.md E8.
    cuda_tf32: bool = False
    profile_prefix: str | None = None
    models_dir: Path | None = None
    # License gate (ADR-0008). PP-OCR ONNX cards are `partial` until decision A1, so the
    # product profile is blocked by design; benchmark/dev use is the default here. The gate
    # and the SHA-256 check of every model file are enforced by the adapters' common loader.
    deployment_profile: str = "benchmark"
    # Only for measuring hand-modified model files; recorded in describe() / bench metadata.
    skip_artifact_verification: bool = False

    def __post_init__(self) -> None:
        # experiment configs arrive as JSON: accept plain dicts for the nested settings
        if isinstance(self.db, dict):
            self.db = DBParams(**self.db)
        if isinstance(self.crop_policy, dict):
            self.crop_policy = CropPolicy(**self.crop_policy)

    def decode_policy(self) -> DecodePolicy:
        return DecodePolicy(mode=self.decoder, beam_width=self.beam_width, sel_tau=self.sel_tau,
                            sel_margin=self.sel_margin, space_bias_ko=self.space_bias_ko,
                            space_bias_lat=self.space_bias_lat)


# Fields added in v0.2 (EXP-003/004/009) with their **v0.1-equivalent** values. A field is left
# out of ``config_sha256`` only while it holds that value, so a v0.1-equivalent configuration
# keeps the v0.1 hash (cache keys, resume), while the v0.2-B default (space_bias_ko 2.0) gets a
# new hash and can never be served v0.1 predictions from the cache.
V02_FIELDS: dict[str, Any] = {"sel_tau": 0.0, "sel_margin": 0.0, "space_bias_ko": 0.0,
                              "space_bias_lat": 0.0, "crop_policy": None, "det_two_pass": None,
                              "cuda_ep_options": None, "rec_output": "full",
                              "model_variant": None, "rec_width_bucket": 0, "retry": None}


@dataclass
class DebugArtifacts:
    det_input: F32Array | None = None
    prob_map: F32Array | None = None
    transform: ImageTransform | None = None
    crops: list[TextCrop] = field(default_factory=list)
    kernel_quads_model: list[Any] = field(default_factory=list)


@dataclass
class PageOCRResult:
    width: int
    height: int
    lines: list[OCRLine]
    timings_ms: dict[str, float]
    det_stats: DBStats
    rec_batches: list[dict[str, int]]
    dropped_duplicates: int = 0
    debug: DebugArtifacts | None = None

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines if ln.text)


class DocOCREngine:
    def __init__(self, config: DocOCRConfig | None = None) -> None:
        from document_intelligence.adapters.ocr.ppocr_onnx import (
            DEFAULT_MODELS_DIR,
            PPOCRDetector,
            PPOCRRecognizer,
        )

        self.config = cfg = config or DocOCRConfig()
        kw: dict[str, Any] = {"models_dir": cfg.models_dir or DEFAULT_MODELS_DIR,
                              "intra_op_threads": cfg.intra_op_threads,
                              "cuda_options": {"use_tf32": int(cfg.cuda_tf32),
                                               **(cfg.cuda_ep_options or {})},
                              "profile": cfg.deployment_profile,
                              "skip_artifact_verification": cfg.skip_artifact_verification}
        det_prof = f"{cfg.profile_prefix}_det" if cfg.profile_prefix else None
        rec_prof = f"{cfg.profile_prefix}_rec" if cfg.profile_prefix else None
        self.detector: PPOCRDetector = PPOCRDetector(
            cfg.det_model_id, cfg.device, params=cfg.db, limit_side_len=cfg.det_limit_side_len,
            limit_type=cfg.det_limit_type, max_side_limit=cfg.det_max_side_limit,
            profile_prefix=det_prof, variant=(cfg.model_variant or {}).get("det"), **kw)
        self.crop_policy = CropPolicy.from_any(cfg.crop_policy)
        self.recognizer: PPOCRRecognizer = PPOCRRecognizer(
            cfg.rec_model_id, cfg.device, batch_size=cfg.rec_batch_size,
            decoder=cfg.decoder, beam_width=cfg.beam_width, sort_by_ratio=cfg.rec_sort_by_ratio,
            decode_policy=cfg.decode_policy(), rec_interp=self.crop_policy.rec_interp,
            rec_output=cfg.rec_output, width_bucket=cfg.rec_width_bucket,
            profile_prefix=rec_prof,
            variant=(cfg.model_variant or {}).get("rec"), **kw)
        self.load_ms: dict[str, float] = {}
        self.gate: dict[str, Any] = {}
        self._gated = False

    def _check_gate(self) -> None:
        """Register both models through the license-gated registry (decision record). The
        same gate plus the per-file SHA-256 check is enforced again by each adapter's
        loader, so direct adapter use cannot bypass it."""
        from document_intelligence.core.interfaces import AdapterRegistry, DeploymentProfile

        reg = AdapterRegistry(DeploymentProfile(self.config.deployment_profile))
        for name, m in (("det", self.detector), ("rec", self.recognizer)):
            self.gate[name] = reg.register(name, m).model_dump(mode="json")
        self._gated = True

    def load(self) -> dict[str, float]:
        if not self._gated:
            self._check_gate()
        self.detector.load()
        self.recognizer.load()
        self.load_ms = {"det_load": self.detector.load_ms or 0.0,
                        "rec_load": self.recognizer.load_ms or 0.0}
        return self.load_ms

    @property
    def runtimes(self) -> dict[str, RuntimeInfo | None]:
        return {"det": self.detector.runtime, "rec": self.recognizer.runtime}

    def describe(self) -> dict[str, Any]:
        info = self.recognizer.info
        return {
            "det_model": self.config.det_model_id, "rec_model": self.config.rec_model_id,
            "det_revision": self.detector.record.revision,
            "rec_revision": self.recognizer.record.revision,
            "device": self.config.device,
            "det_ep": self.detector.runtime.execution_provider if self.detector.runtime else None,
            "rec_ep": (self.recognizer.runtime.execution_provider
                       if self.recognizer.runtime else None),
            "det_limit": f"{self.config.det_limit_type}:{self.config.det_limit_side_len}",
            "db": vars(self.detector.params) if self.detector.params else None,
            "decoder": self.config.decoder, "rec_batch_size": self.config.rec_batch_size,
            "intra_op_threads": self.config.intra_op_threads,
            "cuda_tf32": self.config.cuda_tf32 if self.config.device == "cuda" else None,
            "charset": info.charset_stats if info else None,
            # gate decision + "verified" / "skipped" per model (skipped only via the explicit
            # skip_artifact_verification option)
            "verification": {"det": self.detector.verification,
                             "rec": self.recognizer.verification},
            **self._baseline_describe(),
        }

    def _baseline_describe(self) -> dict[str, Any]:
        """Metadata only (baseline items, evaluation/baseline_meta.py); reads the loaded
        models and the config, changes nothing."""
        import json
        from dataclasses import asdict

        cfg = self.config
        config = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}
        config["db_effective"] = vars(self.detector.params) if self.detector.params else None
        cs = self.recognizer.charset
        tokens = list(cs.tokens) if cs is not None else []
        files: dict[str, str] = {}
        for m in (self.detector, self.recognizer):
            for f, h in sorted(m.record.license.artifact_hashes.items()):
                files[f"{m.record.model_id}/{f}"] = h
        spec = self.recognizer.spec
        info = self.recognizer.info
        return {
            "model_files": files,
            "dictionary": {"sha256": hashlib.sha256("\n".join(tokens).encode()).hexdigest()
                           if tokens else None, "classes": len(tokens),
                           "layout": "index 0 = CTC blank, then inference.yml character_dict "
                                     "in order, last = space (use_space_char)",
                           "source": "rec inference.yml"},
            "rec_output": ("per-frame softmax probabilities (verified: rows sum to 1)"
                           if info and info.probs_are_normalized else None),
            "precision": (",".join(f"{k}:{v}" for k, v in sorted((cfg.model_variant or {})
                                                                   .items())) or "fp32")
                         + ("+tf32" if cfg.device == "cuda" and cfg.cuda_tf32 else ""),
            "rec_output_mode": cfg.rec_output,
            "rec_derived_model": self.recognizer.reduced_record,
            "model_variants": {"det": self.detector.variant_record,
                               "rec": self.recognizer.variant_record},
            "cuda_provider_options": (self.recognizer.provider_options()
                                      if cfg.device == "cuda" else None),
            "config": config,
            "config_sha256": hashlib.sha256(json.dumps(
                {k: v for k, v in config.items()
                 if not (k in V02_FIELDS and v == V02_FIELDS[k])},
                sort_keys=True, default=str).encode()).hexdigest(),
            "preprocessing": {
                "det_resize": f"{cfg.det_limit_type}:{cfg.det_limit_side_len}, multiple of 32, "
                              f"max side {cfg.det_max_side_limit}, cv2 INTER_LINEAR",
                "det_normalize": {"mean": list(self.detector.mean),
                                  "std": list(self.detector.std),
                                  "scale": self.detector.scale, "channel_order": "BGR"},
                "crop": "DLT homography + cv2.warpPerspective INTER_CUBIC, BORDER_REPLICATE; "
                        "size int(max edge lengths); rotate 90° CCW if H/W >= 1.5",
                "crop_policy": self.crop_policy.to_dict(),
                "rec_resize": {"height": spec.height, "min_width": spec.min_width,
                               "max_width": spec.max_width,
                               "interpolation": f"INTER_{spec.interpolation.upper()}",
                               "normalize": "(x/255 - 0.5) / 0.5", "pad": "right, zeros"},
                "rec_batch": {"size": cfg.rec_batch_size, "sort_by_ratio": cfg.rec_sort_by_ratio,
                              "sort": "stable (list.sort)"}},
            "postprocessing": {
                "db": vars(self.detector.params) if self.detector.params else None,
                "decoder": cfg.decoder, "beam_width": cfg.beam_width if cfg.decoder != "greedy"
                else None, "decode_policy": vars(cfg.decode_policy()),
                "rec_score_thresh": cfg.rec_score_thresh,
                "dedupe": {"enabled": cfg.dedupe, "iou": 0.5, "containment": 0.9},
                "text_normalisation": "Unicode NFC (raw text kept as text_raw)",
                "reading_order": "postprocess.sort_reading_order(overlap=0.5) v0.1",
                "empty_text": "dropped after recognition (flag empty_text)"},
        }

    def _detect(self, img: Any, debug: bool, timings: dict[str, float]) -> Any:
        """Single pass, or the EXP-009 two-pass rule: detect at a low resolution first and
        re-detect the whole page at the configured resolution when the first pass suggests
        small text (median box height below ``h_small`` original pixels) or finds fewer than
        ``min_boxes`` boxes. Timings of both passes are summed; ``det_repass`` is 1 when the
        second pass ran."""
        import statistics

        import numpy as np

        tp = self.config.det_two_pass
        if not tp:
            det = self.detector.detect(img, keep_input=debug)
            timings.update(det.timings_ms)
            return det
        d1 = self.detector.detect(img, keep_input=debug,
                                  limit_type=tp.get("first_limit_type", "max"),
                                  limit_side_len=int(tp.get("first_limit", 960)))
        hs = [0.5 * (float(np.linalg.norm(b.quad[3] - b.quad[0]))
                     + float(np.linalg.norm(b.quad[2] - b.quad[1]))) for b in d1.boxes]
        small = (len(hs) < int(tp.get("min_boxes", 1))
                 or (bool(hs) and statistics.median(hs) < float(tp.get("h_small", 20))))
        if not small:
            timings.update(d1.timings_ms)
            timings["det_repass"] = 0.0
            return d1
        d2 = self.detector.detect(img, keep_input=debug)
        for k, v in d1.timings_ms.items():
            timings[k] = v + d2.timings_ms.get(k, 0.0)
        timings["det_repass"] = 1.0
        return d2

    # ------------------------------------------------------------------ main entry

    def ocr_image(self, image: object, *, debug: bool = False,
                  input_order: Literal["RGB", "BGR"] = "RGB") -> PageOCRResult:
        from document_intelligence.ocr.crop import crop_quad
        from document_intelligence.ocr.preprocess import ensure_bgr_u8

        self.load()
        cfg = self.config
        t0 = time.perf_counter()
        img = ensure_bgr_u8(image, input_order=input_order)
        timings: dict[str, float] = {"load_image": (time.perf_counter() - t0) * 1e3}

        det = self._detect(img, debug, timings)
        boxes = filter_degenerate(det.boxes)

        t1 = time.perf_counter()
        pol = self.crop_policy
        if pol.is_default:
            crops = [crop_quad(img, b.quad) for b in boxes]
        else:  # recognition crop region only; the output polygon stays b.quad
            ih, iw = img.shape[:2]
            crops = [crop_quad(img, pol.apply(b.quad, iw, ih), interpolation=pol.warp_interp)
                     for b in boxes]
        timings["crop"] = (time.perf_counter() - t1) * 1e3

        rec = self.recognizer.recognize([c.image for c in crops]) if crops else None
        if rec:
            timings.update(rec.timings_ms)
        else:
            timings.update({"rec_preprocess": 0.0, "rec_infer": 0.0, "rec_decode": 0.0})

        t2 = time.perf_counter()
        lines: list[OCRLine] = []
        for i, b in enumerate(boxes):
            if rec is None:  # pragma: no cover - boxes imply crops imply rec
                break
            h = rec.hypotheses[i]
            raw = rec.texts_raw[i]
            ln = OCRLine(quad=b.quad, text_raw=raw, text=normalize_text(raw),
                         det_score=b.score, rec_score=h.mean_conf, char_scores=h.char_probs,
                         rec_score_min=h.min_conf, rec_score_geo=h.geo_mean_conf,
                         language_model=cfg.rec_model_id,
                         text_greedy=rec.texts_greedy[i] if rec.texts_greedy else raw)
            if not ln.text:
                ln.flags.append("empty_text")
            if ln.rec_score < cfg.rec_score_thresh:
                ln.flags.append("low_confidence")
            lines.append(ln)
        if cfg.retry and lines:
            from document_intelligence.pipeline.retry import RetryPolicy, retry_page

            if getattr(self, "_retry_policy", None) is None:
                from document_intelligence.evaluation.datasets import REPO_ROOT

                self._retry_policy = RetryPolicy.from_config(cfg.retry, REPO_ROOT)
            tr = time.perf_counter()
            retry_page(self, img, boxes, lines, self._retry_policy)
            timings["retry"] = (time.perf_counter() - tr) * 1e3
        dropped = 0
        if cfg.dedupe:
            lines, dup = suppress_duplicates(lines)
            dropped = len(dup)
        lines = [ln for ln in lines if ln.text]
        lines = sort_reading_order(lines)
        timings["postprocess"] = (time.perf_counter() - t2) * 1e3
        timings["total"] = sum(timings[s] for s in STAGES if s in timings)

        dbg = None
        if debug:
            dbg = DebugArtifacts(det_input=det.input_tensor, prob_map=det.prob_map,
                                 transform=det.transform, crops=crops,
                                 kernel_quads_model=[b.kernel_quad_model for b in boxes])
        return PageOCRResult(width=img.shape[1], height=img.shape[0], lines=lines,
                             timings_ms=timings, det_stats=det.stats,
                             rec_batches=rec.batches if rec else [], dropped_duplicates=dropped,
                             debug=dbg)


# ------------------------------------------------------------------------------- UDR


def page_to_regions(result: PageOCRResult, page_index: int, *, model_ids: tuple[str, str],
                    step_id: str) -> list[Any]:
    from document_intelligence.core.language.script import detect_scripts
    from document_intelligence.schemas.udr import (
        BoundingBox,
        Confidence,
        ElementStatus,
        Provenance,
        Region,
        RegionType,
        TextContent,
        TextOrigin,
        TextSpan,
    )

    regions = []
    w, h = result.width, result.height
    for i, ln in enumerate(result.lines):
        x0, y0, x1, y1 = ln.bbox
        poly = [(min(1.0, max(0.0, float(x) / w)), min(1.0, max(0.0, float(y) / h)))
                for x, y in ln.quad]
        bbox = BoundingBox.from_absolute(x0, y0, x1, y1, w, h).model_copy(
            update={"polygon": poly})
        prov = Provenance(producer="pipeline.dococr", producer_version=__version__,
                          model_id=model_ids[1], step_id=step_id)
        conf = Confidence(value=min(1.0, max(0.0, ln.rec_score)), kind="model_raw",
                          producer=model_ids[1])
        scripts = detect_scripts(ln.text)
        status = (ElementStatus.UNCERTAIN if ("low_confidence" in ln.flags
                                              or "uncertain" in ln.flags) else ElementStatus.OK)
        span = TextSpan(id=f"p{page_index}-l{i}-s0",
                        text=TextContent(raw=ln.text_raw, normalized=ln.text),
                        bbox=bbox, confidence=conf, origin=TextOrigin.OCR, provenance=prov)
        # UDR has no "text line" region type and no layout model ran: the region type is
        # honestly UNKNOWN (one region = one OCR line); see docs/research/OCR_PIPELINE.md.
        regions.append(Region(
            id=f"p{page_index}-l{i}", page_index=page_index, type=RegionType.UNKNOWN,
            bbox=bbox, confidence=Confidence(value=min(1.0, max(0.0, ln.det_score)),
                                             kind="model_raw", producer=model_ids[0]),
            spans=[span], scripts=scripts, reading_order=i, status=status, provenance=prov))
    return regions


def build_document(results: list[PageOCRResult], *, sha256: str, media_type: str,
                   size_bytes: int, page_sizes_pt: list[tuple[float, float]],
                   engine: DocOCREngine) -> Document:
    import uuid

    from document_intelligence.schemas.udr import (
        Correction,
        Document,
        Page,
        ProcessingTrace,
        SourceInfo,
        TextSource,
        TraceStep,
    )

    cfg = engine.config
    steps, pages = [], []
    corrections: list[Any] = []
    for i, (res, (wpt, hpt)) in enumerate(zip(results, page_sizes_pt, strict=True)):
        step_id = f"ocr-p{i}"
        pages.append(Page(
            index=i, width_pt=wpt, height_pt=hpt,
            # The text layer (if any) is not analysed by this pipeline: pages are rendered and
            # OCR'd. Image files have no text layer by definition.
            text_source=(TextSource.UNKNOWN if media_type == "application/pdf"
                         else TextSource.IMAGE_ONLY),
            analysis={"ocr": {"lines": len(res.lines), "det_contours": res.det_stats.contours,
                              "dropped_duplicates": res.dropped_duplicates,
                              "image_px": [res.width, res.height]}},
            regions=page_to_regions(res, i, model_ids=(cfg.det_model_id, cfg.rec_model_id),
                                    step_id=step_id)))
        for li, ln in enumerate(res.lines):  # EXP-011 retry changes keep the original
            for c in ln.corrections:
                corrections.append(Correction(
                    target_id=f"p{i}-l{li}-s0", field=str(c["field"]), original=c["original"],
                    corrected=c["new"], reason=str(c["reason"]), step_id=step_id,
                    evidence_ids=[f"p{i}-l{li}"]))
        steps.append(TraceStep(step_id=step_id, component="pipeline.dococr", action="ocr",
                               duration_ms=res.timings_ms.get("total"),
                               model_id=f"{cfg.det_model_id}+{cfg.rec_model_id}",
                               runtime=engine.recognizer.runtime,
                               details={"timings_ms": res.timings_ms}))
    return Document(
        id=sha256[:16], source=SourceInfo(sha256=sha256, media_type=media_type,
                                          size_bytes=size_bytes, page_count=len(pages)),
        pages=pages, corrections=corrections,
        trace=ProcessingTrace(run_id=uuid.uuid4().hex[:12], engine_version=__version__,
                              steps=steps))


def load_pages(path: Path, *, dpi: float = 200.0) -> list[tuple[Any, tuple[float, float]]]:
    """Return ``[(PIL RGB image, (width_pt, height_pt))]`` for a PDF or image file."""
    from document_intelligence.core.ingest.guard import inspect_file

    info = inspect_file(path)
    out: list[tuple[Any, tuple[float, float]]] = []
    if info.media_type == "application/pdf":
        from document_intelligence.adapters.native.pdfium_reader import open_pdf, render_page

        with open_pdf(info.path) as pdf:
            for i in range(len(pdf)):
                page = pdf[i]
                w, h = page.get_size()
                img, _ = render_page(page, dpi)
                out.append((img, (float(w), float(h))))
    else:
        from document_intelligence.adapters.native.image_reader import iter_images

        for li in iter_images(info.path):
            out.append((li.image, (li.width_pt, li.height_pt)))
    return out


def parse_file(path: Path, engine: DocOCREngine, *, dpi: float = 200.0) -> Document:
    from document_intelligence.core.ingest.guard import inspect_file

    info = inspect_file(path)
    pages = load_pages(path, dpi=dpi)
    results = [engine.ocr_image(img) for img, _ in pages]
    return build_document(results, sha256=info.sha256, media_type=info.media_type,
                          size_bytes=info.size_bytes, page_sizes_pt=[s for _, s in pages],
                          engine=engine)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
