"""PP-OCRv5 detection and recognition models executed directly with ONNX Runtime.

No PaddleOCR / PaddleX code is used at run time. From the exported model directory we read
only:

* ``inference.onnx`` — the network (Paddle → ONNX export, opset 11 det / opset 7 rec),
* ``inference.yml``  — pre/post-processing *parameters* (normalisation, DB thresholds) and,
  for recognition, the character dictionary and the decoder name.

Everything around the session (resize, normalisation, DB post-processing, cropping, CTC
decoding) is our own code in :mod:`document_intelligence.ocr`.

Recognition is *not* assumed to be CTC: :func:`inspect_recognizer` checks the declared
post-processor (``PostProcess.name``) **and** the output tensor (rank 3, last dim equal to the
dictionary size + blank + space, per-frame distributions summing to 1). Anything else raises
:class:`UnsupportedRecognizerError` instead of producing garbage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from document_intelligence.adapters.ocr.rec_reduced import OUTPUTS as REDUCED_OUTPUTS
from document_intelligence.core.model_registry import ModelCatalog, ModelRecord
from document_intelligence.ocr.charset import Charset, contains_hangul
from document_intelligence.ocr.ctc import (
    CTCHypothesis,
    DecodePolicy,
    ReducedFrames,
    decode_lines,
    decode_reduced_lines,
)
from document_intelligence.ocr.detection import DBParams, DBStats, DetectedBox, db_postprocess
from document_intelligence.ocr.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    LimitType,
    RecResizeSpec,
    bucket_width,
    normalize_to_chw,
    rec_batch_width,
    resize_for_detection,
    resize_norm_rec,
    to_batch,
)
from document_intelligence.schemas.udr import RuntimeInfo

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from document_intelligence.ocr.preprocess import ImageTransform

    U8Array = NDArray[np.uint8]
    F32Array = NDArray[np.float32]

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_CATALOG_DIR = REPO_ROOT / "configs" / "models"
Device = Literal["cpu", "cuda"]


class UnsupportedRecognizerError(RuntimeError):
    pass


def load_yml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)  # safe loader: no object construction
    if not isinstance(data, dict):
        raise ValueError("inference.yml is not a mapping")
    return data


def model_record(model_id: str, catalog_dir: Path = DEFAULT_CATALOG_DIR) -> ModelRecord:
    return ModelCatalog.from_dir(catalog_dir).get(model_id)


@dataclass
class TensorInfo:
    name: str
    shape: list[int | str | None]
    dtype: str


@dataclass
class ModelIO:
    inputs: list[TensorInfo]
    outputs: list[TensorInfo]

    @classmethod
    def from_session(cls, sess: Any) -> ModelIO:
        return cls(
            inputs=[TensorInfo(i.name, list(i.shape), i.type) for i in sess.get_inputs()],
            outputs=[TensorInfo(o.name, list(o.shape), o.type) for o in sess.get_outputs()],
        )


def verify_model_files(record: ModelRecord, model_dir: Path, profile: str, *,
                       skip_artifact_verification: bool = False) -> dict[str, Any]:
    """License gate + SHA-256 check of **every** file of the model card, run by the common
    loader before any session exists (review fix: no load path may bypass it).

    ``skip_artifact_verification`` exists only for measuring hand-modified models; it is
    recorded in the returned dict (which callers put into benchmark metadata)."""
    from document_intelligence.core.interfaces import LicenseGateError
    from document_intelligence.core.model_registry import (
        DeploymentProfile,
        evaluate_gate,
        verify_artifacts,
    )

    decision = evaluate_gate(record, DeploymentProfile(profile))
    if not decision.allowed:
        raise LicenseGateError(record.model_id, decision)
    status = "skipped"
    if not skip_artifact_verification:
        hashes = record.license.artifact_hashes
        unhashed = [f for f in record.files if f not in hashes]
        if not hashes or unhashed:
            raise RuntimeError(f"{record.model_id}: artifact hashes missing for "
                               f"{unhashed or record.files}")
        problems = verify_artifacts(record, model_dir)
        if problems:
            raise RuntimeError(f"{record.model_id}: artifact check failed: {problems}")
        status = "verified"
    return {"profile": profile, "gate_allowed": True, "gate_warnings": decision.warnings,
            "artifact_hashes": status}


class _OnnxModel:
    """Shared session handling: license gate + hash verification, lazy load, actual-EP
    reporting, load timing. Every load path (pipeline, parity, profile, cold start, CLI)
    goes through :meth:`load`."""

    def __init__(self, model_id: str, device: Device = "cpu", *,
                 models_dir: Path = DEFAULT_MODELS_DIR, catalog_dir: Path = DEFAULT_CATALOG_DIR,
                 intra_op_threads: int | None = None, profile_prefix: str | None = None,
                 cuda_options: dict[str, Any] | None = None, profile: str = "benchmark",
                 variant: str | None = None,
                 skip_artifact_verification: bool = False) -> None:
        self.model_id = model_id
        self.record: ModelRecord = model_record(model_id, catalog_dir)
        self.model_dir = models_dir / model_id
        self.device = device
        self.intra_op_threads = intra_op_threads
        self.profile_prefix = profile_prefix
        self.cuda_options = cuda_options
        self.variant = variant  # EXP-008 derived precision variant (None = original FP32)
        self.variant_record: dict[str, Any] | None = None
        self.profile = profile
        self.skip_artifact_verification = skip_artifact_verification
        self.verification: dict[str, Any] = {}
        self._session: Any = None
        self._runtime: RuntimeInfo | None = None
        self.io: ModelIO | None = None
        self.yml: dict[str, Any] = {}
        self.load_ms: float | None = None

    def load(self) -> None:
        if self._session is not None:
            return
        from document_intelligence.runtime.onnx_session import create_session

        onnx_path = self.model_dir / "inference.onnx"
        if not onnx_path.is_file():
            raise FileNotFoundError(
                f"model file missing for {self.model_id}; run scripts/fetch_models.py")
        t0 = time.perf_counter()
        verification = verify_model_files(
            self.record, self.model_dir, self.profile,
            skip_artifact_verification=self.skip_artifact_verification)
        yml = load_yml(self.model_dir / "inference.yml")
        run_path = onnx_path
        if self.variant:
            # the original FP32 file was verified above; the session runs the derived file
            from document_intelligence.adapters.ocr.model_variants import load_variant

            run_path, self.variant_record = load_variant(onnx_path, self.model_dir.parent
                                                         / "derived", self.variant)
        s = create_session(run_path, self.device, strict=True,
                           intra_op_threads=self.intra_op_threads,
                           profile_prefix=self.profile_prefix, cuda_options=self.cuda_options)
        io = ModelIO.from_session(s.session)
        self._after_load(s.session, io, yml)
        # Publish state only after every step succeeded (a failed hook must not leave a
        # half-initialised model that the next load() would skip).
        self.yml, self.io, self._runtime = yml, io, s.runtime
        self.verification = verification
        self._session = s.session
        self.load_ms = (time.perf_counter() - t0) * 1e3

    def _after_load(self, session: Any, io: ModelIO, yml: dict[str, Any]) -> None:
        """Model-specific validation/parsing; must not publish state on failure."""

    def unload(self) -> None:
        self._session = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def runtime(self) -> RuntimeInfo | None:
        return self._runtime

    @property
    def session(self) -> Any:
        if self._session is None:
            self.load()
        return self._session

    def _io(self) -> ModelIO:
        if self.io is None:
            raise RuntimeError(f"{self.model_id} not loaded")
        return self.io

    def end_profiling(self) -> str | None:
        if self._session is not None and self.profile_prefix:
            return str(self._session.end_profiling())
        return None


# ---------------------------------------------------------------------------- detection


@dataclass
class DetectionOutput:
    boxes: list[DetectedBox]
    prob_map: F32Array  # H×W at model-input resolution
    transform: ImageTransform
    stats: DBStats
    timings_ms: dict[str, float] = field(default_factory=dict)
    input_tensor: F32Array | None = None  # kept only when requested (debug)


class PPOCRDetector(_OnnxModel):
    """DB text detector (PP-OCRv5 mobile/server det).

    I/O (measured, docs/research/TEXT_DETECTION.md §5):
      input  ``x``            float32 [N, 3, H, W], H and W multiples of 32, BGR, ImageNet norm
      output ``fetch_name_0`` float32 [N, 1, H, W], sigmoid probability of "text kernel"
    """

    def __init__(self, model_id: str = "ppocr.v5.mobile_det", device: Device = "cpu", *,
                 params: DBParams | None = None, limit_side_len: int = 64,
                 limit_type: LimitType = "min", max_side_limit: int = 4000,
                 **kw: Any) -> None:
        super().__init__(model_id, device, **kw)
        self._params_override = params
        self.params = params or DBParams()
        self.limit_side_len = limit_side_len
        self.limit_type: LimitType = limit_type
        self.max_side_limit = max_side_limit
        self.mean: tuple[float, float, float] = IMAGENET_MEAN
        self.std: tuple[float, float, float] = IMAGENET_STD
        self.scale = 1 / 255.0

    def _after_load(self, session: Any, io: ModelIO, yml: dict[str, Any]) -> None:
        # Validate everything first, assign afterwards (no partial state on failure).
        if len(io.inputs) != 1 or len(io.outputs) != 1:
            raise UnsupportedRecognizerError("DB detector must have one input and one output")
        pre = {next(iter(op)): next(iter(op.values())) for op in
               yml.get("PreProcess", {}).get("transform_ops", [])}
        norm = pre.get("NormalizeImage") or {}
        mean, std, scale = self.mean, self.std, self.scale
        if norm:
            mean = tuple(float(x) for x in norm["mean"])  # type: ignore[assignment]
            std = tuple(float(x) for x in norm["std"])  # type: ignore[assignment]
            sc = str(norm.get("scale", "1./255.")).replace(" ", "")
            scale = 1 / 255.0 if sc in ("1./255.", "1/255", "1./255") else float(sc)
        params = self.params
        if self._params_override is None:
            post = yml.get("PostProcess", {})
            if post.get("name") != "DBPostProcess":
                raise UnsupportedRecognizerError(f"unexpected detector post-process {post}")
            params = DBParams(thresh=float(post.get("thresh", 0.3)),
                              box_thresh=float(post.get("box_thresh", 0.6)),
                              max_candidates=int(post.get("max_candidates", 1000)),
                              unclip_ratio=float(post.get("unclip_ratio", 1.5)))
        self.mean, self.std, self.scale, self.params = mean, std, scale, params

    def preprocess(self, image_bgr: U8Array, *, limit_type: LimitType | None = None,
                   limit_side_len: int | None = None) -> tuple[F32Array, ImageTransform]:
        resized, tf = resize_for_detection(
            image_bgr,
            limit_side_len=self.limit_side_len if limit_side_len is None else limit_side_len,
            limit_type=self.limit_type if limit_type is None else limit_type,
            max_side_limit=self.max_side_limit)
        return to_batch(normalize_to_chw(resized, self.mean, self.std, self.scale)), tf

    def infer(self, tensor: F32Array) -> F32Array:
        sess = self.session
        io = self._io()
        out: F32Array = sess.run([io.outputs[0].name], {io.inputs[0].name: tensor})[0]
        return out

    def detect(self, image_bgr: U8Array, *, keep_input: bool = False,
               limit_type: LimitType | None = None,
               limit_side_len: int | None = None) -> DetectionOutput:
        self.load()
        t0 = time.perf_counter()
        tensor, tf = self.preprocess(image_bgr, limit_type=limit_type,
                                     limit_side_len=limit_side_len)
        t1 = time.perf_counter()
        out = self.infer(tensor)
        t2 = time.perf_counter()
        prob = out[0, 0]
        stats = DBStats()
        boxes = db_postprocess(prob, tf, self.params, stats=stats)
        t3 = time.perf_counter()
        return DetectionOutput(
            boxes=boxes, prob_map=prob, transform=tf, stats=stats,
            timings_ms={"det_preprocess": (t1 - t0) * 1e3, "det_infer": (t2 - t1) * 1e3,
                        "det_postprocess": (t3 - t2) * 1e3},
            input_tensor=tensor if keep_input else None)


# -------------------------------------------------------------------------- recognition


@dataclass
class RecognizerInfo:
    decoder: str  # "ctc"
    num_classes: int
    input_height: int
    time_stride: float  # input width / output frames (measured)
    probs_are_normalized: bool
    charset_stats: dict[str, int]
    charset_fingerprint: str


def line_is_hangul(tokens: tuple[str, ...] | list[str], idx: list[int]) -> bool:
    """Script of a decoded line for the script-conditional space bias: Hangul if any emitted
    token contains a Hangul syllable or jamo (:func:`charset.contains_hangul`)."""
    return any(contains_hangul(tokens[i]) for i in idx)


@dataclass
class RecognitionOutput:
    hypotheses: list[CTCHypothesis]
    texts_raw: list[str]
    timings_ms: dict[str, float]
    batches: list[dict[str, int]]  # per batch: size, width
    texts_greedy: list[str] = field(default_factory=list)  # unbiased greedy (raw recogniser)
    decode_stats: dict[str, int] = field(default_factory=dict)


def inspect_recognizer(sess: Any, yml: dict[str, Any]) -> tuple[RecognizerInfo, Charset]:
    """Decide the decoder from the model itself (declared post-process + output tensor)."""
    import numpy as np

    post = yml.get("PostProcess", {})
    name = post.get("name")
    if name != "CTCLabelDecode":
        raise UnsupportedRecognizerError(
            f"recogniser post-process '{name}' is not CTC; no decoder implemented for it")
    chars = post.get("character_dict")
    if not isinstance(chars, list) or not chars:
        raise UnsupportedRecognizerError("character_dict missing from inference.yml")
    charset = Charset.for_ctc([str(c) for c in chars], use_space_char=True,
                              source="inference.yml")
    inp = sess.get_inputs()[0]
    h = inp.shape[2]
    if not isinstance(h, int):
        raise UnsupportedRecognizerError(f"dynamic input height {inp.shape} not supported")
    probe = np.zeros((1, 3, h, 320), dtype=np.float32)
    out = sess.run(None, {inp.name: probe})[0]
    if out.ndim != 3:
        raise UnsupportedRecognizerError(f"expected N×T×C output, got {out.shape}")
    charset.check_classes(int(out.shape[2]))
    from document_intelligence.ocr.ctc import check_distribution

    info = RecognizerInfo(decoder="ctc", num_classes=int(out.shape[2]), input_height=h,
                          time_stride=320 / out.shape[1],
                          probs_are_normalized=check_distribution(out[0]),
                          charset_stats=charset.stats(),
                          charset_fingerprint=charset.fingerprint())
    if not info.probs_are_normalized:
        raise UnsupportedRecognizerError("CTC output is not a per-frame distribution (no softmax)")
    return info, charset


class PPOCRRecognizer(_OnnxModel):
    """CTC text-line recogniser (PP-OCRv5 mobile rec: SVTR-LCNet neck + CTC head).

    I/O (measured): input ``x`` float32 [N, 3, 48, W] (BGR, (x/255-0.5)/0.5, right-padded);
    output float32 [N, W/8, C] per-frame softmax, C = dict + blank + space.
    """

    def __init__(self, model_id: str = "ppocr.v5.korean_mobile_rec", device: Device = "cpu",
                 *, batch_size: int = 6, decoder: str = "greedy",
                 beam_width: int = 8, sort_by_ratio: bool = True,
                 decode_policy: DecodePolicy | None = None, rec_interp: str = "linear",
                 rec_output: str = "full", width_bucket: int = 0, **kw: Any) -> None:
        super().__init__(model_id, device, **kw)
        self.batch_size = batch_size
        self.decoder = decoder
        self.beam_width = beam_width
        self.sort_by_ratio = sort_by_ratio
        self.policy = decode_policy or DecodePolicy(mode=decoder, beam_width=beam_width)
        self.rec_interp = rec_interp
        self.info: RecognizerInfo | None = None
        self.charset: Charset | None = None
        self.spec = RecResizeSpec(interpolation=rec_interp)
        if rec_output not in ("full", "reduced"):
            raise ValueError(f"rec_output must be 'full' or 'reduced', not {rec_output!r}")
        if rec_output == "reduced" and self.policy.mode != "greedy":
            # approval §8 path separation: beam / selective beam need the full distribution
            raise ValueError("rec_output='reduced' is the greedy-only fast path; "
                             f"decoder {self.policy.mode!r} needs the full output")
        self.rec_output = rec_output
        self.width_bucket = width_bucket  # EXP-005/006; 0 = exact batch width (default)
        self._reduced: Any = None
        self.reduced_record: dict[str, Any] | None = None

    def _after_load(self, session: Any, io: ModelIO, yml: dict[str, Any]) -> None:
        info, charset = inspect_recognizer(session, yml)
        self.info, self.charset = info, charset
        self.spec = RecResizeSpec(height=info.input_height, interpolation=self.rec_interp)

    def load(self) -> None:
        super().load()
        if self.rec_output == "reduced" and self._reduced is None:
            from document_intelligence.adapters.ocr.rec_reduced import reduced_model_for
            from document_intelligence.runtime.onnx_session import create_session

            cs = self.charset
            if cs is None or not cs.has_space:
                raise RuntimeError("reduced output needs a dictionary with a space class")
            path, rec = reduced_model_for(self.model_dir / "inference.onnx",
                                          self.model_dir.parent / "derived",
                                          space_index=len(cs.tokens) - 1)
            s = create_session(path, self.device, strict=True,
                               intra_op_threads=self.intra_op_threads,
                               cuda_options=self.cuda_options)
            self._reduced = s.session
            self.reduced_record = rec

    def provider_options(self) -> dict[str, Any] | None:
        """Effective CUDA EP options of the (full) recogniser session, as ORT reports them."""
        opts = self.session.get_provider_options().get("CUDAExecutionProvider")
        return dict(opts) if opts else None

    def infer(self, batch: F32Array) -> F32Array:
        sess = self.session
        io = self._io()
        out: F32Array = sess.run([io.outputs[0].name], {io.inputs[0].name: batch})[0]
        return out

    def recognize(self, crops: list[U8Array]) -> RecognitionOutput:
        import numpy as np

        self.load()
        charset = self.charset
        if charset is None:
            raise RuntimeError("recogniser not loaded")
        n = len(crops)
        timings = {"rec_preprocess": 0.0, "rec_infer": 0.0, "rec_decode": 0.0}
        hyps: list[CTCHypothesis | None] = [None] * n
        ghyps: list[CTCHypothesis | None] = [None] * n
        stats = {"beam_lines": 0, "biased_lines": 0}
        space = len(charset.tokens) - 1 if charset.has_space else None  # space is last
        tokens = charset.tokens

        def is_hangul(idx: list[int]) -> bool:
            return line_is_hangul(tokens, idx)

        order = list(range(n))
        if self.sort_by_ratio:  # similar widths per batch -> less padding compute
            order.sort(key=lambda i: crops[i].shape[1] / max(crops[i].shape[0], 1))
        batches_meta: list[dict[str, int]] = []
        for b0 in range(0, n, self.batch_size):
            idx = order[b0:b0 + self.batch_size]
            t0 = time.perf_counter()
            bw = bucket_width(rec_batch_width([crops[i] for i in idx], self.spec),
                              self.width_bucket, self.spec)
            arr = np.stack([resize_norm_rec(crops[i], bw, self.spec)[0] for i in idx])
            t1 = time.perf_counter()
            if self._reduced is not None:
                sess = self._reduced
                outs = sess.run(None, {sess.get_inputs()[0].name: arr})
                t2 = time.perf_counter()
                red = ReducedFrames(**dict(zip(REDUCED_OUTPUTS, outs, strict=True)))
                res = decode_reduced_lines(red, self.policy, space=space, is_hangul=is_hangul)
                frames = int(outs[0].shape[1])
            else:
                probs = self.infer(arr)
                t2 = time.perf_counter()
                res = decode_lines(probs, self.policy, space=space, is_hangul=is_hangul)
                frames = int(probs.shape[1])
            for i, h, g in zip(idx, res.final, res.greedy, strict=True):
                hyps[i] = h
                ghyps[i] = g
            stats["beam_lines"] += res.beam_lines
            stats["biased_lines"] += res.biased_lines
            t3 = time.perf_counter()
            timings["rec_preprocess"] += (t1 - t0) * 1e3
            timings["rec_infer"] += (t2 - t1) * 1e3
            timings["rec_decode"] += (t3 - t2) * 1e3
            batches_meta.append({"size": len(idx), "width": bw, "frames": frames})
        done = [h for h in hyps if h is not None]
        gdone = [h for h in ghyps if h is not None]
        if len(done) != n or len(gdone) != n:
            raise RuntimeError("recognition result count mismatch")
        texts = [charset.decode_indices(h.indices) for h in done]
        return RecognitionOutput(hypotheses=done, texts_raw=texts, timings_ms=timings,
                                 batches=batches_meta,
                                 texts_greedy=[charset.decode_indices(h.indices) for h in gdone],
                                 decode_stats=stats)

    def raw_probs(self, crops: list[U8Array]) -> F32Array:
        """Unbatched raw output for one crop list padded to a common width (analysis/tests)."""
        import numpy as np

        self.load()
        bw = rec_batch_width(crops, self.spec)
        arr = np.stack([resize_norm_rec(c, bw, self.spec)[0] for c in crops])
        return self.infer(arr)
