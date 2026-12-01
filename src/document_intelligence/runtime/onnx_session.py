"""ONNX Runtime session factory that reports the *actually selected* execution provider.

ONNX Runtime silently falls back to CPU when a requested provider cannot be initialized
(missing CUDA/cuDNN DLLs, unsupported op, etc.). We never report such a run as GPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from document_intelligence.schemas.udr import RuntimeInfo

log = logging.getLogger(__name__)

Device = Literal["cpu", "cuda", "auto"]

_PROVIDERS: dict[str, list[str]] = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
}


class DeviceUnavailableError(RuntimeError):
    pass


@dataclass
class OnnxSession:
    session: Any  # onnxruntime.InferenceSession
    runtime: RuntimeInfo


def _preload_cuda_dlls(ort: Any) -> None:
    # onnxruntime>=1.21 can locate CUDA/cuDNN DLLs shipped by pip packages (incl. torch).
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        try:
            preload()
        except Exception as e:
            log.debug("onnxruntime.preload_dlls failed: %s", e)


def create_session(
    model: str | Path | bytes,
    device: Device = "auto",
    *,
    strict: bool = True,
    intra_op_threads: int | None = None,
    log_severity: int = 3,
    profile_prefix: str | None = None,
    graph_optimization: str = "all",
    cuda_options: dict[str, Any] | None = None,
) -> OnnxSession:
    """Create an InferenceSession.

    ``device='cuda'`` with ``strict=True`` raises ``DeviceUnavailableError`` if CUDA EP was
    not actually selected. ``device='auto'`` tries CUDA and records a fallback to CPU.

    ``log_severity`` 3 (= ERROR) hides the converter's "unused initializer" warnings that the
    Paddle→ONNX models emit on every load. ``profile_prefix`` enables ORT's per-node profiler
    (JSON trace incl. the execution provider each node ran on). ``graph_optimization`` is one
    of ``disable|basic|extended|all``.
    """
    import onnxruntime as ort

    requested = device
    want_cuda = device in ("cuda", "auto") and "CUDAExecutionProvider" in (
        ort.get_available_providers()
    )
    if want_cuda:
        _preload_cuda_dlls(ort)
    providers = _PROVIDERS["cuda" if want_cuda else "cpu"]

    # The process-wide default logger also prints (e.g. CUDA "Conv running in Fallback
    # mode" warnings); keep it at the same level as the session logger.
    ort.set_default_logger_severity(log_severity)
    so = ort.SessionOptions()
    so.log_severity_level = log_severity
    so.graph_optimization_level = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[graph_optimization]
    if intra_op_threads:
        so.intra_op_num_threads = intra_op_threads
    if profile_prefix:
        so.enable_profiling = True
        so.profile_file_prefix = profile_prefix
    src = model if isinstance(model, bytes) else str(model)
    prov: list[Any] = list(providers)
    if want_cuda and cuda_options:
        prov = [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
    sess = ort.InferenceSession(src, sess_options=so, providers=prov)
    actual = sess.get_providers()[0]

    fallback = requested in ("cuda", "auto") and actual != "CUDAExecutionProvider"
    if requested == "cuda" and fallback and strict:
        raise DeviceUnavailableError(
            f"CUDAExecutionProvider requested but session uses {actual}"
        )
    info = RuntimeInfo(
        runtime="onnxruntime",
        runtime_version=ort.__version__,
        requested_device=requested,
        execution_provider=actual,
        fallback=fallback,
    )
    return OnnxSession(session=sess, runtime=info)
