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
) -> OnnxSession:
    """Create an InferenceSession.

    ``device='cuda'`` with ``strict=True`` raises ``DeviceUnavailableError`` if CUDA EP was
    not actually selected. ``device='auto'`` tries CUDA and records a fallback to CPU.
    """
    import onnxruntime as ort

    requested = device
    want_cuda = device in ("cuda", "auto") and "CUDAExecutionProvider" in (
        ort.get_available_providers()
    )
    if want_cuda:
        _preload_cuda_dlls(ort)
    providers = _PROVIDERS["cuda" if want_cuda else "cpu"]

    so = ort.SessionOptions()
    if intra_op_threads:
        so.intra_op_num_threads = intra_op_threads
    src = model if isinstance(model, bytes) else str(model)
    sess = ort.InferenceSession(src, sess_options=so, providers=providers)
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
