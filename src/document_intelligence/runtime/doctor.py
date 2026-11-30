"""`docintel doctor`: verify the runtime by actually running things.

Every check reports ``ok`` / ``fail`` / ``skip`` with the evidence it is based on. A
provider being *listed* is not success; a GPU check passes only if an inference ran on the
GPU and its result matched the CPU reference.
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Status = Literal["ok", "fail", "skip", "warn"]

PACKAGES = (
    "pydantic", "pypdfium2", "pillow", "numpy", "onnx", "onnxruntime", "onnxruntime-gpu",
    "torch", "transformers", "safetensors", "psutil", "nvidia-ml-py", "reportlab",
    "opencv-python-headless",
)


@dataclass
class Check:
    name: str
    status: Status
    detail: str
    data: dict[str, Any] = field(default_factory=dict)


def _pkg_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            continue
    return out


def check_python() -> Check:
    return Check(
        "python",
        "ok",
        f"{platform.python_implementation()} {platform.python_version()} on {platform.platform()}",
        {"executable_env": sys.prefix.rsplit("\\", 1)[-1].rsplit("/", 1)[-1],
         "packages": _pkg_versions()},
    )


def check_nvidia() -> Check:
    try:
        import pynvml
    except ImportError:
        smi = shutil.which("nvidia-smi")
        if not smi:
            return Check("nvidia", "skip", "no NVML bindings and no nvidia-smi")
        r = subprocess.run(  # noqa: S603
            [smi, "--query-gpu=name,memory.total,memory.used,driver_version",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=20, check=False
        )
        return Check("nvidia", "ok" if r.returncode == 0 else "fail", r.stdout.strip())
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        name = pynvml.nvmlDeviceGetName(h)
        drv = pynvml.nvmlSystemGetDriverVersion()
        cuda = pynvml.nvmlSystemGetCudaDriverVersion_v2()
        data = {
            "gpu": name if isinstance(name, str) else name.decode(),
            "driver": drv if isinstance(drv, str) else drv.decode(),
            "cuda_driver_api": f"{cuda // 1000}.{(cuda % 1000) // 10}",
            "vram_total_mb": mem.total // 2**20,
            "vram_used_mb": mem.used // 2**20,
            "vram_free_mb": mem.free // 2**20,
        }
        pynvml.nvmlShutdown()
        status: Status = "ok" if data["vram_free_mb"] >= 2048 else "warn"
        return Check("nvidia", status, f"{data['gpu']} free {data['vram_free_mb']} MiB", data)
    except Exception as e:
        return Check("nvidia", "fail", f"NVML error: {e}")


def check_torch() -> Check:
    try:
        import torch
    except ImportError:
        return Check("torch", "skip", "torch not installed in this environment")
    data: dict[str, Any] = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                            "cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        return Check("torch", "fail" if torch.version.cuda else "skip",
                     "CUDA not available to torch", data)
    try:
        dev = torch.device("cuda:0")
        data["device"] = torch.cuda.get_device_name(0)
        data["cudnn"] = torch.backends.cudnn.version()
        a = torch.randn(512, 512, generator=torch.Generator().manual_seed(0))
        b = torch.randn(512, 512, generator=torch.Generator().manual_seed(1))
        ref = a @ b
        t0 = time.perf_counter()
        out = (a.to(dev) @ b.to(dev)).cpu()
        torch.cuda.synchronize()
        data["matmul_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        err = float((out - ref).abs().max())
        data["max_abs_err"] = err
        ok = err < 1e-2
        return Check("torch", "ok" if ok else "fail",
                     f"matmul on {data['device']} {'matches' if ok else 'MISMATCH'} CPU", data)
    except Exception as e:
        return Check("torch", "fail", f"CUDA smoke test failed: {e}", data)


def _tiny_onnx_model() -> bytes:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.arange(16, dtype=np.float32).reshape(4, 4) / 10, "W")
    node_mm = helper.make_node("MatMul", ["X", "W"], ["Y0"])
    node_relu = helper.make_node("Relu", ["Y0"], ["Y"])
    graph = helper.make_graph(
        [node_mm, node_relu], "smoke",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 4])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 4])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return bytes(model.SerializeToString())


def check_onnxruntime(device: str = "cuda") -> Check:
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        return Check("onnxruntime", "skip", "onnxruntime not installed in this environment")
    from document_intelligence.runtime.onnx_session import create_session

    data: dict[str, Any] = {"version": ort.__version__,
                            "available_providers": ort.get_available_providers()}
    try:
        model = _tiny_onnx_model()
    except ImportError:
        return Check("onnxruntime", "skip", "onnx package missing (needed for smoke model)", data)
    x = np.random.default_rng(0).standard_normal((8, 4)).astype(np.float32)
    cpu = create_session(model, "cpu").session.run(None, {"X": x})[0]
    s = create_session(model, "auto", strict=False)
    out = s.session.run(None, {"X": x})[0]
    data["requested"] = device
    data["selected_provider"] = s.runtime.execution_provider
    data["fallback"] = s.runtime.fallback
    data["max_abs_err"] = float(np.abs(out - cpu).max())
    if device == "cuda" and s.runtime.execution_provider != "CUDAExecutionProvider":
        return Check("onnxruntime", "fail",
                     f"CUDA EP requested but session used {s.runtime.execution_provider}", data)
    ok = data["max_abs_err"] < 1e-4
    return Check("onnxruntime", "ok" if ok else "fail",
                 f"inference ran on {s.runtime.execution_provider}", data)


def check_pdfium() -> Check:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return Check("pdfium", "fail", "pypdfium2 missing")
    try:
        doc = pdfium.PdfDocument.new()
        page = doc.new_page(200, 100)
        img = page.render(scale=1).to_pil()
        page.close()
        doc.close()
        return Check("pdfium", "ok", f"rendered blank page {img.size}",
                     {"version": md.version("pypdfium2")})
    except Exception as e:
        return Check("pdfium", "fail", str(e))


def check_tesseract() -> Check:
    exe = shutil.which("tesseract")
    if not exe:
        return Check("tesseract", "skip", "tesseract binary not on PATH (not installed)")
    r = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=20,  # noqa: S603
                       check=False)
    langs = [ln.strip() for ln in r.stdout.splitlines()[1:] if ln.strip()]
    return Check("tesseract", "ok" if r.returncode == 0 else "fail", f"langs: {langs}",
                 {"langs": langs})


def run_doctor(device: str = "cuda") -> list[Check]:
    return [check_python(), check_nvidia(), check_torch(), check_onnxruntime(device),
            check_pdfium(), check_tesseract()]


def as_dicts(checks: list[Check]) -> list[dict[str, Any]]:
    return [asdict(c) for c in checks]
