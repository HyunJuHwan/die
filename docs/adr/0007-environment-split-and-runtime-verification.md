# ADR-0007: Separate core/ML environments; verify runtimes by execution

- Status: Accepted
- Date: 2026-11-30
- Supersedes: the "develop on 3.13" part of ADR-0001

## Context

The Phase 0 review asked us not to assume Python 3.13 is the right choice for this environment, and to verify GPU support by running real inference rather than reading configuration.

What we measured:

- A metadata-only resolve (`uv pip compile` targeting x86_64-pc-windows-msvc) gives identical versions for Python 3.12 and 3.13: torch 2.15.0+cu132, onnxruntime-gpu 1.32.0, transformers 5.24.1, pypdfium2 5.15.2, opencv-python-headless 5.1.0.95.
- The PaddleOCR README and the PaddleX GPU wheel docs only promise Python 3.8–3.12.
- The NVIDIA driver is 610.88 (CUDA UMD 13.3). The display already occupies about 2.8 GB of the 8 GB of VRAM, leaving **about 5.3 GB free**.

## Decision

- **Core environment** `.venv`:
  - Python 3.13 (the system interpreter, left unmodified).
  - Contents: pydantic, pypdfium2, pillow, plus dev tools.
  - Runs unit tests, lint and type checks. No ML runtime is installed.
- **ML environment** `.venv-ml`:
  - Python 3.12, a uv-managed interpreter that is separate from the system Python.
  - Created with `UV_PROJECT_ENVIRONMENT=.venv-ml uv sync --python 3.12 --extra ml`.
  - Both environments use the same `uv.lock`.
  - We chose 3.12 for the widest compatibility with the Paddle-family runtimes.
- **torch** comes from the `pytorch-cu132` index (an explicit uv index).
- **GPU verification:** `docintel doctor` runs real smoke inferences and compares the results against a CPU reference.
  - It records the execution provider that was **actually selected**: `session.get_providers()[0]`.
  - If CUDA was requested and the session fell back to CPU, the check fails, and `RuntimeInfo.fallback=True` is recorded in the trace.
- **Model loading:** at most one model is loaded at a time by default (`ModelSlot(max_loaded=1)`). Loading another model unloads the least-recently-used one.

## Measured results (2026-11-30, `.venv-ml`)

| Check | Result |
|---|---|
| torch 2.15.0+cu132 | CUDA available. A 512×512 matmul on the RTX 3050 matches CPU (max abs err 4.6e-5). cuDNN 9.26 |
| onnxruntime-gpu 1.32.0 | A tiny MatMul+Relu graph ran on **CUDAExecutionProvider** with no fallback and max abs err 0.0 |
| ORT without torch imported | Still ran on CUDAExecutionProvider; `preload_dlls()` found the CUDA DLLs shipped with pip packages |
| pypdfium2 5.15.2 | Render smoke test OK |
| Tesseract | Not installed. Installing it is a system-level step and needs approval |

## Consequences

- Peak VRAM must be measured per model, because a parameter count does not give it. The usable budget on this machine is about 5 GB, not 8 GB.
- Any test that needs the ML environment carries the `gpu` or `model` marker and is excluded from the default unit run.
- The NVIDIA CUDA/cuDNN DLLs bundled inside the torch wheel fall under NVIDIA license terms. Redistributing them requires a review at packaging time (Phase 5).
