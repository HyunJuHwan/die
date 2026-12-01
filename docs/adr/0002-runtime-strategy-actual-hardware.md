# ADR-0002: Runtime strategy given actual hardware

- Status: Accepted (Phase 0) · Date: 2026-11-27

## Context

The spec assumes an Apple Silicon M5 with 48 GB. The measured environment is different:

- Windows 11
- i7-14700F
- **32 GB RAM (31.8 GB 사용 가능)** — 2026-11-30 정정: 최초 기록 15.8 GB는 잘못된 값이었다 (`Win32_ComputerSystem.TotalPhysicalMemory` 31.82 GB, DIMM 합계 32 GB 실측)
- **RTX 3050 8 GB**

Research findings that constrain the runtime choice:

- PaddlePaddle v3.4.0 is the last release with Windows support (RESEARCH F1).
- vLLM has no native Windows support (F15).
- onnxruntime-directml is in sustained engineering (F15).

## Decision

1. **ONNX Runtime is the primary inference runtime** for detection and OCR models. It supports CPU and CUDA EP on Windows and Linux, plus CoreML EP on macOS. OpenVINO is the CPU alternative.
2. **PaddlePaddle is not a product runtime dependency.**
   - Paddle models (PP-OCRv5, PP-DocLayout, SLANeXt) run as ONNX, using the official `_onnx` HF repos or converted models.
   - Their Apache-2.0 notices are retained.
3. **VLMs:**
   - On Windows dev, run them through transformers (CUDA) at ≤4B in bf16, or through Q4 quantized variants. Fallback is llama.cpp (MIT).
   - On Linux servers, serve them with vLLM.
   - Models of 27B and up (e.g. Qwen3.5-27B, KETI HAECHI-27B) need a remote GPU, which needs explicit approval because it costs money.
4. **Runtime selection is an adapter concern.** `device="auto"` resolves per adapter, and core code never imports runtimes.
5. **Apple Silicon is a separate runtime adapter** (CoreML EP / MPS / MLX), validated only when such hardware is available.

## Consequences

- With 32 GB of system RAM (corrected 2026-11-30; originally recorded as 16 GB) the binding limit for VLMs is the 8 GB VRAM, not system RAM. The engine still loads only one VLM at a time. Model loading is lazy and `unload()` is mandatory.
- Performance numbers measured on this machine are labelled with its hardware. They are not used as server targets.
