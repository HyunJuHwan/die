# Download Ledger

- **Approved initial budget: 10 GB.** If a download would push the total past it, request separate approval first.
- Sizes below are measured on disk (installed size), not network transfer.
- The torch CUDA wheel is compressed, so the actual transfer was smaller than the installed size.

## Downloaded

| Date | Item | Size | Location | Why |
|---|---|---|---|---|
| 2026-11-30 | ML environment `.venv-ml` (torch 2.15.0+cu132, onnxruntime-gpu 1.32.0, transformers 5.24.1, onnx, opencv-headless, numpy, reportlab, psutil, nvidia-ml-py and their transitive dependencies) | **3.6 GB** | `.venv-ml/` (git-ignored) | Runtime verification (ADR-0007); VLM and ONNX adapters |
| 2026-11-30 | Python 3.12 (uv-managed interpreter) | ~0.1 GB | uv cache | ML environment (the system Python is left untouched) |
| 2026-11-30 | NanumGothic Regular + Bold + OFL.txt (pinned commit, SHA-256 verified) | 4.1 MB | `data/assets/fonts/` | Fonts for the synthetic test documents |
| 2026-11-30 | Core env dev dependencies (pycocotools, apted, numpy, reportlab) | ~0.1 GB | `.venv/` | Metric parity tests, fixtures |
| | **Total** | **≈ 3.8 GB** | | |

## Planned next (Milestone 4–5, within budget)

| Item | Bytes | Status |
|---|---|---|
| PP-OCRv5 mobile det + korean rec + en rec (ONNX + yml) | 26,194,634 | approved category (OCR ONNX) |
| PP-OCRv6 small rec (ONNX) | 21,309,957 | approved category |
| Docling heron ONNX | 171,221,794 | approved category (layout ONNX) |
| PP-DocLayoutV3 ONNX | 130,503,531 | approved category |
| PaddleOCR-VL v1 (safetensors, bf16) | 1,930,430,918 | approved |
| tessdata_best kor + eng | 27,928,729 | data is approved; **the Tesseract binary is a system install and needs approval** |
| KDoc-OCRBench-V2 (tests + licenses + PDF subset) | ≤ 100 MB (subset) / 280,666,190 (full) | approved after the license check (done, see manifest) |
| DocLayNet v1.2 test shard 4 | 266,503,202 | approved after the license check (done) |
| **Planned subtotal** | **≈ 2.6 GB** | Running total after these downloads would be about **6.4 GB** |

## Needs separate approval (would exceed the budget, or not in the approved scope)

| Item | Bytes | Reason |
|---|---|---|
| Qwen3-VL-2B-Instruct | 4,266,640,306 | Would bring the total to about 10.7 GB, which is over budget |
| Qwen3.5-2B | 4,571,209,639 | Same |
| PubTabNet official tarball | 11,244,059,914 | Over budget. The smaller alternative (apoidea parquet, 230 MB) has unclear provenance |
| Tesseract Windows installer (UB Mannheim) | 26,573,224 | System-level install |
