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
| 2026-11-30 | PP-OCRv5 mobile det + korean rec + en rec ONNX/yml; tessdata_best kor+eng (SHA-256 in `configs/models.lock.json`) | 54 MB | `models/` | DocOCR v0.1, Tesseract B1 |
| 2026-11-30 | `.venv-ref` (paddlepaddle 3.3.1 CPU, paddleocr 3.7.0, paddlex 3.7.2, pyarrow 외 73 배포판) | 0.72 GB | `.venv-ref/` | 공식 PaddleOCR CPU 참조, parity, DocLayNet parquet 추출 |
| 2026-11-30 | PaddleX 공식 모델 (PP-OCRv5_mobile_det, korean/en_PP-OCRv5_mobile_rec, Paddle 형식) | 19 MB | `data/third_party/paddlex_cache/` | 공식 참조 실행 |
| 2026-11-30 | DocLayNet v1.2 test shard 4 (parquet) | 266 MB | `data/datasets/doclaynet_v12_test/` | 영어 실문서 평가 40페이지 |
| 2026-11-30 | KDoc-OCRBench-V2 메타데이터 + PDF 48개 | 17 MB | `data/datasets/kdoc_ocrbench_v2/` | 한국어 실문서 평가 |
| 2026-11-30 | paddlepaddle-gpu 3.3.1 cu126 휠 (보관본) | ~~0.58 GB~~ → **2026-12-01 삭제** | ~~`data/third_party/wheels/`~~ | `.venv-ref-gpu` 설치 원본. 설치가 끝나 실행에 필요 없다(설치 메타데이터 `direct_url.json`만 경로를 기록함). 다시 받을 출처: `https://paddle-whl.bj.bcebos.com/stable/cu126/paddlepaddle-gpu/paddlepaddle_gpu-3.3.1-cp312-cp312-win_amd64.whl`, 579,382,604 bytes, sha256 `ad733bfe59cf5978de2b338b6f29a7b3855bfb34d92b65fcb2d88c77aa312cbf` |
| 2026-11-30 | `.venv-ref-gpu` (paddlepaddle-gpu 3.3.1 + nvidia CUDA 12.6/cuDNN 9.5 pip 런타임 2.3 GB 포함) | **3.7 GB** | `.venv-ref-gpu/` | 공식 PaddleOCR GPU 참조 (주인 승인 Item #11) |
| 2026-11-30 | `.venv-rapid` (rapidocr 3.10.0 + onnxruntime 1.32.0 CPU) | 0.28 GB | `.venv-rapid/` | RapidOCR 같은 조건 비교 (Item #11) |
| 2026-11-30 | RapidOCRLite 저장소 shallow clone (읽기 전용) | < 0.05 GB | `data/third_party/research/` | 조사 |
| 2026-12-01 | KDoc-OCRBench-V2 v0.2 pool PDF 178개 (D1 승인, 원본 그룹이 기존 48장과 겹치지 않음, 그룹당 1페이지). `scripts/fetch_kdoc_subset.py --pool v02`, 2026-12-01T04:24–04:28Z | **52.5 MB** (52,467,364 bytes) | `data/datasets/kdoc_ocrbench_v2/pdfs/` | v0.2 Tuning·Calibration·Validation·Final Blind Test (해시: `evaluation/profiles/kdoc_pool_v02.json`) |
| 2026-12-01 | DocLayNet shard 4의 다른 영어 페이지 81개 추출 | 0 (다운로드 없음, 이미 받은 shard) | `data/datasets/ocr_eval/doclaynet_en_v02_raw/` | v0.2 Tuning·Validation·Blind |
| | **Total** | **≈ 8.85 GB** (2026-12-01 v0.2 KDoc 추가분 52.5 MB 포함) | | 승인 예산 10 GB. **남은 여유 약 1.15 GB** (D3: TensorRT·Paddle 다른 버전·venv 재구축 금지) |
| | (이전 합계) | ≈ 8.8 GB (2026-12-01 휠 보관본 0.58 GB 삭제 후. 이전 9.4 GB) | | 승인 예산 10 GB. 남은 여유는 약 1.2 GB다. 그보다 큰 추가 설치(예: Paddle 다른 버전 약 0.7 GB와 RapidOCR GPU 약 2.3 GB를 함께)는 별도 승인이 필요하다 |

### 2026-12-01 캐시 정리 (주인 승인 Item #11)

| 항목 | 정리 전 | 정리 후 | 비고 |
|---|---|---|---|
| uv 캐시 (`%LOCALAPPDATA%\uv\cache`) | 8.29 GB (8,293,813,965 bytes) | 8.29 GB (8,293,792,146 bytes) | `uv cache prune`은 쓰이지 않는 항목 27개(21.3 KiB)만 지웠다. 나머지는 uv가 사용 중인 캐시로 판단했다. 더 줄이려면 `uv cache clean`이 필요하지만(캐시 전체 삭제, 다음 설치 때 다시 받음) 승인 범위 밖이라 실행하지 않았다. 이 캐시는 설치본과 중복되는 로컬 사본이므로 위 다운로드 합계에 따로 더하지 않는다 |
| `data/third_party/wheels/` | paddlepaddle_gpu-3.3.1 cu126 휠 1개, 579,382,604 bytes | 삭제 (폴더 포함) | 출처 URL과 sha256은 위 표와 LICENSE_INVENTORY §H.5에 있다. 삭제 후에도 `.venv-ref-gpu`에서 `import paddle`이 정상이다(3.3.1, CUDA 빌드) |
| 그 밖 (`models/`, `data/` 데이터셋, `evaluation/reports/raw/`, 가상환경) | – | 유지 | 지우지 않음 |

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
