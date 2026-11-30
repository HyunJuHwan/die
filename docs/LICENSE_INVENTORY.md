# License Inventory

이 표는 아래 범위에서 확인한 내용이다.

- **확인일:** 2026-11-27
- **확인 방법:** 공식 LICENSE 파일, PyPI 메타데이터, HF 카드
- **판정 기준:** LICENSE_POLICY.md

모델 리비전 해시와 LICENSE 원문 사본은 Phase 1에서 모델을 처음 사용할 때 `licenses/<name>/`에 보관한다. 지금은 **아무것도 다운로드하지 않은 상태**다.

## A. 현재 설치된 의존성 (실측: `uv sync` 결과 기준)

| 패키지 | 용도 | 라이선스 | 범위 | 판정 |
|---|---|---|---|---|
| pydantic 2.x | UDR | MIT | runtime | ALLOW |
| pydantic-core | pydantic 네이티브 | MIT | runtime | ALLOW |
| annotated-types, typing-extensions, typing-inspection | pydantic 전이 의존성 | MIT / PSF-2.0 / MIT | runtime | ALLOW |
| pytest 9.2.0 (+ pluggy, iniconfig, Pygments, colorama, packaging) | 테스트 | MIT / MIT / MIT / BSD-2 / BSD / Apache-2.0 OR BSD-2 | dev | ALLOW |
| ruff 0.17.6 | 린트 | MIT | dev | ALLOW |
| mypy 2.4.1 (+ mypy_extensions, librt, ast_serialize) | 타입 검사 | MIT | dev | ALLOW |
| pathspec 1.1.1 (mypy 전이) | – | MPL-2.0 | dev only, 미배포 | COND (dev 전용이므로 문제 없음) |
| hatchling | 빌드 | MIT | build | ALLOW |
| uv 0.13.10 | 패키지 관리 | MIT OR Apache-2.0 | tool | ALLOW |

> `scripts/license_audit.py`가 설치된 배포판의 메타데이터를 스캔한다. 결과는 DEVELOPMENT.md와 Phase 0 보고서에 있다.

## B. Phase 1 도입 예정 라이브러리

| 패키지 | 라이선스 | 판정 | 의무 / 비고 |
|---|---|---|---|
| pypdfium2 | BSD-3 / Apache-2.0 (+ PDFium BSD-3 / Apache-2.0) | ALLOW | 제3자 고지문을 포함해야 함 |
| pypdf | BSD-3 | ALLOW | |
| pdfplumber, pdfminer.six | MIT | ALLOW | |
| Pillow | MIT-CMU (HPND) | ALLOW | |
| opencv-python-headless | Apache-2.0 (FFmpeg LGPL-2.1 번들) | COND | headless 버전만 사용, LGPL DLL은 교체 가능하게 유지, LICENSE-3RD-PARTY 동봉 |
| numpy | BSD-3 | ALLOW | |
| onnxruntime / onnxruntime-gpu | MIT | ALLOW | |
| openvino | Apache-2.0 | ALLOW | |
| torch | BSD-3 (+ 번들 컴포넌트) | ALLOW | |
| transformers, safetensors | Apache-2.0 | ALLOW | |
| rapidfuzz | MIT | ALLOW | TEDS 재구현에 사용 |
| apted | MIT | ALLOW | TEDS 트리 편집 거리 |
| faster-coco-eval | Apache-2.0 | ALLOW | mAP |
| pycocotools | BSD | ALLOW | 대안 |
| jiwer | Apache-2.0 | ALLOW (선택) | 자체 CER/WER 검증용 |
| mlflow | Apache-2.0 | ALLOW | 실험 추적 |
| optuna | MIT | ALLOW | |
| pikepdf | MPL-2.0 (+ qpdf Apache-2.0) | COND | 소스를 수정하지 않는 경우에만 사용 |
| TensorRT | NVIDIA SLA | COND | 런타임 바이너리만 앱에 포함해 재배포 가능 (Phase 4) |
| llama.cpp | MIT | ALLOW | Windows 로컬 VLM 대안 |
| vLLM | Apache-2.0 | ALLOW (Linux만) | |

## C. 제외 라이브러리

| 패키지 | 사유 |
|---|---|
| PyMuPDF / MuPDF | AGPL-3.0 (상용 라이선스는 유료) |
| pdf2image + Poppler | Poppler GPL |
| Ghostscript | AGPL |
| ultralytics 및 의존 모델 (DocLayout-YOLO, YOLOv8/11/26 파인튜닝 모델) | AGPL-3.0 |
| `distance` (PyPI) | GPL. PubTabNet TEDS 원본 코드가 이를 import함 |
| rfdetr[plus] | PML 1.0 |

## D. 모델

판정의 상세 근거는 MODEL_COMPARISON.md에 있다. 아래 표는 현재 후보와 판정만 정리한 것이다.

| 모델 | 코드 | 가중치 | Base | 판정 | 의무 |
|---|---|---|---|---|---|
| PP-OCRv5 det / `korean_PP-OCRv5_mobile_rec` | Apache-2.0 | Apache-2.0 | – | ALLOW | Apache NOTICE |
| PP-DocLayout (L / plus-L / V3), SLANeXt, PP-FormulaNet | Apache-2.0 | Apache-2.0 | – | ALLOW | 〃 |
| PaddleOCR-VL 0.9B (1.0 / 1.5 / 1.6) | Apache-2.0 | Apache-2.0 | ERNIE-4.5-0.3B (Apache-2.0) | ALLOW | 비전 인코더 라이선스는 확인 불가 |
| Docling heron / egret, TableFormer | MIT | Apache-2.0 / CDLA-P-2.0 | – | ALLOW | 학습 데이터셋 라이선스는 확인 불가 |
| Tesseract + `kor` | Apache-2.0 | Apache-2.0 | – | ALLOW | |
| RT-DETRv2, D-FINE, DEIM v1, RF-DETR (N–L) | Apache-2.0 | Apache-2.0 | – | ALLOW | Objects365 사전학습 가중치의 데이터 조건은 법무 확인 필요 |
| Qwen3.5 (전 크기), Qwen3-VL (전 크기), Qwen2.5-VL-7B / 32B | Apache-2.0 | Apache-2.0 | – | ALLOW | |
| Gemma 4 | Apache-2.0 | Apache-2.0 | – | ALLOW | |
| KETI Qwen3.5-KETI-HAECHI-27B | Apache-2.0 | Apache-2.0 | Qwen3.5-27B | COND | 학습 데이터 출처를 KETI에 확인해야 함 |
| KETI Qwen3.5-2B-CorpusClassifier | Apache-2.0 | CC BY 4.0 (KETI 구성요소) | Qwen3.5-2B | COND | 출처 표기, `trust_remote_code` 리뷰 |
| MinerU (Pro-2605 가중치) | MinerU OSL | Apache-2.0 | – | COND / BENCH | 사용 사실 표기, MAU·매출 상한 |
| Marker / Surya | Apache-2.0 | OpenRAIL-M (수정판) | – | BENCH | |
| MultimediaTechLab YOLO, YOLOv9-E2E, dots.ocr, HyperCLOVA X SEED, Kanana | – | – | – | REVIEW | |
| DEIMv2, DocLayout-YOLO, Qwen2.5-VL-3B, Nanonets-OCR2, Chandra, HunyuanOCR, EXAONE 4.5, LayoutLMv3, Upstage TFLOP | – | – | – | EXCL | |

## E. 데이터셋

| 데이터셋 | Annotation 라이선스 | 원본 문서·이미지 | 내부 평가 | 상용 학습 | 판정 |
|---|---|---|---|---|---|
| DocLayNet (v1.2 포함) | CDLA-Permissive-1.0 | 동일 | ✓ | ✓ | ALLOW |
| PubTables-1M | CDLA-Permissive-2.0 | PMC OA | ✓ | ✓ | ALLOW (PMC 출처 표기) |
| PubTabNet | CDLA-Permissive-1.0 | PMC OA (IBM은 이미지 저작권 미보유) | ✓ | ✓ (annotation 기준) | COND |
| PubLayNet | CDLA-Permissive-1.0 | PMC OA | ✓ | ✓ | COND |
| CORD | CC BY 4.0 | 동일 | ✓ | ✓ | COND (출처 표기) |
| **KDoc-OCRBench-V2** | CC BY 4.0 | 공공누리 1유형 또는 제한 없음 | ✓ | (평가셋이므로 학습에 쓰지 않음) | COND (출처 표기) |
| olmOCR-bench | ODC-BY-1.0 | 혼합 | ✓ | – | COND |
| OmniDocBench | 연구 전용, 비상용 | 불명확 | 법무 판단 필요 | ✗ | REVIEW |
| MORE | 연구 및 벤치마크 전용 | 불명확 | 법무 판단 필요 | ✗ | REVIEW |
| FinTabNet | 확인 불가 | – | ? | ? | REVIEW |
| SciTSR, DocBank | 불명확 / 재배포 금지 | – | 법무 판단 필요 | ✗ | REVIEW |
| SROIE, DocVQA | 확인 불가 (사이트 TLS 오류) | – | ? | ? | REVIEW |
| FUNSD | 비상용 | – | ✗ | ✗ | EXCL |
| XFUND | CC BY-NC-SA 4.0 (한국어 없음) | – | ✗ | ✗ | EXCL |
| M6Doc | CC BY-NC-ND 4.0 | – | ✗ | ✗ | EXCL |
| ReadingBank | 연구 전용 | – | ✗ | ✗ | EXCL |
| D4LA | 공식 라이선스 미확인 | RVL-CDIP | ✗ | ✗ | EXCL (근거 없음) |
| AI Hub (공공행정문서 OCR 등) | AI Hub 이용정책 | – | 내국인 신청 필요 | 별도 협의 | REVIEW (사업 판단) |
| synthdog-ko | 확인 불가 | – | – | – | REVIEW (생성 코드는 MIT, 폰트·코퍼스 감사 필요) |

## F. 평가 지표 코드

| 구현 | 라이선스 | 판정 |
|---|---|---|
| 자체 CER / WER / EM (`evaluation/metrics/text.py`) | Proprietary | ✓ |
| PubTabNet TEDS 원본 | Apache-2.0이지만 GPL `distance`를 import | 그대로는 EXCL. apted와 rapidfuzz로 재구현 |
| GriTS (microsoft/table-transformer) | MIT (리포 아카이브됨) | ALLOW (vendoring, 저작권 고지 유지) |
| OmniDocBench 평가 코드 | Apache-2.0 | ALLOW (의존성은 별도 확인 필요) |

## G. 2026-11-30 갱신

### G.1 추가 의존성

`docintel license audit` 실측 결과: core 25개, ML 63개 배포판, 플래그 0건.

| 패키지 | 라이선스 | 범위 | 판정 | 비고 |
|---|---|---|---|---|
| pypdfium2 5.15.2 | BSD-3 / Apache-2.0 (PDFium 포함) | **core runtime** | ALLOW | 제3자 고지 필요 |
| Pillow 13.0.0 | MIT-CMU | **core runtime** | ALLOW | |
| reportlab 5.1.2 | BSD | dev / `synth` extra | ALLOW | 합성 문서 생성기 전용 |
| apted 1.0.3 | MIT | dev 전용 | ALLOW | TEDS parity 테스트 전용, 배포하지 않음 |
| pycocotools 2.0.11 | BSD | dev 전용 | ALLOW | mAP parity 테스트 전용, 배포하지 않음 |
| numpy 2.5.5 | BSD-3 | dev / `vision` extra | ALLOW | |
| onnx 1.23.2 | Apache-2.0 | `onnx-*` extra | ALLOW | |
| onnxruntime-gpu 1.32.0 | MIT | `onnx-gpu` extra | ALLOW | |
| torch 2.15.0+cu132 | BSD-3 외 번들 컴포넌트 (Apache, MIT, BSL, Zlib 등) | `torch` extra | **COND** | **Windows CUDA wheel은 NVIDIA CUDA/cuDNN 런타임 DLL을 내장한다.** NVIDIA 라이선스를 따르며, 재배포는 Phase 5 패키징 검토 대상이다. 패키지 메타데이터에는 NVIDIA 항목이 나타나지 않는다 |
| transformers 5.24.1, safetensors 0.8.0, tokenizers | Apache-2.0 | `torch` extra | ALLOW | |
| opencv-python-headless 5.1.0.95 | Apache-2.0 (+ FFmpeg LGPL 번들) | `vision` extra | COND | 기존 판정 유지 |
| psutil, nvidia-ml-py | BSD-3 | `perf` extra | ALLOW | |

### G.2 비모델 자산

자산 목록은 `configs/assets.lock.json`에 있다.

| 자산 | 라이선스 | 근거 | 사용 |
|---|---|---|---|
| NanumGothic Regular/Bold (google/fonts @1c96438) | SIL OFL 1.1 | OFL.txt 원문을 함께 보관. "NanumGothic"은 예약 폰트명이다 | 합성 문서 렌더링 전용. 제품에 포함하지 않으며 폰트를 수정하지 않음 |

### G.3 모델 레코드

모델별 증거, 리비전, 용량은 `configs/models/*.toml`(ADR-0008)이 원본이다. 이 문서 §D의 판정은 MODEL_COMPARISON §6의 재검토 결과로 갱신됐다.

### G.4 데이터셋 manifest

각 데이터셋의 manifest는 `evaluation/datasets/<name>/manifest.json`에 있다. `smoke`는 생성 데이터(internal)다. `kdoc_ocrbench_v2`(COND), `doclaynet_v12_test`(ALLOW), `pubtabnet_val`(REVIEW, 소스 미정)은 메타데이터만 등록했고 아직 다운로드하지 않았다.
