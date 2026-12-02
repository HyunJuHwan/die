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

## H. 2026-11-30 갱신 — DocOCR v0.1

### H.1 모델 파일 (다운로드 완료, `configs/models.lock.json`에 SHA-256 기록, `models/`는 git 제외)

| 모델 | 리비전 | 파일 SHA-256 (앞 12자) | 코드 / 가중치 | 사용 범위 | 판정 |
|---|---|---|---|---|---|
| PaddlePaddle/PP-OCRv5_mobile_det_onnx | e6f4fa85 | onnx `a431985659dc`, yml `98069072e1b6` | Apache-2.0 / Apache-2.0 (카드 메타데이터) | DocOCR 검출 | ALLOW, product 게이트는 A1 결정 전까지 `partial`로 차단 |
| PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx | 5c6f574b | onnx `92f0b7785e64`, yml `f757fa1c40e9` | 동일 | DocOCR 인식 (ko+en) | 동일 |
| PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx | 3fafbc3b | onnx `b5f833dfc5d0`, yml `27e91d0582f4` | 동일 | DocOCR 인식 (en) | 동일 |
| tesseract-ocr/tessdata_best kor, eng | e12c65a9 | lock 참조 | Apache-2.0 | Baseline B1 | ALLOW |
| PaddlePaddle/PP-OCRv5_mobile_det, korean_PP-OCRv5_mobile_rec, en_PP-OCRv5_mobile_rec (Paddle Inference 형식, HF) | det `0d63e78e` (HF 캐시 메타데이터) | `inference.yml`은 ONNX 배포본과 바이트 단위로 같음 (det `98069072e1b6`, ko rec `f757fa1c40e9`) | Apache-2.0 | **공식 참조 실행 전용** (`.venv-ref`, `data/third_party/paddlex_cache`) | ALLOW (benchmark) |

ONNX 가중치는 Paddle 가중치를 공식 배포자(PaddlePaddle HF 조직)가 변환한 것이다. 변환해도 원본 Apache-2.0 고지 의무는 그대로 남는다(LICENSE_POLICY §3).

**v0.2 Stage C 파생 모델 (2026-12-02, EXP-007/008)**

- 위 ONNX 원본(FP32)을 로컬에서 그래프만 바꾼 파생 파일이다. 새 다운로드는 없다.
- `models/derived/`(git 제외)에 둔다. 파일마다 JSON 기록(원본·출력 SHA-256, 도구 버전, 변환 설정)을 남긴다.
- 원본 파일은 바꾸지 않고, 로드할 때 해시를 검증한다.
- 라이선스와 고지는 원본을 그대로 따른다(Apache-2.0, PaddlePaddle attribution).
- 변환 도구: `onnx` 1.23.2, `onnxruntime` 1.32.0의 `transformers.float16`·`quantization`. 둘 다 이미 설치돼 있고 MIT/Apache-2.0이다(license audit 대상).

| 파생 모델 | 원본 | 내용 | 사용 범위 | 판정 |
|---|---|---|---|---|
| `inference.reduced.v1.<src12>.onnx` (rec) | korean rec onnx `92f0b7785e64` | 출력 축소(ArgMax / ReduceMax / Slice / Cast / ReduceSum 노드 추가, softmax 출력 제거) | greedy 전용 빠른 경로(EXP-007 C) | ALLOW(원본과 같음) |
| FP16 / INT8 파생본(EXP-008) | det·rec 원본 | 정밀도 변환(설정은 기록 JSON) | 실험(EXP-008) | ALLOW(원본과 같음) |

### H.2 소프트웨어

| 항목 | 라이선스 | 범위 | 판정 | 비고 |
|---|---|---|---|---|
| PyYAML 6.x | MIT | `vision` extra (ML env) | ALLOW | `inference.yml` 파싱. `safe_load`만 사용 |
| Tesseract 5.4.0.20240606 (UB Mannheim Windows 빌드, 주인이 winget으로 설치) | Apache-2.0 (tesseract, leptonica BSD-2) | **시스템 설치, benchmark 전용** | COND (benchmark) | CLI subprocess로만 호출한다. 링크하지도, 재배포하지도 않는다. 설치본에 번들된 DLL 중 **LGPL**: cairo(LGPL-2.1/MPL-1.1), pango, glib/gio/gobject, fribidi, libthai, libdatrie, libintl, libiconv(LGPL). 그 밖에 harfbuzz(MIT), ICU 75(Unicode), OpenSSL 3 libcrypto(Apache-2.0), libarchive(BSD-2), libpng/zlib/libjpeg-turbo/libtiff/libwebp/openjpeg(허용형) 등. 파일 목록은 `C:\Program Files\Tesseract-OCR`에서 2026-11-30에 확인했다. 제품에 Tesseract를 넣으려면 별도 검토가 필요하다 |
| `.venv-ref` (Python 3.12, **benchmark 전용**, git 제외, 제품 미포함): paddlepaddle 3.3.1, paddleocr 3.7.0, paddlex 3.7.2, opencv-contrib-python 4.10, pyclipper 1.4.0, shapely 2.2.0, pyarrow 26.0.1, modelscope, aistudio-sdk 외 73개 배포판 | 대부분 Apache-2.0 / MIT / BSD (`license_audit` 실측: 73개 중 플래그 2, unknown 0) | 공식 참조 실행, parity, DocLayNet parquet 추출 | COND (benchmark) | **플래그 2건: python-bidi 0.6.12 (LGPL, paddlex 전이 의존성), crc32c 2.9 (LGPLv2+, 전이 의존성).** 격리된 venv 안에서만 쓰고 product 패키지는 import하지 않는다(architecture test의 `benchmarks` 금지 규칙). 재배포하지 않는다 |

### H.3 데이터셋 사용 기록

| 데이터셋 | 사용분 | 라이선스·의무 | 용도 |
|---|---|---|---|
| KDoc-OCRBench-V2 @e94ba5be | PDF 48개 (카테고리별 12개, 결정적 선택. 37개는 "이용허락범위 제한없음", 11개는 공공누리 1유형), `text_present` 274건 | annotation CC BY 4.0 © ONTHEIT. 공공누리 1유형 문서는 출처를 표시해야 한다(`data/datasets/kdoc_ocrbench_v2/subset.json`의 attribution) | 평가 전용. 학습과 튜닝에 쓰지 않는다 |
| DocLayNet v1.2 test shard 4 @0daf9310 | 영어 40페이지 (manuals 15, patents_euv_sensitivity 15, patents_ep 10) | CDLA-Permissive-1.0, © IBM | 평가 전용 |
| smoke (docintel-synth/0.1) | 24문서 | 자체 생성, NanumGothic OFL | 기능 검증 |

### H.4 참조한 알고리즘과 코드 (복사한 코드 없음)

| 참조 | 출처 | 라이선스 | 사용 방식 |
|---|---|---|---|
| DBNet 후처리 사양 (임계값, fast score, unclip 거리, minAreaRect 재적합) | Liao et al. AAAI 2020. PaddleX `text_detection/processors.py` | 논문 / Apache-2.0 | 동작 사양을 읽고 재구현했다. 정수화는 의도적으로 재현하지 않았다(TEXT_DETECTION §6.1) |
| 검출 입력 크기 규칙, 인식 리사이즈·패딩 (max width 3200) | PaddleX `DetResizeForTest`, `OCRReisizeNormImg` | Apache-2.0 | 사양을 재구현했다. 차이점은 TEXT_RECOGNITION §5에 적었다 |
| CTC greedy와 confidence 정의 | Graves et al. 2006. PaddleX `CTCLabelDecode` | 논문 / Apache-2.0 | 재구현했다. parity 48/48 |
| CTC prefix beam search | Hannun et al. 2014 (arXiv:1408.2873) | 논문 | 재구현 |
| convex hull, 회전 캘리퍼스, Sutherland–Hodgman, DLT homography | Andrew 1979, Freeman & Shapira 1975, Sutherland & Hodgman 1974, Hartley & Zisserman | 교과서 알고리즘 | 직접 구현 |
| 근사 부분문자열 매칭 | Sellers 1980, Myers 1999 (bit-parallel) | 논문 | 직접 구현. olmOCR-bench의 rapidfuzz `partial_ratio`와 정의가 다르다(BASELINE §2) |

### H.5 공식 PaddleOCR GPU 참조 환경 `.venv-ref-gpu` (2026-11-30, 주인 승인 Item #11)

| 항목 | 버전·출처 | 라이선스 | 범위 | 판정 |
|---|---|---|---|---|
| paddlepaddle-gpu | 3.3.1, cu126, cp312 win_amd64. 출처: `https://paddle-whl.bj.bcebos.com/stable/cu126/paddlepaddle-gpu/` (Paddle 공식 인덱스). 579,382,604 bytes, sha256 `ad733bfe59cf5978de2b338b6f29a7b3855bfb34d92b65fcb2d88c77aa312cbf` | Apache-2.0 | benchmark 전용 | COND (benchmark) |
| paddleocr / paddlex | 3.7.0 / 3.7.2 (CPU 참조 환경과 같은 버전) | Apache-2.0 | 〃 | 〃 |
| nvidia-cuda-runtime-cu12 12.6.77, nvidia-cudnn-cu12 9.5.1.17, nvidia-cublas-cu12 12.6.4.1, nvidia-cufft-cu12 11.3.0.4, nvidia-curand-cu12 10.3.7.77, nvidia-cusolver-cu12 11.7.1.2, nvidia-cusparse-cu12 12.5.4.2, nvidia-nvjitlink-cu12 12.9.86 (PyPI, paddlepaddle-gpu의 고정 의존성) | 메타데이터: "NVIDIA Proprietary Software" (CUDA/cuDNN EULA) | 〃. **재배포 안 함** | COND (benchmark). 제품에 포함하려면 NVIDIA SLA 재배포 조건을 검토해야 한다 (torch cu132와 같은 범주, §G.1) |

- 시스템 CUDA Toolkit, cuDNN, 드라이버, 전역 환경 변수는 바꾸지 않았다. CUDA 런타임은 venv 안의 pip 패키지에서 로드된다.

### H.6 RapidOCR 비교 환경 `.venv-rapid`와 조사 대상 (2026-11-30, Item #11)

| 항목 | 버전 | 라이선스 | 범위 | 판정 |
|---|---|---|---|---|
| rapidocr | 3.10.0 (PyPI. 메타데이터에 라이선스 필드가 없다. GitHub `RapidAI/RapidOCR` LICENSE는 Apache-2.0) | Apache-2.0 | benchmark 전용, 같은 가중치 비교 | COND (benchmark) |
| onnxruntime (CPU) | 1.32.0 | MIT | 〃 | ALLOW |
| 기타 의존성 | pyclipper(MIT), shapely(BSD-3), omegaconf(BSD), opencv-python-headless(Apache-2.0), certifi(MPL-2.0), tqdm(MPL-2.0/MIT) 외 | 허용형 | 〃 | ALLOW / COND (MPL은 수정하지 않고 사용) |
| RapidOCRLite @9c876900 (읽기 전용 clone, `data/third_party/research/`) | – | 코드 Apache-2.0. **lite 가중치(Indra OCR)는 수정 OpenRAIL-M: 사용 제한(매출·투자 2천만 달러 초과 기업 제한, 경쟁 금지)이 있다** | 조사만. 코드 복사 없음 | 가중치는 EXCL (제품 불가) |
| Topdu/OpenOCR | – | Apache-2.0 (코드). 가중치와 데이터는 모델별로 따로 확인해야 한다 | 조사만 | 미사용 |
| docling, docling-core, docling-graph, docling-pipelines | – | MIT (코드) | 조사만 (docling heron은 기존 M4 계획) | 미사용 |
| PyMuPDF, pymupdf4llm | – | **AGPL-3.0** (GitHub API, 2026-11-30) | 조사만 | **EXCL (기존 제외 목록 유지)** |
| microsoft/Recognizers-Text | – | MIT | 조사만 (DocSemantic 참고) | 미사용 |
| ePapyrus TextSense | 상용 | 상용 | 공개 웹페이지 정보만 인용 | 해당 없음 |
- 실측 경고: Paddle이 "compiled with CUDNN 9.9, runtime 9.5"라고 경고한다. 휠이 cuDNN 9.5.1.17로 고정되어 있어 그대로 두었다. 정확도 영향은 OCR_BASELINE_REPORT §3에서 CPU 결과와 비교해 확인했다.

### H.7 2026-12-01 갱신 — DocOCR v0.2 데이터 용도 변경 (주인 결정 D1)

| 데이터셋 | 사용분 | 라이선스·의무 | 용도 (변경 후) | 하지 않는 것 |
|---|---|---|---|---|
| KDoc-OCRBench-V2 @e94ba5be — 기존 48장 | 변경 없음 | H.3과 같음 | **Legacy Regression** (v0.1 ↔ v0.2 비교·회귀 평가). 튜닝하지 않는다 | – |
| KDoc-OCRBench-V2 @e94ba5be — v0.2 pool 178장 (52.5 MB, verified `text_present` 1,496건, "이용허락범위 제한없음" 145 + 공공누리 1유형 33) | 원본 그룹(`source_url`)이 기존 48장과 겹치지 않는 그룹당 1페이지 (`pool_v02.json`) | annotation CC BY 4.0 © ONTHEIT. 공공누리 1유형 33개는 출처 표시 의무(문구는 git 제외 `data/.../pool_v02.json`의 attribution) | **OCR 파이프라인 파라미터 튜닝 + 평가** (Tuning / Validation / Final Blind Test 역할, `evaluation/profiles/splits_v02.json`) | 모델 학습·파인튜닝, 데이터 재배포, 원본 외부 전송. 저장소에 이미지·원문을 넣지 않는다(D9) |
| 〃 Calibration 역할 30장 | 분할만 해 둠 | 위와 같음 | **보류**: confidence calibration, 공백 logit bias 학습, INT8 calibration에 쓰는 것이 라이선스·내부 정책상 허용되는지 **확인되지 않았다**(D1). 확인 전에는 이 용도로 쓰지 않는다 | – |
| DocLayNet v1.2 test shard 4 @0daf9310 — 기존 40장 | 변경 없음 | CDLA-Permissive-1.0 © IBM | Legacy Regression | – |
| DocLayNet v1.2 test shard 4 — v0.2 영어 81장 (기존 40장의 원본 문서 11개 밖의 문서 5개) | Tuning 2문서 20장, Validation 2문서 9장, Final Blind 1문서(japanese_laws 영어 번역, 52장 중 20장) | CDLA-Permissive-1.0 (튜닝·평가 허용) | 튜닝 + 평가 | 재배포. 실패 사례 crop을 저장소에 넣으려면 출처 표시 확인 후(D9) |

- 근거: KDoc PDF의 라이선스(공공누리 1유형: 출처 표시 조건으로 상업적 이용·변경 허용, "이용허락범위 제한없음")와 annotation CC BY 4.0은 문서상 파라미터 튜닝을 막지 않는다. 그러나 주인 결정(D1)이 calibration·logit bias·INT8 보정을 "별도 확인" 대상으로 지정했으므로, 그 확인 전까지 해당 용도에 KDoc을 쓰지 않는다.

