# R-007 OCR_BASELINE_REPORT: DocOCR v0.1 기준 성능 (실측, Baseline 고정)

- 트랙: Evaluation / R-OCR
- 상태: **DocOCR v0.1 Baseline 고정 (2026-11-30)**
- 전체 표 (자동 생성): `evaluation/reports/OCR-BASELINE-v0.1.md`
- 원자료 (git 제외): `evaluation/reports/raw/`. 6개 run, `ocr_parity.json`, `ocr_profile.json`, `ocr_coldstart.json`, `crop_boundary.json`, `ocr_analysis.json`, `det_iou03.json`
- 관련: OCR_PIPELINE, TEXT_DETECTION, TEXT_RECOGNITION, CTC_DECODING, ONNX_RUNTIME, COMPETITIVE_RESEARCH

> **측정 원칙**
> - 모든 수치는 아래 run에서 측정했다. 측정하지 않은 항목은 §9에 "미측정"과 이유를 적었다.
> - **SYNTHETIC**(smoke) 결과는 기능 검증용이며 실제 문서 성능이 아니다.
> - 서로 다른 데이터셋과 지원 범위를 한 점수로 합치지 않는다.

## 1. 목적과 비교 대상

1. DocOCR의 독립 실행 경로(PP-OCRv5 ONNX + 직접 구현한 전후처리)가 공식 구현과 같은 정확도를 내는지 확인한다.
2. CPU와 GPU에서의 기준 성능을 고정한다.
3. 정확도 손실과 병목의 원인을 측정으로 밝힌다.

| 경로 | 엔진·런타임 | 가중치 | 비고 |
|---|---|---|---|
| **Official PaddleOCR CPU** | PaddleOCR 3.7.0 / PaddleX 3.7.2 / Paddle 3.3.1 CPU (`.venv-ref`) | PP-OCRv5_mobile_det, korean_PP-OCRv5_mobile_rec (Paddle 형식) | **oneDNN 꺼짐** (§2.2) |
| **Official PaddleOCR GPU** | 같은 버전, paddlepaddle-gpu 3.3.1 cu126 (`.venv-ref-gpu`) | 동일 | CUDA 12.6 / cuDNN 9.5.1 pip 런타임 |
| **DocOCR CPU** | ONNX Runtime 1.32.0 CPU EP | PP-OCRv5 ONNX (공식 export) | 이 저장소 |
| **DocOCR CUDA** | ONNX Runtime 1.32.0 CUDA EP (실제 선택 확인, TF32 꺼짐) | 동일 | 이 저장소 |
| (추가) RapidOCR 3.10.0 CPU | ORT 1.32.0 CPU (`.venv-rapid`) | **DocOCR과 같은 ONNX 파일, 같은 사전** | 같은 조건 설정 (COMPETITIVE_RESEARCH §3) |
| (추가) Tesseract 5.4.0 | CLI, tessdata_best kor+eng | 다른 모델 | psm 3 / 6. 모델 비교 기준선 |

### 1.1 같은 조건의 범위

| 조건 | 내용 |
|---|---|
| 가중치 | ONNX는 PaddlePaddle 공식 HF 조직의 Paddle → ONNX export다. 공식 경로는 Paddle 원본을 쓴다. 두 배포본의 `inference.yml`(사전, 전처리 파라미터)은 **바이트 단위로 같다** (sha256 det `98069072…`, ko rec `f757fa1c…`) |
| 같은 텐서를 넣은 런타임 차이 | prob map 최대 6.4e-4, rec 확률 최대 3.9e-4. 최종 박스와 텍스트는 동일하다(§4) |
| 입력 | 같은 200 DPI PNG (PDFium 렌더) |
| 전처리 설정 | det `min:64`(원본 해상도), ImageNet 정규화(BGR), DB 0.3/0.6/1.5, rec 높이 48 + 배치 6 + 종횡비 정렬. textline orientation과 문서 unwarping은 모두 끔 |
| 정밀도 | FP32. DocOCR CUDA는 TF32 꺼짐. 공식 GPU의 TF32/cuDNN 수학 모드는 Paddle 기본값이고 **확인하지 않았다**(§9) |
| 반복 | 데이터셋마다 untimed warm-up 1회. 반복은 DocOCR, 공식 GPU, RapidOCR이 페이지당 3회, **공식 CPU, Tesseract, ablation은 1회**다. P50/P95는 시스템마다 표본 수가 다르다(§3.2 주의). 시스템별 repeat는 자동 생성 표의 Systems와 Latency 표에 있다 |
| 차이점 (구현) | 공식과 RapidOCR은 박스 좌표를 정수화한다(pyclipper, int16). DocOCR은 float을 유지한다. rec 배치 폭이 3200을 넘는 경우 처리 방식이 다르다(TEXT_RECOGNITION §5) |

## 2. 환경

### 2.1 하드웨어와 소프트웨어

- 하드웨어: Windows 11, i7-14700F (20코어 / 28스레드), **RAM 32 GB (31.8 GB 사용 가능)**, RTX 3050 8 GB (WDDM, 드라이버 610.88), 저장공간 932 GB
- Python 3.12.16. 모든 run은 git `6b8e49d` 위의 작업 트리(dirty)에서 실행했다. 이번 변경은 커밋하지 않았다.

### 2.2 공식 CPU의 oneDNN 제한 (필수 표기)

- Paddle 3.3.1(PyPI CPU 휠, Windows 최신)에서 oneDNN을 켜면 PP-OCRv5 PIR 모델 실행 중 다음 오류가 난다.

  ```
  NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]
  ```

- **재현한 4가지 조건이 모두 같은 오류를 냈다** [실측]:
  1. `.venv-ref` 기본
  2. `.venv-ref` + `FLAGS_enable_pir_in_executor=0`
  3. `.venv-ref` + `FLAGS_enable_pir_api=0`
  4. `.venv-ref-gpu`의 CPU 모드
- 그래서 **공식 CPU 결과는 oneDNN 없이 Paddle 기본 CPU 커널로 측정한 값이다.** 공식 CPU의 지연(§3.2)은 공식 구현의 대표 CPU 성능이 아니다. 정확도 비교만 유효하다.
- 다른 버전(PyPI 3.2.2, Paddle 인덱스 3.4.0 CPU)은 약 0.7 GB를 더 받아야 해서 다운로드 예산(10 GB)을 넘는다. **미검증, 승인 필요.**

### 2.3 GPU 런타임 검증 (공식 Paddle GPU, `run_ref.py validate` 등, 실측)

| 항목 | 결과 |
|---|---|
| Paddle CUDA 빌드 | `compiled_with_cuda=True`, paddle 3.3.1, cuDNN 9.5.1 로드 |
| GPU 장치 인식 | 1개, `gpu:0` = NVIDIA GeForce RTX 3050 |
| GPU 텐서 연산 | 2048² matmul의 결과 위치 `Place(gpu:0)`. CPU float64 대비 상대오차 1.0e-6 |
| Detection 추론 (raw predictor) | `use_gpu=True`, `[1,3,960,736]` → `[1,1,960,736]`, 13.9 ms/회 |
| Recognition 추론 (raw predictor) | `use_gpu=True`, `[6,3,48,320]` → `[6,40,11947]`, 13.2 ms/회 |
| E2E OCR | smoke ko_text-000에서 10줄. 텍스트가 CPU 결과와 같음. 230 ms/page |
| 실제 VRAM | NVML 장치 증가 +724 MB. Paddle allocator 최대 할당 416 MB / 예약 596 MB (smoke 1장). 전체 ko 벤치에서는 최대 할당 837 MB / 예약 1,394 MB |
| CPU fallback | 없음. 근거 3가지: predictor가 `use_gpu=True`로 생성됐다, GPU 사용률이 47%까지 올랐다, 지연이 CPU의 1/28이다 |
| 경고 | "compiled with CUDNN 9.9, runtime 9.5". 휠이 cuDNN 9.5.1.17로 고정되어 있다. **공식 CPU와 정확도가 같으므로(§3.1) 실측 영향은 없다고 판단한다** |

## 3. 결과 — 4개 경로 기준 성능 (ko 인식기)

### 3.1 정확도

| 지표 | 데이터셋 | Official CPU | Official GPU | DocOCR CPU | DocOCR CUDA |
|---|---|---|---|---|---|
| det P / R / **Hmean** (IoU 0.5) | smoke (SYNTH, 24p) | 75.9 / 74.9 / **75.4** | 77.9 / 76.6 / **77.2** | 75.1 / 74.0 / **74.5** | 75.1 / 74.0 / **74.5** |
| | DocLayNet-en (40p, 실문서) | 72.6 / 85.4 / **78.5** | 72.7 / 85.4 / **78.5** | 73.2 / 85.4 / **78.8** | 73.2 / 85.4 / **78.8** |
| E2E Hmean | smoke | 55.8 | 57.3 | 56.9 | 56.9 |
| | DocLayNet-en | 57.1 | 56.9 | 57.2 | 57.2 |
| Line-aligned CER | smoke | 11.91% | 9.47% | 11.70% | 11.70% |
| | DocLayNet-en | 18.15% | 18.04% | 18.09% | 18.09% |
| page CER / WER (읽기 순서 포함) | smoke | 23.06% / 43.47% | 23.02% / 42.24% | 23.17% / 40.20% | 23.17% / 40.20% |
| BoW F1 | DocLayNet-en | 89.7 | 89.7 | 89.7 | 89.7 |
| text_present 통과율 (엄격) | KDoc-ko (48p, 274 tests, 실문서) | **47.4%** | **47.4%** | **47.4%** | **47.4%** |
| text_present (공백 무시, 진단용) | KDoc-ko | 81.0% | 80.7% | 81.0% | 81.0% |
| det Hmean @IoU 0.3 (진단용) | smoke / DocLayNet | 98.4 / 81.3 | 98.6 / 81.4 | 98.4 / 81.5 | 98.4 / 81.5 |

- 언어별 표(ko/en/mixed)는 자동 생성 파일에 있다.
- 요약: **같은 가중치에서 네 경로의 정확도는 사실상 같다.**
  - DocOCR CPU와 CUDA는 TF32를 끄면 결과가 **완전히 같다.**
  - 공식 GPU의 smoke 차이(77.2 vs 75.4)는 smoke en 4페이지(90° 회전 2장 포함)의 경계 박스에서 생긴다. GPU 수치 차이가 원인이다. DocOCR도 TF32를 켜면 같은 페이지에서 같은 방향으로 바뀐다(`dococr-cuda-tf32`의 en det 93.8%). 따라서 **정확도 차이가 아니라 민감도 문제**다(§6).

### 3.2 지연, 처리량, 자원

| 지표 | Official CPU† | Official GPU | DocOCR CPU | DocOCR CUDA |
|---|---|---|---|---|
| repeat (페이지당 시간 측정 횟수, 데이터셋별 warm-up 1페이지 제외) | **1** | 3 | 3 | 3 |
| 출처 run | 52ea58 | 18c757 (재측정) | e157b0 | a072bb (재측정) |
| Cold start: import + load + 1페이지 (자식 측정) | 8,542 ms | 3,011 ms | 2,525 ms | 1,899 ms |
| Cold start: 프로세스 시작 포함 (부모 측정, 두 번째 페이지 제외) | 8,834 ms | 3,496 ms | 2,674 ms | 2,347 ms |
| Warm P50 / P95: smoke | 7,135 / 9,799 | 263 / 333 | 1,879 / 2,094 | 268 / 339 |
| Warm P50 / P95: DocLayNet | 15,750 / 48,515 | 501 / 1,402 | 2,295 / 4,105 | 577 / 1,609 |
| Warm P50 / P95: KDoc | 25,769 / 57,209 | 659 / 1,719 | 2,474 / 5,447 | 804 / 3,586 |
| Throughput (pages/s, 단일 스트림): smoke / DLN / KDoc | 0.14 / 0.04 / 0.03 | 3.87 / 1.49 / 1.26 | 0.55 / 0.38 / 0.34 | 3.80 / 1.29 / 0.85 |
| Peak RAM (RSS) | 1.5–2.7 GB (자식 프로세스) | 1.8–2.0 GB (자식) | 1.6–3.1 GB | 1.6–2.1 GB |
| **Peak VRAM Δ** (smoke / DLN / KDoc, 기준 = 시스템 로드 전 장치 사용량)‡ | – | 837 / 1,092 / 1,702 MB | – | **2,790 / 2,822 / 4,840 MB** |
| Peak 장치 VRAM 절대값 (smoke / DLN / KDoc) | – | 1,790 / 2,045 / 2,655 MB | – | 3,616 / 3,648 / 5,666 MB |

- † oneDNN 꺼짐(§2.2). 공식 CPU의 대표 성능이 아니다.
- **반복 수 차이 주의 (리뷰 1차)**:
  - 공식 CPU의 P50/P95는 **페이지당 1회** 측정에서 나왔다. 데이터셋의 첫 페이지 하나만 warm-up하고, 나머지 페이지는 각자 첫 실행이다.
  - DocOCR과 공식 GPU는 페이지당 3회를 합친 분포다.
  - 그래서 공식 CPU의 수치에는 페이지별 첫 실행 효과(캐시, 메모리 할당)가 더 많이 들어 있고 표본 수도 1/3이다. 공식 CPU와 나머지 지연을 직접 비교할 때는 이 차이와 oneDNN 꺼짐을 함께 감안해야 한다.
  - 공식 CPU는 다시 측정하지 않았다(약 1시간).
- ‡ **VRAM 측정 기준 (리뷰 1차 수정)**:
  - 시스템을 만들고 로드하기 **전의** 장치 사용량(NVML)을 기준으로 잡는다. 데이터셋 구간의 장치 사용량 최대값에서 이 기준을 뺀다.
  - 그래서 프로세스 안에서 로드하는 DocOCR과, 측정 구간 안에서 자식 프로세스로 로드하는 공식 PaddleOCR이 **모두 모델 로드, CUDA 컨텍스트, arena 증가를 포함한 같은 기준**으로 비교된다.
  - WDDM에서는 프로세스별 측정이 불가능하다. 디스플레이 등 다른 프로세스의 변화가 섞일 수 있다.
  - 수정 전 DocOCR CUDA 값(2,540 / 117 / 2,171 MB)은 각 데이터셋 구간 시작을 기준으로 잡아 **이미 로드된 모델을 빼고** 쟀다. 비교할 수 없는 값이었으므로 폐기한다. 수정 전 공식 GPU 값(786 / 961 / 1,775 MB)은 원래 로드를 포함하고 있어서 새 값과 비슷하다.
- **해석**:
  - 같은 기준에서 DocOCR CUDA의 VRAM은 공식 GPU의 1.7–3.3배다. KDoc에서는 장치 기준 5.7 GB를 쓴다.
  - 가설: ORT CUDA arena 확장 전략(`kNextPowerOfTwo`)과 메모리 상한 미설정 때문에 rec 배치 폭이 다양할수록 예약 메모리가 2의 거듭제곱으로 커진다. **검증하지 않았다.** 다음 실험 후보다(§10).
  - 공식 Paddle allocator 통계: 최대 할당 837 MB, 최대 예약 1,394 MB.
- 재측정 run에서 정확도는 이전과 같다(DocOCR CUDA smoke 74.5/56.9, DLN 78.8/57.2, KDoc 47.4%. 공식 GPU 77.2/57.3, 78.5/56.9, 47.4%).
- 재측정 중 **첫 공식 GPU 시도(run a072bb)가 3개 데이터셋 모두 실패했다**:
  - 원인: Windows **Smart App Control**(`VerifiedAndReputablePolicyState=1`)이 venv 안의 DLL(`libpaddle.pyd`, `cryptography _rust`, `pandas`)을 "응용 프로그램 제어 정책"으로 막았다.
  - 직후 같은 DLL을 다시 import하면 정상이었다(간헐적).
  - 같은 명령을 다시 실행해서 성공했다(run 18c757).
  - 시스템 설정은 바꾸지 않았다.
  - 리뷰 수정 ⑥ 덕분에 실패가 run에 기록되고 실행은 계속되었다.
- cold start 입력은 smoke ko_text-000(1653×2339)이고 새 프로세스로 3회 측정한 중앙값이다. 첫 회 이후에는 OS 파일 캐시가 데워져 있다.
- DocOCR CPU 8스레드(`dococr-cpu-t8`, 같은 정확도): P50 1,001 / 1,638 / 2,096 ms. 처리량 1.02 / 0.49 / 0.37 pages/s. 기본 스레드 대비 smoke −47%, KDoc −15%.

### 3.3 단계별 profiling (warm, 페이지 중앙값, ms)

| 단계 (출처: run e157b0, repeat 3) | DocOCR CPU (KDoc) | DocOCR CUDA (KDoc) | DocOCR CUDA (smoke) |
|---|---|---|---|
| det_preprocess | 23.5 | 20.3 | 20.0 |
| det_infer | 865.1 | 83.4 | 83.5 |
| det_postprocess | 130.0 | 67.1 | 17.4 |
| crop | 12.0 | 10.3 | 1.4 |
| rec_preprocess | 33.6 | 16.6 | 3.5 |
| rec_infer | 1,148.8 | 463.4 | 105.2 |
| rec_decode | 46.1 | 22.9 | 4.9 |
| postprocess | 119.1 | 61.1 | 1.8 |

- 공식 PaddleOCR 파이프라인 API는 단계별 시간을 노출하지 않는다. 그래서 같은 입력 크기의 raw predictor 시간만 비교했다:

  | 입력 | Paddle GPU | DocOCR ORT CUDA (TF32 켬, ONNX_RUNTIME E1 second run) |
  |---|---|---|
  | det `[1,3,960,736]` | 13.9 ms | 16.8 ms |
  | rec `[6,3,48,320]` | 13.2 ms | 15.6 ms |

- 자세한 profiling(E1–E10)은 ONNX_RUNTIME.md에 있다.

## 4. 공식 구현과의 component parity (같은 배열 입력, `docintel ocr parity`, 9페이지 + crop 48개)

| 구성요소 | 결과 |
|---|---|
| det 전처리 텐서 | shape 9/9 일치. 최대 절대차 **0.0** (최종 run) |
| DB 후처리 (같은 prob map) | 박스 수 **9/9 페이지 일치**. 평균 IoU 0.931–0.973. 꼭짓점 차이 중앙값 0.57–1.13 px, 최대 2.73 px |
| └ 공식의 정수화를 흉내 낸 경우 | 평균 IoU **0.986–1.000**. 원인은 정수 좌표 처리(pyclipper, int16)로 확인 |
| 네트워크: Paddle Inference CPU vs ORT CPU | prob map 최대 2.3e-4–6.4e-4. 박스 IoU **1.000**. rec 확률 최대 3.9e-4. 텍스트 **48/48** |
| ORT CUDA (TF32 켬) vs ORT CPU | prob map 최대 0.35. rec 텍스트 48/48. TF32를 끄면 1.3e-3에 박스 동일 (TEXT_DETECTION §6.2) |
| rec 전처리 텐서 | 최대 1.2e-7 |
| CTC 디코딩 (`CTCLabelDecode`) | 텍스트 48/48. 점수 최대차 2.0e-7 |

**결론.**

- DocOCR의 런타임(ORT)과 전처리·디코딩은 공식과 수치적으로 같다.
- 남는 차이는 박스 좌표를 정수화하느냐 마느냐 하나다. 이것이 1–2 px crop 차이를 만들고, §6의 인식 결과 차이로 이어진다.
- 이 비교는 **모델 자체의 차이가 아니라 구현 차이**다. 가중치와 사전은 같다.

## 5. 추가 비교

### 5.1 RapidOCR 3.10 (같은 ONNX, 사전, 파라미터, CPU)

| 지표 | smoke | DocLayNet | KDoc |
|---|---|---|---|
| det Hmean | 75.4 | 78.8 | – |
| E2E Hmean | 56.6 | 57.2 | – |
| aligned CER | 11.88% | 18.14% | – |
| text_present 엄격 / 공백 무시 | – | – | 48.2% / 81.4% |
| P50 / P95 (ms) | 2,111 / 3,486 | 2,734 / 7,824 | 3,097 / 7,478 |
| peak RSS (자식) | 837 MB | 838 MB | 1,521 MB |

- 정확도는 공식과 같은 수준이다. 공식처럼 좌표를 정수화하는 방식을 따른다.
- 같은 ORT 버전인데 지연은 DocOCR CPU보다 12–25% 길다. 원인(세션 옵션 `enable_cpu_mem_arena=false` 등 또는 Python 후처리)은 **분해하지 않았다.**
- GPU 비교는 **미측정**(예산, §9).

### 5.2 Tesseract 5.4 (다른 모델. 모델 비교 기준선)

| 설정 | smoke det H (ko / en) | DocLayNet det H / E2E H / aligned CER | KDoc 엄격 / 공백 무시 | KDoc P50 |
|---|---|---|---|---|
| psm 3 (자동 레이아웃) | 6.4% / 95.7% | 74.3 / 49.5 / 25.65% | 10.9% / 42.0% | 2,841 ms |
| psm 6 (단일 블록) | 37.6% / 22.3% | 32.2 / 20.5 / 139.75% | 9.9% / 54.4% | 2,964 ms |

- 한국어 페이지에서는 psm 3의 레이아웃 분석이 무너진다(smoke ko det 6.4%).
- 영어 born-digital 문서는 psm 3이 강하다.
- KDoc 기준 PP-OCRv5 ko(47.4%)가 Tesseract(10.9%)보다 크게 높다. 같은 데이터, 같은 평가 코드에서 측정했지만, 모델과 레이아웃 방식이 다른 시스템끼리의 비교다.

### 5.3 DocOCR ablation (CUDA, repeat 1)

| 변형 | smoke det H / E2E H | DocLayNet det H / E2E H | KDoc 엄격 | KDoc P50 / P95 | 해석 |
|---|---|---|---|---|---|
| 기준 (greedy, min:64, TF32 끔) | 74.5 / 56.9 | 78.8 / 57.2 | 47.4% | 794 / 3,607 | – |
| **beam (폭 8)** | 74.5 / 58.0 | 78.8 / 57.4 | **51.5%** (+4.1pt) | 1,681 / 5,694 | 공백-only 실패가 78 → 68로 준다. Python 디코딩에 페이지당 +0.2–0.8 s |
| **det max:960** | 60.9 / 41.2 | **81.6 / 59.2** | 43.1% (−4.3pt) | 691 / 3,182 | 문서 유형마다 효과가 반대다. smoke의 가로 회전 페이지와 KDoc의 작은 글자에서 손해, DocLayNet에서 이득. 고정값이 아니라 Adaptive Resolution이 필요하다 |
| TF32 켬 | 74.4 / 56.1 | 78.8 / 57.2 | 47.8% | 845 / 3,255 | 정확도에 체계적인 영향은 없다. 경계 박스만 바뀐다 |

## 6. 정확도 저하 원인 (측정 근거)

| 원인 | 근거 (dococr-cuda) | 비중 |
|---|---|---|
| **① 띄어쓰기 누락·삽입** | KDoc 실패 144건 중 **78건(54%)이 공백만 고치면 통과**한다. smoke 공백 오류율 21.3%(한글 문자 오류율은 0.41%). scanned, low_res, skewed 페이지는 문자는 맞고 공백만 빠진다 | 가장 크다 |
| **② 사전에 없는 문자** | KDoc 실패의 21건(15%). `「」` 21회, `○`, 원문자 ⑲–㉙, `■`, `【】`, `〈〉`, `△`. 모델이 출력할 수 없는 문자들이다. 사전 미포함도 실측: ㈜, ℃, ㎡, 『』, 《》, 전각 ～, ％ | 모델·사전 한계 |
| ③ 기호·숫자 | DocLayNet 기호 오류율 20.3% (`$`, `-`, `{}`, `_` 누락. `›`→`-`), 숫자 4.6% | 특허·코드 텍스트 |
| ④ 읽기 순서 (레이아웃 없음) | smoke multi_column: aligned CER 0%, page CER 58.8%. rotated_90: page CER 67% | 레이아웃 통합 과제 (M4 후속) |
| ⑤ 줄 방향 | 90° 회전 페이지는 crop 회전으로 처리한다. 180° 판별기가 없다 | 기능 미구현 |
| ⑥ 평가 단위 차이 (오류 아님) | smoke det H 74.5%(IoU 0.5) vs **98.4%(IoU 0.3)**. GT가 글자에 딱 맞고 DB unclip이 짧은 단어를 상대적으로 크게 만들어서 생긴다. DocLayNet에서는 점선 리더 때문에 줄이 쪼개진다(78.8 → 81.5) | 측정 해석 시 주의 |

## 7. Crop 경계 민감도 (연구 후보, v0.1에서는 기록만)

같은 페이지에서 두 시스템의 박스를 IoU로 짝지은 뒤 줄 텍스트가 같은지 비교했다(`crop_boundary.json`).

| 비교 | smoke | DocLayNet | KDoc | 같은 텍스트일 때 / 다른 텍스트일 때 꼭짓점 차이 중앙값 |
|---|---|---|---|---|
| DocOCR CPU vs 공식 CPU (float vs int 좌표) | 88.8% (349줄) | 94.3% (2,896) | 93.8% (7,751) | 0.75–0.97 px / 0.90–1.26 px |
| DocOCR CPU vs RapidOCR CPU | 89.7% | 94.4% | 94.0% | 0.75–0.97 px |
| DocOCR CUDA vs 공식 GPU | 87.9% | 94.2% | 93.7% | 0.79–1.05 px |
| **공식 CPU vs 공식 GPU** (같은 코드, 수치만 다름) | 96.8% | 98.3% | 98.5% | **0 px / 1.0 px** |
| DocOCR TF32 끔 vs 켬 | 98.6% | 99.2% | 99.3% | 0 px |

- **원인**: 박스가 1 px 움직이면 crop의 상하좌우 여백이 바뀐다. 그러면 높이 48로 리사이즈한 인식 입력의 글자 위치와 크기가 달라지고, CTC 프레임 정렬이 이동한다.
  - 특히 **공백 클래스**의 판단이 경계 부근에서 바뀐다.
  - 증거 1: 텍스트가 다른 경우에만 꼭짓점 차이가 0 → 1 px로 커진다(공식 CPU vs GPU).
  - 증거 2: 차이의 대부분이 공백과 문장부호다.
- **대표 실패 사례** (smoke hybrid-000, GT와 대조): 공식 `분기 대상개정 확인문서사업…` / DocOCR `분기 대상 개정 확인 문서 사업…` (GT와 일치). 꼭짓점 차이 0.6 px.
- **KDoc 사례**: `…경우로서,차량관련` ↔ `…경우로서, 차량관련`(0.4 px). `[9310]` ↔ `[931이]`(1.28 px).
- **누가 맞는가 (smoke GT 판정)**: DocOCR 9, 공식 2, 둘 다 틀림 28. DocLayNet에서는 DocOCR 12, 공식 17, 둘 다 틀림 50. **한쪽이 체계적으로 낫지 않다.** 좌표를 정수화하지 않는다고 해서 정확도가 나아지지는 않는다.
- RapidOCRLite도 같은 현상을 독립적으로 보고했다: 1 px 박스 차이 → crop 이동 → rec 변화 (COMPETITIVE_RESEARCH §2.2).
- 후속 연구 후보(미착수): Adaptive Crop(경계 jitter를 여러 개 주고 합의), confidence 기반 Selective Retry, 공백 전용 후처리.

## 8. 성능 병목 (측정 기준)

1. **CPU**: det_infer(45%)와 rec_infer(46%)가 비슷하다.
   - det는 원본 해상도(min:64)로 돌리는 것이 비용의 원인이다. max:960이면 det가 9배 빨라지지만 정확도 효과는 데이터셋마다 반대다(§5.3).
   - ORT 기본 스레드는 하이브리드 CPU에서 최적이 아니다. 8스레드에서 smoke −47%(전체 벤치), 단일 페이지 −28%(E7).
2. **CUDA**: rec_infer가 전체의 40–62%다. 페이지 중앙값 기준 smoke 40%, DocLayNet과 KDoc 58%, 프로파일 E2 62%. KDoc에서는 463 ms다.
   - ORT trace 기준 Conv 커널 시간이 71%다.
   - 전송(7–8%)과 cuDNN 알고리즘 탐색이 원인이 아님은 실측으로 확인했다(ONNX_RUNTIME 추가 실험).
   - 같은 입력에서 Paddle GPU raw 추론이 15–17% 빠르다(det 13.9 vs 16.8 ms, rec 13.2 vs 15.6 ms). 단, ORT 쪽은 TF32를 켠 상태였다.
   - 밀집 페이지의 P95(3.6 s vs 1.7 s) 차이는 **원인 미분해**다. 가설: rec 커널 효율, Python 후처리 O(n²) 중복 억제.
3. **Python 후처리**: CUDA 경로에서 det_post + post + decode가 KDoc 기준 151 ms(19%)다. GPU가 빨라질수록 비중이 커진다. C++ 이식(R-NAT-1)의 1차 대상이다.
4. **Beam 디코딩**: 정확도 +4.1pt를 얻지만 Python 구현으로 페이지당 +0.2–0.8 s가 든다.

## 9. 미측정 항목과 이유

| 항목 | 이유 |
|---|---|
| 공식 CPU의 oneDNN 경로 | Paddle 3.3.1에서 4가지 조건이 모두 충돌했다(§2.2). 다른 버전은 예산 초과로 승인이 필요하다 |
| 공식 GPU의 단계별 처리 시간 | PaddleOCR 파이프라인 API가 노출하지 않는다. raw predictor 시간만 쟀다(§3.3) |
| 공식 GPU의 TF32/cuDNN 수학 모드 | Paddle 기본값을 확인하지 않았다. 결과는 DocOCR TF32 켬과 같은 방향으로 움직인다(§3.1) |
| RapidOCR GPU | `.venv-rapid`에 CUDA pip 런타임(약 2.3 GB)이 필요해 예산(10 GB)을 넘는다 |
| 프로세스별 VRAM | WDDM에서는 NVML 프로세스별 사용량을 얻을 수 없다. 장치 증가분과 Paddle allocator 통계로 대신했다 |
| 영어 실문서의 page CER/WER | DocLayNet 셀 순서가 읽기 순서를 보장하지 않는다. aligned CER과 BoW F1로 대신했다 |
| KDoc 줄 단위 det/E2E | GT가 text_present 테스트뿐이다(박스 없음) |
| 혼합 언어 실문서 | 라이선스가 확인된 공개 혼합 문서셋이 없다. 합성 mixed(10p)와 KDoc 내 영문 혼용만 있다 |
| 신뢰구간 | repeat 1–3회. 지연은 중앙값만 보고했다 |

## 10. 개선 가능한 알고리즘 (다음 실험, v0.2 이후. 착수하지 않음)

1. **띄어쓰기 복원 (정확도 1순위)**: 공백 클래스 확률을 재보정하거나 한국어 띄어쓰기 LM으로 후처리한다. 측정 목표는 KDoc 엄격 통과율이다. 상한은 공백 무시 81.0%로 측정되어 있다. Beam은 이미 +4.1pt를 보였다.
2. **Adaptive Crop / Selective Retry**: 경계 jitter ±1–2 px로 다시 인식하고, CTC log-prob이나 min_conf가 낮은 줄만 재시도한다. 줄 텍스트가 6–11% 흔들린다는 실측(§7)이 근거다.
3. **Adaptive Resolution**: 페이지의 글자 높이 분포를 추정해서 det 해상도를 정한다. max:960의 상반된 결과(§5.3)와 E5 곡선이 근거다.
4. **rec GPU 최적화와 VRAM**: FP16/TensorRT EP, 출력 argmax/top-k fusion(D2H 32.8 MB → 0.1 MB 미만), CPU 스레드 8 고정. ORT arena 전략(`kSameAsRequested`)과 `gpu_mem_limit`: 같은 기준에서 VRAM이 공식의 1.7–3.3배다(§3.2). 근거는 E4, E7, E10과 §3.2다.
5. **사전 확장 또는 문자 매핑**: `○`, `「」` 등 문서 기호를 처리한다. 미포함 문자를 유사 문자로 매핑하는 규칙은 Correction으로 기록한다. 근본 해결은 파인튜닝(R-OCR-4)이다.
6. **줄 방향 분류기 + 레이아웃 기반 읽기 순서**: multi_column과 rotated의 page CER을 줄인다.

## 11. 재현 명령어

```powershell
# 0) 환경 (기존)
$env:Path = "$env:APPDATA\Python\Python313\Scripts;$env:Path"
uv sync; $env:UV_PROJECT_ENVIRONMENT=".venv-ml"; uv sync --python 3.12 --extra ml
# 1) 모델, 데이터 (pinned, 해시 검증)
.venv-ml\Scripts\python scripts\fetch_models.py ppocr.v5.mobile_det ppocr.v5.korean_mobile_rec ppocr.v5.en_mobile_rec tesseract.v5.best
.venv-ml\Scripts\python scripts\fetch_models.py --verify
uv run python scripts\fetch_assets.py; uv run docintel dataset build-smoke
.venv-ml\Scripts\python scripts\fetch_kdoc_subset.py --per-category 12   # KDoc 메타데이터를 먼저 받는다 (manifest 참조)
#    DocLayNet shard 4 → data\datasets\doclaynet_v12_test\ (manifest revision 고정)
.venv-ref\Scripts\python -I scripts\prepare_doclaynet_ocr.py
.venv-ml\Scripts\docintel ocr dataset build --name all
# 2) 참조 환경 (benchmark 전용, git 제외)
uv venv .venv-ref --python 3.12; uv pip install --python .venv-ref\Scripts\python.exe paddlepaddle==3.3.1 paddleocr==3.7.0 pyarrow
uv venv .venv-ref-gpu --python 3.12; uv pip install --python .venv-ref-gpu\Scripts\python.exe <paddlepaddle_gpu-3.3.1 cu126 whl, sha256 ad733bfe…> paddleocr==3.7.0 paddlex==3.7.2
uv venv .venv-rapid --python 3.12; uv pip install --python .venv-rapid\Scripts\python.exe rapidocr==3.10.0 onnxruntime==1.32.0
.venv-ref-gpu\Scripts\python -I benchmarks\third_party\paddleocr_ref\run_ref.py validate
# 3) 측정 (CPU와 GPU를 동시에 돌리지 않는다)
.venv-ml\Scripts\docintel ocr profile --pages 6 --out evaluation\reports\raw\ocr_profile.json
.venv-ml\Scripts\docintel ocr bench --systems dococr-cpu,dococr-cpu-t8,dococr-cuda,dococr-en-cpu,dococr-en-cuda --repeat 3
.venv-ml\Scripts\docintel ocr bench --systems paddleocr-ref-cpu,paddleocr-ref-en-cpu --repeat 1
.venv-ml\Scripts\docintel ocr bench --systems tesseract-psm3,tesseract-psm6 --repeat 1
.venv-ml\Scripts\docintel ocr bench --systems paddleocr-ref-gpu,paddleocr-ref-en-gpu --repeat 3
.venv-ml\Scripts\docintel ocr bench --systems dococr-cuda-beam,dococr-cuda-max960,dococr-cuda-tf32 --repeat 1
.venv-ml\Scripts\docintel ocr bench --systems rapidocr-cpu,rapidocr-en-cpu --repeat 3
.venv-ml\Scripts\docintel ocr coldstart --image data\datasets\ocr_eval\smoke\ko_text-000-p0.png --systems dococr-cpu,dococr-cuda,paddleocr-ref-cpu,paddleocr-ref-gpu --out evaluation\reports\raw\ocr_coldstart.json
.venv-ml\Scripts\docintel ocr parity --out evaluation\reports\raw\ocr_parity.json
.venv-ml\Scripts\docintel ocr bench --systems dococr-cuda,paddleocr-ref-gpu --repeat 3          # 리뷰 1차: VRAM 기준 수정 후 GPU 재측정
.venv-ml\Scripts\docintel ocr rescore <기존 run dirs...> --reason "..."                          # 점수만 재계산 (추론 없음)
.venv-ml\Scripts\docintel ocr report <run dirs...> --out evaluation\reports\OCR-BASELINE-v0.1.md
# 4) 디버그 이미지
.venv-ml\Scripts\docintel ocr run data\datasets\ocr_eval\smoke\table_doc-000-p0.png --debug-dir out\dbg --gt-sample "smoke:table_doc-000#p0"
```

## 12. 한계

- 실문서는 KDoc 48장과 DocLayNet 40장이다. 실문서셋 규모가 작다.
- smoke는 합성이다. 반복 횟수가 적어 지연 분산을 보고하지 않았다.
- 같은 PC에서 측정했고 디스플레이와 백그라운드 부하를 통제하지 않았다. 중앙값과 순차 실행으로 완화했다.

## 13. 독립 리뷰 1차 수정 (2026-12-01)

리뷰(Codex) 지적 6건을 고쳤다. 고치기 전에 재현 테스트를 먼저 작성했고, 6건 모두 수정 전 코드에서 실패하는 것을 확인했다(`tests/unit/test_ocr_review_regressions.py`). 보고서 수치에 미친 영향은 다음과 같다.

| 지적 | 수치 영향 |
|---|---|
| ① 모델 검증 우회 | 없음. 측정 당시 모든 경로가 같은 해시의 파일을 썼다. `fetch_models --verify` 8/8 |
| ② VRAM 기준 불일치 | **있음.** GPU 2개 경로를 재측정했다. DocOCR CUDA Peak VRAM Δ 2,540/117/2,171 → 2,790/2,822/4,840 MB. 공식 GPU 786/961/1,775 → 837/1,092/1,702 MB (§3.2) |
| ③ 반복 수 표시 | 표기만 바뀜. 시스템별 repeat와 warm-up을 표시하고, §3.2에 공식 CPU repeat 1 주의를 추가했다 |
| ④ ignore GT 매칭 | 없음. 6개 run의 1,452개 페이지 행을 점수만 다시 계산했고 바뀐 지표는 0건이다. 데이터셋에 ignore GT가 없다 |
| ⑤ CTC 빈 입력 | 없음. 측정 데이터에 0프레임 입력이 없었다 |
| ⑥ 실패 처리와 표본 완전성 | 모든 표에 처리/기대 페이지 수를 표시했다. 기존 6개 run과 재측정 run은 모두 완전하다(⚠ 없음) |

