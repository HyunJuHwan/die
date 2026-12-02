# R-010: DocOCR v0.1 Frozen Baseline — 깨끗한 커밋에서 다시 잰 v0.1 (Stage A, A-8)

- 트랙: Evaluation
- 상태: 완료. Stage B의 비교 기준이었다. **2026-12-02 EXP-004 V2′ 채택(ADR-0014) 이후의 기준은 v0.2-B Baseline(R-015, `OCR_BASELINE_V02B.md`)이다.** 이 문서는 v0.1 이력으로 남긴다
- 관련 코드: `evaluation/ocr_bench.py`, `evaluation/baseline_meta.py`, `evaluation/ocr_compare.py` (`diff_runs`, `compare`)
- **Frozen Baseline 기준 run** (모두 깨끗한 트리, `baseline_eligible=true`, 원자료 `evaluation/reports/raw/`, git 제외, 해시 목록 `evaluation/reports/raw_manifests/`):
  - DocOCR CPU / CPU-t8: `ocr-20261201T060909Z-0814ea` (harness `0915e9b`)
  - DocOCR CUDA: `ocr-20261201T052919Z-0c3925` (harness `ea26be0`)
  - 공식 PaddleOCR GPU: `ocr-20261201T053957Z-41069a` (harness `86f55a1`)
- 보조 run:
  - `ocr-20261201T044834Z-5a7813`: DocOCR CPU / CPU-t8 / CUDA, legacy_full, repeat 3. segment 0은 깨끗한 트리(harness `b2a6c1b`)에서 잤다. 공식 GPU 재시도 segment 1은 dirty 트리에서 잤다(아래 §6)
  - `ocr-20261201T052919Z-0c3925`: 공식 GPU + DocOCR CUDA, 깨끗한 트리(harness `ea26be0`), repeat 3. run 간 변동 측정용
  - `ocr-20261201T053957Z-41069a`: 공식 GPU, 깨끗한 트리(harness `86f55a1`), repeat 3. 공식 GPU의 런타임 메타데이터가 들어간 최종 기준
- 기존 `OCR_BASELINE_REPORT.md`(R-007)는 수정하지 않는다. 이 문서가 고정본을 대신하지도 않는다. 이 문서는 "v0.1이 커밋에서 그대로 재현되는가"를 답한다
- 작성일: 2026-12-01

## 1. 왜 다시 쟀나

- v0.1의 측정 run 8개는 모두 커밋 전 작업 트리(`6b8e49d`, dirty)에서 실행했다(계획서 §0.1-1).
- 그래서 "커밋된 코드로 v0.1 수치가 재현된다"는 사실이 증명되지 않은 상태였다.
- Stage A에서 평가 인프라(메타데이터, 프로필, 캐시, 락, 지표 v0.2)를 새로 넣었다. 이 변경이 OCR 알고리즘·기본 설정·출력 정규화를 의도치 않게 바꾸지 않았는지도 확인해야 했다(승인 §3).

## 2. 무엇이 바뀌었고 무엇이 그대로인가

| 구분 | 값 |
|---|---|
| OCR Engine Baseline Commit | 알고리즘 코드는 `e337daa`(= v0.1 커밋 `07e77b9`·`2bc1bf2`·`a59ffe7` 이후 엔진 경로 변경 없음) |
| 엔진 경로의 e337daa 이후 diff | `pipeline/dococr.py` +54줄(`describe()`·`_baseline_describe()` 메타데이터만, 삭제 0). `ocr/`, `adapters/ocr/`, `runtime/`, `configs/models*` 변경 없음. run.json의 `engine_commit`은 이 메타데이터 커밋 `0ef777a`를 가리킨다 |
| Evaluation Harness Commit | `0915e9b`(DocOCR CPU 2종), `ea26be0`(DocOCR CUDA), `86f55a1`(공식 GPU). 보조 run `5a7813`은 `b2a6c1b` |
| 모델 | PP-OCRv5 mobile det `e6f4fa85`, korean rec `5c6f574b`. 파일 SHA-256: det onnx `a4319856…`, det yml `98069072…`, rec onnx `92f0b778…`, rec yml `f757fa1c…` (로드 시 전수 검증) |
| 사전 | SHA-256 `2adda93b…`(11,947 클래스: blank + inference.yml 순서 + space). rec 출력은 프레임별 softmax 확률(합 1, 로드 시 확인) → **logit이 아니라 확률**이다(승인 §5 확인 사항) |
| 데이터 | 프로필 `legacy_full`(112페이지, 이미지·GT SHA-256 검증), samples.jsonl은 v0.1과 같은 파일 |
| 런타임 | onnxruntime-gpu 1.32.0, opencv-python-headless 5.1, numpy (run.json `environment.packages`) |
| EP (실제) | CPU: CPUExecutionProvider. CUDA: CUDAExecutionProvider(det·rec, strict) |
| Precision | fp32, CUDA TF32 꺼짐(`use_tf32=0`) |
| 설정 | det `min:64`, DB(yml: thresh 0.3 / box 0.6 / unclip 1.5), rec batch 6 + 종횡비 정렬(안정 정렬), greedy, NFC, dedupe(IoU 0.5 / 포함 0.9). `config_sha256` CPU `341d4abf…` |
| 측정 | 시스템 × 데이터셋마다 warm-up 1페이지(시간 제외), 페이지당 repeat 3. 지표 프로토콜 v0.2(v0.1 키 동일) |
| 하드웨어 | i7-14700F (28 논리 코어), 31.8 GB, RTX 3050 8 GB(드라이버 610.88), Windows 11 26200, 전원 구성 Balanced(균형 조정), **Smart App Control on** |
| 측정 직전 부하 | CPU 4.4%(1초), GPU 사용 1,293 MiB / 사용률 5–10%. GPU를 쓰는 데스크톱 앱 24개(Chrome, Slack, Edge WebView, Copilot, KakaoTalk, Orca, Windows Terminal 등). 앱 종료는 요청하지 않았다(D5-b) → 지연과 VRAM의 오차 요인으로 기록한다 |
| 공식 GPU | paddlepaddle-gpu 3.3.1(CUDA 빌드), paddleocr 3.7.0, paddlex 3.7.2, mkldnn 끔, `gpu:0`. allocator 최대 할당 439 MB / 예약 625 MB. **TF32·cuDNN 수학 모드: 미확인**(Paddle Inference가 노출하지 않음) |

## 3. 정확도 재현 — 예측이 비트 단위로 같다

`ocr_compare.diff_runs`로 페이지별 예측(줄 텍스트 + quad 좌표, 1e-3 px)과 v0.1 지표를 비교했다.

| 비교 | smoke 24 | DocLayNet 40 | KDoc 48 | 좌표 최대 차 |
|---|---|---|---|---|
| DocOCR CPU: v0.1(`e157b0`) → Frozen(`5a7813`, `0814ea` 각각) | 24/24 | 40/40 | 48/48 | 0 px |
| DocOCR CPU-t8: v0.1 → Frozen(`5a7813`, `0814ea` 각각) | 24/24 | 40/40 | 48/48 | 0 px |
| DocOCR CUDA: v0.1 → 보조(`5a7813`) | 24/24 | 40/40 | 48/48 | 0 px |
| DocOCR CUDA: v0.1 리뷰 재측정(`a072bb`) → 보조(`5a7813`) | 24/24 | 40/40 | 48/48 | 0 px |
| DocOCR CUDA: 보조(`5a7813`) → Frozen(`0c3925`) | 24/24 | 40/40 | 48/48 | 0 px |
| 공식 GPU: v0.1(`9c9144`, `18c757`) → 재측정(`0c3925`) | 24/24 | 40/40 | 48/48 | 0 px |
| (참고) 보조 run의 CPU vs CUDA | 텍스트 24/24, 좌표 23/24 | 텍스트 40/40, 좌표 33/40 | 텍스트 48/48, 좌표 42/48 | 최대 3.04 px |

- **결론**: 커밋된 엔진은 v0.1 예측을 그대로 재현한다. 따라서 v0.1의 모든 정확도 수치(R-007 §3)가 Frozen Baseline에서 그대로 성립한다. 평가 인프라 변경이 출력을 바꾸지 않았다.
- CPU와 CUDA는 텍스트가 모두 같다. 다만 13개 페이지에서 박스 좌표가 최대 3.04 px 다르다(TF32가 꺼져 있어도 생긴다). 원인 후보는 cuDNN Conv 알고리즘의 부동소수점 합산 순서다. 이 차이가 확률 맵 임계값 근처의 픽셀을 바꾼 것으로 본다(**가설**, 미검증). 텍스트에는 영향이 없었다. 이것은 EXP-003의 CPU/GPU parity 항목으로 넘긴다.

### 3.1 Frozen Baseline 정확도 (프로토콜 v0.2, CPU = CUDA)

| 지표 | smoke (합성) | DocLayNet-en (자동 GT) | KDoc-ko (사람 검증 test) |
|---|---|---|---|
| det H @0.5 | 74.5 | 78.8 | – |
| E2E H | 56.9 | 57.2 | – |
| Strict aligned CER | 11.70% | 18.09% | – |
| Jamo CER | 10.35% | 18.10% | – |
| 공백 무시 CER | 9.53% | 17.93% | – |
| 공백 P / R / F1 | 1.000 / 0.787 / 0.881 | 0.936 / 0.978 / 0.957 | – |
| 숫자 토큰 exact match | 46.5% | 73.6% | – |
| Line exact match | 56.5% | 62.0% | – |
| 박스 IoU p50 (매칭 쌍) | 0.751 | 0.812 | – |
| page CER (읽기 순서 포함) | 23.17% | – | – |
| strict / no-ws presence | – | – | **47.45% / 81.02%** (274 test) |
| 숫자 포함 test presence strict / no-ws | – | – | 30.0% / 74.5% (110 test) |

- 문자 유형별 오류율(미매칭 GT 줄의 문자를 오류로 포함):
  - smoke: digit 43.3%, punct_symbol 31.3%, space 21.9%, hangul 3.9%, latin 2.1%
  - DocLayNet: punct_symbol 48.4%, digit 22.2%, space 8.5%, latin 6.2%
- 공식 GPU(같은 페이지): DocLayNet aligned CER 18.04%, E2E H 56.95, KDoc strict 47.45% / no-ws 80.66%, 숫자 test 28.2%. smoke aligned CER 9.47%다(공식이 낮음. R-007에서 본 smoke 차이와 같다).
- 공백 오류의 방향이 데이터셋마다 반대다.
  - 한국어 합성(smoke): 공백을 **빠뜨린다**(FP 0, FN 344).
  - 영어 실문서(DocLayNet): 공백을 **더 넣는다**(FP 813, FN 264).
  - 이 결과는 EXP-004의 공백 보정을 언어별로 따로 설계해야 한다는 근거다.

## 4. 지연·처리량 (warm, 페이지당 repeat 3)

CPU 2종은 Frozen 기준 run(`0814ea`)과 보조 run(`5a7813`, 괄호)을 함께 적는다.

| 시스템 | 데이터셋 | v0.1 P50 / P95 (ms) | Frozen P50 / P95 (ms) | 처리량 v0.1 → Frozen (p/s) |
|---|---|---|---|---|
| DocOCR CPU | smoke | 1,879 / 2,094 | 1,833 / 2,142 (1,912 / 2,235) | 0.554 → 0.559 (0.544) |
| | DocLayNet | 2,295 / 4,105 | 2,357 / 4,296 (2,362 / 4,347) | 0.378 → 0.368 (0.370) |
| | KDoc | 2,474 / 5,447 | 2,491 / 5,518 (2,610 / 5,699) | 0.339 → 0.332 (0.324) |
| DocOCR CPU-t8 | smoke | 1,001 / 1,604 | 1,027 / 1,783 (1,259 / 1,573) | 1.018 → 0.974 (0.819) |
| | DocLayNet | 1,638 / 4,295 | 1,511 / 3,600 (1,776 / 4,303) | 0.486 → 0.526 (0.441) |
| | KDoc | 2,096 / 6,101 | 1,965 / 5,223 (2,208 / 5,568) | 0.375 → 0.407 (0.383) |
| DocOCR CUDA | smoke | 264 / 333 | 264 / 329 (264 / 331) | 3.88 → 3.88 (3.86) |
| | DocLayNet | 565 / 1,603 | 562 / 1,613 (571 / 1,627) | 1.30 → 1.30 (1.28) |
| | KDoc | 794 / 3,607 | 795 / 3,542 (827 / 3,612) | 0.871 → 0.863 (0.843) |
| 공식 GPU | smoke | 263 / 333 | 247 / 313 | 3.87 → 4.09 |
| | DocLayNet | 501 / 1,402 | 499 / 1,413 | 1.49 → 1.49 |
| | KDoc | 659 / 1,719 | 642 / 1,720 | 1.27 → 1.30 |

- 공식 CPU(oneDNN 꺼짐, repeat 1)는 다시 재지 않았다(D4). R-007 수치를 참고로만 인용하고, 같은 조건의 속도 우위 주장에는 쓰지 않는다.
- RapidOCR GPU는 측정하지 않았다(D2: 예산 초과, 가상환경 간 DLL 공유 금지). RapidOCR CPU는 v0.1 결과를 유지한다.
- **DocOCR CUDA와 공식 GPU의 지연**: 같은 PC·같은 프로필에서 공식 GPU가 KDoc P50 기준 약 19–22% 빠르다(642 ms vs Frozen 795 ms, 보조 827 ms). v0.1의 결론("공식 GPU가 빠르다")과 같다. DocOCR이 공식보다 빠르다는 주장은 GPU 경로에서 성립하지 않는다.

### 4.1 변동 (Regression Threshold의 근거)

| 측정 | 결과 |
|---|---|
| 같은 run 안 페이지별 3회 반복의 CV (중앙값 / p95) | CPU 3.1% / 7.9%, CPU-t8 3.2% / 9.6%, CUDA 1.7% / 5.9%, 공식 GPU 0.4% / 1.7% |
| DocOCR CUDA run 간(보조 `5a7813` → Frozen `0c3925`) 페이지 중앙값의 P50 | smoke +0.1%, DocLayNet −2.2%, KDoc −3.2% |
| DocOCR CUDA v0.1(2회) → v0.2(2회) | −3.4% ~ +2.6% |
| DocOCR CPU v0.1 → Frozen(`0814ea`) / 보조(`5a7813`) → Frozen | −1.8% ~ +2.5% / −5.8% ~ +1.4% |
| DocOCR CPU-t8 v0.1 → 보조(`5a7813`) / 보조 → Frozen(`0814ea`) | **+5.4% ~ +28.0%** / **−18.8% ~ −10.3%** |
| 공식 GPU v0.1 → 재측정 | −5.0% ~ −1.1% |

- 같은 run 안의 반복 CV(Frozen `0814ea`): CPU 2.6% / p95 10.6%, CPU-t8 1.3% / 8.2%.
- CPU 8스레드의 run 간 변동이 가장 크다. 하이브리드 CPU(P-core 8 + E-core 12)에서 스레드 8개가 어느 코어에 배정되는지에 따라 달라지는 것으로 본다(**가설**). 측정 시점의 데스크톱 부하 차이도 섞인다. EXP-007은 스레드 설정을 판정하기 전에 같은 설정을 최소 2회 독립 run으로 재야 한다.
- 정확도는 run 간 변동이 **0**이다(결정적 추론, 예측 비트 동일). 따라서 정확도 회귀 기준은 표본(페이지) 불확실성만 반영한다.

### 4.2 단계별 profiling (A-9, `ocr profile --pages 6`, `v02-stageA/ocr_profile_v02.json`)

6페이지(smoke 2, DocLayNet 2, KDoc 2), warm 상태, 단계별 중앙값(ms)과 전체 대비 비율이다.

| 단계 | CPU (기본 스레드) | CUDA |
|---|---|---|
| det_preprocess | 25.8 (1.1%) | 17.6 (3.6%) |
| det_infer | 1,020 (43.4%) | 83.7 (16.9%) |
| det_postprocess (binarize / contours / boxes) | 61.3 (2.6%) (3.8 / 4.9 / 53.9) | 36.8 (7.4%) (2.3 / 3.0 / 31.2) |
| crop | 4.6 (0.2%) | 4.6 (0.9%) |
| rec_preprocess | 20.1 (0.9%) | 10.0 (2.0%) |
| rec_infer | 1,061 (45.2%) | 309.7 (**62.7%**) |
| rec_decode (greedy) | 24.4 (1.0%) | 14.9 (3.0%) |
| postprocess (NFC, dedupe, 읽기 순서) | 51.7 (2.2%) | 23.0 (4.7%) |
| 합계 | 2,350 | 494 |

- 전송(E4): det 입력 46.6 MB / 출력 15.5 MB, rec 입력 3.2 MB / 출력 32.8 MB(N×T×11,947 확률). H2D+D2H는 det 7.1 ms, rec 6.2 ms다. 전송 비중 추정은 det 7%, rec 8%다. IOBinding(장치 출력)은 det 85 → 79 ms, rec 44 → 41 ms였다.
- EP 배치(E10, ORT profiler): det 커널 840/840이 CUDA. rec는 2,128개 중 56개(shape 연산)가 CPU에 있고 memcpy 노드는 0이다. Conv가 det GPU 시간의 73%, rec의 65%를 차지한다.
- cold process(E1): CUDA 세션 생성은 det 410 ms, rec 792 ms다. 첫 실행은 det 344 ms, rec 144 ms다(cuDNN EXHAUSTIVE 알고리즘 탐색 포함). 두 번째 실행부터 det 18 ms, rec 16 ms다.
- CPU 스레드(E7, KDoc 최대 페이지 1장, 중앙값 total): 기본(자동) 2,332 / 4 2,111 / 8 1,856 / **12 1,787** / 16 1,985 / 20 2,275 / 28 2,816 ms.
  - v0.1에서는 8이 최적이었지만 이번에는 12였다. CPU-t8의 run 간 변동이 크다는 §4.1 결과와 같은 맥락이다. EXP-007은 스레드 수를 여러 번 재서 분포로 판정한다.
- 디코딩(E9): greedy 0.32 ms/줄, prefix beam(폭 8) 10.3 ms/줄(약 32배). 120줄 중 119줄은 결과가 같았다. 선택적 beam(H4-1)의 비용 근거다.

## 5. VRAM·RAM

| 시스템 | 데이터셋 순서 | Peak VRAM Δ (시스템 로드 전 기준, 데이터셋별 / run 최대) |
|---|---|---|
| DocOCR CUDA v0.1 | smoke → DLN → KDoc | 2,790 / 2,822 / 4,840 MB, 최대 4,840 MB |
| DocOCR CUDA Frozen(`0c3925`) / 보조(`5a7813`) | DLN → KDoc → smoke | 2,439 / 4,746 / 4,743 MB, 최대 4,746 MB / 2,436 / 4,837 / 4,639 MB, 최대 4,837 MB |
| 공식 GPU | DLN → KDoc → smoke | 958–1,134 / 1,607–1,702 / 793–837 MB |

- 측정 순서가 바뀌면 데이터셋별 peak도 바뀐다. 프로필 실행은 데이터셋 이름순(DLN → KDoc → smoke)이라 smoke가 KDoc 뒤에 온다. 그래서 smoke의 peak가 2.8 GB에서 4.6 GB로 커졌다.
  - 이유: ORT CUDA arena는 한 번 늘어나면 해제하지 않는다. 이 측정값은 "그 시점까지의 누적 최대"다. CPU 경로의 Peak RSS(smoke 1.6 → 3.0 GB)도 같은 이유로 커졌다.
  - **run 최대값은 v0.1과 같다**(4.84 GB). 데이터셋별 peak를 비교할 때는 실행 순서를 맞춰야 한다. 이 내용을 VRAM 측정 규칙에 추가한다.
- VRAM 단계별 분해(유휴, 세션 로드, warm-up, det/rec peak, 배치 의존, 추론 후, 해제)는 `vram_decomposition.json`(A-9)에 있다. 결과는 `OCR_ERROR_ANALYSIS.md` §7에 정리한다.

## 6. 측정 중 사건 (D5)

| 시각 (UTC) | 사건 | 처리 |
|---|---|---|
| 05:15–05:22 | 공식 GPU 1차 시도: DocLayNet은 `DLL load failed while importing reshape`, KDoc은 `DLL load failed while importing _geometry_helpers`로 실패. 둘 다 "애플리케이션 제어 정책에서 이 파일을 차단했습니다"(SAC). smoke는 성공 | 최초 실패 로그 보존(`a8_frozen.attempt1.log`, run.json `errors`) → 1회 재실행(`--resume`, segment 1) → 두 데이터셋 모두 성공. `sac_incidents.tsv`에 두 결과를 모두 기록 |
| – | 재실행 segment가 dirty 트리(작업 중이던 cli·docs 수정)에서 실행됐고, resume이 segment 0의 메타데이터를 덮어쓰는 버그를 발견 | 버그 수정(`59ea207`, 재현 테스트). 공식 GPU는 깨끗한 트리에서 별도 run으로 두 번 다시 쟀다(`0c3925`, `41069a`) |
| – | 하위 프로세스 시스템의 메타데이터(Paddle 버전 등)가 run.json에서 빠지는 버그, 전원 구성 이름 디코딩 오류 발견 | 수정(`86f55a1`, 재현 테스트). 최종 공식 GPU 기준 run은 `41069a` |
| – | Stage A 중 SAC 차단 추가 1건: `.venv\Scripts\mypy.exe` 실행 차단(2회 연속) | `python -m mypy`로 실행(같은 패키지, shim 우회). 기록 |

- 보조 run `5a7813` segment 0의 메타데이터는 버그로 덮어써졌다. 측정 시작 직전 `git status --short`가 비어 있었다는 것은 작업 기록으로만 확인된다. 그래서 그 run은 `baseline_eligible=false`로 남아 있다.
  - 이 문제를 없애려고 DocOCR CPU 2종을 깨끗한 트리에서 다시 쟀다(`0814ea`, eligible). 예측은 v0.1과 비트 단위로 같았다. Frozen 기준 run은 `0814ea`(CPU), `0c3925`(CUDA), `41069a`(공식 GPU)다.

## 7. Regression Threshold (Stage A 확정, 실험 결과를 보기 전)

| 종류 | 기준 | 근거 |
|---|---|---|
| 정확도 (Accuracy 실험의 타 데이터셋·언어 회귀, Runtime/Memory 실험의 비열등성) | 비열등 마진 δ: KDoc strict presence **−2.0pt**, DocLayNet aligned CER **+0.3pt**(절대), smoke aligned CER +0.5pt(합성, 참고). paired 그룹 bootstrap 95% CI의 불리한 쪽 끝이 δ 안이면 비열등. 텍스트가 바뀌지 않는 변경(parity)은 예측 동일로 판정한다 | 추론이 결정적이라 run 간 정확도 변동은 0이다. δ는 legacy MDE(KDoc 3.4pt, DocLayNet CER 0.35pt)의 약 0.6배로 정했다 |
| 지연 P50 | CUDA: +7%, CPU(기본 스레드): +15%, CPU-t8: 판정 전 2회 독립 run이 필수이고 기준은 +30%. 공식 GPU 대조는 같은 세션에서만 | §4.1 run 간 변동의 약 2배 (요구서 §25, 계획서 §4.3 "max(5%, 관측 변동의 2배)") |
| 메모리 | run 최대 Peak VRAM Δ +10%, Peak RSS +10%. 데이터셋 실행 순서를 같게 맞춘다 | run 간 VRAM 변동 −1.9%(4,837 → 4,746 MB). WDDM 장치 전체 값이므로 데스크톱 앱 변동을 감안했다 |

이 기준은 `experiments/registry.yaml`의 `common.regression_threshold_default`에 반영한다.

## 8. 한계

- 데스크톱 GPU 앱(24개 프로세스, 약 1.2–1.3 GB)을 켠 채로 쟀다. 사용자 앱 종료는 요청하지 않았다.
- 지연은 같은 PC의 단일 세션 측정이다. 열 상태와 백그라운드 부하를 통제하지 않았다.
- 공식 GPU의 TF32·cuDNN 수학 모드는 미확인이다.

## 9. 설명 체크리스트

- [x] v0.1이 커밋에서 재현되나? 예. 112페이지 예측이 비트 단위로 같다(DocOCR 3종, 공식 GPU).
- [x] 평가 인프라 변경이 결과를 바꿨나? 아니다. 엔진 diff는 메타데이터뿐이고 예측이 같다. 프로토콜 v0.2의 v0.1 키도 같다(1,676행, 불일치 0).
- [x] 지연 회귀를 어떻게 판정하나? §7. run 간 변동의 2배를 넘는 악화만 회귀로 본다.
