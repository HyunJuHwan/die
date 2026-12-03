# OCR_PERFORMANCE_COMPARISON: DocOCR v0.1 vs v0.2 — Final Blind + Combined Benchmark (Stage E)

- 상태: 완료(Stage E). 요구서 §27 "OCR_PERFORMANCE_COMPARISON", §32 Final Comparison의 근거
- 측정 조건:
  - Final Blind는 고정 커밋 `02fd392`(`docs/DOCOCR_V02_FREEZE.md`)에서 쟀다. Combined는 접근 기록 커밋 `d290544`(엔진 경로는 `02fd392`와 동일)에서 쟀다.
  - **트리 상태(두 기준을 함께 적는다)**:

| run | `environment.git_dirty` (untracked 포함, `git status --porcelain`) | 추적 파일 기준 (`baseline_meta.git`, `--untracked-files=no`) |
|---|---|---|
| Final Blind `991395` | false | clean, `dirty_files` 없음 |
| legacy_full `c3f205` | false | clean |
| dev `3869a5` | **true** | clean, `dirty_files` 없음 |
| validation `c51c35` | **true** | clean, `dirty_files` 없음 |

  - dev·validation이 dirty인 이유: 측정 중에 새 문서 파일(untracked, 이 Stage E 문서들)을 만들고 있었다.
  - 추적 파일(엔진·설정·평가 코드)은 바뀌지 않았다. 그래서 "clean"은 **추적 파일 기준(tracked-only)**이다.
  - `baseline_eligible`도 이 기준으로 판정한다.
  - v0.1 = `dococr-<dev>@EXP-004/v01_greedy`(β 0). Frozen v0.1을 112/112페이지 텍스트·좌표 그대로 재현한다(§4).
  - v0.2 = 고정 기본값(V2′)
- run(원자료, git 제외):
  - Final Blind `ocr-20261203T002716Z-991395`(1회 개봉, 봉인 해제 사유·목적 기록)
  - legacy_full `ocr-20261203T003940Z-c3f205`(repeat 3), dev `ocr-20261203T012040Z-3869a5`, validation `ocr-20261203T012714Z-c51c35`(목적 기록, 판정 없음)
  - 모두 `baseline_missing = []`
- 측정 환경: i7-14700F, RTX 3050 8 GB, Windows 11, ORT 1.32.0. GPU 데스크톱 앱 23–25개를 켠 상태다(종료 요청 안 함, D5-b).
- 통계: 문서 그룹 paired bootstrap 10,000회, 95% CI, MDE. 그룹이 5개 미만이면 결론 불가로 둔다.
- 지표 정의: KDoc **엄격 presence** = 사람이 검증한 `text_present` test 중, test 문자열이 페이지 출력(줄을 개행으로 이은 텍스트)에 정규화 후 부분문자열 편집 거리 `max_diffs` 이하로 나타나는 비율(공백 포함, Myers 근사 매칭). **공백 무시 presence**는 양쪽에서 공백을 지운 같은 계산.
- 지연 근거: **legacy_full repeat 3 run(`c3f205`)만** 쓴다(§5). dev·validation은 repeat 1이라 정확도 근거로만 쓴다.
- 작성일: 2026-12-03

## 1. Final Blind Test (1회 개봉, 결과를 보고 설정을 바꾸지 않음)

| 세트 | 지표 | v0.1 | v0.2 | 차이 [95% CI] | MDE | 그룹 |
|---|---|---|---|---|---|---|
| **KDoc blind (한국어 실문서, 44페이지)** | 엄격 presence | 0.4306 | **0.5861** | **+15.56pt [+9.62, +24.00]** | 10.45 | 44 |
| | 공백 무시 presence | 0.7806 | 0.7806 | 0 (동일) | – | 44 |
| | 숫자 presence | 0.3727 | 0.5318 | +15.91pt [+8.47, +28.47] | 14.85 | 44 |
| 영어 blind (DocLayNet 1문서 20페이지) | aligned CER | 0.0020 | 0.0020 | 0 (페이지 텍스트 20/20 동일) | – | **1 → 결론 불가** |

- CPU와 CUDA의 지표값은 같다. v0.2의 CPU·CUDA 페이지 텍스트는 64/64 같다.
- v0.1 대비 v0.2에서 바뀐 페이지는 KDoc 42/44, 영어 0/20이다.
- **결론**: 개발 중 한 번도 보지 않은 한국어 실문서에서 v0.2의 개선(+15.6pt, CI 0 제외)이 재현된다.
  - 이득은 띄어쓰기에서 온다(공백 무시 presence 동일).
  - 영어 blind는 1문서라 경향으로만 본다. 영어는 보정하지 않으므로 출력이 같다.

## 2. 정확도 — 프로필별 (v0.1 → v0.2, CPU = CUDA)

| 프로필 · 세트 | 지표 | v0.1 | v0.2 | 차이 [95% CI] | 그룹 |
|---|---|---|---|---|---|
| legacy KDoc (48p) | 엄격 presence | 0.4745 | **0.6022** | +12.77pt [+7.32, +18.26] | 44 |
| legacy KDoc | 숫자 presence | 0.3000 | 0.4909 | +19.09pt [+9.52, +27.93] | 44 |
| legacy KDoc | 공백 무시 | 0.8102 | 0.8102 | 0 | 44 |
| legacy DocLayNet (40p) | aligned CER | 0.1809 | 0.1809 | 0 (동일) | 11 |
| legacy smoke (24p, 합성) | aligned CER | 0.1170 | 0.0823 | −3.47pt [−6.93, −1.00] | 24 |
| dev KDoc (Tuning) | 엄격 presence | 0.3563 | 0.5172 | +16.09pt [+9.78, +24.46] | 28 |
| dev smoke | aligned CER | 0.1391 | 0.1051 | −3.40pt [−8.40, −0.08] | 12 |
| validation KDoc | 엄격 presence | 0.3934 | 0.5180 | +12.46pt [+7.29, +18.15] | 43 |
| validation KDoc | 숫자 presence | 0.2466 | 0.3973 | +15.07pt [+7.38, +23.64] | 43 |
| dev·validation DocLayNet v0.2 | aligned CER | 0.2786 / 0.4461 | 같음 | 0 | 2 (결론 불가) |

## 3. 언어별·문서 유형별 (legacy_full, 합의 비율)

| 언어 / 유형 | 지표 | v0.1 | v0.2 |
|---|---|---|---|
| 한국어 실문서 KDoc 전체 | 엄격 | 0.475 | 0.602 |
| └ Manuals / Notices / Reports / Statistics | 엄격 | 0.487 / 0.476 / 0.270 / 0.589 | 0.645 / 0.533 / 0.459 / 0.768 |
| 한국어 합성 smoke ko | CER | 0.342 | 0.225 |
| 혼합 smoke mixed | CER | 0.015 | 0.003 |
| 영어 합성 smoke en | CER | 0.077 | 0.077 |
| 영어 실문서 DocLayNet (manuals / patents_ep / patents_euv) | CER | 0.246 / 0.175 / 0.147 | 같음 |
| smoke 유형: scanned / low_res / skewed / receipt | CER | 0.289 / 0.284 / 0.061 / 0.025 | 0.025 / 0.056 / 0.012 / 0.000 |
| smoke 유형: rotated_90 / table_doc / invoice | CER | 0.154 / 0.760 / 0.648 | 0.154 / 0.760 / 0.644 |

- 합성 한국어 페이지(스캔·저해상도)에서 CER이 크게 줄었다. 공백 누락이 몰려 있던 유형이다.
- 회전·표·송장 유형의 큰 CER은 그대로다. 읽기 순서·검출 문제라서 v0.2 범위 밖이다.

## 4. 재현성

| 비교 | 텍스트 | 좌표 |
|---|---|---|
| Frozen v0.1 CUDA(`0c3925`) ↔ Stage E v0.1 CUDA | 112/112 | 112/112 |
| Frozen v0.1 CPU(`0814ea`) ↔ Stage E v0.1 CPU | 112/112 | 112/112 |
| v0.2-B CUDA·CPU(`74f577`) ↔ Stage E v0.2 | 112/112 | 112/112 |

## 5. 지연·처리량 (legacy_full, repeat 3, 페이지 중앙값의 P50 / P95, ms)

| 시스템 | smoke | DocLayNet | KDoc | 디코딩 ms/page (KDoc) |
|---|---|---|---|---|
| v0.1 CUDA | 267 / 341 | 606 / 1,658 | 823 / 4,805 | 36.7 |
| **v0.2 CUDA** | 283 / 340 | 586 / 1,699 | 886 / 4,747 | 81.1 |
| v0.1 CPU | 1,900 / 2,248 | 2,360 / 4,305 | 2,596 / 6,780 | 64.3 |
| **v0.2 CPU** | 1,882 / 2,320 | 2,339 / 4,289 | 2,667 / 7,004 | 155.3 |

같은 페이지 짝 중앙값(v0.2/v0.1 − 1):

| 장치 | 전체 | smoke | DocLayNet | KDoc |
|---|---|---|---|---|
| CUDA | −0.0% | +4.8% | −3.6% | +3.4% |
| CPU | +0.7% | +0.5% | −1.3% | +2.0% |

처리량(pages/s), v0.1 → v0.2:
- CUDA: smoke 3.76 → 3.65, DocLayNet 1.23 → 1.27, KDoc 0.81 → 0.79
- CPU: 0.55 / 0.37 / 0.32 → 0.55 / 0.37 / 0.32

**판정**: 전체 페이지 지연 차이는 0–1%다. 한국어 페이지에서 디코딩이 늘었다(KDoc CUDA +44 ms, CPU +91 ms/page). 그래도 KDoc 페이지 짝 중앙값은 +2–3%다.

## 6. 메모리 (legacy_full, 장치 전체 VRAM Δ와 peak RSS, run.json)

| 시스템 | peak VRAM Δ | peak RSS | 로드 |
|---|---|---|---|
| v0.1 CUDA | 4,800 MB | 2,173 MB | 1.5 s |
| v0.2 CUDA | 4,696 MB | 2,190 MB | 1.1 s |
| v0.1 CPU | – (50 MB) | 4,108 MB | 0.5 s |
| v0.2 CPU | – (67 MB) | 4,107 MB | 0.5 s |

- 모델과 런타임이 같으므로 메모리는 같은 수준이다(차이는 측정 변동).
- VRAM은 WDDM 장치 전체 값이고 같은 프로세스에서 순서대로 쟀다. 원인 분석은 R-016을 보라.

## 7. 다른 구현 (기존 결과 재사용, 같은 조건이 아님 — 참고용)

| 시스템 | KDoc 엄격 | KDoc P50 / P95 (ms) | 출처·제한 |
|---|---|---|---|
| 공식 PaddleOCR GPU (paddle 3.3.1) | 47.4% | 642 / 1,720 | R-010 Frozen run `41069a`(repeat 3). **별도 세션(2026-12-01) 참고값**이고 같은 세션 비교가 아니다 |
| 공식 PaddleOCR CPU | 47.4% | 25,769 / 57,209 | R-007, **oneDNN 꺼짐(Paddle 3.3.1 충돌), repeat 1** — 속도 비교에 쓰지 않는다 |
| RapidOCR 3.10 CPU (같은 ONNX·사전) | 48.2% | 3,097 / 7,478 | R-007 §5.1, repeat 3 |
| DocOCR v0.1 CUDA / CPU | 47.4% | 823 / 4,805 · 2,596 / 6,780 | 이번 측정 |
| **DocOCR v0.2 CUDA / CPU** | **60.2%** | 886 / 4,747 · 2,667 / 7,004 | 이번 측정 |

- 같은 가중치의 네 경로(공식 CPU·GPU, DocOCR CPU·CUDA)는 v0.1에서 정확도가 같았다(47.4%).
- v0.2의 한국어 공백 보정이 이 차이를 만든다.
- 공식 GPU의 KDoc P50(642 ms)은 별도 세션 참고값이다. 이번 세션 DocOCR(823–886 ms)과 단순 비교하면 약 25% 빠르지만, 같은 조건 비교가 아니다.
- 공식 구현과 RapidOCR은 이번 단계에서 다시 재지 않았다(D4: 기존 결과 재사용).

## 8. 한계

- 영어 blind는 1문서다. 영어 결과는 경향으로만 본다(영어 평가셋 보강은 향후 과제).
- DocLayNet v0.2 프로필은 2그룹이라 CI가 없다. 영어 비열등 근거는 legacy DocLayNet(11그룹, 출력 동일)이다.
- 지연은 데스크톱 GPU 앱이 켜진 상태의 값이다. 다른 구현과의 지연 비교는 세션이 다르다.
- KDoc의 근접 오류·사전 밖 문자·누락(R-011)은 v0.2에서도 그대로다(`OCR_FAILURE_CASES.md`).
