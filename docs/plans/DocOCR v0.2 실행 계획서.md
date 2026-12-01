# DocOCR v0.2 실행 계획서 (승인 요청안)

- 작성: 2026-12-01, Architect 역할, **읽기 전용 점검 후 작성** (저장소 변경 없음)
- 기준 요구서: `<주인 로컬 문서 폴더>\DocOCR v0.2.txt` (§1–§32 전체)
- 기준 저장소: `<저장소 루트>`, `main` = `origin/main` = `e337daa`, 작업 트리 깨끗함(`git status` 변경 없음)
- 이 문서는 계획이다. 구현·실험·다운로드는 주인 승인 뒤에 시작한다.

---

## 0. 한 화면 요약

### 0.1 핵심 발견 (계획을 바꾸는 사실 5가지)

1. **v0.1 측정 run 8개가 모두 커밋 전 작업 트리에서 실행됐다.** `run.json`의 기록이 전부 `git_commit=6b8e49d6, dirty=True`다. 코드는 그 뒤 `a59ffe7`~`e337daa`로 커밋됐다. 그래서 "커밋에서 재현 가능한 Baseline"은 아직 증명되지 않았다. Stage A에서 깨끗한 커밋으로 DocOCR CPU/CUDA를 다시 측정해야 한다(약 30분).
2. **KDoc 48장은 원본 문서 44개에서 나왔다.** 또 KDoc 전체 849장 중 110장이 이 44개 원본과 `source_url`이 같다. 문서 단위 분할에서 `source_url`을 그룹 키로 쓰지 않으면 누수가 생긴다. 849장은 원본 문서 320개에 해당한다.
3. **DocLayNet 40장은 원본 문서 11개에서 나왔다.** 한 문서가 13장을 차지한다. 이미 받은 shard 4(266 MB)에 이 11개 문서 밖의 영어 페이지가 더 있다. **추가 다운로드 없이** Tuning 세트를 만들 수 있다. 다만 GT는 PDF 텍스트 레이어에서 자동 생성했고 사람이 검증하지 않았다.
4. **Smart App Control(SAC) 간헐 차단을 오늘 다시 재현했다.** ML env pytest 1회차에서 `numpy.random.mtrand` DLL이 "애플리케이션 제어 정책"으로 차단되어 1건이 실패했다(27.0 s). 2회차는 201개 모두 통과했다(5.7 s). v0.1 체크포인트에서 이름을 확보하지 못한 core pytest 1회 실패(24.7 s)와 같은 패턴이다. 측정 재현성 정책이 필요하다(결정 D5).
5. **다운로드 여유는 그대로 약 1.2 GB다.** uv 캐시는 원장에서 처음부터 "설치본과 중복되는 로컬 사본이라 합계에 더하지 않는다"고 적혀 있었다. 그래서 캐시를 비워도 예산은 늘지 않는다. 현재 캐시 크기는 0 B로 측정했다. 대신 앞으로 환경을 다시 만들면 전부 다시 받아야 한다.

### 0.2 단계와 주요 산출물

| 단계 | 핵심 산출물 | 예상 기간 (에이전트 작업일, 측정 대기 포함) |
|---|---|---|
| **A. Baseline Freeze & 인프라** | 깨끗한 커밋에서 다시 측정한 v0.1 Baseline(메타데이터 15항목), 평가 프로필 Smoke/Dev/Full과 고정 manifest, 문서 단위 Tuning/Held-out 분할, Prediction Cache·Resume·중복 실행 방지, Jamo CER·GT-crop 인식 전용 평가·paired bootstrap, `experiments/` 레지스트리, 오류 분류 확장, 경쟁 조사 보강 | 4–6일 |
| **B. 정확도 (Numerical Parity & Accuracy)** | EXP-003(crop 경계·parity), EXP-004(디코딩·공백 보정), **EXP-009(Adaptive Resolution, D단계에서 앞당김)**, EXP-002(축소) | 5–8일 |
| **C. 런타임** | EXP-007(ORT: 스레드·arena·VRAM·출력 축소), EXP-008(FP16 GPU → INT8 CPU), EXP-005+006(통합, 축소) | 3–5일 |
| **D. 적응형** | EXP-010(Confidence Calibration), EXP-011(Selective Retry) | 3–5일 |
| **E. 통합** | 채택 항목 통합, Full 프로필 CPU/GPU 비교, 회귀 테스트, 라이선스 감사, v0.2 RC(로컬 태그), C++ 이식 노트, 최종 보고서 | 2–3일 |

### 0.3 추천 우선순위 (요구서 §29의 순서에서 근거를 가지고 변경)

| 순위 | 실험 | 근거 (v0.1 실측) |
|---|---|---|
| 1 | **EXP-004 디코딩 + 공백 보정** | KDoc 실패의 54%가 띄어쓰기다. beam(폭 8)이 이미 +4.1pt를 보였다. 다만 페이지당 +0.2–0.8 s가 든다 → 선택적 beam과 공백 재보정 |
| 1 | **EXP-003 Crop 경계** (A·B·C·D·F·G) | 1 px 차이로 줄 텍스트 6–11%가 바뀌고, 그 차이는 대부분 공백과 기호다. 1순위인 공백 문제와 원인이 겹친다. 요구서도 초기 우선순위로 지정했다 |
| 2 | **EXP-009 Adaptive Resolution** (D → B로 앞당김) | CPU 시간의 45%가 det이고, max960으로 9배 빨라진다. 그런데 정확도 효과가 데이터셋마다 반대다(DLN E2E +2.0, KDoc −4.3pt). 정확도와 속도를 함께 얻을 수 있는 가장 큰 후보다 |
| 3 | **EXP-007 ORT 런타임** | CPU 8스레드로 −15–47%를 이미 실측했다(채택만 남음). DocOCR CUDA의 VRAM이 공식의 1.7–3.3배(KDoc 4.84 GB)인데 원인을 검증하지 않았다 |
| 3 | **EXP-008 FP16 (GPU)** | CUDA rec_infer가 40–62%이고 Conv가 71%다. 전송과 알고리즘 탐색은 원인에서 배제됐다. 도구가 이미 설치되어 있다(`onnxruntime.transformers.float16`) |
| 4 | EXP-010 → EXP-011 | 앞 실험의 결과를 조합하는 단계라서 순서를 유지한다 |
| 5 (축소) | EXP-002 검출 파라미터 | det H는 IoU 0.3 기준 98.4(smoke)이고, 0.5에서 낮은 이유는 GT 단위 차이다. 파라미터 탐색 효과가 작을 것으로 보이고, 자동 GT에 과적합할 위험이 있다 |
| 5 (축소) | EXP-005 + EXP-006 통합 | 종횡비 정렬은 이미 있다(패딩 −49%). E6에서 CPU는 bs1≈bs6, CUDA는 bs6에서 포화된다. 남은 이득이 작다 |
| 보류 후보 | EXP-001 Adaptive Preprocessing | 입력이 200 DPI 렌더라 품질 문제가 적다. 한글 문자 오류율은 0.41%이고 실패 원인은 공백과 사전이다. Stage A 품질 지표가 품질 관련 실패를 보여줄 때만 축소 실행한다 |
| 보류 | TensorRT EP, INT8 정적 양자화의 KDoc 보정 데이터 | TensorRT 라이브러리 다운로드가 예산을 넘는다(미설치 확인). 보정 데이터는 D1에 따른다 |

### 0.4 주인 결정이 필요한 항목 (상세는 §6)

| # | 결정 | 추천 |
|---|---|---|
| D1 | KDoc을 튜닝에 써도 되는가 + 겹치지 않는 KDoc PDF 약 150–200장 추가(약 50–70 MB 추정) | **승인 권장.** 기존 48장은 Held-out으로 고정하고, 원본 문서(`source_url`)가 겹치지 않는 PDF를 Tuning/Dev로 쓴다 |
| D2 | RapidOCR GPU 측정 | **측정하지 않고 "미측정(사유)"으로 기록 권장.** 예산을 넘고(2.3 GB > 1.2 GB), 같은 ONNX와 같은 ORT CUDA EP라서 모델 연산이 같다 |
| D3 | 남은 예산 1.2 GB의 용도 | KDoc 추가분과 소형 도구만 쓴다. Paddle 다른 버전(0.7 GB)과 TensorRT는 쓰지 않는다 |
| D4 | 공식 CPU를 repeat 3으로 다시 측정할지 (약 3시간) | 하지 않고 v0.1 수치와 주의 문구를 유지한다 |
| D5 | SAC 간헐 차단 대응 | 시스템 설정은 그대로 두고 "실패 기록 + 1회 재실행 + 로그 첨부" 정책을 쓴다. 측정 중 GPU 사용 앱 종료 |
| D6 | A1: product 프로필 근거 기준 | v0.2 연구 동안은 benchmark 프로필을 유지한다. RC 전에 결정 |
| D7 | 외부 띄어쓰기 LM, 사전 확장 | v0.2에서는 CTC 내부 방법만 쓴다. 외부 LM은 라이선스 조사만 한다 |
| D8 | 로컬 커밋 단위, 독립 리뷰 시점, push | 작업 단위로 로컬 커밋하고, A·B·E 끝에 독립 리뷰. push는 단계마다 주인 승인 |
| D9 | 실패 사례 이미지를 문서에 넣는 범위 (KDoc 공공누리 출처 표시) | 저장소에는 합성(smoke)과 DocLayNet crop만 넣는다. KDoc은 id로만 참조한다 |

---

## 1. 현재 상태 점검표 (요구서 §2 기준, 2026-12-01 실측)

### 1.1 요구서 §2 항목

| 항목 | 상태 | 근거 |
|---|---|---|
| CLAUDE.md | ✅ 있음 | 규칙 8개. 커밋 규칙(HyunJuHwan noreply, Co-Authored-By 금지, 파일 골라 stage) 반영됨 |
| AGENTS.md | ✅ 있음 | 에이전트 3종(research/evaluation/reviewer), 병렬 규칙 |
| ROADMAP | ✅ `docs/ROADMAP.md` | M4 진행 중, R-OCR/R-NAT 트랙. **v0.2 항목은 아직 없다** |
| ARCHITECTURE | ✅ `docs/ARCHITECTURE.md` | §8 DocOCR v0.1, §9 장기 모듈 |
| ADR | ✅ `docs/adr/0001–0012` | ADR-0012 DocOCR v0.1 |
| RESEARCH | ✅ `docs/RESEARCH.md`, `docs/research/` 노트 8개 + TEMPLATE | R-003~R-008 |
| COMPETITIVE_RESEARCH | ⚠ 부분 | `docs/research/COMPETITIVE_RESEARCH.md`. RapidOCR/RapidOCRLite/docling/Recognizers-Text/ePapyrus는 있다. **OpenOCR은 표 한 줄 수준이고, Upstage Document AI, Reducto, google/langextract는 없다.** RapidOCR의 polygon scoring·unclip·resize·padding 코드 수준 비교도 부분적이다 |
| 체크포인트·작업 기록 | ✅ | `docs/CHECKPOINT_DOCOCR_V01.md`, `CHECKPOINT_PHASE1_M3.md`, `CHECKPOINT_PHASE0.md` |
| OCR Pipeline | ✅ | `ocr/`(전처리, DB, crop, CTC, 후처리), `pipeline/dococr.py` |
| Model Adapter | ✅ | `adapters/ocr/ppocr_onnx.py`(공통 로더: 게이트 + 해시 검증), `tesseract_cli.py` |
| Evaluation Harness | ✅ (v0.2 요구 일부 없음, §1.2) | `evaluation/ocr_bench.py`, `ocr_parity.py`, `ocr_profile.py`, `ocr_coldstart.py`, `ocr_analysis.py`, `ocr_report.py`, `rescore` |
| Benchmark Report | ✅ | `evaluation/reports/OCR-BASELINE-v0.1.md`, `docs/research/OCR_BASELINE_REPORT.md` |
| Git 상태 | ✅ 깨끗함 | `main...origin/main`, HEAD `e337daa`. 변경과 미추적 파일 없음 |
| 테스트 결과 | ⚠ 간헐 실패 1건 (SAC) | ML env `pytest tests/unit`: **1회차 1 failed / 200 passed / 6 deselected (27.0 s)**. 실패는 `test_ocr_ctc.py::test_forward_algorithm_matches_brute_force`이고 원인은 `ImportError: DLL load failed while importing mtrand: 애플리케이션 제어 정책에서 이 파일을 차단했습니다`. **2회차 201 passed / 6 deselected (5.7 s).** core env, ruff, mypy, model/gpu 테스트는 이번에 실행하지 않았다(§9 미검증) |
| 현재 실행 중인 실험 | 없음 | python/docintel 프로세스 없음. GPU 사용 1,233 MiB / 사용률 25%는 데스크톱 앱(Chrome, Slack, Copilot, Edge WebView 등) 몫이다. **측정 중 VRAM Δ와 지연에 섞일 수 있다** |
| 원자료 `evaluation/reports/raw/` | ✅ 보존 (56.3 MB) | run 8개, `partial-…-killed`, `ort_profile/`, `crop_boundary.json`, `ocr_parity.json`, `ocr_profile.json`, `ocr_coldstart.json`, `ocr_analysis*.json`, `det_iou03.json`, bench 로그 7개. **git 제외라서 백업이 없다** → Stage A에서 해시 목록을 커밋하고 복사본 위치를 정한다 |
| RAM 표기 | ✅ 정정됨 | 문서에 남은 16 GB/15.8 GB 표기는 모두 "정정" 맥락이다(CLAUDE.md, ADR-0002, RESEARCH F16, CHECKPOINT_PHASE0). `TEXT_RECOGNITION.md:107`의 15.8%는 오류율이라 무관하다 |
| 환경 | ✅ | `.venv`(3.13), `.venv-ml`(3.12, torch 2.15 cu132, onnxruntime-gpu 1.32.0, onnx 1.23.2, opencv-headless 5.1), `.venv-ref`, `.venv-ref-gpu`(구축 완료), `.venv-rapid`. **scipy와 scikit-learn은 없다.** ORT FP16 변환기와 양자화 도구는 있다. TensorRT EP DLL(0.9 MB)은 있지만 TensorRT 런타임 라이브러리는 없다 |

### 1.2 v0.2 요구사항 대비 v0.1에 없는 것

| 요구 (§) | 상태 | 근거 / 비고 |
|---|---|---|
| Experiment Registry `experiments/` (§9) | ❌ 없음 | 디렉터리가 없다. 변형 시스템은 `ocr_bench.SYSTEMS`에 코드로 등록되어 있다(`dococr-cuda-beam` 등) |
| Smoke/Development/Full 프로필 + 고정 manifest (§8) | ❌ 없음 | `ocr bench`는 `--datasets`와 `--limit`만 있다. 데이터셋 manifest(`evaluation/datasets/*/manifest.json`)는 원천 파일 단위이고, 평가 샘플 목록(`samples.jsonl`)의 해시는 고정되어 있지 않다 |
| Prediction Cache (§8) | ❌ 없음 | 대신 `rescore`가 저장된 예측(`pages.jsonl`)에서 점수만 다시 계산한다(정확도 재평가용으로 일부 대체) |
| Checkpoint / Resume / 실험 실패 후 재개 (§8) | ❌ 없음 | `pages.jsonl`은 시스템×데이터셋마다 바로 기록되지만 이어서 실행하는 기능은 없다. 실패는 기록하고 계속 진행한다(리뷰 ⑥) |
| 중복 실행 방지 (§8) | ❌ 없음 | 락 없음. CPU·GPU 동시 측정 방지도 사람이 지키는 규칙뿐이다 |
| Model Session Reuse (§8) | ✅ | 시스템마다 한 번 로드하고 모든 데이터셋에서 재사용한다 |
| 문서별 처리 시간, 결과 자동 집계 (§8) | ✅ | 페이지별 `latency_ms`, `stages_ms`, `ocr report` |
| 단계별 진행률 (§8) | ⚠ 부분 | 시스템×데이터셋 단위 로그만 있다 |
| Jamo CER (§10, §24) | ⚠ 부분 | `metrics/text.py`의 `cer(unit="jamo")`가 있고 M3 harness(`benchmark.py:178`)는 쓴다. **OCR bench(`ocr_bench.score_sample`)와 aligned CER에는 없다** |
| Recognition-only (GT crop) 평가 (§23) | ❌ 없음 | smoke(정확한 quad)와 DocLayNet(병합 직사각형)에서 가능하다. KDoc은 박스가 없어서 불가능하다 |
| Tuning/Held-out 문서 단위 분할 (§13, §23) | ⚠ smoke만 | smoke는 seed 0이 tuning, 1이 eval이다(문서 24개, 12/12). DocLayNet과 KDoc은 manifest에 `usage: internal_eval`만 있다. **LICENSE_INVENTORY H.3: KDoc은 "평가 전용. 학습과 튜닝에 쓰지 않는다"** → D1. `records.py::assign_split`(문서 id 해시 분할)은 DocRouter용으로 이미 있다(재사용 가능) |
| 누수 방지(동일 문서·유사 이미지) (§23) | ❌ 없음 | KDoc `source_url`, DocLayNet `original_filename`으로 묶을 수 있다(§4). 이미지 근접 중복 검사는 없다 |
| Paired bootstrap (§23) | ❌ 없음 | 신뢰구간을 보고하지 않았다(BASELINE §9) |
| WER, Line Exact Match, Bounding IoU | ⚠ | WER과 page CER은 있다(smoke). Line exact match와 박스 IoU 분포는 aligned 매칭 결과에서 계산할 수 있지만 지표로 보고하지 않는다 |
| False Correction Rate (§24) | ❌ 없음 | Retry/보정 실험에서 필요하다 |
| Golden Artifact (§11) | ⚠ 부분 | `ocr parity`가 같은 입력으로 component를 비교한다(9페이지 + crop 48개). 산출물(prob map, crop, 텐서, logits)을 해시와 함께 고정 저장하지는 않는다 |
| 이미지 품질별 분석 (§10) | ⚠ 부분 | smoke의 `kind`(scanned, low_res, skewed 등)로만 나눈다. 품질 지표(blur, contrast, noise) 계산은 없다 |

### 1.3 Baseline 메타데이터 15항목 (요구서 §4) — v0.1 `run.json` 기준

| 항목 | 기록 여부 | 실제 기록 / 부족한 점 | 보강 방법 (Stage A-1) |
|---|---|---|---|
| Git Commit | ⚠ | 기록됨. 그러나 **8개 run 모두 `6b8e49d` dirty**다 | 깨끗한 커밋에서 다시 측정한다. dirty면 `git diff` 해시를 함께 기록하고 Baseline으로 인정하지 않는다 |
| Model Revision | ✅ | `det_revision`, `rec_revision` | – |
| Model Weight Hash | ⚠ 간접 | `verification.artifact_hashes = "verified"`만 있다. 실제 값은 `configs/models.lock.json`(커밋)에 있다 | run.json에 파일별 SHA-256 값을 직접 기록한다 |
| Dictionary Hash | ❌ | `charset_stats`(개수)만 있다. `inference.yml` 해시는 lock에 간접적으로 있다 | 실제로 쓰는 문자 목록(blank, 공백 포함 순서)의 SHA-256을 기록한다 |
| Dataset Revision | ⚠ | 원천 manifest에는 revision이 있지만 run.json에는 페이지 수, 언어, DPI만 있다 | `samples.jsonl`과 프로필 manifest의 SHA-256, 원천 revision |
| Dataset Manifest | ⚠ | 원천 파일 단위만 고정 | 프로필 manifest(샘플 id + 이미지 SHA-256 + GT SHA-256) |
| Runtime Version | ✅ | `environment.packages` | Paddle·RapidOCR 쪽은 자식 메타데이터로 있다. 그대로 둔다 |
| Execution Provider | ✅ | `det_ep`, `rec_ep` (실제 선택된 EP) | – |
| Hardware | ⚠ | `processor`, GPU(NVML) | RAM 용량, CPU 모델명, 드라이버, 전원 모드, SAC 상태를 추가한다 |
| Precision | ⚠ 암묵 | `cuda_tf32`만 있다. FP32는 암묵적이다 | `precision: fp32/fp16/int8` 필드를 명시한다 |
| Configuration | ✅ 대부분 | det limit, DB, decoder, batch, threads | 설정 전체를 dataclass dump로 기록하고 해시를 함께 남긴다 |
| Preprocessing Parameters | ⚠ | det limit만 있다 | rec 높이, 정규화 mean/std, 최대 폭, 보간 방식, crop 방식(DLT/cv2, 보간, border) |
| Postprocessing Parameters | ⚠ | DB 파라미터만 있다 | dedupe, `rec_score_thresh`, NFC, 읽기 순서 규칙 버전 |
| Random Seed | ❌ | 없음 | 추론은 결정적이라는 것(`"rng": "none"`)과 bootstrap/샘플링 seed를 명시한다 |
| Evaluation Protocol | ❌ | 코드에 암묵적으로만 있다 | `protocol_version`: IoU 0.5, ICDAR 2015 don't-care, presence(Myers) 정의, 정규화 규칙, warm-up과 repeat |

---

## 2. Stage A 상세 계획 — Baseline Freeze & 인프라

### 2.1 v0.1에서 재사용하는 것 (다시 만들지 않는다)

- 엔진과 알고리즘: `ocr/*`, `pipeline/dococr.py`, `adapters/ocr/ppocr_onnx.py`(게이트 + 해시 검증)
- 비교 경로 6종: 공식 CPU/GPU, DocOCR CPU/CUDA, RapidOCR CPU, Tesseract. 시스템 등록은 `ocr_bench.SYSTEMS`
- parity 도구(`ocr parity`), profiling(`ocr profile`, ORT profiler), cold start, crop 경계 분석(`ocr_analysis.crop_boundary_disagreement`), 디버그 시각화(`--debug-dir` 01–08)
- `rescore`(예측 저장본에서 점수 재계산), 보고서 자동 생성(`ocr report`)
- 문서 단위 결정적 분할 함수 `evaluation/records.py::assign_split`(salt 기반 해시)
- v0.1 측정 수치: **공식 CPU(oneDNN 끔, repeat 1), 공식 GPU, RapidOCR CPU, Tesseract, ablation은 다시 측정하지 않고 인용한다.** 같은 하드웨어이고, 정확도가 코드 변경과 무관함을 A-8에서 DocOCR 재측정으로 확인한다. 요구서 §5의 Preview 표는 v0.1 최종 수치(BASELINE §3)로 대체한다

### 2.2 새로 만드는 것 (작업 단위)

| ID | 작업 | 주요 파일 (소유 범위) | 산출물 |
|---|---|---|---|
| A-1 | Baseline 메타데이터 보강 (§1.3의 15항목) | `evaluation/ocr_bench.py`, `evaluation/benchmark.py::environment_metadata`, `pipeline/dococr.py::describe`, `adapters/ocr/ppocr_onnx.py`(사전 해시) | run.json에 `baseline_meta` 블록. 누락 항목이 있으면 테스트가 실패하게 한다 |
| A-2 | 평가 프로필과 분할 | 새 `evaluation/ocr_profiles.py`, `evaluation/profiles/*.json`(커밋), `ocr_data.py`(그룹 키 필드 추가), `scripts/fetch_kdoc_subset.py`(D1 승인 시 tuning 추출 옵션), `scripts/prepare_doclaynet_ocr.py`(tuning 페이지 추출 옵션) | Smoke/Dev/Full/HeldOut manifest(샘플 id, 이미지 SHA-256, GT SHA-256, 그룹 키, split). 누수 검사: 그룹 교차 0, 이미지 해시 중복 0, 근접 중복(dHash, numpy로 직접 구현) 보고 |
| A-3 | 지표와 통계 보강 | `evaluation/metrics/ocr.py`, `metrics/text.py`(재사용), 새 `evaluation/stats.py` | 줄 단위 aligned **Jamo CER**, Line Exact Match, 박스 IoU 분포, 문자 유형별(한글/라틴/숫자/기호/공백) 오류율 표준화, **문서 그룹 단위 paired bootstrap**(seed 기록, 10,000회), False Correction Rate 정의 |
| A-4 | GT-crop 인식 전용 평가 | 새 `evaluation/ocr_recog_eval.py`, CLI `docintel ocr receval` | smoke·DocLayNet의 GT 박스로 crop → 인식 CER/Jamo CER. **±1–2 px jitter 모드**(EXP-003의 측정 기반). KDoc은 박스가 없어 제외한다고 문서화 |
| A-5 | Cache·Resume·락 | `evaluation/ocr_bench.py`(A-1 다음, 같은 담당), 새 `evaluation/cache.py` | 캐시 키 = SHA-256(모델 파일 해시들 + 사전 해시 + 입력 이미지 해시 + 런타임·EP·버전 + 코드 버전(커밋 + dirty diff 해시) + 전후처리 설정 + 정밀도). 캐시는 정확도에만 쓰고 지연 행은 `cached=true`로 표시해 집계에서 뺀다. `--resume <run>`, 페이지 단위 진행률, **측정 락 파일**(CPU·GPU 측정 동시 실행 차단, 시간 측정 run끼리 상호 배제) |
| A-6 | Experiment Registry | 새 `experiments/registry.yaml`, `experiments/EXP-0xx-*/README.md`(요구 §9의 14개 필드), `config.yaml`, 결과 요약 json(소형, 커밋). 원자료는 `evaluation/reports/raw/`(git 제외) | 설정 기반 변형 시스템 `dococr@<config>`을 추가해 실험마다 `SYSTEMS`를 고치지 않게 한다. `docintel exp list/validate/report` |
| A-7 | 오류 분석 확장 | `evaluation/ocr_analysis.py`, `devtools/ocr_debug.py`(재사용) | §10 분류 18종 중 데이터로 판정 가능한 것을 자동 분류한다: 공백만, 사전 밖 문자, 자모 단위, 숫자, 기호, 혼합 언어, 검출 누락/오검출(박스 GT가 있는 세트), crop 경계(jitter로 판정), 잘림(경계 문자 누락), 인접 오염. 언어·문자 체계·문서 유형·**이미지 품질 지표**(Laplacian 분산, 대비, 노이즈 추정, 글자 높이)별 집계. 대표 사례 시각화. 판정 불가 유형(읽기 순서, 유니코드 정규화 등)은 수동 검토 표본으로 둔다 |
| A-8 | Baseline Freeze 재측정 | 측정만 (코드 변경 없음) | 깨끗한 커밋(A-1~A-5 커밋 뒤)에서 DocOCR CPU, CPU-t8, CUDA를 Full 프로필(=v0.1과 같은 112페이지), repeat 3으로 측정한다. **정확도가 v0.1과 같은지 확인한다**(차이가 있으면 원인 분석 전까지 Stage B를 시작하지 않는다). 공식 GPU는 같은 세션 조건 확보를 위해 다시 측정한다(약 5분). 결과는 `OCR-BASELINE-v0.1-frozen` 보고서로 남긴다 |
| A-9 | 단계별 profiling 갱신 | `ocr profile` 재사용 | Dev 프로필에서 단계별 P50/P95, 모델 로드, H2D/D2H(E4), VRAM. GPU 데스크톱 앱을 정리한 상태와 그렇지 않은 상태의 차이를 한 번 기록한다 |
| A-10 | 경쟁 조사 보강 (문서만) | `docs/research/COMPETITIVE_RESEARCH.md` (research 에이전트 담당 가능) | RapidOCR DB 후처리(polygon scoring 방식 fast/slow, unclip, 좌표 반올림, resize/pad/정규화) 코드 확인. RapidOCRLite parity CI. OpenOCR(CTC 디코더, SVTRv2, UniRec, ScriptMoE, 합성 데이터, 가중치·데이터 라이선스 각각). docling 계열, langextract, Upstage, Reducto(공개 정보만). [공개]/[코드 확인]/[실측] 표기, URL과 조회일 기록 |
| A-11 | 원자료 보존 | `evaluation/reports/raw/` 해시 목록(커밋) | v0.1 원자료(56 MB)의 파일별 SHA-256 목록을 커밋한다. 백업 복사 위치는 주인이 정한다(D8에 포함) |

### 2.3 RapidOCR GPU 측정 여부 (결정 D2)

- **필요성이 낮다.**
  - RapidOCR GPU 경로는 DocOCR과 **같은 ONNX(SHA-256 동일)를 같은 ORT CUDA EP로** 실행한다.
  - 그래서 모델 연산 부분은 DocOCR CUDA와 같다. 차이는 Python 전후처리와 세션 옵션뿐이다.
  - 그 차이는 CPU 비교(RapidOCR이 12–25% 느림, 정확도 동등)에서 이미 관찰했다.
  - GPU 측정으로 새로 알 수 있는 것은 "RapidOCR 전후처리가 GPU 경로에서 차지하는 비중" 정도다.
- **예산을 넘는다.** 원장 기준 CUDA pip 런타임이 약 2.3 GB인데 여유는 약 1.2 GB다.
- **대안**(승인 시, 약 0.2–0.3 GB 추정):
  - `.venv-rapid`에 onnxruntime-gpu 휠만 넣는다.
  - CUDA/cuDNN DLL은 `.venv-ml`의 torch 번들을 경로로 빌려 쓴다.
  - 단점: 환경 간 DLL 공유는 재현성이 약하고 SAC 차단 위험도 커진다. **권장하지 않는다.**
- **추천**: "미측정 — 사유: 예산 초과, 같은 가중치·같은 EP라 모델 연산 동일, 전후처리 차이는 CPU에서 측정됨"으로 기록한다. 요구서 §4의 "동일 모델 사용이 불가능하면 분리" 조항과는 상관없다. 동일 모델 사용은 가능했기 때문이다.

### 2.4 Stage A 완료 기준

- Baseline 메타데이터 15항목이 run.json에 모두 기록된다(테스트로 강제)
- 깨끗한 커밋에서 재측정한 DocOCR 정확도가 v0.1과 같다. 지연은 v0.1 대비 변동폭을 기록한다(이후 Regression Threshold 근거)
- 프로필 manifest와 split이 커밋되고, 누수 검사가 0건이다
- v0.1 결과에 대해 paired bootstrap 95% CI와 MDE(최소 검출 효과)를 계산한다. 예: beam의 +4.1pt가 유의한지
- `experiments/registry.yaml`에 EXP-001~011(+필요시 추가)이 "planned" 상태로 등록된다
- 오류 분석 보고서(OCR_ERROR_ANALYSIS.md)가 나오고, Stage B 이후 순서를 그 근거로 다시 확정한다(§3.0의 재검토 지점)

---

## 3. Stage B~E 실험 계획

### 3.0 공통 규칙

- **데이터 프로필** (§4에서 정의):
  - **Smoke**: 회귀 확인용, 10페이지, 수 분
  - **Dev**: 탐색용, Tuning 풀, 40–50페이지, GPU 우선
  - **Held-out**: 채택 판정에만 쓴다. 실험당 1회만 열어 본다
  - **Full**: v0.1과 같은 112페이지. 최종 비교와 CPU/GPU 성능
- **채택 기준 공통**:
  - 주 지표 1개를 사전 등록한다(registry에 기록).
  - Held-out에서 문서 그룹 단위 paired bootstrap 95% CI의 하한이 0보다 커야 한다.
  - 다른 데이터셋·언어에서 악화 폭이 Stage A에서 정한 Regression Threshold 안이어야 한다.
  - 지연·메모리 변화는 따로 보고한다. 한 점수로 합치지 않는다.
  - 여러 변형을 비교했다면 Held-out에는 Tuning에서 고른 1–2개만 올린다(다중 비교 억제).
- **재검토 지점**: Stage A의 오류 분석 결과가 아래 우선순위와 다르면(예: crop 경계 유형이 공백 실패의 작은 부분만 설명) 근거를 registry와 계획서에 기록하고 순서를 바꾼다.
- **소요 시간**: 에이전트 작업일 기준 대략값이다. GPU 측정은 Dev 프로필 1회에 수 분, Full CPU 1회에 약 15–20분이다(v0.1 지연에서 추정).

### 3.1 Stage B — 정확도

#### EXP-003 Crop Boundary Sensitivity & Numerical Parity (1순위)

| 항목 | 내용 |
|---|---|
| 가설 | H3-1: 공식 대비 줄 텍스트 불일치(6–11%)의 주원인은 crop 경계 차이(좌표 정수화)다. H3-2: 경계 여백 정책(고정, 상대, 비대칭)으로 ±1 px jitter에 대한 인식 불안정률을 30% 이상 줄일 수 있고, CER은 나빠지지 않는다. H3-3: 보간(crop warp, rec resize) 방식이 불안정률에 영향을 준다 |
| 세부 | **A** 같은 좌표에서 공식(cv2 `getPerspectiveTransform` + 정수 좌표)과 DocOCR(DLT, float) crop의 픽셀 차이와 rec 결과. Golden Artifact 저장(prob map, 폴리곤, crop, rec 입력 텐서, logits, 디코딩 텍스트, 고정 9페이지 + crop 48개. 해시는 커밋, 파일은 git 제외). **B** float / round / floor / ceil / 공식 int16 재현. **C** 고정 여백 0/1/2/4/8 px. **D** 글자 높이 비례 여백 k ∈ {0.05, 0.1, 0.15, 0.2}. **F** warp INTER_CUBIC/LINEAR/AREA × rec resize LINEAR/AREA/CUBIC. **G** 상하/좌우 비대칭. **E**(적응형)와 **H**(후보 선택)는 비용이 드는 다중 추론이므로 EXP-011에서 Retry 후보로 다룬다 |
| 데이터 | GT-crop 평가(A-4): smoke 전체(합성, 354줄) + DocLayNet **Tuning** 페이지. E2E 확인: Dev 프로필. 채택 판정: Held-out(KDoc 48 presence, DocLayNet 40 aligned CER) |
| 지표 | jitter 불안정률(같은 줄을 ±1–2 px로 흔들었을 때 텍스트가 바뀌는 비율), GT-crop CER/Jamo CER, 공백 오류율, 기호 오류율, E2E aligned CER, KDoc presence(엄격과 공백 무시), 공식 대비 줄 일치율, crop 시간 |
| 성공·채택 | 진단(A·B·F)은 채택 대상이 아니라 원인 판정 결과다. 정책(C·D·G)은 불안정률 −30% 이상, Held-out CER·presence 비악화(CI)일 때 기본값 후보로 올린다. 공식과의 비트 일치는 목표가 아니고 "parity 모드"(선택 설정)로만 제공한다 |
| 소요 | 2–3일 (A-4 jitter 도구가 있다는 전제) |
| 선행 | A-1~A-6 |
| 다운로드·라이선스 | 없음. 공식 crop 산술은 PaddleX(Apache-2.0) 사양을 읽고 다시 구현한다(복사 금지, 출처 기록) |
| 위험 | 인식 모델 자체가 경계에 민감해서 여백 정책만으로 효과가 작을 수 있다. 그러면 결론을 "민감도는 모델 특성"으로 기록하고 EXP-011(다중 crop 합의)로 넘긴다. 1–2 px 신호라서 jitter 표본이 작으면 잡음이 크므로 줄 단위 bootstrap을 쓴다 |

#### EXP-004 Recognition Decoding + 공백 보정 (1순위)

| 항목 | 내용 |
|---|---|
| 가설 | H4-1: CTC prefix beam의 +4.1pt(KDoc 엄격) 대부분은 confidence가 낮은 줄에서 나온다. 선택적 beam(최소 문자 conf < τ 또는 top-2 margin < m인 줄만)으로 이득의 80% 이상을 유지하면서 디코딩 비용을 25% 이하로 줄인다. H4-2: 공백 클래스 확률의 사후 보정(공백 logit bias 또는 blank↔space 임계값, Tuning 세트에서 1–2 파라미터 학습)으로 공백 오류율을 줄일 수 있다. H4-3: beam을 numpy로 벡터화하면 줄당 10.5 ms를 크게 줄인다 |
| 세부 | greedy / prefix beam(폭 4·8·16) / 선택적 beam / 공백 보정 × {greedy, beam}. CTC blank, 반복 문자, log-prob, prefix 확률, beam pruning 원리를 정리한다(CTC_DECODING.md 확장). 사전이나 LM은 쓰지 않는다(D7) |
| 데이터 | 파라미터 탐색: Dev(KDoc Tuning + DocLayNet Tuning + smoke tuning). 판정: Held-out |
| 지표 | KDoc presence 엄격(주 지표), 공백 오류율, CER/Jamo CER, 숫자·라틴 오류율(악화 감시: 혼합 언어와 숫자에 대한 잘못된 수정), 디코딩 ms/줄, 페이지 지연 |
| 성공·채택 | Held-out KDoc 엄격 통과율 상승(CI 하한 > 0), DocLayNet aligned CER 비악화, 디코딩 추가 비용 ≤ 페이지당 0.1 s(CUDA 경로) |
| 소요 | 2–3일 |
| 선행 | A-3(공백 오류율, bootstrap), A-6, D1(KDoc Tuning) |
| 다운로드·라이선스 | 없음. 알고리즘은 논문 기반 자체 구현(Graves 2006, Hannun 2014) |
| 위험 | 공백 보정은 데이터 분포(공문서 띄어쓰기 관행)에 과적합할 수 있다 → 문서 유형별 결과를 보고한다. 원문 덮어쓰기 금지 원칙: 보정은 디코딩 단계 설정이고, 원시 greedy 결과는 디버그와 provenance에 남긴다 |

#### EXP-009 Adaptive Resolution (2순위, Stage D에서 앞당김)

| 항목 | 내용 |
|---|---|
| 가설 | H9-1: 저해상도(max:960) 1차 검출의 박스 높이 분포로 페이지의 글자 크기를 추정할 수 있다. 작은 글자가 많은 페이지·영역만 고해상도로 다시 검출하면 min:64(원본)의 정확도(KDoc 47.4%)를 유지하면서 CPU det 시간을 50% 이상 줄일 수 있다. H9-2: DocLayNet에서 max:960이 준 E2E +2.0을 유지할 수 있다 |
| 세부 | 고정 해상도(min:64, max 736/960/1280/1600) → 동적(글자 높이 기반 limit 선택) → 영역 단위(작은 글자 영역만 crop해서 재검출) → confidence 기반 고해상도 재시도(EXP-011과 연결). Pareto frontier(정확도 × det 지연)를 그린다 |
| 데이터 | Dev → Held-out. 회전 페이지(smoke rotated_90)는 별도로 보고한다 |
| 지표 | det P/R/H, E2E H, KDoc presence, CPU·CUDA det_infer, 페이지 지연, 재검출 비율 |
| 성공·채택 | CPU 페이지 지연 −30% 이상이면서 Held-out 정확도 비악화. 또는 정확도 상승이면서 지연 비악화 |
| 소요 | 2일 |
| 선행 | A-5(캐시: 같은 det 설정을 반복 계산하지 않음), A-9 |
| 다운로드 | 없음 |
| 위험 | 글자 높이 추정이 표·도형에서 틀릴 수 있다. 재검출 박스 병합(중복, 경계 잘림)이 새 오류원이 된다 |

#### EXP-002 Text Detection Optimization (축소)

| 항목 | 내용 |
|---|---|
| 가설 | H2-1: DB thresh / box_thresh / unclip_ratio의 소규모 격자 탐색으로 E2E 지표가 개선될 수 있다. 단, det H(IoU 0.5)는 GT 단위 차이에 지배되므로 주 지표로 쓰지 않는다 |
| 세부 | thresh {0.2, 0.3, 0.4} × box {0.5, 0.6, 0.7} × unclip {1.3, 1.5, 1.8}, 최소 박스 크기, polygon scoring(fast vs 폴리곤 마스크), 점선 리더에서 줄이 쪼개지는 문제(DocLayNet) 진단 |
| 데이터 | **Tuning만**(Dev). Held-out은 최종 1개 설정만 확인한다 |
| 지표 | E2E H, aligned CER, presence(주 지표), det P/R/H, IoU 0.3/0.5, 위치 오차, det_postprocess 시간 |
| 채택 | Held-out 주 지표 CI 하한 > 0일 때만. 그렇지 않으면 "효과 없음"으로 기록한다 |
| 소요 | 1일 (캐시로 det만 다시 실행하면 rec도 다시 돌아야 하므로 GPU에서 한다) |
| 위험 | 자동 GT(DocLayNet) 관례에 과적합한다. 효과가 작을 가능성이 높다 |

#### EXP-001 Adaptive Image Preprocessing (보류 후보, 조건부 축소 실행)

- **보류 이유**
  - 평가 입력은 PDF를 200 DPI로 렌더한 이미지다(KDoc 공문서, DocLayNet born-digital).
  - 한글 문자 오류율은 0.41%이고, 실패의 주원인은 공백(54%)과 사전 밖 문자(15%)다. 전처리로 고칠 수 없는 문제다.
  - 모델이 학습한 분포를 해칠 위험이 있다(요구서 §12).
- **실행 조건**: A-7의 품질 지표 분석에서 "품질 저하 페이지의 실패 비중"이 의미 있게 크게 나오면 실행한다. 예: 저품질 사분위의 presence 실패율이 상위 사분위의 2배 이상.
- **실행 범위**:
  - 대상: smoke scanned/low_res/skewed(합성 6페이지)와 KDoc 스캔 유형
  - 기법: CLAHE, Otsu/adaptive threshold, deskew, 약한 denoise만
  - 각 기법을 따로 측정한 뒤 품질 지표 기반 선택 규칙을 만든다
- **위험**: 합성 저품질 페이지가 적어서(6페이지) 결론이 약하다. 실제 스캔 데이터가 필요하면 별도 데이터 승인 대상이다.

### 3.2 Stage C — 런타임

#### EXP-007 ONNX Runtime Optimization (3순위)

| 항목 | 내용 |
|---|---|
| 가설 | H7-1: CPU intra-op 8스레드(P-core 수)를 기본값으로 하면 이 PC에서 −15–47%다(이미 측정됨 → Dev/Full에서 확인 후 "하드웨어별 권장값" 설정으로 채택). H7-2: DocOCR CUDA의 VRAM 과다(공식의 1.7–3.3배)는 ORT arena 확장 전략(`kNextPowerOfTwo`)과 상한 미설정 때문이다 → `arena_extend_strategy=kSameAsRequested`와 `gpu_mem_limit`로 VRAM을 50% 이상 줄이고 지연은 5% 이내로 유지한다. H7-3: rec 그래프 끝에 ArgMax/TopK를 붙이면 D2H 전송(32.8 MB → 0.1 MB 미만)과 디코딩 시간이 줄어든다. H7-4: I/O binding은 전송 비중 7–8%라서 효과가 작다(검증 후 기각 예상) |
| 세부 | 스레드, inter-op, P/E-core(affinity는 시스템 설정을 바꾸지 않는 프로세스 수준만), memory arena, EP 옵션, cudaSync 위치(GPU 비동기 시간 측정 보정), CPU fallback과 전송 확인(ORT profiler), 페이지 간 파이프라이닝(CPU 전후처리와 GPU 추론 겹치기)은 시간이 남으면 한다 |
| 데이터 | Dev(지연), Full(최종). 정확도는 parity로 확인한다(출력 텐서 최대 오차, 텍스트 동일) |
| 지표 | P50/P95, 처리량, Peak VRAM Δ(같은 기준), Peak RAM, 단계별 시간, 전송 시간 |
| 채택 | 텍스트 결과가 같고(또는 parity 허용 오차 안) 지연이나 메모리가 개선되면 채택. 그래프 수정 모델은 "파생 아티팩트"로 해시를 기록하고 라이선스 고지(Apache-2.0 파생)를 유지한다 |
| 소요 | 2일 |
| 선행 | A-1, A-5(락), A-9 |
| 다운로드 | 없음 |
| 위험 | WDDM에서 VRAM은 장치 전체 값이라 데스크톱 앱 변동이 섞인다 → 측정 전 GPU 앱 정리 + 3회 반복 |

#### EXP-008 Model Quantization (3순위: FP16 GPU 먼저, INT8 CPU 다음)

| 항목 | 내용 |
|---|---|
| 가설 | H8-1: rec(와 det)를 FP16으로 변환하면 RTX 3050의 CUDA Conv 병목(71%)이 줄어 rec_infer가 30% 이상 빨라지고 VRAM이 줄어든다. 정확도 변화는 parity 허용 오차 안이다. H8-2: CPU INT8 동적/정적(QDQ) 양자화로 CPU det/rec가 빨라진다. 다만 depthwise conv가 많은 경량 모델이라 정확도 손실 위험이 있다 |
| 세부 | `onnxruntime.transformers.float16`(설치됨)으로 FP16 변환, `keep_io_types`, 민감 연산 블록리스트. `onnxruntime.quantization`(설치됨) 동적/정적, per-channel. 보정 데이터는 smoke 합성 + DocLayNet Tuning(CDLA-P)을 쓰고, KDoc Tuning은 D1에 따른다. 지원하지 않는 연산이 있으면 강제로 적용하지 않고 기록한다. **TensorRT EP는 보류**(TensorRT 런타임 미설치, 다운로드가 예산을 넘음) |
| 데이터 | Dev → Held-out(정확도), Full(지연) |
| 지표 | 모델 크기, CER/Jamo CER, Hmean, presence, 지연, 처리량, RAM, VRAM, CPU/GPU 출력 parity |
| 채택 | FP16: Held-out 정확도 비악화 + rec 지연 −20% 이상이면 CUDA 경로의 **선택 설정**으로 채택한다. 기본값으로 바꾸는 것은 CPU/GPU 결과 재현성(v0.1의 TF32 결정과 같은 기준)을 다시 판단한 뒤에 한다. INT8: 정확도 손실이 Regression Threshold 안일 때만 |
| 소요 | 2일 |
| 선행 | EXP-007(arena 설정이 VRAM 측정에 영향) |
| 다운로드·라이선스 | 없음. 변환 모델은 파생 아티팩트로 해시를 기록한다 |
| 위험 | FP16에서 CTC 확률 분포가 바뀌어 공백 판단이 흔들릴 수 있다(EXP-004와 상호작용) → EXP-004 채택 설정과 조합해서 다시 확인한다 |

#### EXP-005 + EXP-006 Dynamic Batching & Aspect Ratio Bucketing (통합, 축소)

- **축소 이유**: E6 실측에서 종횡비 정렬이 이미 패딩을 49% 줄였다. CPU는 bs1과 bs6이 같고 bs32는 2.5배 느리다. CUDA는 bs6에서 포화된다. 남은 이득이 작다.
- **남은 가치**: VRAM 상한 기반 배치(총 폭 × 배치 크기 상한)가 EXP-007의 VRAM 문제와 연결된다. 버킷 폭(320/640/960/…)으로 고정하면 cuDNN 커널 재사용과 arena 단편화가 줄어들 수 있다.
- **실행 범위**:
  - 고정 배치, 동적 배치, 메모리 인식 배치를 비교한다.
  - 버킷은 2–3개 설정만 본다.
  - 지표: rec 지연, E2E 지연, 처리량, Peak VRAM/RAM, OOM 횟수.
- **소요**: 1일. EXP-007 다음에 한다(같은 파일 `adapters/ocr/ppocr_onnx.py`).
- **보류 조건**: EXP-007 이후 VRAM 문제가 해결되고 지연 차이가 5% 이내면 "효과 없음"으로 기록하고 끝낸다.

### 3.3 Stage D — 적응형

#### EXP-010 Confidence Calibration

| 항목 | 내용 |
|---|---|
| 가설 | H10-1: 줄 단위 model_raw confidence(mean/min/geo-mean char prob)는 실제 정답 확률과 어긋나 있다(ECE > 0.05로 예상). temperature scaling이나 isotonic 회귀로 ECE를 절반 이하로 줄일 수 있다. H10-2: min char prob나 CTC sequence log-prob가 mean보다 오류 판별력(AUROC)이 높다 |
| 세부 | 줄 정답 레이블은 GT-crop 평가(smoke, DocLayNet Tuning)의 exact match에서 만든다. KDoc은 줄 박스가 없어서 presence 기반 근사 레이블만 가능하다 → 별도 표시. 검출 confidence와 인식 confidence, 문자 단위와 줄 단위를 구분한다. isotonic(PAV)은 직접 구현한다(scikit-learn 미설치, 의존성 추가 안 함). 결과는 UDR `Confidence(kind="calibrated", calibration_id=…)`에 담는다(스키마에 이미 있음, 변경 불필요) |
| 데이터 | **Calibration 세트(Tuning 풀 일부) ≠ Final Test(Held-out)**. Tuning 풀을 문서 그룹 단위로 tune/calib로 다시 나눈다 |
| 지표 | ECE, Brier, reliability diagram, risk-coverage, AUROC |
| 채택 | Held-out에서 ECE와 Brier 개선(CI). 모델·설정마다 calibrator를 따로 둔다(다른 모델의 raw confidence를 비교하지 않는다는 규칙 유지) |
| 소요 | 1.5–2일 |
| 선행 | A-4, Stage B·C에서 채택한 설정(설정이 바뀌면 다시 보정해야 함) |
| 위험 | 줄 레이블 표본이 작다(smoke 354줄 + DocLayNet Tuning). 언어별 보정은 표본 부족으로 불가능할 수 있다 → "미검증"으로 표기 |

#### EXP-011 Adaptive Selective Retry

| 항목 | 내용 |
|---|---|
| 가설 | H11-1: 보정된 confidence가 낮은 줄(하위 k%)만 다시 추론하면(대체 여백·보간 crop, 고해상도 영역 재검출, beam, 180° 회전) 페이지 추가 비용 ≤ 20%로 오류의 일부를 고칠 수 있다. 잘못된 수정 비율(False Correction Rate)은 고친 비율보다 충분히 낮다 |
| 세부 | 후보 = EXP-003 E/H(다중 crop 합의), EXP-004 beam, EXP-009 고해상도, 180° 방향(rec 점수 비교, 별도 모델 없이). 선택 기준 = 보정 confidence, det 품질, 글자 크기, 이미지 품질, 후보 간 불일치, 예상 비용. Retry 예산: 줄당 최대 1회, 페이지 예산 상한, 무한 재시도 금지. 기존 결과보다 낫다는 근거(합의 또는 보정 confidence 차이 임계)가 없으면 원래 결과를 유지하고 `UNCERTAIN`으로 남긴다. 변경 시 `Correction`에 원문을 보존한다 |
| 데이터 | Dev(정책 설계) → Held-out |
| 지표 | presence/CER 개선량, False Correction Rate, 재시도 비율, 추가 지연, UNCERTAIN 비율 |
| 채택 | Held-out에서 정확도 개선 CI 하한 > 0, FCR ≤ 개선 비율의 1/3(사전 등록 값, Stage A에서 확정), 추가 지연 ≤ 20% |
| 소요 | 2일 |
| 선행 | EXP-010 + Stage B의 후보 기법 중 효과가 검증된 것 |
| 위험 | 후보 기법이 모두 효과가 없으면 Retry도 효과가 없다 → 그 경우 "선택 재시도 기반만 구현, 기본 꺼짐"으로 기록한다 |

### 3.4 Stage E — 통합

1. 채택 항목을 `DocOCRConfig`의 기본값 또는 선택 설정으로 반영한다. 실험 설정과 Production Default를 분리한다(`configs/`에 v0.2 기본 프로필).
2. Combined Benchmark:
   - Full 프로필(112페이지)에서 DocOCR v0.1 설정과 v0.2 설정을 CPU·CUDA 각각 repeat 3으로 측정한다.
   - 공식 GPU는 같은 세션에서 다시 측정한다. 공식 CPU, RapidOCR CPU, Tesseract는 v0.1 수치를 인용하고 표기한다.
   - Held-out 결과는 bootstrap CI와 함께 보고한다.
3. Full Regression: core/ML pytest, model/gpu 테스트, 다국어 회귀(ko/en/mixed별 지표가 v0.1 대비 임계 안), parity 게이트(Golden Artifact 대비 허용 오차).
4. 라이선스 감사: `docintel license audit`, `check_wheel.py`, `fetch_models --verify`, 파생 모델 아티팩트(FP16 등) 기록.
5. v0.2 RC:
   - 로컬 태그(예: `dococr-v0.2-rc1`)를 만든다. push는 승인 후에 한다.
   - `docs/CHECKPOINT_DOCOCR_V02.md`, ADR(평가 프로토콜, 채택 기본값)을 쓴다.
6. C++ Native Runtime 이식 계획(`DOC_RUNTIME_MIGRATION_NOTES.md`): 이식 대상 알고리즘, Python 참조 구현, Golden Tensor/Output, parity 요구치, 메모리 소유권, 스레딩, 병목. 구현은 하지 않는다(R-NAT-0 툴체인은 시스템 설치 승인 사항이다).
7. 최종 보고서(요구서 §32 구조).

### 3.5 요구서 실험 목록 밖에서 기록만 할 것

- **사전 밖 문자(KDoc 실패의 15%)**
  - `「」`, `○`, 원문자, `■` 등은 모델이 출력할 수 없는 문자다.
  - 후처리 매핑은 원문 추측이 되므로(예: `[`→`「`) v0.2에서 하지 않는다.
  - 상한 효과(이 실패를 모두 고쳤을 때의 통과율)만 계산해 OCR_ERROR_ANALYSIS에 적는다. 근본 해결은 파인튜닝(R-OCR-4)이다.
  - 사전 누락 보고는 오픈소스 기여 후보로 정리한다.
- **읽기 순서(multi_column page CER 59%)**: 레이아웃 트랙(M4 heron)의 과제다. v0.2 범위 밖으로 기록한다.

---

## 4. 데이터 분할·평가 무결성 계획

### 4.1 현재 데이터 (실측)

| 세트 | 페이지 | 원본 문서(그룹) | GT 종류 | 라이선스·현재 용도 | 분할 가능성 |
|---|---|---|---|---|---|
| smoke (합성) | 24 (ko 10, en 4, mixed 10), 12종 × 2 seed | 24 (seed별 독립 생성) | 정확한 줄 quad + 읽기 순서 텍스트 (354줄) | 자체 생성, NanumGothic OFL / tuning + eval | 이미 분할됨: seed 0 = tuning 12, seed 1 = eval 12. 같은 템플릿이라 **유사 이미지 누수는 구조적으로 있다** → 합성은 기능 검증 전용으로 쓰고 채택 판정의 주 근거로 삼지 않는다. 생성기로 seed를 늘려 Tuning을 추가할 수 있다(다운로드 없음) |
| DocLayNet-en | 40 (manuals 15, patents 25) | **11** (euv 7, manuals 2, ep 2. 한 문서가 13페이지) | PDF 텍스트 셀을 줄로 병합(**자동, 사람 검증 아님**). 2,480줄. 읽기 순서 보장 없음 | CDLA-P-1.0 / internal_eval | 40장 안에서 나누면 그룹이 너무 적다(5/6). **이미 받은 shard 4의 다른 영어 페이지에서 11개 문서를 뺀 Tuning 세트를 새로 만드는 것을 권장한다**(다운로드 없음, 정확한 페이지 수는 A-2에서 확인) |
| KDoc-ko | 48 (4범주 × 12) | **44** (`source_url` 기준, 4쌍이 같은 원본) | 사람 검증 text_present 274건(박스 없음) | annotation CC BY 4.0, 문서 37 "제한없음" + 11 공공누리 1유형 / **평가 전용(H.3)** | 48장 안에서 나누면 Held-out이 줄어 통계력이 약해진다. **전체 849장(320개 원본) 중 48장의 원본 44개와 `source_url`이 겹치는 110장을 뺀 691장(276개 원본)이 후보다.** 메타데이터(text_present 6,290건 중 6,016건이 subset 밖)는 이미 받았고, PDF만 추가로 받으면 된다(D1) |

### 4.2 권장 분할안 (D1 승인 시)

| 프로필 | 구성 | 용도 |
|---|---|---|
| **Held-out (= v0.1 Full)** | KDoc 48 + DocLayNet 40 + smoke eval 12 | 채택 판정 전용. v0.1 수치와 직접 비교할 수 있다. 실험당 1회만 연다 |
| **Full** | v0.1과 같은 112페이지(smoke 24 포함) | 최종 CPU/GPU 성능과 v0.1 대비 비교표. smoke tuning seed 0이 섞이므로 정확도 판정은 Held-out 부분을 따로 보고한다 |
| **Dev (Tuning 풀)** | KDoc 신규 약 24–32장(범주별 6–8, 원본 그룹이 겹치지 않음) + DocLayNet 신규 약 12–16장(Tuning 문서) + smoke tuning 12 → 약 50페이지 | 알고리즘과 파라미터 탐색, GPU 우선 |
| **Tuning 예비 / Calibration** | KDoc 신규 나머지(약 100–150장)와 DocLayNet Tuning 나머지 | EXP-010 보정 세트, EXP-008 INT8 보정 데이터, Dev 교체용 |
| **Smoke** | Dev에서 고정 10페이지(ko 4, en 3, mixed 3) | 코드 변경 후 회귀 확인(수 분) |

- 그룹 키: KDoc `source_url`, DocLayNet `original_filename`(로그와 manifest에는 해시만 쓴다. 파일명은 남기지 않는다. SECURITY 규칙), smoke `doc_id`.
- 누수 검사(A-2):
  - 프로필 간 그룹 교집합 0
  - 이미지 SHA-256 중복 0
  - 근접 중복은 dHash 해밍거리 임계 이하인 쌍을 목록으로 보고하고 사람이 판정한다
- **D1을 거절하면**:
  - KDoc 48장을 `source_url` 그룹 단위로 Tuning 16 / Held-out 32로 나눈다(범주 층화).
  - 그러면 v0.1 Full과의 직접 비교는 Held-out 32장으로 한정되고 통계력이 약해진다(§4.3).
  - 이 경우 LICENSE_INVENTORY H.3의 "튜닝에 쓰지 않는다" 기록도 바꿔야 하므로, 결국 주인 결정이 필요하다.

### 4.3 표본 크기와 통계 한계

- **KDoc presence 274건**
  - 비독립 표본이다. 48페이지, 44개 원본에 몰려 있다.
  - 독립 이항으로 근사해도 통과율 47.4%의 95% 구간은 ±5.9pt다. 문서 군집 효과를 넣으면 더 넓다.
  - 대신 **같은 페이지를 두 설정으로 비교하는 paired 차이**는 분산이 훨씬 작다. 그래서 그룹 단위 paired bootstrap을 기본으로 한다.
  - v0.1 beam의 +4.1pt(공백-only 실패 78 → 68건)가 유의한지는 A-3에서 처음 계산한다(현재 미검증).
- **DocLayNet**
  - 11개 문서이고 한 문서가 13/40을 차지한다. 문서 단위 bootstrap의 실효 표본이 작다.
  - 범주별(manuals/patents) 결과는 경향으로만 보고한다.
- **smoke**: 합성이고 종류별 2장뿐이다. 회귀·기능 확인용이며 통계 판정에 쓰지 않는다.
- **혼합 언어 실문서가 없다.** 공개 혼합 문서셋 중 라이선스가 확인된 것이 없다(BASELINE §9). 합성 mixed 10장과 KDoc 안의 영문 혼용만 있다 → "혼합 언어 지원 검증"은 제한적이라고 명시한다.
- **지연 측정**: repeat 3, 같은 PC, 백그라운드 부하 통제 없음. A-8에서 재측정 변동폭을 구해 Regression Threshold(예: P50 ±max(5%, 관측 변동의 2배))로 쓴다.
- **다중 비교**: 실험마다 사전 등록한 주 지표 1개만 판정에 쓴다. 나머지 지표는 기술 통계로만 보고한다.

### 4.4 추가 데이터 후보 (다운로드는 모두 승인 필요)

| 후보 | 용량 | 라이선스 | 판단 |
|---|---|---|---|
| KDoc-OCRBench-V2 추가 PDF (겹치지 않는 원본 그룹) | 약 0.33 MB/장(전체 280.7 MB / 849장에서 추정) → 150–200장이면 약 50–70 MB | annotation CC BY 4.0, 문서는 공공누리 1유형 / 제한없음(파일별 licenses.csv) | **권장(D1).** 원장의 "승인 범주(라이선스 확인 완료)" 안이다. 예산 여유 1.2 GB 안에 든다 |
| DocLayNet shard 4의 다른 영어 페이지 | 0 (이미 보유) | CDLA-P-1.0 | **권장.** manifest의 `usage`에 tuning을 추가한다(라이선스상 허용) |
| smoke 생성기 추가 seed | 0 | 자체 | Tuning 보강용(합성) |
| 실제 스캔·저품질 한국어 문서 | 미정 | 미정 | EXP-001을 실행할 때만 필요하다. 후보 조사부터 승인을 받는다 |
| 혼합 언어 실문서 | 미정 | 미정 | v0.2에서는 조사만 한다 |

---

## 5. 작업 분할과 실행 방식

### 5.1 작업 단위와 병렬성

| 단위 | 소유 파일 | 병렬 가능 | 비고 |
|---|---|---|---|
| A-1 → A-5 | `evaluation/ocr_bench.py`, `benchmark.py`, `cache.py`(신규), `pipeline/dococr.py::describe`, `adapters/ocr/ppocr_onnx.py`(사전 해시만) | **순차** (같은 파일) | 메인 세션 담당 (adapter·pipeline을 건드림) |
| A-2 | `evaluation/ocr_profiles.py`(신규), `evaluation/profiles/`, `ocr_data.py`, `scripts/prepare_doclaynet_ocr.py`, `scripts/fetch_kdoc_subset.py` | A-1과 병렬 가능 | evaluation 에이전트. 다운로드 단계는 D1 승인 후 |
| A-3 | `evaluation/metrics/*`, `evaluation/stats.py`(신규), `tests/unit/test_metrics*` | 병렬 가능. 단 `ocr_bench.score_sample` 연결은 A-5 담당이 마지막에 한다 | evaluation 에이전트 |
| A-4 | `evaluation/ocr_recog_eval.py`(신규), `cli/ocr.py`(서브커맨드 추가) | 병렬 가능. `cli/ocr.py`는 A-6과 겹친다 → CLI 등록은 한 사람이 모아서 한다 | |
| A-6 | `experiments/`(신규), `cli/extra.py` 또는 신규 `cli/exp.py` | 병렬 가능 | |
| A-7 | `evaluation/ocr_analysis.py` | 병렬 가능 | |
| A-10 | `docs/research/COMPETITIVE_RESEARCH.md` | 완전 병렬 | research 에이전트 (문서만) |
| A-8, A-9 | 측정만 | **다른 측정과 동시 실행 금지** | A-1~A-6 커밋 뒤 |
| EXP-003 / EXP-004 | 003: `ocr/crop.py`, `ocr/preprocess.py`, 신규 `ocr/crop_policy.py`. 004: `ocr/ctc.py`, 디코더 설정 | 코드 작업은 병렬 가능(파일 분리). **측정은 직렬** | `pipeline/dococr.py` 설정 필드 추가는 한 사람이 모아서 한다 |
| EXP-009 | `ocr/detection.py`, `pipeline/dococr.py` | EXP-003/004 측정이 끝난 뒤 | |
| EXP-007 → 005/006 → 008 | `adapters/ocr/ppocr_onnx.py`, `runtime/onnx_session.py` | 순차 | GPU 측정 독점 |
| EXP-010 → 011 | 신규 `ocr/calibration.py`, 신규 `pipeline/retry.py` | 순차 | |

- **측정 규칙**
  - 시간 측정 run은 한 번에 하나만 돈다(A-5 측정 락으로 강제).
  - CPU 측정과 GPU 측정을 동시에 하지 않는다.
  - 측정 중에는 pytest나 빌드를 돌리지 않는다.
  - 캐시를 쓰는 정확도 전용 평가는 코드 작업과 겹쳐도 되지만 시간 측정 run과는 겹치지 않는다.
  - GPU 측정 전에 GPU를 쓰는 데스크톱 앱 상태를 기록한다. 가능하면 앱을 종료한다(주인 PC 사용과 충돌하므로 D5에서 확인).
- **UDR과 `core/interfaces.py`**: v0.2에서는 바꿀 필요가 없다. `Confidence.kind="calibrated"`, `calibration_id`, `Correction`, `ElementStatus.UNCERTAIN`이 이미 있다. 바꿔야 하면 메인 세션 한 곳에서만 고친다.

### 5.2 Quality Gate (작업 단위마다)

| 게이트 | 명령 | 언제 |
|---|---|---|
| lint | `uv run ruff check .` | 모든 단위 |
| type | `uv run mypy` (strict) | 모든 단위 |
| core 테스트 | `uv run pytest` (.venv, Py 3.13) | 모든 단위 |
| ML 테스트 | `.venv-ml\Scripts\python -B -m pytest -q tests/unit` | 모든 단위 |
| model·gpu 테스트 | `.venv-ml\Scripts\python -m pytest -m "model or gpu"` | 모델, 런타임, 파이프라인을 건드린 단위 + 단계 종료 |
| parity 게이트 | `docintel ocr parity` + Golden Artifact 비교 (A 이후) | ocr/·adapters/ 변경 |
| license | `uv run docintel license audit`, `uv run python scripts/check_wheel.py`, `fetch_models.py --verify` | 의존성·모델·데이터 변경, 단계 종료 |
| 실험 기록 | `docintel exp validate` (registry 필드 14개) | 실험 단위 종료 |
| SAC 대응 | 실패하면 출력 전체를 보존하고 1회 재실행한다. 재실행에서 통과하고 실패 원인이 "애플리케이션 제어 정책" DLL 차단이면 **두 결과를 모두** 보고서에 적는다. 다른 원인이면 실패로 처리한다 | 항상 |

### 5.3 로컬 커밋 단위 (push 없음)

- 규칙:
  - 작성자는 HyunJuHwan noreply, Co-Authored-By 줄 금지.
  - `git add <파일>`로 파일을 골라 stage하고, 커밋 전에 `git diff --cached`를 확인한다.
  - 메시지 형식은 `<영역> · <영역>: <무엇을 — 왜 · 세부>`.
- 단위(안):
  1. `eval: Baseline 메타데이터 15항목` (A-1)
  2. `eval · data: 평가 프로필·manifest·문서 단위 분할·누수 검사` (A-2)
  3. `eval: Jamo CER·Line EM·paired bootstrap` (A-3)
  4. `eval · cli: GT-crop 인식 전용 평가와 jitter` (A-4)
  5. `eval: 예측 캐시·resume·측정 락` (A-5)
  6. `experiments · cli: 실험 레지스트리` (A-6)
  7. `eval: 오류 분류 확장·품질 지표` (A-7)
  8. `docs: Baseline Freeze 재측정·오류 분석·경쟁 조사 보강` (A-8~A-11)
  9. 이후 실험마다 "구현 + 테스트" 커밋과 "결과 + 연구 노트" 커밋을 나눈다. 채택 결정(기본값 변경)은 별도 커밋으로 한다.
- 원자료(`evaluation/reports/raw/`)는 커밋하지 않는다. 요약 json과 해시 목록만 커밋한다.

### 5.4 독립 리뷰 시점 (read-only reviewer 또는 Codex)

1. **Stage A 종료 후**: 평가 인프라(캐시 키 완전성, 누수 검사, bootstrap 구현, 메타데이터). 이것이 틀리면 이후 모든 결론이 틀리므로 가장 중요하다.
2. **Stage B 채택 결정 전**: EXP-003/004/009의 Held-out 판정과 통계 처리.
3. **Stage E RC 전**: 통합 기본값, 회귀, 라이선스, 보고서 주장(같은 조건 비교인지).
- 리뷰 지적은 v0.1 방식대로 재현 테스트를 먼저 쓰고 고친다.

---

## 6. 주인 결정이 필요한 항목

| # | 항목 | 왜 필요한가 | 선택지 | 추천 | 결정하지 않으면 |
|---|---|---|---|---|---|
| **D1** | KDoc 튜닝 사용 + 추가 PDF 다운로드 | LICENSE_INVENTORY H.3에 "KDoc은 평가 전용, 튜닝에 쓰지 않음"이 기록되어 있다. 한국어 실문서 Tuning 세트가 없으면 §13 "Tuning만으로 탐색" 원칙을 지킬 수 없다 | (a) 원본 그룹이 겹치지 않는 PDF 150–200장(약 50–70 MB) 추가, 기존 48장은 Held-out 고정 (b) 기존 48장을 그룹 단위로 16/32 분할 (c) 한국어 Tuning 없이 합성과 영어만 사용 | **(a)** | (c)로 진행한다. 한국어 파라미터(공백 보정 등)를 합성 데이터에서만 고르게 되고, 실문서 과적합 검증이 약해진다 |
| **D2** | RapidOCR GPU 측정 | 요구서 §4 비교 경로 | (a) 미측정 기록 (b) 2.3 GB 설치(예산 초과 승인) (c) 0.2–0.3 GB 우회 설치(DLL 공유) | **(a)** | (a)로 간주하고 보고서에 "미측정(사유)"를 적는다 |
| **D3** | 다운로드 예산 | 여유 약 1.2 GB. uv 캐시는 원래 합계에 없었다. 환경을 다시 만들면 전부 다시 받아야 한다 | (a) 여유 안에서 KDoc 추가분만 쓰고 나머지 대형 설치 금지 (b) 예산 증액 | **(a)** | (a) |
| **D4** | 공식 CPU repeat 3 재측정 | v0.1 공식 CPU는 repeat 1이고 oneDNN이 꺼져 있다 | (a) 하지 않음(주의 문구 유지) (b) 약 3시간 측정 | **(a)**. oneDNN이 꺼진 값이라 대표 성능이 아니어서 다시 재도 의미가 작다 | (a) |
| **D5** | Smart App Control 간헐 차단 (기존 O8) | 오늘 pytest에서 다시 재현됐다(numpy mtrand). 측정 run이 중간에 실패하거나 지연이 왜곡될 수 있다 | (a) SAC 유지 + 실패 기록·1회 재실행·로그 첨부 정책 (b) SAC 끄기(시스템 변경. 다시 켜려면 OS 재설치가 필요할 수 있다고 알려져 있음, **미검증**) (c) 앱 예외 등록 가능 여부 조사 | **(a)**, 필요하면 (c)를 조사만 | (a)로 진행 |
| **D5-b** | 측정 중 GPU 사용 앱 | 현재 데스크톱 앱이 VRAM 1.2 GB를 쓰고 GPU 사용률이 25%다 | (a) 측정 시간대에 앱 종료 요청 (b) 그대로 측정하고 기록 | (a)를 Full 측정(A-8, E)에만 적용 | (b)로 측정하고 오차 요인으로 적는다 |
| **D6** | A1 product 프로필 근거 (기존 O2) | v0.2 기본값을 product 프로필로 쓸 수 있는지 | (a) RC 전까지 benchmark 유지 (b) HF 카드 메타데이터 + 원저장소 Apache-2.0을 근거로 인정 | **(a)**, RC 전에 결정 | v0.2 RC도 benchmark 프로필로만 실행된다(product 게이트 차단 유지) |
| **D7** | 외부 띄어쓰기 LM·사전 | 공백 실패가 가장 크다 | (a) v0.2는 CTC 내부 방법만, 외부 LM은 라이선스 조사만 (b) 외부 LM 실험 승인 | **(a)**. 공개 한국어 띄어쓰기 도구는 GPL/LGPL 계열이 많다고 알려져 있다(**미검증**, 개별 확인 필요). LM은 OCR 원문을 추측으로 덮어쓸 위험도 있다(§14) | (a) |
| **D8** | 커밋·리뷰·push·원자료 백업 | 규칙 확인 | 로컬 커밋 단위(§5.3), 리뷰 3회(§5.4), push는 단계 종료마다 승인 요청, raw 원자료 백업 위치 | 제안대로 | 로컬 커밋만 하고 push는 하지 않는다. 원자료는 단일 사본으로 남는다 |
| **D9** | 실패 사례 이미지와 출처 표시 (기존 O5) | OCR_FAILURE_CASES.md에 이미지를 넣으면 재배포가 된다 | (a) 합성과 DocLayNet crop만 저장소에 넣고 KDoc은 id만 (b) KDoc crop을 출처 표시와 함께 포함 | **(a)** | (a) |
| D10 | UDR `text_line` 유형 (기존 O4) | v0.2에는 필요 없다(UNKNOWN 유지) | 보류 | **보류** (레이아웃 마일스톤에서) | 영향 없음 |
| D11 | ePapyrus 비교 (기존 O6) | 외부 전송 | 하지 않음 | **하지 않음** (범위 밖) | 영향 없음 |
| D12 | LGPL 벤치마크 전용 (기존 O3) | 현재 상태 유지 확인 | 유지 | **유지** | 영향 없음 |
| D13 | 우선순위 변경 승인 | 요구서 §29 순서와 다름 | §0.3 순서 / 요구서 순서 | **§0.3 순서**. 단 Stage A 오류 분석 뒤 재확정 | 요구서 순서대로 한다. EXP-001/002를 축소 없이 먼저 수행하게 된다 |

---

## 7. 문서 계획 (요구서 §27)

`docs/research/`에 두고 TEMPLATE을 따른다(번호 R-009~). 이미 있는 주제는 새 문서에 복붙하지 않고 기존 노트를 확장하고 링크한다.

| 요구 문서 | 처리 | 내용 |
|---|---|---|
| COMPETITIVE_RESEARCH.md | **기존 확장** | A-10: OpenOCR, Upstage, Reducto, langextract, RapidOCR 후처리 코드 비교 |
| OCR_ERROR_ANALYSIS.md | **신규** | A-7 분류, 자모/음절 CER, 언어·문서 유형·품질별, 사전 밖 문자의 상한 효과 |
| OCR_NUMERICAL_PARITY.md | **신규** | parity 체계(목표 A·C), Golden Artifact 명세·해시, 허용 오차, CPU/GPU/TF32/FP16 parity. BASELINE §4와 TEXT_DETECTION §6은 링크하고 요약만 옮긴다 |
| OCR_CROP_SENSITIVITY.md | **신규** | EXP-003 B 목표: 원리(경계 → resize → CTC 프레임 정렬), 실험, 정책, 실패 |
| OCR_OPTIMIZATION_RESEARCH.md | **신규 (색인 + 원리 요약)** | 실험별 원리·수학·텐서 shape·복잡도. 상세는 주제 노트(CTC_DECODING, TEXT_DETECTION, ONNX_RUNTIME, TEXT_RECOGNITION)에 추가하고 여기서 연결한다 |
| OCR_EXPERIMENT_REPORT.md | **신규** | registry에서 자동 생성한 실험표 + 해설(가설, 결과, 개선량, 실패, 채택) |
| OCR_PERFORMANCE_COMPARISON.md | **신규** | v0.1 vs v0.2, CPU vs CPU, GPU vs GPU, 정확도-지연, RAM/VRAM, 언어·문서 유형별. **OCR_BASELINE_REPORT.md는 고정본으로 수정하지 않는다** |
| OCR_FAILURE_CASES.md | **신규** | 대표 실패 시각화(D9 범위), 원본 id와 좌표 연결 |
| DOC_RUNTIME_MIGRATION_NOTES.md | **신규** | Stage E 6번 항목 |
| (추가) CHECKPOINT_DOCOCR_V02.md, ADR-0013(v0.2 평가 프로토콜·프로필·분할), ADR-0014(채택 기본값) | 신규 | |
| (갱신) ROADMAP, ARCHITECTURE §8, BENCHMARK, LICENSE_INVENTORY(데이터 용도 변경, 파생 모델), DOWNLOAD_LEDGER, research/README 색인 | 갱신 | |
| (추가) 오픈소스 기여 후보 목록 (요구서 §28) | COMPETITIVE_RESEARCH §4를 확장하거나 `docs/research/OSS_CONTRIBUTION_CANDIDATES.md` 신규 | 재현 코드, 버전, 개선안, 라이선스. 외부 Issue·PR은 만들지 않는다 |

---

## 8. 위험과 범위 밖

### 8.1 위험

| 위험 | 영향 | 완화 |
|---|---|---|
| 실문서 표본이 작음 (KDoc 44그룹, DocLayNet 11그룹) | 작은 개선을 유의하게 판정하지 못한다 | paired bootstrap, 사전 등록 주 지표, D1로 Tuning 분리 |
| DocLayNet GT가 자동 생성 (텍스트 레이어, 셀 병합 규칙) | det/E2E 지표가 GT 관례를 반영한다 | 주 지표를 presence(KDoc, 사람 검증)와 aligned CER로 둔다. det H는 보조 지표 |
| SAC 간헐 DLL 차단 | 테스트·측정 실패, 지연 왜곡 | D5 정책, 실패 run 보존 |
| WDDM VRAM 측정이 장치 전체 값 | VRAM Δ에 다른 앱 변동이 섞임 | D5-b, 3회 반복, 기준값 기록 |
| 하이브리드 CPU 스케줄링·발열 | 지연 변동 | A-8에서 변동폭 측정, 순차 실행, 중앙값 |
| Tuning 과적합 / Held-out 반복 열람 | 낙관 편향 | Held-out은 실험당 1회, 열람 기록을 registry에 남김 |
| 원자료 단일 사본 | 분실 시 v0.1 재현 근거 손실 | A-11 해시 목록, D8 백업 |
| 예산 1.2 GB | TensorRT 등 불가 | D3, 보류 기록 |
| uv 캐시가 비어 있음 | 환경을 다시 만들면 대량 재다운로드(예산 계산 혼선) | v0.2 동안 기존 환경을 다시 만들지 않는다. 소형 패키지 추가만 허용하고 원장에 기록한다 |
| FP16/INT8과 공백 판단의 상호작용 | 정확도 회귀 | 조합 재검증(EXP-008 위험 항목) |
| 공식 PaddleOCR 대비 "빠르다" 주장 | 조건 불일치(oneDNN 끔, repeat 1) | 같은 장치·같은 조건일 때만 주장한다. 공식 CPU 비교에는 주의 문구를 필수로 붙인다 |

### 8.2 범위 밖 (이번 Milestone에서 하지 않음)

- C++ 전체 전환. R-NAT-0 툴체인 설치(시스템 설치 승인 사항)와 C++ 구현도 포함한다. 이식 계획 문서만 쓴다
- 대규모 파인튜닝과 모델 학습(R-OCR-4). 사전 확장도 포함한다
- 신규 의미 분석 모듈(DocSemantic, DocIndex 등), 외부 LM 기반 문장 보정
- Web UI, 상용 서비스
- 외부 Issue·PR 생성, push(승인 없이), 외부 서비스로 문서 전송(ePapyrus 등)
- 유료 API, 원격 GPU, TensorRT 설치, Paddle 다른 버전 설치, 대규모 데이터 다운로드
- 시스템 변경(CUDA/cuDNN/드라이버/전역 환경변수/WSL2/SAC 설정)
- 레이아웃 기반 읽기 순서(M4 heron 트랙)

---

## 9. 이번 점검에서 실행한 명령과 미검증 항목

### 9.1 실행한 명령 (모두 읽기 전용)

- `git log --oneline -15`, `git status -sb`, `git branch -a`, `git rev-parse HEAD origin/main` → `e337daa` 두 개 일치, 변경 없음
- 파일 읽기: 요구서 전체, `CLAUDE.md`, `AGENTS.md`, `docs/CHECKPOINT_DOCOCR_V01.md`, `docs/DOWNLOAD_LEDGER.md`, `docs/research/OCR_BASELINE_REPORT.md`, `COMPETITIVE_RESEARCH.md`, `ONNX_RUNTIME.md`(E5–E10), `ROADMAP.md`(후반), `LICENSE_INVENTORY.md` H절, `evaluation/ocr_bench.py`, `ocr_data.py`, `pipeline/dococr.py`(설정, describe), `adapters/ocr/ppocr_onnx.py`(검증부), `evaluation/datasets/doclaynet_v12_test/manifest.json`, 각 문서 헤더 목록, grep(Jamo/split/seed/cache, UDR Confidence, RAM 표기)
- 데이터 구성 집계: 스크래치 스크립트를 `python -B -I`로 실행했다. 저장소 밖에 있고 파일을 읽기만 한다
  - smoke 24/354줄
  - DocLayNet 40페이지/11문서
  - KDoc 48장/44 원본, 전체 849장/320 원본, 겹치는 110장, 후보 691장
- `run.json` 8개의 commit/dirty, raw 크기 56.3 MB, uv 캐시 크기 0 B, `.venv-ml` 패키지·ORT provider DLL, 디스크 여유 880 GB, 실행 중 프로세스(없음), `nvidia-smi`(1,233 MiB 사용, 25%)
- **테스트**: `.venv-ml\Scripts\python.exe -B -m pytest -q tests/unit -p no:cacheprovider`
  - 1회차: **1 failed, 200 passed, 6 deselected (27.03 s)**. `test_ocr_ctc.py::test_forward_algorithm_matches_brute_force`, `ImportError: DLL load failed while importing mtrand: 애플리케이션 제어 정책에서 이 파일을 차단했습니다`
  - 2회차: **201 passed, 6 deselected (5.73 s)**

### 9.2 미검증

- core env(.venv, Py 3.13) pytest, `ruff`, `mypy`, `-m "model or gpu"` 테스트(6개 deselected), license audit, `fetch_models --verify`: 이번에 실행하지 않았다
- DocLayNet shard 4 안의 사용 가능한 추가 영어 페이지 수: A-2에서 확인한다
- KDoc 추가 PDF의 정확한 용량: 평균(280.7 MB/849장)으로 추정했다
- RapidOCR GPU 우회 설치 용량(0.2–0.3 GB): onnxruntime-gpu 휠 크기 기억 기반 추정이다
- SAC를 끈 뒤 다시 켤 수 있는지, 공개 한국어 띄어쓰기 도구들의 라이선스: 확인하지 않았다
- v0.1 beam +4.1pt의 통계적 유의성: A-3에서 처음 계산한다
- 공식 GPU의 TF32/cuDNN 수학 모드(v0.1부터 미확인)
