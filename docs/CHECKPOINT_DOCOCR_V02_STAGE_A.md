# DocOCR v0.2 Stage A 체크포인트 — Baseline Freeze & 평가 인프라

- 일자: 2026-12-01
- 기준 문서: `docs/plans/`의 요구서 §1–§32, 실행 계획서, **승인 및 보완사항**(우선 적용)
- 시작 커밋 `e337daa` → Stage A 종료 커밋은 §2 표의 마지막 커밋. 모두 로컬 커밋이고 **push하지 않았다**
- 다음 단계: 코디네이터가 독립 리뷰(Codex, D8)를 붙인다. 리뷰 지적은 재현 테스트를 먼저 쓰고 고친다. 그 뒤 Stage B를 시작한다
- 상세 근거:
  - `docs/research/OCR_EVALUATION_PROTOCOL.md` (R-009, ADR-0013)
  - `OCR_FROZEN_BASELINE_V01.md` (R-010)
  - `OCR_ERROR_ANALYSIS.md` (R-011)
  - `COMPETITIVE_RESEARCH.md` §9
  - `OSS_CONTRIBUTION_CANDIDATES.md`
  - `experiments/registry.yaml`

## 1. Stage A Quality Gate (승인 §14, 18항목)

| # | 항목 | 상태 | 근거 |
|---|---|---|---|
| 1 | 재현 가능한 v0.1 Frozen Baseline | ✅ | R-010. 커밋된 엔진이 v0.1 예측을 **비트 단위로** 재현한다(DocOCR CPU / CPU-t8 / CUDA, 공식 GPU, 112/112페이지, 텍스트·좌표 차 0). 15항목 메타데이터는 run.json `baseline_meta` + `describe()`에 있다(`missing_baseline_items` = []) |
| 2 | 기존 run과 신규 run의 차이 분석 | ✅ | R-010 §3(예측 diff), §4·§4.1(지연 v0.1 대비, run 간 변동), §5(VRAM이 실행 순서에 의존함). 엔진 diff는 `describe()` 메타데이터 +54줄뿐이다 |
| 3 | 고정 모델 및 데이터셋 Hash | ✅ | 모델 파일 SHA-256 4개(로드 시 검증) + 사전 SHA-256 `2adda93b…`. 프로필 페이지마다 이미지·GT SHA-256(`evaluation/profiles/*.json`, 불일치 시 실행 거부). KDoc pool PDF SHA-256 178개(`evaluation/profiles/kdoc_pool_v02.json`). `samples.jsonl` SHA-256은 run.json에 있다. `fetch_models --verify` 8/8 |
| 4 | 문서 단위 데이터 분할 결과 | ✅ | `splits_v02.json`. 아래 §3 |
| 5 | 독립 데이터셋 누수 검사 | ✅ | 독립 역할 사이와 legacy 대비 그룹·가족·이미지 교집합 0(`ocr profiles check`, 테스트). 실제 누수 후보 2건 발견·처리: pool 안의 같은 내용 2장 → 한 가족, legacy kdoc046과 겹치는 1장 → excluded |
| 6 | 새로운 평가 지표 및 통계 검증 | ✅ | 손 계산 테스트 17개(`test_metrics_v02.py`). v0.1 run 8개 1,676행을 v0.2로 재계산해 v0.1 키 불일치 0. bootstrap 성질 테스트(그룹 단위 재표본, 결정성, 상수 차이 CI) |
| 7 | Cache / Resume / Measurement Lock 테스트 | ✅ | `test_bench_infra.py` 20개: 캐시 키가 모든 입력에 반응, 키 위조 거부, 페이지 checkpoint, resume, segment 환경이 다르면 지연을 합치지 않음, 락 배타·예외 해제, **비정상 종료(자식 kill) 후 stale 락 처리**, 오래된·손상 락, 살아 있는 락 보존, blind 봉인·validation 기록. 실제 A-8에서 resume을 써서 버그 3건을 찾아 재현 테스트와 함께 고쳤다(R-010 §6: segment 메타데이터 덮어쓰기, 하위 프로세스 메타데이터 누락, 전원 구성 디코딩) |
| 8 | 실제 OCR Error Distribution | ✅ | R-011 §3–§4. KDoc 실패 = 공백만 54.2%, 근접 오류 26.4%(기호·공백 위주), 사전 밖 문자 14.6%, 누락 4.9%. 줄 단위 분류 18종 중 자동 판정 가능한 것 |
| 9 | Whitespace Error Analysis | ✅ | 한국어는 공백 **누락**(KDoc 137 vs 추가 7, smoke FN 344 / FP 0). 영어 DocLayNet은 **추가**(FP 813 / FN 264). 공백 F1(위치 비교): smoke 0.881, DocLayNet 0.957. 숫자 test 실패의 35%가 공백. 54% 산정 기준을 기록했다 |
| 10 | GT-crop Recognition Evaluation | ✅ | R-011 §5. DocLayNet GT-crop CER 5.2% vs E2E 18.1%. ±2 px jitter에서 줄의 21–40%가 불안정하고, 틀린 줄의 10–33%는 다른 crop으로 맞는다(오라클). smoke(exact_quad)와 DocLayNet(auto_rect)은 따로 보고한다. **KDoc은 줄 박스가 없어 평가하지 않았다** |
| 11 | CPU/GPU Stage-level Profiling | ✅ | R-010 §4.2. CPU det 43% / rec 45%, CUDA rec_infer 63%. 전송 7–8%, EP 배치(det 840/840 CUDA). 스레드, 디코딩 비용. 112페이지 단계별 P50/P95는 run summary에 있다 |
| 12 | VRAM Measurement | ✅ (한계 있음) | R-011 §7: 새 프로세스 3회, 단계별 분해(세션 0.1 GB → 첫 실행 +1.0 GB → det peak +2.2 GB → rec 배치 16 +3.2 GB → 해제 후 0.1 GB). ORT 옵션을 기록했다. WDDM이라 장치 전체 값만 읽을 수 있고 프로세스 VRAM은 측정 불가 |
| 13 | Competitive Research | ✅ | COMPETITIVE_RESEARCH §9(RapidOCR 3.10 코드 수준 비교, RapidOCRLite parity CI, OpenOCR 라이선스 분리, docling 계열·LangExtract, Upstage·Reducto·ePapyrus 공개 정보), OSS 후보 11개. research 하위 에이전트가 작성했다. RapidOCR crop 사양은 로컬 소스와 대조해 확인했다. 나머지 외부 주장은 문서의 URL·조회일 기준이고, 내가 독립 재검증하지 않았다 |
| 14 | Experiment Registry | ✅ | `experiments/registry.yaml`: EXP-001~011, 14필드 + 사전 등록 주 지표·채택 기준, regression threshold. `docintel exp validate` 문제 0 |
| 15 | 원자료 백업 및 해시 검증 | ✅ | v0.1 원자료 72파일 58,995,551 bytes → `<저장소 밖 로컬 백업 경로>\raw\v0.1-20261201`, 검증 72/72. Stage A 신규 원자료도 §5에 백업하고 검증했다. 같은 물리 디스크라 디스크 고장에는 보호되지 않는다 |
| 16 | 최종 연구 우선순위 | ✅ | R-011 §8: **D13 순서 유지**(EXP-003 → 004 → 009 → 002 → 007 → 008 → 005+006 → 010 → 011, EXP-001 deferred). 추가: EXP-002 누락 사례 사람 검토, EXP-010 crop 불일치 신호 |
| 17 | 독립 Reviewer 검토 결과 | ✅ 1차 수정 완료, 코디네이터 확인 대기 | Codex 리뷰 1차: Critical 2, High 4, Medium 4. 모두 재현 테스트를 먼저 쓰고(수정 전 31개 실패 확인) 고쳤다. §9. 리뷰어가 독립 확인한 것: unit 통과, 프로필 해시, 역할 교차 0, 재채점 불일치 0, Frozen 예측 일치, 추론 diff는 describe() 전용 |
| 18 | 라이선스 및 다운로드 원장 갱신 | ✅ | DOWNLOAD_LEDGER(KDoc pool 52.5 MB, 합계 ≈ 8.85 GB, 여유 약 1.15 GB), LICENSE_INVENTORY H.7(KDoc 용도 변경, calibration 용도 보류). 새 패키지 설치 없음. license audit은 §6에 있다 |

계획서 §5.2 게이트의 결과는 §6에 있다.

## 2. 로컬 커밋 (e337daa 이후, push 없음)

| 커밋 | 내용 | 작업 |
|---|---|---|
| `5ac47f8` | 요구서·계획서·승인 원문을 `docs/plans/`에 바이트 그대로 넣음 (`-text`) | – |
| `9cf9f72` | 원자료 해시 목록 + 저장소 밖 백업 도구, 거부 동작 테스트 | A-11 |
| `a7b5edd` | v0.2 프로필·5역할 분할·근접 중복 가족·누수 검사, KDoc pool 178장, 원장·라이선스 | A-2 |
| `37e2fad` | 경쟁 조사 §9, OSS 기여 후보 | A-10 |
| `0ef777a` | `describe()` Baseline 메타데이터(추론 경로 불변) | A-1 |
| `b2a6c1b` | 지표 v0.2, 그룹 bootstrap, 메타데이터, 캐시, resume, 측정 락 | A-1·A-3·A-5 |
| `59ea207` | 버그 수정: resume이 segment 0 메타데이터를 덮어씀 | A-8 중 발견 |
| `2cd451f` | GT-crop 평가 + jitter, 오류 분류 확장, VRAM 분해, run 예측 diff | A-4·A-7·A-9 |
| `ce3626b` | 실험 레지스트리 EXP-001~011 | A-6 |
| `6317aef` | R-009 평가 프로토콜, ADR-0013 | A-2·A-3 |
| `ea26be0` | ROADMAP v0.2 | 승인 §13 |
| `86f55a1` | 버그 수정: 하위 프로세스 시스템 메타데이터 누락, 전원 구성 디코딩 | A-8 중 발견 |
| `0915e9b` | R-010·R-011 초안, Regression Threshold, 레지스트리 반영 | A-7·A-8·A-9 |
| `9fb41af` | R-010 최종(깨끗한 CPU 재측정 반영), Stage A 원자료 해시 목록, 체크포인트, research 색인 | A-8·A-11 |
| `2223873` | 리뷰 1차 C2: 백업 경로 검증 | 리뷰 |
| `a9b670b` | 리뷰 1차 H6: 측정 락 경쟁 조건 | 리뷰 |
| `8efcec8` | 리뷰 1차 M7·M8·M9: URL 정규화 통합, 다운로더 해시, git 실패 시 dirty | 리뷰 |
| `a925c98` | 리뷰 1차 C1·H3·H4·H5·M7·M10: blind 봉인, resume 무결성, compare 동일성, 소표본 통계, 그룹 drift, 재채점 불일치 | 리뷰 |
| (이 문서 커밋) | 리뷰 1차 결과를 체크포인트(§9)와 R-009에 기록 | 리뷰 |

- 바뀐 파일 요약
  - 신규 코드: `evaluation/{ocr_profiles,baseline_meta,cache,measure_lock,stats,ocr_compare,ocr_recog_eval,ocr_error_analysis,ocr_vram,experiments}.py`, `evaluation/metrics/ocr_ext.py`, `scripts/raw_backup.py`
  - 수정 코드: `evaluation/{ocr_bench,ocr_data}.py`, `pipeline/dococr.py`(메타데이터만), `cli/{ocr,extra}.py`, `scripts/{fetch_kdoc_subset,prepare_doclaynet_ocr}.py`
  - 테스트: 6개 파일 신규(`test_raw_backup`, `test_ocr_profiles`, `test_metrics_v02`, `test_bench_infra`, `test_error_analysis_receval`, `test_experiments_registry`), `test_dococr_models`에 1개 추가
  - 데이터 manifest:
    - `evaluation/profiles/*`(분할, 프로필, KDoc pool 해시)
    - `evaluation/datasets/{kdoc_ocrbench_v2,doclaynet_v12_test}/manifest.json`(usage에 tuning 추가)
  - 실험: `experiments/`
  - 문서: R-009·R-010·R-011, ADR-0013, COMPETITIVE_RESEARCH §9, OSS 후보, ROADMAP, DOWNLOAD_LEDGER, LICENSE_INVENTORY H.7, research 색인, 이 체크포인트, `.gitattributes`
- 다운로드:
  - KDoc PDF 178개, **52,467,364 bytes**(2026-12-01T04:24–04:28Z)만 받았다.
  - 패키지 설치나 venv 변경은 없다.
  - 원장 합계는 ≈ 8.85 GB / 10 GB이고, 여유는 약 1.15 GB다.

## 3. 데이터 분할 결과 (승인 §2)

| 역할 | KDoc (원본 문서 = source_url 그룹) | DocLayNet (원본 = original_filename) | smoke |
|---|---|---|---|
| Legacy Regression | 48페이지 / 44그룹 | 40페이지 / 11문서 | 24페이지(합성) |
| Tuning | 60 / 60 (범주 S17·R17·M17·N9) | 20 / 2문서 (manuals 17, euv 3) | seed 0 12페이지(`tuning_synthetic`) |
| Calibration | 30 / 29가족 — **KDoc 보정 용도 미확인으로 사용 보류(D1)** | 없음 | – |
| Validation | 43 / 43 | 9 / 2문서 | – |
| Final Blind Test | 44 / 44 | 20 / **1문서**(japanese_laws 영어 번역, 52장 중 20) — 봉인 | – |
| excluded | 1 (legacy와 근접 중복) | – | – |

- KDoc 추가분(D1): 178 PDF, 52,467,364 bytes, verified test 1,496건. 원본 그룹이 legacy 48장과 겹치지 않는 그룹당 1페이지를 골랐다.
- DocLayNet 추가분: 같은 shard에서 legacy 원본 11문서 밖의 영어 문서 5개, 81페이지다(다운로드 없음).
- **통계적 한계**
  - 영어 blind는 사실상 1개 문서이고 문서 유형도 다르다 → 경향 확인용이고 CI가 없다(새 영어 blind 확보 실패를 보고함, 승인 §2).
  - 영어 validation은 2문서다.
  - KDoc strict presence의 MDE는 legacy 기준 약 3.4pt(44그룹)다.
  - 혼합 언어 실문서가 없다.
  - 영어 실문서 calibration 세트가 없다.

## 4. Frozen Baseline 핵심 수치와 v0.1 대비 (R-010)

- 기준 run(모두 깨끗한 트리, `baseline_eligible=true`):
  - CPU 2종: `ocr-20261201T060909Z-0814ea`
  - CUDA: `ocr-20261201T052919Z-0c3925`
  - 공식 GPU: `ocr-20261201T053957Z-41069a`
- **재현**: 네 경로 모두 v0.1과 예측이 비트 단위로 같다(112/112페이지). 따라서 v0.1의 정확도 수치가 그대로 Frozen Baseline이다.

| 지표 | smoke (합성) | DocLayNet (자동 GT) | KDoc (사람 검증) |
|---|---|---|---|
| det H / E2E H | 74.5 / 56.9 | 78.8 / 57.2 | – |
| aligned CER / Jamo CER / 공백 무시 CER | 11.70 / 10.35 / 9.53% | 18.09 / 18.10 / 17.93% | – |
| 공백 F1 | 0.881 (R 0.787) | 0.957 (P 0.936) | – |
| GT-crop CER (인식만) | ko 1.54%, mixed 14.95%, en 0.11% | 5.20% | 측정 불가(박스 없음) |
| presence strict / no-ws | – | – | 47.45% / 81.02% (숫자 test 30.0 / 74.5%) |
| CUDA P50 (ms) | 264 | 562 | 795 |
| CPU P50 (ms) | 1,833 | 2,357 | 2,491 |
| 공식 GPU P50 (ms) | 247 | 499 | 642 |

- run 최대 Peak VRAM Δ: DocOCR CUDA 4.75 GB, 공식 GPU 1.6–1.7 GB.
- **v0.1 대비 차이**:
  - 정확도 차이 0(예측 동일).
  - 지연: CUDA −3.4~+2.6%, CPU −1.8~+2.5%, 공식 GPU −5.0~−1.1%. 모두 run 간 변동 범위 안이다.
  - CPU-t8만 보조 run에서 +28%, 기준 run에서 −19~+4%로 크게 흔들렸다(하이브리드 CPU 스케줄링 가설).
  - VRAM 데이터셋별 peak는 실행 순서에 따라 바뀐다(arena 누적). run 최대값은 v0.1과 같다.
  - GPU 경로에서는 공식이 KDoc P50 기준 약 19% 빠르다(v0.1 결론과 같음).
- **통계 재분석 (v0.1 Legacy, paired 그룹 bootstrap)**: beam +4.0pt [+1.9, +6.7](legacy 세트라 blind 검증은 아니다), max960 −4.4pt [−7.6, −0.7], DocOCR−공식 GPU KDoc 0.0pt [−2.9, +2.5]. KDoc MDE는 약 3.4pt다.
- **Regression Threshold**(결과를 보기 전에 확정):
  - 정확도 δ: KDoc −2.0pt, DocLayNet CER +0.3pt
  - 지연 P50: CUDA +7%, CPU +15%, CPU-t8은 2회 run 후 +30%
  - 메모리: +10%

## 5. 원자료 보존

| 묶음 | 파일 | 크기 | 백업 위치 | 검증 |
|---|---|---|---|---|
| v0.1 원자료 | 72 | 58,995,551 bytes | `<저장소 밖 로컬 백업 경로>\raw\v0.1-20261201` | 72/72 ok. Stage A 종료 시 원본도 72/72 그대로 |
| Stage A 신규: 측정 run 5개, receval 2개, VRAM·profile·분석·게이트 로그, v0.1 run의 `*.v0.2.*` 재채점 파일 | 113 | 57,548,324 bytes | `<저장소 밖 로컬 백업 경로>\raw\v02-stageA-20261201` | 113/113 ok |

- 해시 목록은 커밋했다: `evaluation/reports/raw_manifests/{v0.1-raw-20261201,v02-stageA-raw-20261201}.json`
- 디스크는 C: 하나뿐이다(여유 814.7 GB). 백업은 OneDrive 밖의 로컬 폴더(`<저장소 밖 로컬 백업 경로>`)에 두었다. 같은 물리 디스크라서 디스크 고장에는 보호되지 않는다.
- KDoc PDF(`data/`)는 원장의 출처·리비전·SHA-256으로 다시 받을 수 있으므로 백업하지 않았다.

## 6. 품질 검사 (계획서 §5.2 + 승인 §14 "미실행 검사 실제 수행")

최종 실행: 2026-12-01 15:4x, 커밋 `0915e9b`에 문서 변경만 얹은 트리. 로그는 `evaluation/reports/raw/v02-stageA/gate-final/`에 있다.

| 검사 | 결과 |
|---|---|
| `ruff check .` | All checks passed |
| `mypy` (strict) | 87 files, no issues |
| pytest core env (Py 3.13) | 252 passed, 10 skipped |
| pytest ML env (Py 3.12) | 269 passed, 7 deselected |
| pytest `-m "model or gpu"` (실제 가중치·CUDA) | 7 passed |
| license audit core / ML | 25 / 63 배포판, 플래그 0, unknown 0 |
| `scripts/check_wheel.py` | OK |
| `scripts/fetch_models.py --verify` | 8/8 ok |
| `docintel exp validate` | 11 experiments, 0 problem |
| `docintel ocr profiles check` | 7 프로필 해시 일치, 누수 위반 0 |

- Stage A 시작 전(`9cf9f72` 직후)에도 같은 게이트를 모두 돌렸고 모두 통과했다. 계획서가 "이번 점검에서 미실행"으로 적은 검사(core pytest, ruff, mypy, model/gpu, license audit, 모델 무결성)를 이렇게 실제로 수행했다.
- **SAC 기록 (D5)**: `evaluation/reports/raw/v02-stageA/sac_incidents.tsv`
  1. `.venv\Scripts\mypy.exe` 실행이 2회 연속 차단됐다 → `python -m mypy`로 실행했다(같은 패키지).
  2. A-8 공식 GPU 1차 실행에서 DocLayNet·KDoc의 DLL 로드가 차단됐다(`reshape`, `_geometry_helpers`) → 로그를 보존하고 1회 재실행해 성공했다.
- 그 밖의 테스트 실패는 SAC와 무관한 실제 실패였다. 모두 고친 뒤 다시 실행했다(게이트 로그 `gate-a135`, `gate-a46` 등 보존).

## 7. 미검증 항목

- 공식 GPU의 TF32·cuDNN 수학 모드: Paddle Inference가 노출하지 않아 확인하지 못했다.
- 프로세스별 VRAM: WDDM에서는 측정할 수 없다. 장치 전체 값만 있다.
- VRAM 증가의 원인(cuDNN workspace, 알고리즘 탐색, arena 확장)은 가설이다. EXP-007에서 검증한다.
- CPU와 CUDA의 박스 좌표 차이(최대 3.04 px, 텍스트 동일)의 원인은 가설이다(cuDNN 합산 순서).
- CPU 스레드 최적값의 변동(v0.1 8 → 이번 12)과 CPU-t8 run 간 변동의 원인은 가설이다(하이브리드 코어 배정).
- KDoc GT-crop 인식 평가: 줄 박스가 없어 할 수 없다.
- en rec 모델의 crop 민감도는 측정하지 않았다(ko rec만 측정).
- jitter 변형의 텍스트가 공백만 바뀌었는지는 측정하지 않았다. 줄당 변형 이름 8개만 저장했다. EXP-003에서 측정한다.
- 자동 오류 분류를 사람이 표본 검토하지 않았다(특히 KDoc missing과 other의 경계, DocLayNet 누락 289건). EXP-002의 첫 단계로 넣었다.
- 텍스트 레이어가 없는 스캔 PDF 25장의 근접 중복 검사는 dHash와 test 문자열에만 기대고 있다.
- 보조 run `5a7813`의 segment 0이 깨끗한 트리였다는 근거는 작업 기록뿐이다(메타데이터 덮어쓰기 버그 때문). 기준 run은 모두 깨끗한 트리에서 다시 쟀다.
- 경쟁 조사의 외부 주장(URL·조회일 표기)은 하위 에이전트의 조사 결과다. 내가 직접 대조한 것은 RapidOCR crop 사양(로컬 소스)뿐이다.
- 사용자 GPU 앱(24개 프로세스, 약 1.3 GB)을 켠 채로 측정했다. 앱 종료는 요청하지 않았다(D5-b).

## 8. 주인 결정이 필요한 것

| # | 결정 | 이유 / 현재 처리 |
|---|---|---|
| 1 | KDoc을 **confidence calibration, 공백 logit bias 학습(EXP-004 H4-2), INT8 calibration**에 써도 되는가 | D1이 별도 확인을 요구했다. 라이선스 문서(공공누리 1유형, "제한없음", annotation CC BY 4.0)는 이 용도를 막지 않는 것으로 읽힌다. 그러나 내부 정책 판단은 주인 몫이다. **현재는 쓰지 않는다**: calibration 30장 보류, EXP-004 공백 보정 파라미터는 DocLayNet·smoke로만 탐색할 예정 |
| 2 | 영어 Final Blind Test 보강 | 독립된 영어 blind가 1개 문서(법령 번역 20장)뿐이다. 보강하려면 새 데이터 다운로드 승인이 필요하다(DocLayNet 다른 shard 약 266 MB/shard, 예산 여유 1.15 GB 안). 하지 않으면 영어 blind 결과는 경향으로만 보고한다 |
| 3 | push | Stage A 커밋 19개(리뷰 수정 포함)는 로컬에만 있다(D8: 단계마다 승인) |
| 4 | Full 측정 때 GPU 앱 종료 | 이번에는 요청하지 않고 기록만 했다. Stage E 최종 비교 전에 종료를 요청할지 정해야 한다 |
| 5 | Stage A 리뷰 후 Stage B 착수 | Codex 리뷰와 수정이 끝나면 EXP-003·EXP-004부터 시작한다(D13) |

## 9. 독립 리뷰(Codex) 1차 지적과 수정 (2026-12-01)

각 항목은 재현 테스트를 먼저 썼다. 수정 전 코드에서 실패하는 것을 확인한 뒤 고쳤다(수정 전 실행 로그: `evaluation/reports/raw/v02-stageA/review1_repro_before.txt`). 테스트 파일은 `tests/unit/test_review1_{backup,lock,data_meta,heldout_resume}.py`이다.

| # | 등급 | 지적 | 재현 (수정 전) | 수정 | 커밋 |
|---|---|---|---|---|---|
| C1 | Critical | profile 없이 `--datasets`로 원본 풀을 돌리면 blind 페이지가 들어간다 | `test_c1_*` 4개 실패: blind·validation 포함, 분석 진입점과 `--gt`에 가드가 없음 | `ocr_profiles.heldout_filter`·`drop_sealed_rows`·`assert_not_sealed`. 데이터셋 경로에서 blind는 unseal 사유가, validation은 purpose가 있을 때만 포함하고 기록한다. compare, 오류 분석, receval, `ocr run --gt`에도 같은 규칙을 적용했다. parity·profile·vram·coldstart는 legacy 데이터만 쓴다(코드 확인) | `a925c98` |
| C2 | Critical | 백업 manifest 경로를 검증하지 않아 대상 폴더 밖에 쓸 수 있다 | `test_c2_*` 5개 실패(`../`, 절대 경로, `C:`, 역슬래시) | `safe_target()`: 위험한 경로를 거부하고 resolve 후 기준 폴더 아래인지 확인한다. backup은 전체를 먼저 검증한다. verify도 같다 | `2223873` |
| H3 | High | resume을 lock 밖에서 읽고, 설정 동일성을 검사하지 않으며, 이전 segment 메타데이터를 덮어쓰고, 다른 환경의 stage·throughput을 합친다. rescore도 같다 | `test_h3_*` 6개 실패 | lock 안에서 읽고, `_check_resume`·`_preflight_systems`로 거부, `*_by_segment`, `_segment_aware`, 공통 요약 경로 | `a925c98` |
| H4 | High | compare가 두 run의 입력 동일성을 확인하지 않는다 | `test_h4_*` 3개 실패(image/gt/profile) | 행의 image·GT SHA-256과 run의 프로필 SHA-256을 대조한다(`InputMismatchError`). 새 run부터 행에 `gt_sha256`을 기록한다 | `a925c98` |
| H5 | High | 그룹 1개에서도 CI/MDE를 낸다 | `test_h5_*` 2개 실패 | `MIN_GROUPS=5` 미만이면 점 추정만 내고 "inconclusive: insufficient groups"로 표시한다 | `a925c98` |
| H6 | High | 락 생성과 stale 탈취의 경쟁 | `test_h6_stale_takeover…` 실패(두 보유자), 빈 파일·새 손상 락 2개 실패. 동시 2프로세스 정상 경쟁 테스트는 수정 전에도 통과 | `os.link` 원자 생성, 손상 락 유예 10초, breaker 락 아래 재검증 탈취, token 해제 | `a9b670b` |
| M7 | Medium | source_url 정규화가 불완전하고, 스크립트와 패키지가 따로 구현했고, manifest와 대조하지 않는다 | `test_m7_*` 4개 실패(http/https, fragment, 쿼리 순서, 공유 함수, group drift) | `normalize_source_url` 하나로 합쳤다. `ocr profiles check`가 그룹 drift를 검사한다. 실데이터 849 URL에서 정규화 결과 변화 0, drift 0 | `8efcec8`, `a925c98` |
| M8 | Medium | 다운로더가 해시를 확인하지 않는다 | `test_m8_*` 실패 | `fetch_verified`: 커밋된 SHA-256과 대조하고, 불일치 다운로드는 쓰지 않는다. 기존 파일도 검증한다 | `8efcec8` |
| M9 | Medium | git status가 실패하면 clean으로 간주한다 | `test_m9_*` 실패 | `dirty="unknown"`, `baseline_eligible=false` | `8efcec8` |
| M10 | Medium | 재채점 불일치를 세기만 한다 | `test_m10_*` 실패 | 불일치가 있으면 아무것도 쓰지 않고 `RescoreMismatchError`를 낸다(`--allow-mismatch`일 때만 기록 후 진행). **함께 발견**: ext가 있는 v0.2 run을 재채점하면 모든 행이 불일치로 세어지던 비교 버그 | `a925c98` |

- **기존 테스트 3개를 새 규칙에 맞게 바꿨다.**
  - 새 손상 락은 유예한다.
  - bootstrap 테스트 2개는 5그룹 이상으로 만들었다. 검증 대상(그룹 단위 재표본, 결정성)은 그대로다.
- **측정 재실행: 없음.** 추론 경로를 바꾸지 않았다.
  - 데이터셋 경로 가드와 resume 거부는 실데이터로 기능 확인만 했다(스크래치 출력, 2페이지, dococr-cuda).
  - 그 결과 KDoc v0.2에서 blind 44장과 validation 43장, DocLayNet v0.2에서 blind 52장과 validation 9장이 기본 제외됐다. protocol을 바꾼 resume은 거부됐다.
- **결과 불변 확인**:
  - v0.1 run 8개를 재채점한 pages는 바이트 단위로 같다. 요약 값도 같고, `latency_rows` 필드만 추가됐다.
  - paired 비교의 점 추정·MDE·판정이 같다(beam +4.0pt [+1.9, +6.7], max960 −4.4pt [−7.6, −0.7], DocOCR−공식 GPU 0.0pt). 공식 GPU 비교는 a·b 방향을 바꿔 실행해 CI가 정확히 뒤집힌 값([−2.5, +2.9] ↔ [−2.9, +2.5])으로 나왔다. 값 자체는 같다.
  - 분할 누수 0, 그룹 drift 0이다. Frozen Baseline 수치는 바뀌지 않았다.
- **품질 검사 재실행**(`gate-review1/`):
  - ruff 통과, mypy 87 files
  - core 288 passed / 10 skipped, ML 305 passed / 7 deselected, model·gpu 7 passed
  - license 25 / 63 배포판 플래그 0, wheel OK, 모델 해시 8/8
  - exp validate 문제 0, profiles check 누수 0·drift 0
  - SAC 차단은 이번에 없었다.
- **남은 점(미검증)**
  - KDoc calibration 역할(D1 미확인)은 코드로 막지 않는다. 문서 규칙으로만 막혀 있다. 데이터셋 경로에서도 tuning과 함께 포함된다.
  - 행에 GT 해시가 없는 이전 run끼리 비교하면 입력 동일성이 "unverified"로 남는다.
  - 락 경쟁은 스레드 주입 재현과 2프로세스 정상 경쟁으로만 시험했다. 여러 머신이 공유하는 디스크(네트워크 드라이브)에서는 검증하지 않았다.
