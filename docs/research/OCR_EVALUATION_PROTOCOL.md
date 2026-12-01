# R-009: DocOCR v0.2 평가 프로토콜 — 데이터 역할·누수 검사·지표 v0.2·통계·측정 인프라

- 트랙: Evaluation
- 상태: 완료 (Stage A). 이후 실험은 이 프로토콜을 따른다. 바꾸면 이 문서와 ADR-0013을 함께 고친다
- 관련 코드: `evaluation/ocr_profiles.py`, `evaluation/metrics/ocr_ext.py`, `evaluation/stats.py`, `evaluation/ocr_compare.py`, `evaluation/baseline_meta.py`, `evaluation/cache.py`, `evaluation/measure_lock.py`, `evaluation/ocr_bench.py`, `evaluation/ocr_recog_eval.py`, `evaluation/experiments.py`
- 관련 기준 문서: `docs/plans/DocOCR v0.2 승인 및 보완사항.md` §2·§3·§4·§5·§11, 계획서 §4
- 작성일: 2026-12-01

## 1. 문제 정의

v0.1 Baseline은 같은 112페이지를 오류 분석과 개선 방향 결정에 이미 썼다. 그래서 v0.2의 개선을 그 112페이지로만 판정하면 낙관 편향이 생긴다. 또 같은 원본 문서의 페이지가 튜닝과 평가에 나뉘어 들어가면 누수가 생긴다. 표본도 작다(KDoc 44개 원본, DocLayNet 11개 원본). 이 노트는 다음 네 가지를 고정한다.

1. 어떤 페이지를 어떤 목적으로만 쓰는가 (역할)
2. 무엇을 어떻게 세는가 (지표 정의, 프로토콜 버전)
3. 차이를 얼마나 믿을 수 있는가 (문서 그룹 bootstrap, MDE)
4. 같은 조건의 재현 (메타데이터, 캐시, resume, 측정 락)

## 2. 데이터 역할과 분할

### 2.1 역할 (승인 §2)

| 역할 | 구성 | 용도 | 열람 규칙 |
|---|---|---|---|
| Legacy Regression | v0.1 Full 112페이지 (smoke 24, DocLayNet 40, KDoc 48) | v0.1 ↔ v0.2 직접 비교, 회귀 | 제한 없음. **blind 아님** |
| Tuning | KDoc v0.2 pool 60장(60그룹), DocLayNet 2문서 20장 + smoke seed 0 12장(합성, `tuning_synthetic`) | 탐색, 파라미터 선택 (`dev` 프로필) | 제한 없음 |
| Calibration | KDoc 30장(29가족) | confidence calibration, (허용 시) INT8 보정 | **KDoc 보정 용도는 D1 미확인 → 확인 전 사용 금지**. 영어 실문서 calibration 문서는 없다 |
| Validation | KDoc 43장, DocLayNet 2문서 9장 | 실험 후보 채택 판정 | 실행마다 `experiments/heldout_access.jsonl`에 자동 기록 (`--purpose` 필수) |
| Final Blind Test | KDoc 44장, DocLayNet 1문서(japanese_laws 영어 번역) 20장 | 모든 기본값을 고정한 뒤 최종 1회 | 봉인. `--unseal-blind <이유>` 없이는 bench가 거부한다. 결과를 보고 설정을 바꾸면 더 이상 blind가 아니다 |

- **데이터셋 이름 경로의 가드** (리뷰 1차 C1, 2026-12-01): 프로필 없이 `--datasets kdoc_ko_v02` 같은 원본 풀을 돌려도 split 역할을 따른다.
  - blind 페이지는 `--unseal-blind <이유>`가 있을 때만 들어간다.
  - validation 페이지는 `--purpose`가 있을 때만 들어간다.
  - 포함된 역할은 `heldout_access.jsonl`에 `dataset:<이름>:<역할>`로 기록된다. 제외 수는 run.json `heldout_excluded`에 남는다.
  - compare, 오류 분석(`ocr_analysis`, `ocr_error_analysis`), GT-crop 평가는 blind 행을 기본으로 제외한다. `ocr run --gt`는 blind GT를 보여 주지 않는다.
  - 실데이터 확인: KDoc v0.2 풀에서 blind 44장과 validation 43장, DocLayNet v0.2에서 blind 52장과 validation 9장이 기본 제외된다.
| excluded | KDoc 1장 | legacy 페이지와 근접 중복 | 사용 안 함 |

분할 파일: `evaluation/profiles/splits_v02.json` (버전 `v02-1`). 역할별 페이지 목록(프로필)은 `evaluation/profiles/<name>.json`이다.

### 2.2 그룹과 가족 (누수 단위)

- 그룹 키 (해시만 저장, 파일명·URL은 저장소에 남기지 않는다):
  - KDoc: `source_url`을 정규화한 값 (뒤의 `#`·`/` 제거, 소문자)
  - DocLayNet: `original_filename`
  - smoke: `doc_id`
- 그룹을 다시 **가족**으로 합친다. 다음 중 하나라도 해당하면 두 그룹은 같은 가족이다.
  1. 이미지 SHA-256이 같다.
  2. 256-bit dHash(16×16) 해밍 거리가 24 이하(약 9%)다.
  3. KDoc PDF 텍스트 레이어의 8-gram shingle 포함률 min(|A∩B|)/min(|A|,|B|)이 0.3 이상이다.
  4. 검증 test 문자열(공백 제거)을 공유한다. 25자 이상 1개, 또는 15자 이상 2개.
- 임계값 근거 (2026-12-01 실측, 371페이지 전체 쌍):
  - 64-bit dHash는 문서 종류가 다른 쌍(KDoc↔DocLayNet)도 거리 8 이하로 묶었다(흰 여백이 많은 페이지). 그래서 쓰지 않는다.
  - 256-bit dHash에서 실제 같은 문서 쌍은 3–24였다(smoke 템플릿, DocLayNet 같은 문서).
  - 다른 데이터셋 사이의 최소 거리는 45였다.
- 발견한 실제 누수 후보:
  - KDoc pool 안에서 서로 다른 `source_url`인데 같은 내용인 두 장 (공유 test 문자열 14개, 텍스트 포함률 0.42) → 한 가족으로 합쳤다(Calibration).
  - pool의 한 장이 legacy `kdoc046`과 27자 test 문자열을 공유하고 텍스트 포함률이 0.34였다 → `excluded`.
- 스캔 PDF 25장은 텍스트 레이어가 없다. 이 페이지들은 dHash와 test 문자열로만 검사된다(한계).

### 2.3 분할 규칙 (결정적)

- KDoc v0.2 pool:
  - `source_url` 그룹이 legacy 48장과 겹치지 않는 그룹에서 그룹당 1페이지를 고른다(`scripts/fetch_kdoc_subset.py --pool v02`).
  - 범주별(Statistics/Reports/Manuals/Notices)로 가족을 `sha256("v02-role:"+가족)` 순서로 정렬한다.
  - 그 순서대로 tuning 1/3, calibration 1/6, validation 1/4, blind 1/4을 최대 나머지 방식으로 배정한다.
- DocLayNet v0.2: 같은 shard에서 legacy 40장의 원본 11문서 밖에 있는 영어 문서 5개다.
  - legacy에 있는 컬렉션(manuals, patents)은 문서를 크기순으로 tuning, validation, tuning, … 순서로 번갈아 배정한다.
  - legacy에 없는 컬렉션(japanese_laws, 1문서)은 blind로 보낸다. 프로필에는 20장만 넣는다(`page_hash` 기반 결정적 선택).
- 독립 역할(tuning, calibration, validation, blind)끼리, 그리고 legacy 대비: 그룹·가족·이미지 교집합이 **0**이다(`docintel ocr profiles check`, 테스트 `test_committed_splits_have_no_leakage`).
- Smoke/Dev, Full/Legacy처럼 의도적으로 포함 관계를 둔 프로필의 중복은 허용한다(승인 §2).

### 2.4 프로필

| 프로필 | 페이지 | 그룹 | 용도 |
|---|---|---|---|
| `legacy_full` = `full` | 112 | 79 | v0.1과 같은 Full. 최종 CPU/GPU 비교 |
| `dev` | 51 (KDoc 28, DocLayNet 11, smoke 12) | 42 | 탐색, GPU 우선 |
| `smoke` | 10 (ko 4, en 3, mixed 3) | 10 | 코드 변경 후 수 분 회귀 |
| `tuning` | 92 | 74 | Tuning 역할 전체 |
| `calibration` | 30 | 30 | 보류(D1) |
| `validation` | 52 | 45 | 채택 판정, 열람 기록 |
| `blind` | 64 | 45 | 봉인 |

모든 프로필 항목에는 이미지 SHA-256과 GT SHA-256(평가가 읽는 GT 필드 전체의 정규 JSON)이 있다. `load_profile()`은 하나라도 다르면 실행을 거부한다.

### 2.5 통계적 한계 (분할의 결과)

- **영어 Blind는 사실상 1개 문서**다(japanese_laws, 법령 영어 번역). 문서 유형도 tuning과 다르다. 영어 blind 결과는 경향 확인용이고 CI를 계산하지 않는다(그룹 1개).
- 영어 validation은 2문서 9장이다. 문서 단위 bootstrap의 실효 표본이 2다 → 영어 채택 판정은 legacy DocLayNet 40장(11문서)을 회귀 비교로 함께 본다. 다만 legacy는 blind가 아니라는 표기를 붙인다.
- KDoc validation 43그룹, blind 44그룹이다. KDoc strict presence 기준 MDE는 v0.1 legacy 48장(44그룹)에서 약 3.4pt였다(§4.3). validation도 규모가 비슷하므로 비슷한 MDE를 예상한다(**가설**, 각 실험에서 실측한다).
- 혼합 언어 실문서는 없다. 합성 mixed와 KDoc 안의 영문 혼용만 있다.

## 3. 지표 — 프로토콜 v0.1과 v0.2

### 3.1 원칙

- **v0.1 키는 바꾸지 않는다.** `score_sample(protocol="v0.2")`는 v0.1과 같은 키를 같은 값으로 내고, 새 지표는 `ext` 블록에만 넣는다(테스트 `test_score_sample_v02_keeps_v01_numbers`).
- 같은 저장 예측을 두 프로토콜로 다시 계산할 수 있다: `docintel ocr rescore <run> --protocol v0.2`는 원본을 건드리지 않고 `pages.v0.2.jsonl` / `summary.v0.2.json`을 쓴다.
- v0.1 run 8개(1,676행)를 다시 계산했고, v0.1 키 불일치는 **0건**이었다. 따라서 v0.1과 v0.2의 수치 차이는 프로토콜 차이가 아니라 실행 결과의 차이다.
- 새 기준과 옛 기준의 차이를 알고리즘 개선으로 보고하지 않는다.

### 3.2 정의 (`metrics/ocr_ext.py`)

| 지표 | 정의 |
|---|---|
| Strict CER (line-aligned) | v0.1 `aligned_cer`: (Σ 매칭 줄 편집거리 + Σ\|미매칭 GT\| + Σ\|미매칭 예측\|) / Σ\|GT\|. NFC + 공백 1칸으로 접음 |
| Jamo CER | 위와 같은 정렬 CER을 NFD(초성·중성·종성 분해) 문자열에서 계산. 받침 하나 틀림 = 1 |
| Whitespace-insensitive CER | 양쪽 공백을 모두 지운 문자열로 계산 |
| Whitespace P / R / F1 | 비공백 문자열을 정렬한 뒤 공백 **위치**를 비교한다. 예측의 공백(문자 j 뒤)을 참조의 공백(문자 i 뒤)과 맞으려면 j↔i, j+1↔i+1이 정렬(일치 또는 치환)되어 있어야 한다. 매칭된 줄만 센다. 공백 개수 비교가 아니다 |
| Character type error rate | 매칭 줄 정렬에서 참조 문자의 유형(hangul / latin / digit / punct_symbol / space / other)별 (치환+삭제)/개수. 삽입은 삽입된 문자의 유형으로 따로 센다. 미매칭 GT 줄은 전부 삭제로 센다 |
| Numeric exact match | 참조 줄의 숫자 토큰(`\d[\d,.:/%-]*\d\|\d`)이 매칭 예측 줄에 그대로 있는 비율(다중집합). 미매칭 GT는 실패 |
| Line exact match | e2e_tp / n_gt (조건부: e2e_tp / det_tp) |
| Box IoU 분포 | 매칭 쌍의 IoU: p05, p50, 평균, ≥0.9 비율 |
| KDoc strict / no-ws presence | v0.1과 같음: semi-global 편집거리(Myers) ≤ max_diffs. no-ws는 양쪽 공백 제거 |
| KDoc numeric presence | 숫자가 들어 있는 test만으로 계산한 strict / no-ws presence |
| False Correction Rate | 바꾸기 전에 맞던 항목 중 바꾼 뒤 틀린 비율. fix rate = 틀린 항목 중 고친 비율 (`correction_outcomes`) |

- KDoc presence 실패율과 OCR 문자 오류율은 같은 지표가 아니다. presence는 test 문장(평균 약 20자)이 페이지 OCR 텍스트 어딘가에 허용 편집 수 안에서 나타나는지를 보는 이진 지표다.
- 공백을 일괄 제거한 지표(no-ws)는 진단용이다. 정확도 개선으로 보고하지 않는다.

## 4. 통계 (`evaluation/stats.py`, `ocr_compare.py`)

### 4.1 문서 그룹 bootstrap

- 모든 지표는 비율 추정량 Σnum/Σden이다.
- 재표본 단위는 **문서 그룹**이다. 그룹을 복원 추출하고, 같은 추출에서 두 시스템의 비율을 함께 다시 계산한다(paired). 그래서 페이지 난이도가 상쇄된다.
- 10,000회, seed 20261201, 95% percentile CI.
- crop jitter 변형은 같은 줄의 반복 측정이다. 줄 단위로 먼저 집계하고, 그 줄이 속한 문서 그룹으로 재표본한다(승인 §6).
- MDE = (z₀.₉₇₅ + z₀.₈) × SE(bootstrap 차이의 표준편차). 정규 근사이고, 그룹 수와 함께 보고한다.
- **표본 하한** (리뷰 1차 H5): 문서 그룹이 5개(`MIN_GROUPS`) 미만이면 CI와 MDE를 계산하지 않는다. 점 추정만 내고 `insufficient_groups`를 붙인다. 판정은 "inconclusive: insufficient groups"다.
  - 그룹이 1개면 모든 복제가 같다. 2–4개면 복제 분포의 값이 몇 개뿐이라 percentile CI가 의미가 없다.
  - 영어 validation(2문서)과 영어 blind(1문서)는 이 규칙 때문에 CI가 나오지 않는다(§2.5).
- **입력 동일성** (리뷰 1차 H4): `ocr compare`는 짝지은 페이지의 이미지 SHA-256과 GT SHA-256, 두 run의 프로필 SHA-256이 다르면 비교를 거부한다(`InputMismatchError`).
  - GT SHA-256은 리뷰 수정 이후의 run부터 행에 기록된다.
  - 해시가 없는 v0.1 run은 비교하되 `input_identity.unverified=true`로 표시한다.

### 4.2 판정 문구

| CI | 판정 |
|---|---|
| 개선 방향으로 0을 포함하지 않음 | improved |
| 악화 방향으로 0을 포함하지 않음 | worse |
| 0을 포함 | inconclusive (효과 없음이라고 확정하지 않는다, 승인 §4) |
| 차이 0, CI [0, 0] | identical |

### 4.3 v0.1 Legacy 결과에 적용한 결과 (2026-12-01, `pages.v0.2.jsonl`)

기준 시스템: dococr-cuda (run `ocr-20261130T050820Z-e157b0`). 비교 대상은 같은 페이지에서 잰 다른 run이다. 차이는 b − a다.

| 비교 | 데이터 | 지표 | 차이 | 95% CI | MDE | 판정 |
|---|---|---|---|---|---|---|
| beam(폭 8) − greedy | KDoc (48p, 44그룹) | strict presence | **+4.0pt** | [+1.9, +6.7] | 3.4pt | improved |
| 〃 | KDoc | no-ws presence | +0.4pt | [0.0, +1.3] | 1.0pt | inconclusive |
| 〃 | smoke (24p) | aligned CER | −0.46pt | [−0.87, −0.15] | 0.53pt | improved (합성) |
| 〃 | DocLayNet (40p, 11그룹) | aligned CER | +0.01pt | [−0.01, +0.03] | 0.03pt | inconclusive |
| max960 − min64 | KDoc | strict presence | **−4.4pt** | [−7.6, −0.7] | 5.0pt | worse |
| 〃 | DocLayNet | E2E recall | −1.3pt | [−2.9, +0.1] | 2.1pt | inconclusive |
| TF32 on − off | KDoc | strict presence | +0.4pt | [0.0, +1.2] | 1.0pt | inconclusive |
| DocOCR CUDA − 공식 GPU | KDoc | strict presence | 0.0pt | [−2.9, +2.5] | 3.9pt | inconclusive (동등) |
| 〃 | DocLayNet | aligned CER | +0.05pt | [−0.21, +0.27] | 0.35pt | inconclusive |
| DocOCR CUDA − RapidOCR CPU | KDoc | strict presence | −0.7pt | [−3.0, +1.2] | 3.0pt | inconclusive |
| DocOCR CPU − CUDA | 세 세트 | 주 지표 | 0 | [0, 0] | – | identical |

해석:

- beam의 +4.0pt는 v0.1에서 처음 통계적으로 확인됐다. 다만 **legacy 세트에서** 확인된 것이다. 이 세트는 이 결론을 끌어낸 바로 그 데이터이므로 blind 검증이 아니다. EXP-004는 validation에서 다시 판정한다.
- KDoc strict presence의 MDE는 약 3–5pt다. 이보다 작은 개선은 이 표본 크기로는 확인하기 어렵다.

## 5. 재현 메타데이터와 측정 인프라

### 5.1 Baseline 메타데이터 (`baseline_meta.py`, 요구서 §4 15항목 + 승인 §3)

- `run.json`의 `baseline_meta`에는 다음을 기록한다.
  - git: harness commit(HEAD)과 engine commit(엔진 경로의 마지막 커밋)을 분리한다. dirty 여부와 `git diff HEAD`의 SHA-256, `baseline_eligible`도 남긴다.
  - 하드웨어(CPU 이름, 논리 코어, RAM, 전원 구성, SAC 상태)와 측정 직전 부하(CPU %, GPU 사용 앱, VRAM)
  - 데이터셋 `samples.jsonl` SHA-256과 원천 revision, 프로필 SHA-256, 난수(추론에는 없음, bootstrap seed), 프로토콜 정의
- 시스템별로는 다음을 기록한다(`DocOCREngine.describe()`).
  - 모델 파일 SHA-256, 사전 SHA-256, 실제 EP, precision, 전체 config와 그 SHA-256, 전처리·후처리 파라미터
- 누락 항목은 `run.json.baseline_missing`에 적는다. 테스트가 필수 항목을 강제한다.

### 5.2 예측 캐시 (`cache.py`)

- 키: 모델 파일 해시, 사전 해시, 이미지 SHA-256, 실제 EP, 실행 패키지 버전(onnxruntime, opencv, numpy, pillow, pypdfium2), engine commit과 엔진 경로 미커밋 diff의 해시, `config_sha256`(전후처리·디코더·배치·스레드·장치·precision 포함).
- 키 구성요소가 하나라도 없으면 캐시를 쓰지 않는다(`ValueError`).
- 캐시 행은 `cached: true`이고 지연·처리량 통계에서 빠진다. 정확도 평가에만 쓴다.

### 5.3 Checkpoint / Resume

리뷰 1차 H3에서 보강했다.

- resume은 측정 락을 잡은 **뒤에** run.json과 pages.jsonl을 읽는다.
- 다음 중 하나라도 첫 segment와 다르면 거부한다(`ResumeMismatchError`):
  - 프로토콜, repeat
  - 페이지 목록(`data_identity`: 프로필 이름·SHA-256과 데이터셋별 id 목록)
  - 시스템 집합
  - 각 시스템의 정체성(모델 파일, 사전, EP, precision, config SHA-256)
- 첫 segment의 시스템 메타데이터(load, resources, describe)는 최상위에 그대로 둔다. 이후 segment의 값은 `*_by_segment`에만 쌓는다.
- 환경 지문이 다른 segment가 섞이면 지연·stage 시간·처리량을 합치지 않는다. segment별 값만 보고한다(재채점 요약도 같다).
- 재채점(`rescore --protocol`)에서 저장된 v0.1 지표와 다른 행이 하나라도 있으면 아무것도 쓰지 않는다(`--allow-mismatch`일 때만 기록 후 진행).

기존 동작:

- 페이지 행은 점수를 매기자마자 `pages.jsonl`에 추가하고 flush한다.
- `--resume <run>`은 이미 있는 (시스템, 데이터셋, 페이지)를 건너뛴다. 새 행에는 `segment` 번호가 붙는다.
- segment마다 환경 지문(하드웨어, harness commit, 패키지)을 기록한다. 지문이 다르면 지연을 합치지 않고 segment별로만 보고한다(승인 §11).

### 5.4 측정 락 (`measure_lock.py`)

- `ocr bench`, `ocr receval`, VRAM 측정은 저장소의 `evaluation/reports/raw/.measure.lock`을 `O_CREAT|O_EXCL`로 잡는다.
- 다음 중 하나면 stale 락으로 보고 깨뜨린다. 깨뜨린 락은 `lock_history.jsonl`에 남긴다.
  - 같은 호스트에서 소유 프로세스가 종료됨(Windows: `GetExitCodeProcess` ≠ STILL_ACTIVE)
  - 12시간 초과
  - 손상된 락 파일
- 비정상 종료는 자식 프로세스를 kill하는 테스트로 확인한다.
- 경쟁 조건 (리뷰 1차 H6):
  - 락 파일은 내용을 임시 파일에 쓴 뒤 `os.link`로 원자적으로 만든다. 그래서 빈 락이나 반쯤 쓴 락이 보이지 않는다.
  - 파싱할 수 없는 락은 10초가 지나야 stale로 본다.
  - stale 락 탈취는 별도의 breaker 락 아래에서 한다. 락을 다시 읽어 같은 락이고 여전히 stale일 때만 깬다. 그래서 같은 stale 락을 본 두 경쟁자가 동시에 락을 가질 수 없다. 늦은 쪽이 새 락을 지우던 경쟁을 결정적으로 재현하는 테스트가 있다.
- pytest와 빌드는 락으로 막을 수 없다. "측정 중에는 돌리지 않는다"는 사람이 지키는 규칙이다.

## 6. Regression Threshold

A-8 재측정 결과로 정했다(2026-12-01, 실험 결과를 보기 전). 근거는 `OCR_FROZEN_BASELINE_V01.md` §4.1·§7에 있다.

| 종류 | 기준 |
|---|---|
| 정확도 비열등 마진 δ | KDoc strict presence −2.0pt, DocLayNet aligned CER +0.3pt, smoke aligned CER +0.5pt(합성, 참고). paired 그룹 bootstrap 95% CI의 불리한 쪽 끝이 δ 안이면 비열등 |
| 지연 P50 | CUDA +7%, CPU(기본 스레드) +15%, CPU-t8은 2회 독립 run 후 +30% |
| 메모리 | run 최대 Peak VRAM Δ / Peak RSS +10%, 데이터셋 실행 순서 동일 |

- 추론은 결정적이다. 같은 설정의 run 간 예측이 비트 단위로 같았다(112/112페이지). 그래서 정확도 δ는 페이지 표본의 불확실성만 반영한다. δ는 legacy MDE의 약 0.6배다.

## 7. 한계

- DocLayNet GT는 PDF 텍스트 셀을 자동 병합한 것이다. 사람이 검증하지 않았다. 박스 지표(det, E2E)는 GT 관례를 반영한다.
- KDoc에는 줄 박스가 없다. GT-crop 인식 평가에서 제외하고, 제외했다고 보고한다.
- 근접 중복 검사는 시각 해시와 텍스트에 기반한다. 같은 양식에 내용만 다른 문서(공문 서식)는 가족으로 묶이지 않을 수 있다. 기관 접두어 수준의 겹침은 §2.5 한계로 남긴다.
- MDE는 정규 근사다. 그룹이 2–11개인 영어 세트에서는 의미가 약하다.

## 8. 다음 단계

- 각 실험은 결과를 보기 전에 `experiments/registry.yaml`에 주 지표와 채택 기준을 등록한다.
- KDoc calibration 용도는 주인 확인 후 연다(D1).
- 영어 blind 보강은 추가 데이터 승인 사항이다(`DocOCR v0.2 승인 및 보완사항.md` §2).

## 9. 설명 체크리스트

- [x] 왜 역할을 5개로 나누나? v0.1 데이터가 이미 분석에 쓰여 blind가 아니고, 튜닝·보정·채택·최종 판정이 같은 데이터를 쓰면 낙관 편향이 생긴다.
- [x] 누수는 어떤 단위로 막나? source_url/원본 파일 그룹을 근접 중복으로 합친 가족 단위다.
- [x] 왜 그룹 bootstrap인가? 같은 문서의 페이지와 같은 줄의 jitter는 독립 표본이 아니다.
- [x] 프로토콜 변경을 개선으로 착각하지 않으려면? v0.1 키를 고정하고, 같은 예측을 두 프로토콜로 다시 계산해 v0.1 키 불일치 0을 확인한다.
