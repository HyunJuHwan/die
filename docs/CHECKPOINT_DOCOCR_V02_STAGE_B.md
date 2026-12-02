# DocOCR v0.2 Stage B 체크포인트 — 정확도 실험 (EXP-003 → 004 → 009 → 002)

- 일자: 2026-12-02
- 기준 문서:
  - `docs/plans/`의 요구서, 실행 계획서, 승인 및 보완사항(우선 적용)
  - **주인 결정 2026-12-01**(`docs/plans/DocOCR v0.2 주인 결정 2026-12-01.md`)
- 시작 커밋 `fd51cb5`(Stage A 리뷰 수정 완료) → Stage B 커밋은 §3 표에 있다. 모두 로컬 커밋이고 **push하지 않았다**
- **기본 설정**: Stage B 측정 중에는 바꾸지 않았다. 리뷰·주인 승인 뒤 단독 커밋 `5e11287`로 EXP-004 V2′를 채택했다(§10, ADR-0014). 기준선은 v0.2-B(R-015)다.
  - 채택 후보(EXP-004 V2)는 독립 리뷰(D8)를 거친 뒤 별도 커밋으로 기본값을 바꾼다.
  - **갱신(2026-12-02, §9)**:
    - D8 리뷰 1차 지적을 고치고 다시 측정했다.
    - 주인 결정으로 채택 후보가 **V2'**(β_ko +2.0, β_lat 0)로 바뀌었다.
    - 기본값 변경과 새 Baseline 기록은 코디네이터 재확인 뒤에 한다.
    - §1.2의 "+31 ms"와 "출력 동일"은 §9.1·§9.2에서 정정했다.
  - 이 단계 종료 시점의 기본 출력은 Frozen Baseline과 비트 단위로 같다(§6).
- 상세 근거:
  - `docs/research/OCR_CROP_SENSITIVITY.md` (R-012, EXP-003)
  - `docs/research/OCR_WHITESPACE_DECODING.md` (R-013, EXP-004)
  - `docs/research/OCR_DETECTION_TUNING.md` (R-014, EXP-009·EXP-002)
  - `experiments/registry.yaml`
- 통계: 문서 그룹 paired bootstrap 10,000회(GT-crop 비교는 4,000회), seed 20261201, 95% CI. MDE는 α 0.05, 검정력 0.8 기준. 그룹이 5개 미만이면 CI·MDE를 내지 않는다(Inconclusive)

## 1. 실험별 요약

### 1.1 EXP-003 Crop 경계 민감도·Numerical Parity — 제안 상태 **Rejected**(정책), parity는 산출물

**가설**:
- H3-1: 공식과의 불일치는 좌표 정수화 때문이다.
- H3-2: 여백 정책으로 jitter 불안정률을 −30% 이상 줄인다.
- H3-3: 보간 방식이 불안정률에 영향을 준다.

**Parity(legacy 9페이지, 공식 박스 461개)**:
- 공식과 우리 결과가 다른 줄은 44개(9.5%)다.
- 원인별로 나누면: 박스 좌표 정수화 33, int32 + minAreaRect 재적합 11, crop 구현 잔차 3, 배치 6 vs 1 효과 9(2%).
- → **H3-1 지지.**

**Golden Artifact** 재검증(같은 머신): 모든 단계의 최대 오차가 0이다. crop과 텍스트 모두 461/461 일치한다.

**정책(dev GT-crop 623줄, 14그룹)**:
- 기본 불안정률은 0.196이다.
- 최선은 pad 2 px로 −25%(차이 CI [−11.0, +3.9]pt), 그다음 pad 1 px −22%다.
- 정수화 정책은 모두 +16~29% 악화했다(CI 0 제외).
- 보간은 개선이 없었다.

**판정**: −30% 기준을 넘는 정책이 없다. → 후보 없음, **validation 미열람**.

**표본 한계**:
- DocLayNet dev는 2문서라 데이터셋별 CI가 없다.
- jitter는 ±1 px만 썼다.

### 1.2 EXP-004 디코딩·공백 — 제안 상태 **V2 Adopted 후보(D8 리뷰 대기)**, V1·V3 **Optional**

**가설**:
- H4-1: 선택적 beam이 beam 이득의 80%를 비용 25% 이하로 얻는다.
- H4-2: 공백 bias(1–2 파라미터)가 공백 F1을 올린다.

**β 선택(KDoc 사용 안 함, 주인 결정)**:
- `β_ko=+2.0`: smoke ko/mixed 99줄 GT-crop에서 ws F1 0.932 → 0.941.
- `β_lat=−0.25`: DocLayNet + smoke en 524줄에서 사실상 효과 없음.
- 두 값을 validation 전에 고정했다(`4087a0b`).

**Validation(KDoc 43그룹, 기본 0.393)**:

| 후보 | KDoc strict 차이 [95% CI] | MDE | 디코딩 추가 비용 | 제안 |
|---|---|---|---|---|
| V1 sel_tau9 (선택적 beam) | +5.9pt [+2.5, +10.0] | 5.3pt | +0.64 s/page | Optional(비용 > 0.1 s) |
| **V2 space_final** (공백 bias, greedy) | **+12.5pt [+7.3, +18.1]** | 7.8pt | **+31 ms/page** | **Adopted 후보** |
| V3 sel_tau9_space | +12.8pt [+7.8, +18.3] | 7.5pt | +0.83 s/page | Optional(V3−V2 +0.3pt [−1.1, +1.8]) |

**언어·문자 체계별 (V2)**:

| 묶음 | 결과 |
|---|---|
| 한국어 실문서 (KDoc validation) | +12.5pt, 개선 |
| 한국어 실문서 (KDoc legacy, 비blind) | +12.8pt [+7.3, +18.3] |
| 한국어 합성 (smoke ko GT-crop) | 줄 정확 0.892 → 0.909, CER 1.54 → 1.20%, 개선 |
| 혼합 (smoke mixed) | 0.831 → 0.877, 개선 |
| 영어 실문서 (DocLayNet legacy 11그룹) | CER −0.00pt [−0.02, +0.01], 비열등 |
| 영어 실문서 (DocLayNet validation) | 2그룹, **Inconclusive** |
| 영어 합성 (smoke en) | 그룹 부족 |

- **FCR**(GT-crop legacy): 2건 / 고친 줄 12건(0.10%).
- no-ws presence는 +0.3pt뿐이다. 이득은 거의 전부 공백에서 나온다.

**사전 등록 Adopted 규칙 충족 여부**:
- KDoc CI 하한 > 0 ✅
- legacy DocLayNet CER CI 상한 ≤ +0.3pt ✅
- 디코딩 +0.1 s/page 이하 ✅

**표본 한계**:
- 영어 판정은 legacy(비blind)에만 기댄다.
- `β_ko`는 격자 끝 값이다.
- 페이지 P50이 +7.1%다(repeat 1, §5).

### 1.3 EXP-009 Adaptive Resolution — 제안 상태 **Rejected**(영역 단위 재검출은 **Deferred**)

**가설**: H9-1 저해상도 1차 검출 + 재검출로 CPU 지연 −50%, 정확도 유지.

**dev CPU 결과**:

| 설정 | 페이지 P50 변화 | smoke CER |
|---|---|---|
| max960 | −28% | +20.7pt [+0.4, +53.5] 악화 |
| max1280 | −17% | +9.6pt [+0.1, +22.9] 악화 |
| max1600 | −8% | – |
| 페이지 단위 2-pass | 재검출 0–4%, max960과 같은 결과 | – |

- KDoc은 결론 불가다(28그룹, MDE 7.8pt).

**판정**: 후보 규칙(−30% + 정확도 비열등)을 만족하는 설정이 없다. → **validation 미열람**.

**표본 한계**:
- CPU 지연은 repeat 1이다(run 간 변동 약 7%).
- DocLayNet dev는 2그룹이다.

### 1.4 EXP-002 검출 최적화(축소) — 제안 상태 **Rejected**

**1단계(AI 보조 분류, 사람 검토 아님)**:
- DocLayNet 누락 361줄의 내역: 긴 예측 줄 안에 포함 30%, 부분 겹침 24%, 점선·기호 23%, 분할 12%, 예측 없음 11%.
- 예측 없음은 대부분 깨진 텍스트 레이어였다.
- 결론: DocLayNet 검출 지표는 주로 GT 관례를 반영한다.
- KDoc missing 7건(5페이지)은 미해결이다(주인 이미지 검토 필요, §8).

**dev 격자 27점**:
- 규칙으로 선택한 후보는 t2_b6_u18(thresh 0.2, box 0.6, unclip 1.8)이다.
- dev KDoc +1.5pt [−2.5, +5.7]. 선택 기록은 validation 전에 커밋했다(`292a526`).

**Validation과 legacy 결과**:

| 지표 | 차이 [95% CI] | 판정 |
|---|---|---|
| KDoc validation strict | −0.3pt [−2.5, +2.2], MDE 3.4pt | 개선 없음 |
| legacy DocLayNet CER | **+1.05pt [+0.12, +2.25]** | 마진 +0.3pt 초과 → 악화 |
| smoke det recall | −9.9pt | 악화 |
| smoke det precision | −9.8pt | 악화 |

**판정**: Rejected. 기본 DB 파라미터는 그대로 둔다.

## 2. Quality Gate (계획서 §5.2 게이트 + 실험 규칙)

| # | 항목 | 상태 | 근거 |
|---|---|---|---|
| 1 | 사전 등록 후 측정 | ✅ | `04d43af`(측정 전), 후보 고정 `4087a0b`(EXP-004), `292a526`(EXP-002). 모두 validation 실행 전이다. 결과를 본 뒤 기준·격자·데이터 정책을 바꾸지 않았다 |
| 2 | 주인 결정 준수 | ✅ | KDoc은 β 선택·보정 학습·calibration에 쓰지 않았다(β는 smoke·DocLayNet GT-crop만). KDoc 결과를 보고 β를 바꾸지 않았다. 영어 데이터 추가 다운로드 없음. push 없음. 언어별로 보고했다(§1.2) |
| 3 | 기본 출력 불변 | ✅ | Stage B 코드로 다시 잰 legacy 112페이지 기본 예측이 Frozen Baseline run 2개(`5a7813`, `0c3925`)와 텍스트·좌표 112/112 일치한다(캐시 사용 0). 기본값일 때 `config_sha256` 불변(`V02_FIELDS`, 테스트) |
| 4 | Held-out 규칙 | ✅ | validation 열람 3회, 모두 목적을 기록했다(`experiments/heldout_access.jsonl`, 커밋). blind 봉인 유지(열람 0) |
| 5 | 구현·결과 커밋 분리 | ✅ | 구현: `00dea04`, `7a2ca84`, `7481c72`, `7a60f6d`. 결과·기록: `292a526`, `900c206`, `78123c7`, 본 문서. 기본값 변경 커밋 없음 |
| 6 | 연구 노트 | ✅ | R-012, R-013, R-014(TEMPLATE 구조, 실패·한계 포함) |
| 7 | 원자료 보존 | ✅ | §4 |
| 8 | 품질 검사 | ✅ | §5 |

## 3. 로컬 커밋 (`fd51cb5` 이후, push 없음)

| 커밋 | 내용 | 종류 |
|---|---|---|
| `04d43af` | 주인 결정 원문 기록, 사전 등록 v2(EXP-003·004·009·002·010) | 등록 |
| `00dea04` | crop 정책·디코딩 정책·2단계 검출 구현(기본값 비트 동일) | 구현 |
| `7a2ca84` | crop parity·Golden Artifact 도구, 설정 기반 GT-crop 평가, 실험 설정 | 구현 |
| `4087a0b` | EXP-004 validation 후보 고정(validation 전) | 등록 |
| `7481c72` | 상대 여백 '글자 높이' 버그 수정(재현 테스트), receval 짝 비교, 검출 누락 분류 | 구현·수정 |
| `7a60f6d` | 공백 bias 빠른 경로(출력 동일), det_review mypy 수정 | 구현 |
| `67c0d35` | validation 열람 기록 커밋 | 기록 |
| `292a526` | EXP-002 dev 결과와 후보 1개 기록(validation 전) | 등록 |
| `900c206` | 레지스트리 결과·상태, R-012, 열람 기록 2건 | 결과 |
| `78123c7` | R-013, R-014, 연구 색인, ROADMAP | 결과 |
| (이 커밋) | 본 체크포인트, Stage B 원자료 해시 목록 | 결과 |

## 4. 원자료 보존

| 묶음 | 파일 | 크기 | 백업 위치 | 검증 |
|---|---|---|---|---|
| Stage B 신규: 측정 run 12개, receval 44개, Golden Artifact 9페이지(npz, manifest), 분석 요약, 게이트 로그, 락 이력 | 344 | 200,372,861 bytes | `<저장소 밖 로컬 백업 경로>\raw\v02-stageB-20261202` | 백업 344/344 ok(누락·변경 0). 원본도 344/344 그대로(나머지 185파일은 이전 묶음) |

- 해시 목록: `evaluation/reports/raw_manifests/v02-stageB-raw-20261202.json`(커밋)
- 만들 때 이전 묶음(v0.1, Stage A) 185파일을 다시 확인했다. 변경 0, 누락 0.
- 백업은 OneDrive 밖 로컬 폴더에 있다. 같은 물리 디스크라 디스크 고장에는 보호되지 않는다.
- Golden Artifact와 review sheet에는 문서 이미지 crop이 들어 있다. git에 넣지 않았고 로컬에만 둔다(D9).

## 5. 품질 검사

최종 실행: 2026-12-02, 커밋 `78123c7` 트리. 로그는 `evaluation/reports/raw/v02-stageA/gate-stageB-final/`에 있다(게이트 스크립트의 기존 경로).

| 검사 | 결과 |
|---|---|
| `ruff check .` | All checks passed |
| `mypy` (strict) | 90 files, no issues |
| pytest core env (Py 3.13) | 288 passed, 11 skipped |
| pytest ML env (Py 3.12) | 322 passed, 7 deselected |
| pytest `-m "model or gpu"` | 7 passed |
| license audit core / ML | 25 / 63 배포판, 플래그 0, unknown 0 |
| `scripts/check_wheel.py` | OK |
| `scripts/fetch_models.py --verify` | ok |
| `docintel exp validate` | 11 experiments, 0 problem |
| `docintel ocr profiles check` | validation 52 / blind 64 해시 일치, 누수 위반 0, 그룹 drift 0 |

- Stage B 중 SAC 차단은 기록된 것이 없다.
- 측정 중 발견해 고친 결함:
  - 상대 여백 버그(`7481c72`, 재현 테스트 포함)
  - 공백 bias 비용 문제(`7a60f6d`, 출력 동일을 dev·validation 전 페이지로 확인)
  - crop-parity CLI의 cp949 출력 실패(ASCII JSON으로 바꿈)
  - `7481c72`에 mypy 오류가 남은 채 커밋된 것(다음 커밋 `7a60f6d`에서 수정, 메시지에 기록)

### 5.1 중단된 측정 처리

- Orca 재시작으로 EXP-003 dev E2E run `ocr-20261201T100444Z-f00bd7`(상대 여백 수정 후 재측정)이 268/357행에서 끊겼다. segment 0은 running 상태였고 stale 락이 남았다.
- resume 규칙대로 같은 시스템으로 이어서 실행했다(segment 1 완료, 각 시스템 28/28페이지).
  - 환경이 다른 segment가 섞였으므로 `latency_comparable=False`다. **이 run은 정확도 판정에만 썼다.**
  - stale 락은 다음 측정 시작 때 "older than max age" 규칙으로 탈취·기록됐다(`lock_history.jsonl`, 2026-12-01T23:56:27Z).

## 6. 기본 설정이 바뀌지 않았다는 근거

- 모든 새 필드(`decoder`, `sel_tau`, `sel_margin`, `space_bias_ko`, `space_bias_lat`, `crop_policy`, `det_two_pass`)의 기본값은 v0.1 동작과 같다.
- 이 필드들은 기본값일 때 `config_sha256` 계산에서 빠진다(테스트 `test_config_accepts_json_dicts_and_keeps_default_hash_fields`).
- 실측 근거:
  - legacy 112페이지 기본 예측이 Frozen Baseline과 비트 단위로 같다(§2-3).
  - EXP-002 `t3_b6_u15`(기본값과 같은 DB 값을 설정 파일로 준 것)가 기본 결과를 정확히 재현했다.

## 7. 미검증 항목

- **EXP-004 V2 페이지 지연**: validation 1회(repeat 1)에서 페이지 P50 +7.1%(821 → 879 ms)였다. CUDA 회귀선 +7%와 거의 같다.
  - 디코딩 단계 증가는 +31 ms(3.8%)이고, dev는 +3.4%였다.
  - 채택 전 반복 측정(repeat ≥ 3, 같은 세션)으로 확인해야 한다.
- **영어 효과**: DocLayNet validation 2그룹이라 결론을 낼 수 없다. legacy DocLayNet은 비blind다.
- `β_ko=+2.0`이 격자 끝이다. 최적값이 더 클 가능성을 확인하지 않았다(사전 등록 위반을 피하려고).
- KDoc missing 7건의 실제 원인(이미지 미열람).
- EXP-002 1단계는 AI 보조 분류이고 사람 검토가 아니다. 표본 40줄은 복원 추출이라 중복이 있다.
- Golden Artifact 재현은 같은 머신·같은 ORT에서만 확인했다. 다른 환경의 허용 오차는 재지 않았다.
- EXP-003 jitter는 ±1 px만 썼다(Stage A는 ±2 px).
- EXP-009 지연은 CPU repeat 1이다.
- 선택적 beam의 near-tie 경로 비효율(전체 정렬)은 고치지 않았다. 결과를 본 뒤의 튜닝이 되기 때문이다.
- 사용자 GPU 앱을 켠 채로 측정했다(D5-b, 종료 요청 안 함). 정확도는 결정적이라 영향이 없고, 지연은 같은 run 안의 짝 비교만 해석했다.

## 8. 주인 결정이 필요한 것

| # | 결정 | 이유 / 현재 처리 |
|---|---|---|
| 1 | **EXP-004 V2(공백 bias)를 기본값으로 채택할지** — D8 독립 리뷰 후 | 사전 등록 Adopted 규칙을 충족한다. 기본값 변경은 리뷰 뒤 별도 커밋으로 한다. 채택하면 `space_bias_ko=2.0`, `space_bias_lat=-0.25`가 되고, `config_sha256`과 Frozen Baseline 대비 출력이 바뀐다(새 Baseline 기록 필요) |
| 2 | 영어 부분 Inconclusive를 어떻게 다룰지 | 현재 근거는 legacy DocLayNet 비열등뿐이다. 영어에만 bias를 끄는 선택지(`β_lat=0`)도 있다. 측정상 −0.25와 0은 차이가 없다 |
| 3 | V2 채택 전 지연 반복 측정 | 페이지 P50 +7.1%(repeat 1)가 회귀선과 겹친다. 반복 측정을 승인하면 진행한다 |
| 4 | KDoc missing 7건 이미지 검토 | 5페이지(legacy id: kdoc004, kdoc013, kdoc017, kdoc030, kdoc033). 원문 비공개 원칙 때문에 내가 보지 않았다 |
| 5 | `β_ko` 격자 확장 | 격자 끝이다. 확장하려면 새 버전으로 다시 등록하고 smoke/DocLayNet에서만 골라야 한다(KDoc 사용 금지). 하지 않아도 V2 판정은 유효하다 |
| 6 | EXP-009 영역 단위 재검출 | Deferred. Stage C 이후 별도 실험으로 할지 |
| 7 | push | Stage B 커밋 11개는 로컬에만 있다 |
| 8 | 다음 단계 | 리뷰·결정 후: 기본값 변경 커밋(채택 시) → Stage C(EXP-007 ORT → EXP-008 → EXP-005+006) |

## 9. 독립 리뷰(D8) 1차 지적·수정·재측정 (2026-12-02)

- **리뷰어가 독립 재현한 것**: unit 322 passed, KDoc validation +12.459pt [7.287, 18.150], MDE 7.813pt, legacy DocLayNet CER CI 상한 +0.0102pt, FCR 2/수정 12, Frozen 112/112·해시 일치, 후보 고정·validation 열람 기록, β 선택에 KDoc 미사용, EXP-003/009/002 기각 타당.
- **리뷰어 권고**: V2 기본값 채택 보류.
- **주인 결정(2026-12-02, Item #16)**:
  - 리뷰를 통과하면 V2를 채택한다.
  - 영어 보정값은 β_lat=0으로 한다.
  - β_ko 범위 확장은 향후 과제로 남긴다.
  - → 채택 후보는 **V2'**(β_ko +2.0, β_lat 0)이다. 측정 전에 등록했다(`33e6412`).
- 상세는 R-013 §10에 있다. 원자료는 `evaluation/reports/raw/v02-stageB-review1/`에 있다.

### 9.1 항목별 재현·수정·결과

| # | 지적 | 재현(수정 전 실패) | 수정 (`613b2f5`) | 결과 |
|---|---|---|---|---|
| D8-1 | 빠른 경로가 기존 정확 구현과 비트 동치가 아님 | 동률·비트 동치 테스트 7개 실패 | 정식 정의를 정했다: 레이블 = `p_c·w_c`의 float64 argmax(동률은 낮은 인덱스), 확률 = `float32(p·w/Z)`(Z = 실제 행 합 + p_s(e^β−1)). beam 입력도 같은 Z를 쓴다 | 빠른 경로는 **정식 정의와** 비트 동치다(테스트, 정확한 동률 포함). 정식 정의와 **첫 구현은 합성 경계(반올림 동률) 사례에서 레이블이 다를 수 있다.** 첫 구현과 레이블·점수가 같다는 것은 측정한 실데이터(약 100만 프레임)에 한정된 관찰이다. 이전 빠른 경로는 텍스트는 같고 점수가 96%의 줄에서 최대 2.3e-6 달랐다. **"출력이 같다"는 이전 보고를 정정한다** |
| D8-2 | β_lat 코호트에 smoke ko/mixed 52줄이 섞임 | 코호트 테스트 실패 | `evaluation/space_bias_select.py`가 등록 정의(DocLayNet v0.2 tuning + smoke en = 472줄)를 고정한다 | 처음 run 재계산과 정식 디코더 재측정 모두에서 **승자 같음**(β_ko +2.0, β_lat −0.25). 후보 값 불변 |
| D8-3 | 한글 판정이 자모를 놓침. 원시 greedy가 정규화돼 저장됨 | 테스트 3개 실패 | `contains_hangul`(조합형·호환·확장·반각 자모 포함). `text_greedy`를 원시로 저장하고 `text_raw`·`hyp_raw`·`hyp_greedy_raw`를 추가 | validation의 자모만 있는 2줄이 한국어 분기로 바뀌었다. V2 재측정이 첫 판정 run과 2/52페이지에서 다른 이유다. 평가 텍스트는 그대로다 |
| D8-4 | near-tie에 blank가 포함됨 | 테스트 실패 | blank를 빼고, 공백과 최선의 비blank·비공백 문자를 비교한다 | V1·V3는 `sel_margin`을 쓰지 않아 **변화 없음**. sel_m1/m2(비후보)는 고친 뒤에도 거의 모든 줄에서 beam을 쓴다(디코딩 약 1.1 s/page). 등록 문구 그대로의 한계다 |

수정 전 실패 로그: `repro_before_fix.log`(12 failed, 1 passed). 수정 뒤 이 파일의 14개가 모두 통과한다.

### 9.2 재측정 판정 (값 고정, validation 열람 2회 — 목적 기록)

| 후보 | KDoc validation strict | KDoc legacy strict | legacy DocLayNet CER | FCR (GT-crop legacy) | 디코딩 추가 (KDoc) |
|---|---|---|---|---|---|
| V2 (β_lat −0.25) | +12.46pt [+7.29, +18.15], MDE 7.81 | +12.77pt [+7.32, +18.26] | −0.00pt [−0.02, +0.01] | 2/12 (0.10%) | **+85–110 ms/page** (정식 구현, 한도에 걸림) |
| **V2'** (β_lat 0) | **+12.46pt [+7.29, +18.15]** | +12.77pt [+7.32, +18.26] | **기본과 동일** | 0/9 (0%) | **+45 ms/page** (한도 0.1 s 안) |

- V2'의 줄 일치:
  - 한글 줄은 V2와 같다: legacy 3,318/3,318, validation 2,704/2,704.
  - 라틴 줄은 기본과 같다: 7,681/7,681, 5,281/5,281.
  - 테스트로도 확인했다(`0f9c97d`).
- **판정**: V2'는 사전 등록 Adopted 규칙을 충족한다. 영어는 보정하지 않으므로 Inconclusive를 유지한다.
- V2는 정확도는 같지만 비용 때문에 V2'로 대체한다.

### 9.3 반복 지연 (CUDA, 같은 세션, GPU compute 프로세스 23개 전후 동일)

- legacy_full은 교차 순서(AB, BA, AB, BA)로 4 run씩 돌렸다. validation은 repeat 3으로 1회 돌렸다.
- V2' − 기본, 같은 페이지 짝 중앙값:

| 측정 | 짝 중앙값 | 페이지 P50 변화 |
|---|---|---|
| legacy 전체 | +1.8 ~ +2.5% | −1.8 ~ +3.2% |
| legacy KDoc | +5.2 ~ +6.4% | +3.0 ~ +10.0% |
| validation 전체 / KDoc | +2.1% / +2.9% | +5.3% / +7.6% |

- P95: legacy 전체 기본 1962–2068 ms, V2' 2008–2127 ms.
- **기본끼리 run 간 변동**: P50 −4.8 ~ +7.0%, 짝 −2.1 ~ +3.8%.
  - CUDA P50 회귀선 +7%는 run 간 변동과 겹친다. 그래서 비용은 짝 중앙값과 디코딩 단계로 판단한다.
- 판정: V2' 디코딩 +45 ms/page ≤ 0.1 s/page.
- **채택 판정 기준과 적용 범위**:
  - 채택 판정은 사전 등록 기준으로 했다: 디코딩 추가 ≤ 0.1 s/page(V2' +44.67 ms)와 프로필 전체 페이지 P50(공통 회귀선 +7%; validation 전체 +5.28%, legacy 전체 −1.81 ~ +3.19%).
  - **주의**: 같은 +7%를 KDoc 페이지 부분집합에만 적용하면 넘는 측정이 있다. validation KDoc **+7.56%**, legacy P3 run KDoc **+10.02%**다(다른 legacy run +3.02 ~ +5.47%, KDoc 짝 중앙값 +2.92 ~ +6.45%). 판정에는 쓰지 않았고 주의사항으로 기록한다.
- **집계 범위**: 정확도 지표는 validation 52페이지, 줄 일치는 51페이지(줄 수가 다른 1페이지 제외), legacy 줄 일치는 112페이지 전체다.

### 9.4 그 밖의 확인

- 기본 출력 불변: 이번 legacy 4 run의 기본 예측이 Frozen Baseline과 텍스트·좌표 112/112 일치한다.
- QG(`gate-stageB-review1`):

| 검사 | 결과 |
|---|---|
| ruff, mypy strict | 통과 (91 files) |
| pytest core / ML / model·gpu | 302 passed (11 skipped) / 336 passed / 7 passed |
| license core / ML | 25 / 63, 플래그 0 |
| wheel, models verify | OK / ok |
| exp validate | 0 problem |
| profiles check | 누수 0, drift 0 |

### 9.5 커밋 (`af70d50` 이후, push 없음)

| 커밋 | 내용 |
|---|---|
| `613b2f5` | D8-1~4 수정 + 재현 테스트(구현) |
| `33e6412` | 주인 결정에 따른 V2' 후보 등록(측정 전), β_ko 확장을 향후 과제로 기록 |
| `0f9c97d` | V2' 동치 테스트 |
| (이 커밋) | R-013 §10, 레지스트리 review_round1, validation 열람 기록 2건, 본 절 |
| (다음 커밋) | 원자료 해시 목록 v02-stageB-review1 |

기본값 변경 커밋은 하지 않았다.

### 9.6 미검증 항목 (이번 라운드)

- 정식 구현의 디코딩 비용 증가(정확한 float64 행 합)는 재측정 후에 확인됐다. 비용을 줄이려고 정의를 다시 바꾸지 않았다. 바꾸려면 리뷰 판단이 필요하다.
  - 근사 Z를 쓰면 점수가 최대 2.3e-6 달라지고 텍스트는 같다.
- 실데이터에는 정확한 동률 프레임이 없어, 동률 처리 차이는 합성 테스트로만 확인했다.
- sel_m의 등록 문구 한계(blank 지배 프레임)는 고치지 않았다. 비후보다.
- validation 한 페이지에서 기본 99줄, V2·V2' 98줄이다. 첫 판정 run과 같은 동작이고 원인은 분석하지 않았다. 중복 제거 규칙으로 추정한다.
- 영어는 Inconclusive를 유지한다(보정하지 않음).

## 10. 채택과 v0.2-B Baseline — Stage B 마무리 (2026-12-02)

- **재확인 결과**: Codex 재확인은 "V2′ 조건부 채택 가능"이었다. 주인은 "리뷰 통과 시 채택(지연 반복 측정 포함)"을 이미 승인했다(Item #16).
- **채택 전 정리** (재현 테스트를 먼저 쓰고 수정):
  - 예측 캐시 hit가 저장된 원시 필드(`text_greedy`, `text_raw`)를 버리던 문제를 고쳤다(`3f6b3c7`). 수정 전에는 `KeyError`로 실패했다.
  - 문구를 정정했다(`d6f3efc`). 정식 정의와 첫 구현은 합성 경계 사례에서 비동치이고, "비트 동치"는 실데이터 범위의 관찰이다. validation 줄 집계 범위는 정확도 52페이지, 줄 일치 51페이지다.
  - 지연 주의사항을 적었다(`d6f3efc`). 판정은 사전 등록 기준(디코딩 ≤ 0.1 s/page, 프로필 전체 P50)으로 했다. KDoc 부분집합은 P50 +7.56% / +10.02%로 주의사항이다.
- **기본값 변경 단독 커밋** `5e11287`:
  - `space_bias_ko = 2.0`, `space_bias_lat = 0.0`, greedy. ADR-0014.
  - 레지스트리 EXP-004 `adopted`, 영어는 Inconclusive.
  - v0.1 재현 설정 `v01_greedy`.
- **v0.2-B Baseline** (R-015, 깨끗한 트리 `5e11287`, 15항목 메타데이터 결측 0, repeat 3, CPU / CPU-t8 / CUDA):
  - legacy 112페이지, dev, validation(기록용, 목적 기록)을 쟀다. Final Blind은 봉인을 유지했다.
  - **Frozen v0.1 대비 줄 단위**:
    - 박스는 112/112 같고, 라틴 줄은 7,681/7,681 같다.
    - 한글 줄 602/3,318이 바뀌었다. 그중 592줄은 공백만 바뀌었다.
    - 10줄은 문자가 1–2개 빠졌다. 한 프레임짜리 문자 프레임이 공백으로 바뀐 경우다. 공백 무시 presence는 그대로다.
  - **정확도**: KDoc 엄격 presence legacy 0.4745 → 0.6022, DocLayNet CER 동일, smoke CER 0.1170 → 0.0823.
  - **지연 주의**:
    - CPU 디코딩이 KDoc에서 +98 ms/page다(사전 등록 기준은 CUDA 경로). CPU KDoc P50은 +9.8%로 CPU 회귀선 +15% 안이다.
    - Frozen 대비 CUDA KDoc P50 +14.0%는 세션이 다른 비교라 변동이 섞여 있다. 같은 세션 짝 비교에서는 +5–6%였다.
- **원자료**: manifest `v02-stageB-adopt-raw-20261202.json`, 백업 검증(§10 커밋 메시지).
- **QG**: `gate-stageB-adopt`.
- **Stage B 종료.** 이후 기준선은 v0.2-B다. Stage C(EXP-007 → EXP-008 → EXP-005+006)를 사전 등록 후 시작한다.
