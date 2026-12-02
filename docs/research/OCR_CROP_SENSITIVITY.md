# R-012: Crop 경계 민감도와 공식 구현과의 Numerical Parity (EXP-003)

- 트랙: R-OCR / R-NAT
- 상태: 완료 (Stage B). **정책 채택 후보 없음**(사전 등록 규칙), parity 진단과 Golden Artifact는 산출물로 남긴다
- 관련 코드: `ocr/crop_policy.py`, `ocr/crop.py`, `evaluation/crop_parity.py`(`docintel ocr crop-parity [--verify]`), `evaluation/ocr_recog_eval.py`(`receval --config`), `evaluation/ocr_compare.py`(`compare_receval`)
- 사전 등록: `experiments/registry.yaml` EXP-003 `preregistration_v2`(커밋 `04d43af`, 측정 전)
- 원자료(git 제외): `evaluation/reports/raw/v02-stageB/exp003_*`, `evaluation/reports/raw/golden/v02-exp003a/`
- 작성일: 2026-12-02

## 1. 문제 정의

- v0.1에서 공식 PaddleOCR과 DocOCR은 같은 가중치를 쓰는데도 줄 텍스트가 6–11% 달랐다. 박스는 1–2 px 차이였다.
- Stage A의 GT-crop 평가에서는 같은 GT 박스를 ±2 px 흔들면 줄의 21–40%가 바뀌었다(R-011 §5).
- 질문은 두 가지다.
  - (A) 공식과의 불일치는 어느 단계에서 생기는가?
  - (B) crop 정책(정수화, 여백, 보간)으로 경계 민감도를 30% 이상 줄일 수 있는가? 정확도는 잃지 않아야 한다.

## 2. 동작 원리

인식 입력은 `검출 quad → (정책) → 원근 변환 crop → 높이 48 리사이즈 → 정규화`로 만들어진다.

- CTC 인식기는 폭 8 px마다 한 프레임을 낸다.
- crop 경계가 1 px 움직이면 리사이즈 배율이 바뀐다. 그러면 프레임 경계도 글자에 대해 이동한다. 공백이나 기호처럼 확률이 경합하는 프레임에서는 argmax가 뒤집힐 수 있다.
- 정책은 인식 crop 영역만 바꾼다. **출력 폴리곤은 바뀌지 않는다**(요구서 §11).
  - 정수화: `none`(기본, float), `round`, `floor`, `ceil`, `outward`, `official`
    - `official`은 PaddleX 사양의 재구현이다: DBPostProcess의 round+clip, CropByPolys의 int32 + `minAreaRect` 재적합. 코드는 복사하지 않았다(Apache-2.0 사양).
  - 여백: quad 축 방향으로 고정 px, 또는 글자 높이(quad의 짧은 변) × k
  - 보간: warp(cubic / linear), rec resize(linear / area / cubic)

## 3. 실험 A — 단계별 parity (공식과 같은 입력)

방법:

- legacy 9페이지(데이터셋당 3)를 쓴다. 같은 확률 맵을 공식 `DBPostProcess`(`.venv-ref`)에 넣어 얻은 공식 박스 461개 각각을 네 가지로 crop한다.
  - 공식 `CropByPolys`
  - 우리 재구현 `official_crop_quad` + `crop_quad`
  - 공식 정수 박스를 그대로 우리 `crop_quad`
  - 우리 float 박스(IoU로 대응)
- 네 crop을 **같은 ORT 인식기**(CPU, 배치 1, greedy)로 읽는다. 런타임과 배치 구성 차이를 없애기 위해서다.

| 비교 | 바뀐 줄 / 461 | 해석 |
|---|---|---|
| 공식 crop ↔ 우리 float 박스 crop (전체) | **44 (9.5%)** | v0.1 불일치와 같은 크기 |
| 박스 좌표: 공식 정수 박스 ↔ 우리 float 박스 (같은 crop 코드) | **33** | DB 출력 정수화가 가장 크다 |
| int32 cast + minAreaRect 재적합 ↔ 그대로 | 11 | 공식 crop 연산의 박스 재적합 |
| crop 구현 잔차: 공식 crop ↔ 우리 재구현 | 3 | 픽셀 동일 257/458(크기 같은 458개 중). DLT(float64)와 `getPerspectiveTransform`(float32)의 작은 차이 |
| 배치 구성: 파이프라인 배치 6 ↔ 배치 1 (우리 crop) | 9 / 461 (2%) | 패딩 폭 효과. 존재하지만 작다(COMPETITIVE_RESEARCH §9.6) |
| 공식 crop 연산을 우리 float 박스에 적용 ↔ 우리 crop | 31 | 재적합·정수화가 우리 박스에서도 같은 크기의 차이를 만든다 |

- **H3-1 지지**: 공식과의 불일치는 주로 좌표 정수화(DB 출력 반올림 → 33, crop 연산의 int32·재적합 → 11)에서 온다. crop 구현 자체의 잔차는 작다(3줄).
- 어느 쪽도 체계적으로 더 정확하지 않다. 예시에서 우리 crop이 맞는 경우("개선 관련")와 공식이 맞는 경우("JOB" vs "J0B")가 섞여 있다(원자료 `exp003_crop_parity.json`, 비KDoc 예시만).
- **Reference Parity Mode**: `rounding="official"`로 공식 crop을 텍스트 기준 99.3%(458/461) 재현한다. 비트 동일은 아니다.
  - 승인 §6: "실제 필요한 경우에만 구현". 정확도 이점이 없고(§4: 오히려 불안정) parity 자체가 목표가 아니므로, 별도 모드를 기본 경로로 만들지 않는다. 설정 값으로만 남긴다.

### 3.1 Golden Artifact

- `evaluation/reports/raw/golden/v02-exp003a/page0–8.npz`(git 제외, 약 40 MB)와 SHA-256 manifest
- 내용: det 입력 텐서, 확률 맵, 우리 박스·공식 박스, crop, 배치 1 rec 입력 텐서, 프레임별 top-5 확률(인덱스+값), greedy 텍스트, 입력 이미지 SHA-256
- `docintel ocr crop-parity --verify`가 같은 머신에서 단계별 최대 오차를 다시 계산한다.
  - 2026-12-02 재실행 결과: 9페이지 파일 해시 일치, det 입력·확률 맵·박스·rec 입력 최대 오차 모두 0, crop 461/461과 텍스트 461/461 일치(`exp003_golden_verify.json`).
  - 같은 머신·같은 런타임에서의 재현성만 확인한 것이다. 다른 머신이나 다른 ORT 버전에서의 허용 오차는 아직 재지 않았다.
- C++ 런타임은 이 파일을 단계별 허용 오차의 기준으로 쓴다(R-NAT, DOC_RUNTIME_MIGRATION_NOTES 예정).

## 4. 실험 B–G — crop 정책과 경계 민감도

방법(사전 등록 v2):

- dev GT-crop을 쓴다: smoke seed 0(정확한 quad) + DocLayNet v0.2 tuning(자동 직사각형). 623줄, 문서 그룹 14개.
- jitter ±1 px(10변형), 배치 1. 줄 단위 불안정률을 문서 그룹 paired bootstrap(4,000회)으로 비교한다.
- 후보 규칙: 상대 감소 30% 이상 + dev E2E가 비열등 마진 안이어야 한다.

| 정책 | 불안정률 (기본 0.196) | 상대 변화 | 95% CI (차이) | GT-crop CER (기본 8.46%) |
|---|---|---|---|---|
| round / floor / ceil / official | 0.228–0.252 | +16 ~ +29% | 0 제외(**악화**) | 8.41–8.55% |
| outward | 0.204 | +4% | 0 포함 | 8.47% |
| pad 1 px | 0.152 | −22% | [−9.2, +2.9]pt | 8.50% |
| **pad 2 px** (최선) | 0.148 | **−25%** | [−11.0, +3.9]pt | 8.55% |
| pad 4 / 8 px | 0.169 / 0.247 | −14 / +26% | 0 포함 | 9.06 / 10.00% (악화) |
| 상대 여백 k=0.05–0.20 (수정 후) | 0.172–0.202 | −12 ~ +3% | 0 포함 | 8.60–9.71% |
| 세로만 2 px / 0.1h | 0.173 / 0.181 | −11 / −7% | 0 포함 | 8.54 / 9.16% |
| 가로만 2 px / 0.1h (수정 후) | 0.193 / 0.204 | −2 / +4% | 0 포함 | 8.45 / 8.49% |
| warp linear / rec area / rec cubic / linear+area | 0.207 / 0.244 / 0.207 / 0.249 | +6 / +25 / +6 / +27% | — | 8.44–8.58% |

- **사전 등록 기준(−30%)을 넘는 정책이 없다.** 그래서 validation 확인 단계로 넘어간 후보가 없다(validation 미열람).
- 정수화는 모두 불안정을 키운다. DocOCR v0.1의 float 좌표 유지(ADR-0012 §3)가 경계 안정성에서도 맞는 선택이었다는 근거다.
- 여백 효과는 데이터셋마다 방향이 반대다.
  - DocLayNet(박스가 글자에 딱 맞는 자동 직사각형)에서는 pad 2 px가 불안정률을 −31% 줄였다. 다만 dev 2문서뿐이라 CI가 없다.
  - smoke(정확한 quad)에서는 +10% 늘었다.
  - 이것은 "여백이 필요한가"가 **GT 박스의 관례**에 달려 있음을 뜻한다. 실제 파이프라인 입력인 검출 박스는 이미 unclip 1.5로 넓혀져 있다.
- dev E2E(검출 박스, CUDA)에서도 개선이 확인되지 않았다.
  - pad1: KDoc tuning strict +1.5pt [−1.2, +4.5]
  - pad2: −1.5pt [−4.9, +0.5]
  - DocLayNet은 2문서라 CI가 없다.
- 상대 여백 구현 버그(측정 중 발견, `7481c72`):
  - 글자 높이로 세로 변 길이를 써서, 세로로 긴 박스에서 줄 길이만큼 여백이 붙었다(재현 테스트 있음).
  - 이 때문에 첫 측정에서 smoke E2E CER이 13.9% → 25%로 튀었다. 고친 뒤 다시 잰 값은 14.2–15.8%다.
  - 표의 상대 여백 값은 수정 후 값이다. 수정 전 값은 원자료에 그대로 남겼다.

## 5. 결론과 상태 (사전 등록 status_rule)

| 항목 | 상태(제안) | 근거 |
|---|---|---|
| parity 진단 A·B·F | 산출물(채택 대상 아님) | 불일치 원인 = 좌표 정수화(33+11/44), 구현 잔차 3, 배치 2% |
| 정수화 정책 B | **Rejected** | 불안정 +16~29%(CI 0 제외) |
| 고정·상대·비대칭 여백 C·D·G | **Rejected** | −30% 기준 미달(최선 −25%, CI 0 포함), 큰 여백은 CER 악화 |
| 보간 F | **Rejected** | 개선 없음(rec area +25% 악화) |
| Reference Parity Mode | 설정 값으로만 유지(`rounding="official"`) | 텍스트 기준 99.3% 재현, 정확도 이점 없음 |
| 적응형 crop E·후보 선택 H | EXP-011로 이월 | 오라클 상한(틀린 줄의 10–33%가 다른 crop으로 맞음, R-011 §5)은 그대로 유효하다. 고정 정책이 아니라 줄별 선택만 남은 경로다 |

## 6. 한계

- dev의 DocLayNet은 2문서다. 데이터셋별 불안정률의 CI는 smoke(12그룹)에만 있다.
- jitter는 ±1 px(10변형)이다. Stage A의 ±2 px(28변형)보다 작다. 측정 비용 때문이다.
- crop parity는 9페이지 461줄이다. KDoc은 GT 박스가 없어 parity(공식 박스 기준)만 쟀다.
- 공식 crop 비트 동일 재현은 하지 않았다(float32 `getPerspectiveTransform`을 쓰지 않음).

## 7. 설명 체크리스트

- [x] 공식과 다른 이유는? 주로 좌표 정수화다(DB 반올림, crop 연산의 int32·재적합). 런타임이나 crop 수식이 아니다.
- [x] 여백을 주면 안정해지나? 정확한 quad에서는 오히려 불안정해지고, 딱 맞는 자동 GT 박스에서만 줄어든다. 30% 기준을 넘는 정책은 없었다.
- [x] 무엇이 남았나? 줄별로 crop 후보를 고르는 방식(EXP-011)과 C++ parity용 Golden Artifact다.
