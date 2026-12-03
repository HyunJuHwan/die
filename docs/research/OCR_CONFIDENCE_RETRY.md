# R-017: Confidence Calibration과 Adaptive Selective Retry (Stage D: EXP-010 → EXP-011)

- 트랙: R-OCR / Evaluation
- 상태: 완료(Stage D). **기본값 변경 후보 없음.**
  - EXP-010 인식 줄 calibration: Optional
  - EXP-010 검출 calibration: Rejected
  - EXP-011: Rejected
- 기준선: v0.2-B(R-015).
- 사전 등록(측정 전 커밋):
  - EXP-010: `b1c39f4`
  - EXP-011: `cbb740f`, 측정 전 명확화 `86d5d27`
- 주인 결정(2026-12-01): KDoc은 calibrator 적합에 쓰지 않는다. 고정된 calibrator의 평가에만 쓴다.
- 관련 코드:
  - `evaluation/calibration.py`(지표·calibrator·수집), `evaluation/calibration_run.py`
  - `pipeline/retry.py`, `evaluation/retry_eval.py`
  - 합성 적합 세트 `smoke_calib`(`docintel dataset build-smoke --calib`)
- calibrator: `experiments/EXP-010-confidence-calibration/calibrators.json`(숫자만, KDoc 미사용)
- 원자료(git 제외): `evaluation/reports/raw/v02-stageD/{exp010,exp011}/`
- 작성일: 2026-12-03

## 1. 문제 정의

- **EXP-010**: 엔진이 내는 confidence(문자 확률 평균)가 실제 정답 확률과 맞는가? 맞지 않으면 작은 보정으로 맞출 수 있는가?
  - 다음 단위를 나눠서 본다: 인식 줄(GT crop / E2E), 문자, 검출 박스.
- **EXP-011**: 보정된 confidence가 낮은 줄만 다른 방식으로 다시 읽으면 오류를 싸게 고칠 수 있는가? 근거 없이 결과를 바꾸면 안 된다.

## 2. 동작 원리

**Calibrator**

- Platt: `p = σ(a·logit(x) + b)`, 파라미터 2개.
- Isotonic: 단조 계단 함수(PAV).
- 단위마다 적합 세트 안에서만 5-fold 문서 그룹 CV Brier로 하나를 고른다.
- 보정은 순서를 바꾸지 않는다. 그래서 AUROC와 위험-커버리지는 원래 점수와 같다. 바뀌는 것은 ECE와 Brier다.

**Retry**

- 보정 confidence가 τ 미만인 줄을 고른다. 낮은 순서로 페이지 줄의 최대 30%까지, 1회만 한다.
- 후보 최대 4개: beam(같은 공백 bias), 여백 2 px, 여백 1 px, 180° 회전.
- 교체 조건: 다른 텍스트이고, 보정 confidence가 원본보다 δ 이상 높아야 한다.
- 교체하면 원본을 `OCRLine.corrections` / UDR `Correction`에 보존한다.
- 끝까지 τ 미만인 줄은 UNCERTAIN으로 표시하고 텍스트는 그대로 둔다.

## 3. 데이터 역할 (KDoc 적합 금지)

| 역할 | 데이터 |
|---|---|
| 적합 | `smoke_calib`(같은 생성기, 새 seed 2–5, 48문서 677줄, 합성) + DocLayNet v0.2 Tuning(649줄) |
| 평가(비KDoc, 적합·선택에 미사용) | DocLayNet legacy(11그룹, 실문서 영어, 자동 GT), smoke seed 1 legacy(12그룹, 합성) |
| 평가(KDoc, 고정 calibrator) | KDoc validation(목적 기록), KDoc legacy. 줄 박스가 없어 presence test proxy를 쓴다 |
| EXP-011 파라미터 선택 | dev(Tuning 역할: KDoc tuning, DocLayNet tuning, smoke seed 0) |

**KDoc proxy**: test마다 부분문자열 편집 거리가 가장 작은 예측 줄을 찾는다(test 길이의 절반 이하면 "찾음"). 라벨은 그 test의 strict 통과 여부, 점수는 그 줄의 confidence다.

## 6. 실험

### 6.1 EXP-010 결과 (보정 전 → 후)

| 평가 세트 · 단위 | 정확도 | ECE | Brier (차이 95% CI) | 판정 |
|---|---|---|---|---|
| DocLayNet legacy · 줄(GT crop) | 0.665 | **0.270 → 0.040** | 0.271 → 0.188 ([+0.038, +0.132]) | 개선 |
| DocLayNet legacy · 줄(E2E) | 0.725 | **0.252 → 0.037** | 0.260 → 0.191 ([+0.025, +0.125]) | 개선 |
| DocLayNet legacy · 문자 | 0.983 | 0.0187 → 0.0108 (−42%) | [+0.0015, +0.0031] | Brier 개선, ECE −50% 미달 |
| DocLayNet legacy · 검출 | 0.732 | 0.114 → 0.201 | CI 0 포함 | 악화 |
| smoke seed 1 · 줄(GT crop) | 0.888 | 0.083 → 0.109 | CI 0 포함 | 결론 불가(효과 없음) |
| smoke seed 1 · 문자 | 0.997 | 0.0169 → 0.0022 | 개선 | 개선 |
| **KDoc validation proxy** (263/305 test) | 0.574 | **0.393 → 0.098** | 0.396 → 0.251 ([+0.090, +0.189]) | 개선 |
| KDoc legacy proxy (242/274) | 0.669 | 0.302 → 0.061 | [+0.052, +0.149] | 개선 |

- **선택된 calibrator**: 줄(GT crop / E2E) 모두 Platt on mean(a ≈ 0.40, b ≈ −0.86 for E2E), 문자와 검출은 isotonic.
- **원래 confidence는 실문서에서 크게 과신**한다. 적합된 Platt map으로 보면 평균 문자 확률 0.98인 줄의 추정 정답 확률은 약 0.69다.
- **오류 판별력(AUROC, H10-2)**:

| 세트 | mean | min | geo |
|---|---|---|---|
| DocLayNet | 0.700 | **0.733** | 0.704 |
| KDoc validation proxy | 0.558 | **0.604** | – |
| smoke | **0.877** | 0.803 | – |

  - 실문서에서는 최소 문자 확률이 낫고, 합성에서는 평균이 낫다.
- **H10-3 crop 불일치**(±1 px jitter, 원래 변형의 비율):
  - AUROC: DocLayNet 0.749, smoke 0.810.
  - 틀린 줄의 58–63%가 흔들리고, 맞는 줄은 3–11%만 흔들린다.
  - 실문서에서는 어떤 확률 특징보다 좋거나 같은 오류 신호다. 다만 인식을 한 번 더 해야 한다.
- **1차 run의 버그**: 첫 Platt 구현은 감쇠 없는 Newton을 써서 발산했다(a ≈ 5e10).
  - 사전 등록 선택에 영향을 주었다. 그래서 재현 테스트를 먼저 쓰고 고친 뒤(`6a2c78f`) 전부 다시 쟀다.
  - 1차 결과는 원자료에 남겼다. KDoc validation 열람 2회는 모두 기록했다.

### 6.2 EXP-011 결과 (dev, 18개 설정, 같은 run의 기본 대비)

| 설정 묶음 | 재시도 줄 | 교체 | KDoc strict (dev) | 고친 / 망가진 테스트 | GT 줄 고침 / 오수정 | 추가 시간 (짝 중앙값) |
|---|---|---|---|---|---|---|
| τ 0.5 | 9% | 87–154 | −0.38pt | 0 / 1 | 0 / 0 | crops3 +7 ~ +8%, all4 +15 ~ +18% |
| τ 0.6 | 18% | 108–208 | −1.15 ~ −1.53pt | 0–1 / 3–4 | 0 / 0–1 | +30 ~ +80% |
| τ 0.7 | 27% | 113–226 | −1.53 ~ −2.30pt | 0–1 / 4–7 | 0 / 1 | +62 ~ +138% |

- 교체를 많이 고른 후보는 **180° 회전(52–81줄)**, 여백 2 px, 여백 1 px 순이었다. beam은 2–16줄뿐이다.
- 같은 텍스트를 낸 후보(195–906)는 아무것도 바꾸지 않았다.
- **사전 등록 선택 조건(오수정 ≤ 고침/3, 추가 시간 ≤ 20%)을 만족하는 설정이 없다.** 그래서 validation을 열지 않았다.

## 7. 실패 원인과 한계

- **보정 confidence는 후보 사이의 비교 기준이 될 수 없었다.** calibrator는 정상 방향 줄로 적합했다. 그래서 회전·여백 변형에서 자신 있게 틀린 읽기가 더 높은 점수를 받는다.
- **KDoc 실패는 대부분 띄어쓰기**다. confidence가 이를 거의 반영하지 않아(proxy AUROC 0.56–0.60), 낮은 confidence 트리거가 실패 줄에 잘 닿지 않는다.
- **crop 불일치 신호(H10-3)는 트리거로 시험하지 않았다.** 인식을 한 번 더 해야 해서 비용 한도를 넘을 가능성이 높다. 향후 과제다.
- 합성 적합 데이터 `smoke_calib`는 평가용 smoke seed 1과 템플릿이 같다(seed가 다름). DocLayNet 라벨은 자동 GT다(검출 calibration이 무의미한 원인).
- KDoc proxy는 test를 한 줄에 매핑한다. 여러 줄에 걸친 test는 부분적으로만 반영된다(305 중 42 test는 찾지 못해 제외).
- EXP-011 dev 1차 run은 89/969행에서 원인 모를 정지(약 1.5시간 무출력)로 버렸다. 같은 페이지를 따로 돌리면 1.2초였다. 기본을 포함한 2개 run으로 다시 쟀다.

## 8. 결론

| 항목 | 상태 | 근거 |
|---|---|---|
| EXP-010 인식 줄 calibrator | **Optional** | 실문서(DocLayNet, KDoc proxy) ECE −75 ~ −85%. 합성 seed 1에서 효과 없음 → 사전 등록 Adopted 조건(두 비KDoc 세트 모두) 미충족 |
| EXP-010 문자 calibrator | Optional | Brier 개선, DocLayNet ECE −42%(기준 −50% 미달) |
| EXP-010 검출 calibrator | Rejected | 악화(자동 GT 라벨) |
| EXP-011 selective retry | Rejected | 고친 것이 거의 없고 오수정이 있다. 비용 초과 |

기본 출력은 바뀌지 않는다(retry = None, confidence는 `model_raw` 그대로). 보정된 confidence를 기본 출력에 넣는 것은 Adopted 조건을 충족하지 못했다. 그래서 주인이 결정할 항목으로 남긴다.

## 9. 설명 체크리스트

- [x] confidence를 믿을 수 있나? 원래 값은 실문서에서 과신이 크다(ECE 0.25–0.39). 2-파라미터 보정으로 0.04–0.10까지 내려간다.
- [x] 무엇이 오류를 잘 가려내나? 최소 문자 확률과 crop 불일치다(실문서 AUROC 0.73–0.75). 평균 확률보다 낫다.
- [x] 낮은 confidence만 다시 읽으면? 이번 설계로는 고치지 못하고 비용만 늘었다. 후보 사이 비교에 쓸 점수가 필요하다.
