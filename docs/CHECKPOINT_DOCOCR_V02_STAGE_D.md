# DocOCR v0.2 Stage D 체크포인트 — Confidence Calibration · Adaptive Selective Retry

- 일자: 2026-12-03
- 기준: v0.2-B Baseline(R-015, ADR-0014). 주인 결정 2026-12-01: KDoc은 calibrator 적합에 쓰지 않고 고정 calibrator 평가에만 쓴다.
- 모두 로컬 커밋이다. **push하지 않았다.** **Stage E(통합·Final Blind·RC)는 시작하지 않았다.**
- **기본 설정을 바꿀 후보는 나오지 않았다**(EXP-010 Optional·Rejected, EXP-011 Rejected). 기본값 변경 없이 Stage D를 끝냈다.
- 상세: `docs/research/OCR_CONFIDENCE_RETRY.md`(R-017), `experiments/registry.yaml`

## 0. Stage C 남은 질문 처리 (코디네이터 판단)

- CPU 12스레드: 이 PC의 하드웨어 종속 권장값으로 기록했다(R-016, 레지스트리 future_work). 기본값은 그대로다.
- FP16·TensorRT 재검토: 이번 Milestone에서는 하지 않는다. 향후 과제로 기록했다(ROADMAP, 레지스트리).
- push: 하지 않는다. (`b6f9cc3`)

## 1. 실험별 결과

| 실험 | 사전 등록 | 핵심 결과 | 상태 |
|---|---|---|---|
| EXP-010 인식 줄 calibration (Platt on mean, KDoc 미사용 적합) | `b1c39f4` | ECE: DocLayNet legacy 0.270 → 0.040, KDoc validation proxy 0.393 → 0.098, KDoc legacy proxy 0.302 → 0.061. Brier CI 0 제외(모두 개선). 합성 smoke seed 1에서는 0.083 → 0.109(CI 0 포함) | **Optional**: 사전 등록 Adopted 조건은 "두 비KDoc 세트 모두 효과"인데 합성에서 미충족 |
| EXP-010 문자 calibration | 같음 | Brier 개선(두 세트). ECE: DocLayNet −42%(기준 −50% 미달), smoke −87% | Optional |
| EXP-010 검출 calibration | 같음 | 악화(0.114 → 0.201, CI 0 포함). DocLayNet 자동 GT 라벨 한계 | Rejected |
| EXP-010 H10-2 / H10-3 | 같음 | 실문서에서 min 문자 확률이 mean보다 오류 판별력이 높다(DocLayNet 0.733 vs 0.700, KDoc 0.604 vs 0.558). crop 불일치 AUROC 0.749(DocLayNet), 0.810(smoke) | 보고 |
| EXP-011 selective retry (18 설정) | `cbb740f` (+측정 전 명확화 `86d5d27`) | 교체 87–226줄(180° 회전이 가장 많음), 고친 KDoc 테스트 0–1 / 망가진 1–7, GT 줄 고침 0 / 오수정 0–1, KDoc strict −0.4 ~ −2.3pt, 추가 시간 +7 ~ +138% | **Rejected** (선택 조건을 만족하는 설정이 없어 validation 미열람) |

통계와 표본:

- 문서 그룹 bootstrap 10,000회. 그룹 수: DocLayNet 11, smoke 12, KDoc validation 40(찾은 test 기준), KDoc legacy 43.
- KDoc은 줄 박스가 없어 presence test proxy로 평가했다(찾은 test 263/305, 242/274).

## 2. 사전 등록과 그 이후의 기록

- 모든 사전 등록은 측정 전에 커밋했다. EXP-010은 데이터 생성 전에, EXP-011은 구현 전에 커밋했다.
- EXP-010 1차 run의 Platt 적합 발산 버그는 재현 테스트 후 고쳤고(`6a2c78f`), 전체를 다시 쟀다.
  - 1차 결과는 원자료에 남겼다.
  - KDoc validation 열람 2회는 모두 목적과 함께 기록했다(`experiments/heldout_access.jsonl`).
- EXP-011 측정 전 명확화: 같은 텍스트 후보는 아무것도 바꾸지 않는다(4페이지 sanity run 후, 격자 측정 전).
- EXP-011 dev 1차 run(`ocr-20261202T101210Z-32e3fc`)은 89/969행에서 원인 모를 정지(약 1.5시간 무출력)로 버렸다.
  - 다음 페이지만 따로 돌리면 1.2초였다.
  - resume하지 않은 이유: 같은 segment 안의 기본 대비 시간 비교가 선택 조건이라서다.
  - 기본을 포함한 2개 run으로 다시 쟀다(`interrupted_run_note.txt`).
- Final Blind는 봉인을 유지했다(열람 0).

## 3. 로컬 커밋 (`f56c392` 이후, push 없음)

| 커밋 | 내용 | 종류 |
|---|---|---|
| `b6f9cc3` | Stage C 남은 질문 기록 | 문서 |
| `b1c39f4` | EXP-010 사전 등록 v2 | 등록 |
| `2b03111` | EXP-010 구현(지표·calibrator·수집, smoke_calib 경로) | 구현 |
| `e12f799` | smoke_calib CLI·manifest | 구현·데이터 |
| `33e216c` | EXP-010 측정 진입점 | 구현 |
| `6a2c78f` | Platt 발산 수정(재현 테스트) | 수정 |
| `de44018` | EXP-010 결과, calibrator, 열람 기록 | 결과 |
| `cbb740f` | EXP-011 사전 등록 v2 | 등록 |
| `86d5d27` | EXP-011 구현, 18개 설정, 측정 전 명확화 | 구현 |
| `9a609ef` | EXP-011 분석 모듈 | 구현 |
| `0025829` | EXP-011 결과 | 결과 |
| (이 커밋) | R-017, 본 체크포인트, 색인·ROADMAP, 원자료 해시 목록 | 결과 |

## 4. 원자료 보존

- `evaluation/reports/raw/v02-stageD/`와 Stage D의 `ocr-*`·`receval-*` run.
- 해시 목록 `evaluation/reports/raw_manifests/v02-stageD-raw-20261203.json`, 백업 `<저장소 밖 로컬 백업 경로>\raw\v02-stageD-20261203`. 검증 결과는 이 커밋 메시지에 있다.
- 합성 적합 세트 `smoke_calib`는 생성기와 seed로 다시 만들 수 있다. manifest는 커밋했고, 이미지는 git에서 제외했다.

## 5. 품질 검사

| 검사 | 결과 |
|---|---|
| ruff / mypy strict | 통과 / 98 files no issues |
| pytest core / ML / model·gpu | 325 passed (14 skipped) / 374 passed / 7 passed |
| license audit core / ML | 25 / 63 배포판, 플래그 0, unknown 0 |
| wheel, models verify | OK / ok |
| exp validate, profiles check | 11 experiments 0 problem / 누수 0, drift 0 |

게이트 로그: `evaluation/reports/raw/v02-stageA/gate-stageD-final/`. Stage D에서 SAC 차단은 없었다.

## 6. 미검증 항목

- 보정된 confidence가 다른 문서 유형·다른 언어로 옮겨 가는지(적합: 합성 + 영어 실문서). 한국어 실문서 줄 단위 GT가 없어 KDoc proxy로만 확인했다.
- crop 불일치(H10-3)를 retry 트리거로 쓰는 설계. 비용 때문에 이번에는 시험하지 않았다.
- 후보 사이 비교에 쓸 수 있는 점수(변형별 calibrator나 정답 쌍 학습). 이번 범위 밖이다.
- EXP-011 1차 run 정지의 원인.

## 7. 주인 결정이 필요한 것

| # | 결정 | 현재 처리 |
|---|---|---|
| 1 | 보정된 confidence를 출력에 넣을지(예: `kind="calibrated"` 추가 필드) | Optional. 사전 등록 Adopted 조건(합성 포함 두 비KDoc 세트)을 충족하지 못해 기본 출력은 그대로다. 실문서 개선은 크다(ECE −75 ~ −85%) |
| 2 | 한국어 실문서 줄 단위 GT(소량) 확보 | KDoc proxy의 한계를 없애는 길이다. 새 데이터·라벨 작업이 필요하다 |
| 3 | retry 재설계(crop 불일치 트리거, 후보 비교 점수) | Rejected로 기록했다. 향후 과제 |
| 4 | push | 로컬에만 있다 |
| 5 | Stage E(통합·Final Blind 개봉·RC) | 코디네이터 확인 후 지시를 기다린다 |
