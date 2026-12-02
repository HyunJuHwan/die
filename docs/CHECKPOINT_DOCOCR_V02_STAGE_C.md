# DocOCR v0.2 Stage C 체크포인트 — 런타임·메모리·정밀도 (EXP-007 → EXP-008 → EXP-005+006)

- 일자: 2026-12-02
- 기준: v0.2-B Baseline(R-015, ADR-0014, 기본값 변경 커밋 `5e11287`)
- 범위: Stage B 마무리(채택 전 정리, V2′ 기본값 채택, v0.2-B Baseline)와 Stage C 전체. Stage B 부분은 `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md` §10에 있다.
- 모두 로컬 커밋이다. **push하지 않았다.**
- **Stage C에서 기본 설정을 바꿀 후보는 나오지 않았다.** 그래서 기본값 변경 없이 Stage C를 끝냈다.
- 상세: `docs/research/OCR_RUNTIME_OPTIMIZATION_V02.md`(R-016), `experiments/registry.yaml`

## 1. 실험별 결과 (사전 등록 `0936399`, 측정 전)

| 실험 | 가설 | 핵심 결과 | 상태 |
|---|---|---|---|
| EXP-007 A: CUDA EP 옵션·VRAM 원인 | VRAM 과다는 workspace / 알고리즘 탐색 / arena 중 하나 | workspace·HEURISTIC은 영향 없음. arena kSameAsRequested는 초기 단계 −30 ~ −39%이지만 전체 실행 peak는 그대로(−2 ~ +5%). 텍스트는 모든 경우 112/112 동일 | Rejected (원인 가설 2개 기각, peak는 실제 최대 할당 — 가설) |
| EXP-007 B: CPU 스레드 | 하이브리드 CPU에서 기본 스레드가 비효율 | 12스레드 P50 −19.3 / −21.7 / −18.4%(3 run), 8스레드 −13 ~ −14%. 텍스트 동일 | **Optional** (하드웨어 종속, 사전 등록 규칙) |
| EXP-007 C: 인식 출력 축소 | D2H·디코딩 감소 | 공백 보정 정보 보존(텍스트·점수 동일). 디코딩 −87%. 그러나 페이지 P50 −1.9 ~ −2.7%(기준 −5% 미달), VRAM +10–12%, CPU는 느려짐 | Rejected (opt-in 경로 유지) |
| EXP-008 FP16 (GPU) | rec −30%, 정확도 유지 | rec_infer +5 ~ +13%(느림), det FP16은 det −33%지만 박스가 바뀜(페이지 텍스트 6/51), 전체 P50 +2 ~ +11% | Rejected |
| EXP-008 INT8 (CPU) | 정확도 손실이 마진 안일 때만 | 동적: KDoc −41.4pt, 51–57% 느림. 정적 v1: 출력 검사 실패(측정 불가). 정적 v2: MinMax −49.8pt, Percentile −28.7pt | Rejected |
| EXP-005+006 배치·폭 버킷 | 지연 −5% 또는 VRAM −20% | 지연 5% 기준 미달(라운드 간 변동 수준), bs16 VRAM +26 ~ +33%. 배치 구성이 줄의 1–2% 텍스트를 바꾸지만 정확도 영향은 없음 | Rejected (효과 없음 종료) |

통계와 표본:

- 지연: 교차 순서 반복 run(CUDA는 설정마다 새 프로세스로 3라운드, CPU는 2–3 run).
- 정확도: dev 문서 그룹 paired bootstrap 10,000회 + legacy 112페이지 텍스트 동일성.
- validation은 Stage C에서 열지 않았다. 후보가 없어 확인 단계로 가지 않았다.

## 2. 사전 등록과 그 이후의 변경 기록

- EXP-008 v2(`b9dbe93`)는 v1 정적 QDQ가 인식기 출력 분포 검사에서 거부된 뒤, v2를 측정하기 전에 등록했다. 인식기 최종 Softmax를 양자화에서 뺀 것이고, 기준은 그대로다.
- ORT 1.32 도구 문제를 우회했다(빌드 구현 커밋, 측정 전):
  - `CalibMaxIntermediateOutputs`가 수집분을 버리는 문제(`41b780b`)
  - Percentile calibration의 RAM 부족(`8493244`, `0753984`)
  - Percentile calibration의 같은 shape 요구(`c86932b`)
- 모든 지연 판정 기준(교차 반복, 짝 중앙값)은 Stage B에서 잰 run 간 변동을 근거로 측정 전에 정했다.

## 3. 로컬 커밋 (이번 지시 이후, push 없음)

| 커밋 | 내용 | 종류 |
|---|---|---|
| `3f6b3c7` | 캐시 hit 원시 필드 보존 + 재현 테스트 | 수정 |
| `d6f3efc` | R-013·체크포인트 문구 정정(비트 동치 범위, 줄 집계 범위, KDoc 지연 주의) | 문서 |
| `5e11287` | **기본값 변경 단독 커밋**: V2′(β_ko +2.0, β_lat 0), ADR-0014, 레지스트리 adopted, v01_greedy | 기본값 |
| `9e2af73` | v0.2-B Baseline(R-015), Stage B 체크포인트 마무리, validation 기록용 열람 | 결과 |
| `d98c78c` | v0.2-B·채택 단계 원자료 해시 목록 | 원자료 |
| `0936399` | Stage C 사전 등록 v2 | 등록 |
| `cbbb9f6` | EXP-007 구현 | 구현 |
| `34bb9aa` | EXP-007 결과 | 결과 |
| `f2857e0`, `41b780b`, `8493244`, `c86932b`, `0753984` | EXP-008 구현·빌드 수정 | 구현 |
| `b9dbe93` | EXP-008 v2 등록(측정 전) | 등록 |
| `2fe3a01`, `e697b6f` | EXP-008 v2 구현 | 구현 |
| `21ba9ea` | EXP-008 결과 | 결과 |
| `5407a71` | EXP-005/006 구현 | 구현 |
| `7f7f6ee` | EXP-005/006 결과 | 결과 |
| (이 커밋) | R-016, 본 체크포인트, 색인·ROADMAP, 원자료 해시 목록 | 결과 |

## 4. 원자료 보존

- Stage C 원자료: `evaluation/reports/raw/v02-stageC/`, Stage C의 `ocr-*`·`receval-*` run.
- 해시 목록은 `evaluation/reports/raw_manifests/v02-stageC-raw-20261202.json`에 있고, 백업 위치는 `<저장소 밖 로컬 백업 경로>\raw\v02-stageC-20261202`다. 검증 결과는 이 커밋 메시지에 있다.
- 파생 모델(`models/derived/`, git 제외)은 원본에서 다시 만들 수 있다. 빌더와 JSON 기록(원본·출력 SHA-256, 옵션)으로 재현한다. 정적 INT8의 calibration 페이지는 Tuning 프로필의 페이지 id 해시로 고정돼 있다.

## 5. 품질 검사

| 검사 | 결과 |
|---|---|
| ruff / mypy strict | 통과 / 94 files no issues |
| pytest core / ML / model·gpu | 314 passed (13 skipped) / 356 passed / 7 passed |
| license audit core / ML | 25 / 63 배포판, 플래그 0, unknown 0 |
| wheel, models verify | OK / ok |
| exp validate, profiles check | 11 experiments 0 problem / 누수 0, drift 0 |

게이트 로그는 `evaluation/reports/raw/v02-stageA/gate-stageC-final/`에 있다.

- SAC: Stage C에서 `uv run python -m mypy`가 1회 차단됐다("DLL load failed … application control policy"). 다시 실행해 통과했다.
  - 기록: `evaluation/reports/raw/v02-stageA/sac_incidents.tsv`.
  - 커밋 `8493244`는 mypy 결과를 보기 전에 만들었다. 직후 재실행에서 문제가 없음을 확인했다.

## 6. 미검증 항목

- VRAM peak의 실제 구성 요소(어떤 텐서가 peak를 만드는지): ORT arena 내부가 노출되지 않고, WDDM에서는 프로세스별 VRAM을 잴 수 없다.
- FP16이 느린 이유: cuDNN frontend "No execution plans" 경고와 대체 커널로 추정한다. 커널 단위 분석은 하지 않았다.
- INT8 정확도 붕괴가 calibration 크기 때문인지 모델 구조 때문인지는 분리하지 않았다. calibration이 작았다(Percentile은 det 6타일·rec 8배치).
- CPU 스레드 효과는 이 PC에만 해당한다. 다른 CPU에서는 재지 않았다.
- 모든 지연은 GPU 데스크톱 앱 23개가 켜진 상태의 값이다(D5-b).
- Stage C에서는 validation을 열지 않았다(후보 없음).

## 7. 주인 결정이 필요한 것

| # | 결정 | 현재 처리 |
|---|---|---|
| 1 | CPU 스레드 12를 이 PC의 권장 설정으로 문서화할지, 기본값을 "P-core 수" 같은 규칙으로 바꾸는 별도 실험을 할지 | Optional로 기록했다. 하드웨어 종속이라 기본값은 바꾸지 않았다 |
| 2 | FP16·TensorRT를 다른 GPU에서 다시 볼지 | 이번 조합(RTX 3050, ORT 1.32, TensorRT 금지)에서는 Rejected |
| 3 | 출력 축소 경로의 float32 행 합 변형(점수 비트 동치 포기)을 새 사전 등록으로 시도할지 | 이번에는 하지 않았다(결과를 본 뒤 변형을 추가하면 사후 조정이 된다) |
| 4 | push | Stage B 마무리 + Stage C 커밋은 로컬에만 있다 |
| 5 | 다음 단계: Stage D(EXP-010 Confidence Calibration → EXP-011 Selective Retry) | 지시를 기다린다 |
