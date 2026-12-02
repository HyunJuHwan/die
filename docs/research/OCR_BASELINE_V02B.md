# R-015: DocOCR v0.2-B Baseline — EXP-004 V2′ 채택 후 기준선

- 트랙: Evaluation
- 상태: 완료. **Stage C 이후 모든 비교의 기준**이다. Frozen v0.1(R-010)은 이력으로 남긴다
- 결정: ADR-0014(기본 디코딩 = 한글 줄 공백 bias β_ko +2.0, 라틴 줄 보정 없음)
- **기준 run** (모두 깨끗한 트리, engine = harness = `5e11287`, `baseline_missing = []`, `baseline_eligible = true`, 지연 segment 비교 가능; 원자료 `evaluation/reports/raw/`, git 제외):
  - legacy_full 112페이지, DocOCR CPU / CPU-t8 / CUDA, repeat 3: `ocr-20261202T051435Z-74f577`
  - dev 51페이지, CPU / CUDA, repeat 3: `ocr-20261202T054609Z-032ce9`
  - validation 52페이지, CPU / CUDA, repeat 3(목적 기록 "v0.2-B Baseline record", 판정 없음): `ocr-20261202T055519Z-c7fc6b`
  - Final Blind은 봉인을 유지했다(열지 않음)
- 분석: `evaluation/reports/raw/v02-baseline-B/analysis.txt|json`
- 작성일: 2026-12-02

## 1. 무엇이 바뀌었나

| 구분 | Frozen v0.1 (R-010) | v0.2-B |
|---|---|---|
| 디코딩 | greedy | greedy + 공백 bias(한글이 있는 줄만 β_ko +2.0, 라틴 줄 β_lat 0) |
| `config_sha256` | CPU `341d4abf…` | CPU `c49a5fcf…`, CPU-t8 `81604d57…`, CUDA `13274c7b…` (새 값 → 캐시가 v0.1 예측을 내주지 않는다) |
| 모델·사전·검출·crop·후처리 | – | 같음 (det `min:64`, DB 0.3/0.6/1.5, rec batch 6 정렬, TF32 끔, NFC, dedupe) |
| EP (실제) | CPU: CPUExecutionProvider, CUDA: CUDAExecutionProvider | 같음 |
| 하드웨어·부하 | – | 같은 PC. 측정 전후 GPU compute 프로세스 23개, 시작 시 VRAM 사용 1,205 MiB |

v0.1 동작은 `dococr-<cpu|cuda>@EXP-004/v01_greedy`로 재현된다(`space_bias_ko 0.0` → v0.1 `config_sha256`).

## 2. Frozen v0.1과의 차이는 공백 보정뿐인가 (legacy_full, 줄 단위)

| 시스템 | 박스 동일 페이지 | 라틴 줄 동일 | 한글 줄 변경 | 그중 공백만 변경 | 문자까지 변경 |
|---|---|---|---|---|---|
| CPU | 112/112 | 7,681/7,681 | 602/3,318 | 592 | 10 |
| CPU-t8 | 112/112 | 7,681/7,681 | 602/3,318 | 592 | 10 |
| CUDA | 112/112 | 7,681/7,681 | 602/3,318 | 592 | 10 |

- **라틴 줄은 하나도 바뀌지 않았다.** 검출 박스도 모두 같다.
- 바뀐 한글 줄 602개 중 592개는 공백만 다르다.
- 나머지 10줄은 문자가 1–2개 빠졌다(9줄 1자, 1줄 2자). 공백 bias가 한 프레임짜리 문자 프레임을 공백으로 바꾼 경우다.
  - CTC에서는 한 프레임짜리 문자가 그 프레임 하나로만 표현된다. 그래서 그 프레임이 공백이 되면 문자가 사라진다. 공백 보정의 알려진 부작용이다.
  - 공백을 무시한 KDoc presence는 바뀌지 않았다(0.8102 → 0.8102). 따라서 이 10줄은 presence 테스트에 영향을 주지 않았다.

## 3. 정확도 (프로토콜 v0.2)

### 3.1 legacy_full: Frozen v0.1 → v0.2-B (CPU = CPU-t8 = CUDA, 문서 그룹 paired bootstrap)

| 데이터셋 | 지표 | Frozen v0.1 | v0.2-B | 차이 [95% CI] |
|---|---|---|---|---|
| KDoc (44그룹) | 엄격 presence | 0.4745 | **0.6022** | +12.77pt [+7.32, +18.26] |
| KDoc | 공백 무시 presence | 0.8102 | 0.8102 | 0 (동일) |
| DocLayNet (11그룹) | aligned CER | 0.1809 | 0.1809 | 0 (동일) |
| smoke (24그룹, 합성) | aligned CER | 0.1170 | 0.0823 | −3.47pt [−6.93, −1.00] |

### 3.2 프로필별 v0.2-B 절대값 (CPU와 CUDA 값 동일)

| 프로필 | KDoc 엄격 / 공백 무시 presence | DocLayNet v0.2 aligned CER | smoke aligned CER |
|---|---|---|---|
| dev | 0.5172 / 0.7050 | 0.2786 | 0.1051 |
| validation | 0.5180 / 0.7180 | 0.4461 | – |
| legacy_full | 0.6022 / 0.8102 | 0.1809 (legacy DocLayNet) | 0.0823 |

- CPU와 CUDA의 페이지 텍스트:
  - legacy 112/112, dev 51/51 동일.
  - validation은 49/52다. 다른 3페이지는 모두 CPU와 CUDA의 검출 박스 좌표가 다른 페이지다(알려진 CPU/GPU 좌표 차이, R-010 §3). 그중 1페이지는 줄 수도 다르다(149 vs 148).
  - 지표값은 4자리까지 같다.

## 4. 지연 (warm, 페이지당 repeat 3, 페이지 중앙값의 P50/P95)

| 시스템 | 데이터셋 | Frozen P50 / P95 (ms) | v0.2-B P50 / P95 (ms) | P50 변화 | 디코딩 ms/page Frozen → v0.2-B |
|---|---|---|---|---|---|
| CPU | smoke | 1,844 / 2,161 | 1,914 / 2,298 | +3.8% | 8.1 → 29.5 |
| | DocLayNet | 2,371 / 4,295 | 2,403 / 4,430 | +1.3% | 51.4 → 56.1 |
| | KDoc | 2,491 / 6,401 | 2,735 / 6,942 | **+9.8%** | 58.6 → **156.6** |
| CPU-t8 | smoke | 1,030 / 1,978 | 1,002 / 1,322 | −2.7% | 6.9 → 18.7 |
| | DocLayNet | 1,505 / 3,601 | 1,488 / 3,639 | −1.1% | 31.6 → 33.6 |
| | KDoc | 1,975 / 6,454 | 1,779 / 5,707 | −9.9% | 45.9 → 99.9 |
| CUDA | smoke | 262 / 330 | 286 / 347 | +9.2% | 5.3 → 14.9 |
| | DocLayNet | 556 / 1,617 | 564 / 1,617 | +1.5% | 24.1 → 25.6 |
| | KDoc | 783 / 4,437 | 893 / 4,676 | **+14.0%** | 30.5 → 78.3 |

- **이 표는 세션이 다른 비교다**(Frozen 2026-12-01, v0.2-B 2026-12-02).
  - 같은 세션의 짝 비교(R-013 §10.4, legacy 4 run 교차)에서 CUDA KDoc 짝 중앙값은 +5.2 ~ +6.4%였다.
  - 그 세션의 기본(v0.1 디코딩) KDoc P50 자체가 831–871 ms로, Frozen(783 ms)보다 이미 6–11% 높았다.
  - 따라서 +14.0%에는 세션 간 변동이 섞여 있다. 회귀 판정은 같은 세션 짝 비교로 한다.
- **CPU 디코딩 비용**: KDoc에서 +98 ms/page다(58.6 → 156.6).
  - 사전 등록 비용 기준(디코딩 ≤ 0.1 s/page)은 CUDA 경로 기준이었다. CPU 경로는 판정에 쓰지 않았다.
  - CPU에서는 한도에 거의 닿는다. ORT CPU 스레드와 경합하는 float64 행 합 때문으로 보인다(**추정**, 미검증).
  - CPU 페이지 P50 +9.8%는 CPU 회귀선(+15%) 안이다.
  - EXP-007(C, 인식 출력 축소)에서 다룬다. 행 합과 공백 확률을 그래프 안에서 계산하면 줄어들 수 있다.
- CPU-t8의 −9.9%는 Stage A에서 기록한 CPU-t8 run 간 변동(최대 28%) 안이다. 개선으로 해석하지 않는다.

## 5. 한계

- 지연은 같은 PC에서 하루 차이로 잰 값이다. 데스크톱 GPU 앱 23개가 켜져 있었다(D5-b, 종료 요청 안 함).
- VRAM 분해는 다시 재지 않았다. 디코딩 정책은 VRAM과 무관하고, EXP-007(A)에서 다시 잰다.
- 영어 효과는 판정하지 않는다(보정 안 함, Inconclusive).
- validation은 판정 없이 기록용으로 열었다. 열람 기록은 `experiments/heldout_access.jsonl`에 있다.

## 6. 설명 체크리스트

- [x] v0.1과 무엇이 다른가? 한글 줄의 띄어쓰기뿐이다(592줄). 문자가 1–2개 빠진 10줄이 부작용으로 있다. 라틴 줄과 박스는 같다.
- [x] 얼마나 좋아졌나? KDoc 엄격 presence가 legacy +12.77pt, validation 0.393 → 0.518이다.
- [x] 비용은? CUDA 디코딩 +48 ms/page(KDoc)다. CPU 디코딩 +98 ms/page(KDoc)는 주의사항이고, EXP-007에서 다룬다.
