# DocOCR v0.2 Stage E 체크포인트 — 고정 · Final Blind · Combined Benchmark · 라이선스 · RC

- 일자: 2026-12-03
- 주인 결정(2026-12-03): 기본 설정을 지금 상태(V2′만 채택)로 고정하고 Stage E를 진행한다. 보정 confidence 출력은 넣지 않는다(EXP-010 Optional로만 기록).
- 모두 로컬 커밋이다. **push하지 않았다.** 로컬 태그 `v0.2.0-rc1`.
- **RC 전 독립 리뷰(D8)는 코디네이터가 붙인다.**
- 최종 보고서: `docs/DOCOCR_V02_FINAL_REPORT.md`

## 1. 단계별 결과

| 단계 | 결과 |
|---|---|
| 1. 설정 고정 | `02fd392`. 패키지 0.2.0rc1(메타데이터만). `evaluation/freeze/dococr_v0.2.0rc1.json`에 기본 CPU·CUDA와 v0.1 동등 설정의 모델·사전·config 해시와 전체 파라미터를 기록했다. `config_sha256`은 CPU `c49a5fcf…`, CUDA `13274c7b…`로 v0.2-B와 같다. 이후 엔진 경로(`src/document_intelligence/{ocr,adapters,pipeline,runtime}`)는 바꾸지 않았다(§4) |
| 2. Final Blind (1회) | 봉인 해제 사유·목적을 기록했다(`experiments/heldout_access.jsonl`, run `20261203T002716Z-991395`). KDoc blind 엄격 presence **0.431 → 0.586, +15.56pt [+9.62, +24.00]**, MDE 10.45, 44그룹. 영어 blind는 1문서라 결론 불가(출력 동일). CPU = CUDA. 결과를 보고 설정을 바꾸지 않았다 |
| 3. Combined Benchmark | legacy_full repeat 3, dev, validation(기록용), CPU·CUDA × v0.1·v0.2. KDoc +12.5 ~ +16.1pt, DocLayNet 동일, smoke CER −3.4pt. 지연 짝 중앙값 CUDA −0.0%, CPU +0.7%(KDoc +2–3%). 메모리 같은 수준. v0.1·v0.2 모두 이전 Baseline을 112/112 재현(`OCR_PERFORMANCE_COMPARISON.md`) |
| 4. 라이선스 감사 | core 25 / ML 63 배포판 플래그 0, wheel OK. product 프로필은 A1 미해결로 계속 차단. 미해결 사항은 별도 보고(`LICENSE_AUDIT_DOCOCR_V02_RC1.md`) |
| 5. RC | `CHANGELOG.md`, `docs/RELEASE_NOTES_DOCOCR_V0.2.0-rc1.md`, 로컬 태그 `v0.2.0-rc1` |
| 6. 문서 | 최종 보고서, §27 문서(아래 §2) |

## 2. 요구서 §27 문서

| 문서 | 상태 |
|---|---|
| COMPETITIVE_RESEARCH.md | 기존(R-008, Stage A 보강) |
| OCR_ERROR_ANALYSIS.md | 기존(R-011) |
| **OCR_NUMERICAL_PARITY.md** | 신규 — parity 체계 통합, C++ 허용 오차 |
| OCR_CROP_SENSITIVITY.md | 기존(R-012) |
| **OCR_OPTIMIZATION_RESEARCH.md** | 신규 — 주제별 설명(수식, 설계 이유, 방법론) |
| **OCR_EXPERIMENT_REPORT.md** | 신규 — EXP-001 ~ 011 표 |
| **OCR_PERFORMANCE_COMPARISON.md** | 신규 — Final Blind·Combined 결과 |
| **OCR_FAILURE_CASES.md** | 신규 — 남은 실패 유형(원문 없이 개수·유형만) |
| **DOC_RUNTIME_MIGRATION_NOTES.md** | 신규 — DocRuntime v0.1 이식 계획 |

## 3. 측정 중 사건

- **Final Blind 1차 시도**: `--purpose` 누락으로 가드가 거부했다. 페이지를 읽기 전이고 접근 기록도 없다. 2차 시도가 유일한 개봉이다(`attempt1_note.txt`).
- **Combined 1차 시작**: blind 개봉으로 바뀐 `heldout_access.jsonl` 때문에 트리가 dirty였다. 약 1분 만에 내가 중단했다(run `cf72d9`, 사용 안 함).
  - 기록을 커밋한 뒤(`d290544`) 깨끗한 트리에서 다시 쟀다.
  - stale 락은 정상 경로(owner process gone)로 정리됐다.
- 측정 전후 GPU compute 프로세스는 23–25개다(데스크톱 앱, 종료 요청 안 함).

## 4. 고정 이후 엔진 경로 불변 확인

- `git diff 02fd392 HEAD -- src/document_intelligence/{ocr,adapters,pipeline,runtime}` = 비어 있음(이 커밋 기준, §6 QG와 함께 확인).

## 5. 로컬 커밋 (`dd7ab7e` 이후)

| 커밋 | 내용 |
|---|---|
| `02fd392` | 설정 고정 + 0.2.0rc1 + freeze 기록 |
| `d290544` | Final Blind 개봉 기록 |
| (이 커밋) | §27 문서, 성능 비교, 최종 보고서, 라이선스 감사, CHANGELOG, 릴리스 노트, 본 체크포인트, 원자료 해시 목록 |
| 태그 `v0.2.0-rc1` | 이 커밋 |

## 6. 품질 검사

| 검사 | 결과 |
|---|---|
| ruff / mypy strict | 통과 / 98 files no issues |
| pytest core / ML / model·gpu | 325 passed (14 skipped) / 374 passed / 7 passed |
| license audit core / ML | 25 / 63 배포판, 플래그 0, unknown 0 |
| wheel, models verify | OK / ok |
| exp validate, profiles check | 11 experiments 0 problem / 누수 0, drift 0 |
| 엔진 경로 diff (`02fd392`..HEAD) | 없음 |
| CLI 실행 (`docintel ocr run … --format udr`) | 정상, engine_version 0.2.0rc1 |

게이트 로그: `evaluation/reports/raw/v02-stageA/gate-stageE-final/`. Stage E에서 SAC 차단은 없었다.

## 7. 미검증 항목

- 영어 실문서 일반화(blind 1문서).
- 다른 하드웨어(CPU·GPU)에서의 지연과 parity.
- product 프로필의 라이선스 근거(A1).
- KDoc 누락 7건의 원인(사람 검토).

## 8. 주인 결정이 필요한 것

| # | 결정 |
|---|---|
| 1 | RC 독립 리뷰(D8) 후 v0.2.0 정식 태그 여부 |
| 2 | push 여부·시점 |
| 3 | 라이선스 A1(product 프로필), 프로젝트 라이선스 |
| 4 | 보정 confidence 출력 추가(현재 넣지 않음) |
| 5 | 다음 Milestone(DocRuntime v0.1) 착수 |
