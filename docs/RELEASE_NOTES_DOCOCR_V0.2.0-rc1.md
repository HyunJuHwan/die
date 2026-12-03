# DocOCR v0.2.0-rc1 릴리스 노트

- 날짜: 2026-12-03
- 태그: 로컬 `v0.2.0-rc1`(push 안 함). 패키지 버전 `0.2.0rc1`.
- 기본 설정 고정: `02fd392`(`docs/DOCOCR_V02_FREEZE.md`).
- 상태: **Release Candidate**.
  - RC 전 독립 리뷰(D8)를 기다린다.
  - 배포 프로필은 benchmark다. product 프로필은 라이선스 결정 A1 전까지 막혀 있다(`docs/LICENSE_AUDIT_DOCOCR_V02_RC1.md`).

## 무엇이 달라졌나

**한국어 띄어쓰기 보정(기본값)**

- 인식기가 한국어 공백을 빠뜨리는 성향을 CTC 디코딩 단계에서 보정한다.
  - 공백 클래스의 log 확률에 +2.0을 더한다. 한글이 있는 줄에만 적용한다.
  - 모델·검출·crop·영어 줄은 v0.1과 같다.
- **실측(고정 커밋)**:

| 세트 | v0.1 → v0.2 (엄격 presence) |
|---|---|
| Final Blind KDoc(44그룹, 1회 개봉) | 0.431 → 0.586 (+15.6pt, 95% CI [+9.6, +24.0]) |
| validation KDoc | 0.393 → 0.518 (+12.5pt [+7.3, +18.2]) |
| legacy KDoc | 0.475 → 0.602 |

- 영어 결과는 같다. 페이지 지연 차이는 0–1%다(KDoc 페이지 +2–3%).

## 호환성

- 출력 텍스트가 한국어 줄에서 바뀐다(대부분 띄어쓰기).
  - legacy 3,318줄 중 602줄이 바뀌었다.
  - 그중 10줄은 문자가 1–2개 빠지는 부작용이 있다(`OCR_FAILURE_CASES.md` §1).
- v0.1 동작이 필요하면 `space_bias_ko=0.0`을 준다(`experiments/EXP-004-ctc-decoding-whitespace/configs/v01_greedy.json`, v0.1 `config_sha256` 재현).
- 보정 전 원시 greedy 텍스트(`text_greedy`)와 최종 원시 텍스트(`text_raw`)를 정규화 텍스트와 함께 보존한다.
- 출력 confidence는 `model_raw`(평균 문자 확률) 그대로다. 보정된 confidence는 넣지 않았다(EXP-010 Optional).

## 실험 기능 (기본 꺼짐)

- crop 정책, 선택적·전체 beam, 2단계 검출, CUDA EP 옵션, 인식 출력 축소, FP16/INT8 파생 모델, 폭 버킷, selective retry.
- 모두 설정으로만 켠다. 기본값일 때 `config_sha256`은 바뀌지 않는다. 결과와 비채택 사유는 `docs/research/OCR_EXPERIMENT_REPORT.md`에 있다.

## 알려진 한계

- 영어 Final Blind는 1문서라 결론을 낼 수 없다.
- 사전 밖 문자(「」 ○ 원문자 등)는 그대로다. v0.3 모델 연구 대상이다.
- 공식 PaddleOCR GPU가 KDoc P50에서 약 25% 빠르다.
- 측정은 데스크톱 GPU 앱이 켜진 상태다.

## 문서

- `docs/DOCOCR_V02_FINAL_REPORT.md`
- `CHANGELOG.md`
- `docs/CHECKPOINT_DOCOCR_V02_STAGE_{A,B,C,D,E}.md`
- `docs/research/`(R-009 ~ R-017, §27 문서)
