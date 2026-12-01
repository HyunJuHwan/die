# ADR-0013: DocOCR v0.2 평가 프로토콜 — 데이터 5역할, 근접 중복 가족 분할, 프로토콜 v0.2, 문서 그룹 bootstrap

- Status: Accepted (DocOCR v0.2 Stage A)
- Date: 2026-12-01
- 관련: ADR-0012 (DocOCR v0.1), `docs/plans/DocOCR v0.2 승인 및 보완사항.md` (D1, D8, D9, §2–§5, §11), 상세 근거 `docs/research/OCR_EVALUATION_PROTOCOL.md` (R-009)

## Context

- v0.1의 112페이지는 오류 분석과 v0.2 개선 방향 결정에 이미 쓰였다. 그래서 독립 검증 세트가 아니다.
- 실문서 표본이 작다(KDoc 44개 원본, DocLayNet 11개 원본). 같은 원본의 페이지와 같은 줄의 반복 측정은 독립 표본이 아니다.
- 주인이 KDoc 추가 데이터를 승인했다(D1). 승인 범위는 파이프라인 파라미터 튜닝과 평가다. calibration, logit bias, INT8 보정 용도는 별도 확인 대상이다.
- 평가 인프라를 바꾸면 같은 예측의 점수가 달라질 수 있다. 그 변화가 알고리즘 개선으로 보고되면 안 된다.

## Decision

1. **데이터 역할을 5개로 나눈다.**
   - Legacy Regression(v0.1 112페이지), Tuning, Calibration, Validation, Final Blind Test, 그리고 excluded.
   - 분할 단위는 원본 문서 그룹(KDoc `source_url`, DocLayNet `original_filename`, smoke `doc_id`)이다. 근접 중복(이미지 해시, 256-bit dHash ≤ 24, 텍스트 레이어 포함률 ≥ 0.3, 공유 test 문자열)으로 그룹을 **가족**으로 합친 뒤 가족 단위로 나눈다.
   - 독립 역할 사이와 legacy 대비 교집합 0을 테스트로 강제한다.
2. **프로필은 고정 manifest다.** 각 페이지의 이미지 SHA-256과 GT SHA-256을 커밋하고, 실행 전에 검증한다. `blind`는 봉인한다(해제 사유 필수). `validation`과 `blind`의 실행은 `experiments/heldout_access.jsonl`에 남긴다.
3. **프로토콜 v0.2는 v0.1을 포함한다.** v0.1 키는 그대로 두고, 새 지표(Jamo CER, 공백 무시 CER, 공백 위치 P/R/F1, 문자 유형 오류율, 숫자 exact match, line EM, IoU 분포, 숫자 presence, FCR)는 `ext`에만 넣는다. 저장된 예측을 두 프로토콜로 다시 계산할 수 있어야 한다.
4. **통계 판정은 문서 그룹 paired bootstrap으로 한다**(10,000회, seed 고정, 95% CI, MDE 보고). 채택 기준은 실험 종류별로 다르다(승인 §4). 결과를 보기 전에 `experiments/registry.yaml`에 주 지표와 기준을 등록한다. CI가 0을 포함하면 "inconclusive"이고, "효과 없음"으로 확정하지 않는다.
5. **재현 메타데이터를 필수로 한다.** run.json에 15항목과 engine/harness commit을 분리해 기록한다. dirty 상태의 run은 `baseline_eligible=false`다.
6. **캐시는 정확도에만 쓴다.** 키에는 모델, 사전, 이미지, 런타임, EP, precision, 코드 버전, 전체 설정이 모두 들어간다. 캐시 행은 지연 통계에서 뺀다.
7. **측정 락을 둔다.** 측정 run은 한 번에 하나만 돈다. stale 락은 기록을 남기고 깬다.
8. **KDoc 이미지와 원문은 저장소에 넣지 않는다**(D9). manifest에는 해시와 내부 id만 둔다.

## Consequences

- 영어 실문서의 독립 세트가 작다(validation 2문서, blind 1문서). 영어 채택 판정은 legacy DocLayNet 비교를 함께 쓰되, legacy가 blind가 아니라고 표기한다.
- KDoc calibration 30장은 주인 확인 전까지 쓰지 않는다. EXP-010의 실문서 보정은 그때까지 보류한다.
- 이후 모든 실험 비교는 `docintel ocr compare`(paired bootstrap)와 프로필 실행으로 한다. 임의의 페이지 목록으로 판정하지 않는다.
- 분할 규칙이나 임계값을 바꾸면 split 버전을 올린다. 이전 결과와 섞지 않는다.
