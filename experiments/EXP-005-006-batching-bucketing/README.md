# EXP-005 + EXP-006 Dynamic Batching & Aspect Ratio Bucketing

- 단계 C, 우선순위 7 (승인 D13). 상태·가설·사전 등록 주 지표·채택 기준은 `experiments/registry.yaml`이 기준이다(여기에 복사하지 않는다).
- 설정: `configs/<name>.json` = `DocOCRConfig` 덮어쓰기 값. 실행: `docintel ocr bench --profile dev --systems dococr-cuda@EXP-005/<name>`.
- 원자료는 `evaluation/reports/raw/`(git 제외). 요약 json과 결론만 이 디렉터리에 커밋한다.
- validation·blind 열람은 `experiments/heldout_access.jsonl`에 자동 기록된다.

## 진행 기록

- 2026-12-01: 등록(planned). Stage A 종료 후 독립 리뷰를 거쳐 시작한다.
