# Research Notes

연구 기록과 학습 문서를 모아 두는 곳이다. 핵심 알고리즘 기능은 다음 세 가지가 모두 있어야 **완료**로 본다 (ADR-0011).

1. 구현과 테스트
2. 실측 결과
3. 이 디렉터리의 노트

## 작성 규칙

- 파일 이름은 `R-NNN-<topic>.md` 형식으로 하고, [TEMPLATE.md](TEMPLATE.md)를 따른다.
- 코드를 보지 않고도 원리를 설명할 수 있게 쓴다. 수식, 그림(ASCII), 작은 예제를 쓴다.
- 측정값에는 run id(`evaluation/reports/`)와 환경을 함께 적는다. 측정하지 않은 값은 "가설" 또는 "기대치"로 표시한다.
- 실패한 실험도 기록한다. 실패 원인과 한계가 핵심 산출물이다.
- 외부 코드나 논문을 참고했다면 출처를 적는다. 코드를 차용했다면 라이선스도 적는다 (GPL/AGPL 코드는 읽기만 하고 복사하지 않는다).

## 색인

| ID | 주제 | 트랙 | 상태 | 관련 코드 |
|---|---|---|---|---|
| R-001 | PDF 텍스트 레이어 신뢰성 판정과 Fast Path | Doc structure | 📝 작성 예정 (구현은 완료, ADR-0010) | `core/ingest/page_analyzer.py` |
| R-002 | 평가 지표 구현: COCO mAP와 TEDS(Zhang–Shasha 트리 편집 거리) | Evaluation | 📝 작성 예정 (구현과 parity 검증은 완료) | `evaluation/metrics/` |
| R-003 | DBNet 계열 검출의 후처리: 확률 맵 → 폴리곤, unclip | R-OCR | ⏭ M4 | `ocr/detection/` (예정) |
| R-004 | CTC 디코딩: greedy, beam, 한국어 사전 구조 | R-OCR | ⏭ M4 | `ocr/recognition/` (예정) |
| R-005 | PP-OCRv5 파이프라인 해부: 입력 정규화, 리사이즈, 배치 | R-OCR | ⏭ M4 | `adapters/ocr/` (예정) |
| R-006 | ONNX Runtime 세션과 Execution Provider 선택·fallback 동작 | R-NAT | 📝 작성 예정 (실측 데이터 있음, ADR-0007) | `runtime/onnx_session.py` |
