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
| R-003 | [TEXT_DETECTION.md](TEXT_DETECTION.md): DB 검출 후처리 (확률 맵 → 폴리곤, unclip, 좌표 복원) | R-OCR | ✅ v0.1 | `ocr/detection.py`, `ocr/geometry.py` |
| R-004 | [CTC_DECODING.md](CTC_DECODING.md): CTC greedy / prefix beam / forward, 한국어 사전 구조 | R-OCR | ✅ v0.1 | `ocr/ctc.py`, `ocr/charset.py` |
| R-005 | [OCR_PIPELINE.md](OCR_PIPELINE.md), [TEXT_RECOGNITION.md](TEXT_RECOGNITION.md): 파이프라인 해부, crop, 인식 입력·배치 | R-OCR | ✅ v0.1 | `pipeline/dococr.py`, `ocr/crop.py`, `adapters/ocr/` |
| R-006 | [ONNX_RUNTIME.md](ONNX_RUNTIME.md): 세션, EP 선택과 실제 배치, 단계별 프로파일링 | R-NAT | ✅ v0.1 측정 | `runtime/onnx_session.py`, `evaluation/ocr_profile.py` |
| R-007 | [OCR_BASELINE_REPORT.md](OCR_BASELINE_REPORT.md): DocOCR vs 공식 PaddleOCR(CPU/GPU) vs RapidOCR vs Tesseract, Baseline 고정 | Evaluation | ✅ v0.1 | `evaluation/ocr_bench.py`, `ocr_parity.py` |
| R-008 | [COMPETITIVE_RESEARCH.md](COMPETITIVE_RESEARCH.md): 경쟁·참고 프로젝트 조사, RapidOCRLite parity 연구, 비교 설계 | Research | ✅ v0.1 조사, v0.2 Stage A 보강(§9) | `benchmarks/third_party/` |
| R-009 | [OCR_EVALUATION_PROTOCOL.md](OCR_EVALUATION_PROTOCOL.md): v0.2 평가 프로토콜 — 데이터 5역할, 근접 중복 가족 분할, 지표 v0.2, 문서 그룹 bootstrap·MDE, 재현 인프라 (ADR-0013) | Evaluation | ✅ v0.2 Stage A | `evaluation/ocr_profiles.py`, `metrics/ocr_ext.py`, `stats.py` |
| R-010 | [OCR_FROZEN_BASELINE_V01.md](OCR_FROZEN_BASELINE_V01.md): 깨끗한 커밋에서 다시 잰 v0.1 Frozen Baseline, 재현성, 변동, Regression Threshold | Evaluation | ✅ v0.2 Stage A | `evaluation/ocr_bench.py`, `baseline_meta.py` |
| R-011 | [OCR_ERROR_ANALYSIS.md](OCR_ERROR_ANALYSIS.md): 실제 오류 분포(공백·사전·기호), GT-crop jitter, 품질, VRAM 분해, 연구 우선순위 | R-OCR | ✅ v0.2 Stage A | `evaluation/ocr_error_analysis.py`, `ocr_recog_eval.py`, `ocr_vram.py` |
| R-012 | [OCR_CROP_SENSITIVITY.md](OCR_CROP_SENSITIVITY.md): crop 경계 민감도와 공식 구현 numerical parity, Golden Artifact (EXP-003) | R-OCR / R-NAT | ✅ v0.2 Stage B (정책 Rejected) | `ocr/crop_policy.py`, `evaluation/crop_parity.py` |
| R-013 | [OCR_WHITESPACE_DECODING.md](OCR_WHITESPACE_DECODING.md): 선택적 beam과 문자 체계별 공백 bias, 언어별 효과·FCR·비용 (EXP-004) | R-OCR | ✅ v0.2 Stage B (V2′ 채택, ADR-0014) | `ocr/ctc.py` |
| R-014 | [OCR_DETECTION_TUNING.md](OCR_DETECTION_TUNING.md): 적응형 검출 해상도(EXP-009)와 DB 파라미터 격자·검출 누락 검토(EXP-002) | R-OCR | ✅ v0.2 Stage B (Rejected) | `pipeline/dococr.py`, `evaluation/det_review.py` |
| R-015 | [OCR_BASELINE_V02B.md](OCR_BASELINE_V02B.md): v0.2-B Baseline — EXP-004 V2′ 채택 후 기준선, Frozen v0.1 대비 줄 단위 차이(공백만), 프로필별 정확도·지연 | Evaluation | ✅ v0.2 Stage B | `evaluation/ocr_bench.py` |
| R-016 | [OCR_RUNTIME_OPTIMIZATION_V02.md](OCR_RUNTIME_OPTIMIZATION_V02.md): Stage C — VRAM 원인 검증(CUDA EP 옵션), CPU 스레드, 인식 출력 축소(공백 보정 정보 보존), FP16/INT8 파생 모델, 배치·폭 버킷 | R-NAT | ✅ v0.2 Stage C (기본값 변경 없음) | `adapters/ocr/rec_reduced.py`, `adapters/ocr/model_variants.py` |
| R-017 | [OCR_CONFIDENCE_RETRY.md](OCR_CONFIDENCE_RETRY.md): Stage D — confidence calibration(줄·문자·검출, KDoc 적합 금지, presence proxy 평가)과 adaptive selective retry | R-OCR / Evaluation | ✅ v0.2 Stage D (기본값 변경 없음) | `evaluation/calibration.py`, `pipeline/retry.py` |
| §27 | [OCR_NUMERICAL_PARITY.md](OCR_NUMERICAL_PARITY.md) · [OCR_OPTIMIZATION_RESEARCH.md](OCR_OPTIMIZATION_RESEARCH.md) · [OCR_EXPERIMENT_REPORT.md](OCR_EXPERIMENT_REPORT.md) · [OCR_PERFORMANCE_COMPARISON.md](OCR_PERFORMANCE_COMPARISON.md) · [OCR_FAILURE_CASES.md](OCR_FAILURE_CASES.md) · [DOC_RUNTIME_MIGRATION_NOTES.md](DOC_RUNTIME_MIGRATION_NOTES.md): v0.2 통합 문서(parity 체계, 주제별 최적화 설명, 실험 표, Final Blind·Combined 비교, 실패 유형, C++ 이식 계획) | Evaluation / R-NAT | ✅ v0.2 Stage E (RC1) | – |
| – | [OSS_CONTRIBUTION_CANDIDATES.md](OSS_CONTRIBUTION_CANDIDATES.md): 오픈소스 기여 후보(외부 활동 없음, 승인 필요) | Research | 📝 목록 | – |

DocOCR v0.1 문서(R-003~R-008)는 요구사항에서 정한 파일명(`OCR_PIPELINE.md` 등)을 쓴다. 내용은 TEMPLATE.md 구조를 따른다.
