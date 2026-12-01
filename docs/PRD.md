# PRD — Multilingual Document Intelligence Engine

- 상태: Draft v0.1 (Phase 0) · 작성일: 2026-11-27
- 범위: Core Engine / CLI / Model Adapter / Evaluation Harness. Web UI·SaaS·결제는 범위 밖.

## 1. 문제 정의

기존 Document AI는 두 부류다.

- **상용 API**(Azure, Google, AWS, Upstage 등)는 비공개 문서를 외부로 보내야 하고, 온프레미스에서 쓰기 어렵고, 처리 과정을 추적할 수 없다.
- **오픈소스 파이프라인**(Docling, MinerU, PaddleOCR 등)은 단일 경로 처리에 머문다. 페이지·영역별 적응형 처리, 검증·자가수정, 상용 라이선스 보증이 없다.

## 2. 목표

| ID | 목표 | 측정 방법 |
|---|---|---|
| G1 | 한/영 문서에서 상용 Baseline과 동등 이상의 정확도 | 동일 평가셋에서 CER, TEDS, Reading Order, Layout mAP 측정 (BENCHMARK.md) |
| G2 | 영역별 적응형 라우팅으로 VLM 호출 최소화 | 페이지당 GPU 시간, Model Invocation Count |
| G3 | 검증 엔진으로 오류 탐지 및 선택적 재처리 | Error Detection P/R, False Correction Rate |
| G4 | 추측하지 않는 출력 (Uncertain 상태 명시) | Hallucination Rate, Confidence Calibration (ECE) |
| G5 | 온프레미스 상용 배포가 가능한 라이선스 | LICENSE_INVENTORY 상 product 경로에 EXCLUDED/REVIEW가 0건 |
| G6 | 다국어 확장 가능한 구조 | 언어 추가 시 Core 코드를 변경하지 않음 (Adapter·설정만 추가) |

**목표 수치는 Baseline 측정 이후 설정한다.** 현재 확정된 성능 목표값은 없다.

## 3. 비목표 (Phase 0–2)

- 번역, 요약, 질의응답 같은 생성형 기능
- 사용자 관리, 결제, Web UI
- 클라우드 API로 고객 문서 전송

## 4. 사용자 및 사용 시나리오

1. **SDK 사용자(개발자)**: `DocumentEngine.parse()`를 호출해 UDR(JSON), Markdown, RAG chunk를 얻는다.
2. **평가 엔지니어**: `docintel bench`로 모델과 설정을 동일 조건에서 비교하고 Regression Gate를 실행한다.
3. **온프레미스 운영자**: GPU 유무에 따라 `device=auto`로 동작하고, 처리 Trace를 감사(audit)한다.

## 5. 기능 요구사항 요약

전체 내용은 프로젝트 명세 §5를 따르며, 모듈별 설계는 ARCHITECTURE.md에 있다.

| 영역 | Phase | 우선순위 |
|---|---|---|
| Ingestion (PDF/PNG/JPEG/TIFF), PDF 유형 분류 | 1 | P0 |
| 입력 보안 가드 (크기, 시그니처, 페이지 수, 픽셀 폭탄) | 0–1 | P0 |
| Native PDF 텍스트 추출 | 1 | P0 |
| OCR Adapter (한/영) | 1 | P0 |
| Layout Adapter | 1 | P0 |
| VLM Adapter | 1 | P1 |
| UDR + JSON/Markdown Export | 0–1 | P0 |
| Rule-based Router | 0 (골격) / 2 | P0 |
| Reading Order, Table Structure 복원 | 2 | P0 |
| Verification (numeric, table, grounding, cross-model) + Selective Retry | 2 | P0 |
| Confidence Calibration | 2 | P1 |
| 전처리 (deskew, perspective, denoise, 품질 평가) | 1–2 | P1 |
| DocRouter, DocLayout, DocVerifier 학습 | 3 | P1 |
| ONNX/INT8 최적화 | 4 | P1 |

## 6. 제약

- **라이선스**: LICENSE_POLICY.md를 따른다. 코드, 가중치, Base Model, 데이터를 각각 독립적으로 검증한다.
- **하드웨어 (실측)**: Windows 11, i7-14700F, RAM 32GB (31.8GB 사용 가능, 2026-11-30 정정), RTX 3050 8GB.
  - 명세가 가정한 M5/48GB와 다르다 (ADR-0002).
  - 로컬 VLM은 약 4B(Q4 기준 ~9B)가 한계이고, 대형 모델은 원격 GPU가 필요하다.
- **보안**: 모든 입력은 신뢰할 수 없는 데이터로 취급한다 (SECURITY.md).

## 7. 성공 기준 (Phase 1 종료 시점)

- 동일 평가셋에 대해 후보 파이프라인 3개 이상의 재현 가능한 Baseline Report가 있다.
- 결과는 Cold/Warm 지연, P50/P95, Peak RAM/VRAM을 포함한다.
- 모든 product 후보의 라이선스 검증 기록이 LICENSE_INVENTORY에 있다.

## 8. 프로젝트 목적 갱신 (2026-11-30, ADR-0011)

이 프로젝트는 상업용 서비스 개발만을 위한 것이 아니다. 아래 네 목적을 동시에 추구하는 **장기 개인 R&D 프로젝트**다. 그에 따라 §1–§7의 "상업화 우선"은 "상업화 가능성 유지"로 완화한다.

| 목적 | 성공 기준 (검증 가능한 형태) |
|---|---|
| M1. OCR / AI Core Engineer 역량 확보 | 검출·인식 알고리즘(DB 후처리, CTC, SVTR 계열)을 직접 구현하고 설명할 수 있다. 연구 노트에 원리·실험·실패 분석이 남아 있다 |
| M2. 독자 Document AI 알고리즘·모델 연구 | 공개 Baseline 대비 개선 여부를 동일 조건 실측과 Ablation으로 입증한다 (개선이 없으면 채택하지 않음) |
| M3. 오픈소스 개발·기여 | 독립 공개 가능한 모듈 경계를 유지한다(ARCHITECTURE §7). 상위 프로젝트에 재현 가능한 버그 리포트·PR을 낸다 |
| M4. 사업화 가능성 확보 | 라이선스 클린 상태를 유지한다(전 의존성 허용형). 모든 배포 옵션(전체 공개, Open Core, 상용 SDK, 가중치 판매, 온프레미스)을 계속 선택할 수 있다 |

- **프로젝트 라이선스와 공개 범위는 미결정이다.** 결정 전까지 어떤 권리도 부여하지 않는다.
- **우선순위**: OCR 알고리즘 → CV 모델 연구 → 실제 학습 → 추론 최적화 → C++ 코어 → 문서 구조 → 평가·신뢰성 → SDK·제품화. Web UI와 서비스 기능은 계속 범위 밖이다.
- **완료 기준 추가**: 핵심 기능은 구현·실측·연구 노트(`docs/research/`)가 모두 있어야 완료로 본다.
