# Phase 0 Checkpoint — 사용자 검토 요청

- 일자: 2026-11-27
- 상태: **검토 대기. 승인 전에는 Phase 1을 시작하지 않는다.**

## 1. 실행한 검증 (실측)

| 검사 | 결과 |
|---|---|
| `uv run pytest` | **43 passed** |
| `uv run ruff check .` | All checks passed |
| `uv run mypy` (strict) | no issues, 21 files |
| `scripts/license_audit.py` | 18 distributions, 0 flagged, 0 unknown |
| `docintel version` / `schema` | 정상 동작. UDR JSON Schema 28,544 bytes 생성 |

테스트는 순수 로직만 다룬다. 실제 모델과 문서를 처리한 성능 측정은 **0건**이다.

## 2. 결정이 필요한 사항

| # | 질문 | 권고안 |
|---|---|---|
| D1 | 개발 환경이 명세(M5 / 48GB)와 다르다 (Windows / 16GB → 2026-11-30 정정: 실제 32GB / RTX 3050). 이 환경으로 진행할지, Mac이나 원격 GPU를 확보할지 | 이 환경으로 Phase 1을 진행한다. 로컬 VLM은 4B 이하로 제한하고, 27B급은 원격 GPU를 따로 승인받는다 |
| D2 | ADR-0006 초기 후보(잠정안) 승인 여부 | 승인. 실측 후 재검토한다 |
| D3 | 모델 다운로드 승인 범위 | 1차: PP-OCRv5 det + korean rec ONNX(수십 MB), Docling heron ONNX(약 170MB 추정), PP-DocLayout ONNX. 2차(별도 승인): PaddleOCR-VL 0.9B(약 2GB 추정) |
| D4 | 데이터셋 다운로드 범위 | KDoc-OCRBench-V2 전체(849 PDF), DocLayNet test 샘플, PubTabNet val 샘플 |
| D5 | OmniDocBench·MORE(연구 전용 조건)를 내부 평가에 쓸지 | 법무 판단 전까지 사용하지 않는다 |
| D6 | KETI HAECHI-27B 학습 데이터 출처를 KETI에 문의할지 | 서버 VLM 후보로 유지하려면 문의한다 |
| D7 | AI Hub 데이터 사용 여부. 내국인 신청, 별도 협의, 상용화 조건 미명시 | 사업 주체와 법무가 판단한다. 그 전까지 사용하지 않는다 |
| D8 | 체크포인트로 git 초기 커밋을 할지 | 승인하면 `main`에 Phase 0 커밋 |

## 3. 다음 단계

승인되면 ROADMAP.md의 Phase 1 작업 분해를 따른다. 진행 순서는 다음과 같다.

1. 다운로드가 필요 없는 작업(P1-01~03, P1-11~13, P1-18)
2. 승인된 모델 Adapter
