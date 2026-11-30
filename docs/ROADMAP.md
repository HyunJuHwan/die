# Roadmap

## Phase 0 — Research & Foundation (현재, 체크포인트 대기)

| 항목 | 상태 |
|---|---|
| 환경 분석 | ✅ (Windows 11 / i7-14700F / 15.8GB / RTX 3050 8GB / Py 3.13 / uv 0.13.10) |
| 모델·라이선스 조사, 경쟁 기술 비교 | ✅ RESEARCH.md, MODEL_COMPARISON.md |
| 라이선스 정책 및 인벤토리 | ✅ |
| 초기 후보 선정 | ✅ ADR-0006 (실측 전 잠정안) |
| 아키텍처 및 UDR 초안 | ✅ 코드와 문서 |
| Evaluation Harness 설계 | ✅ 설계 완료. 텍스트 지표만 구현 |
| 개발 하네스 (CLAUDE.md, AGENTS.md, .claude/agents) | ✅ |
| 최소 코드 (스키마, 인터페이스, 라우터, 가드, 검증, exporter, CLI) 및 테스트 | ✅ |

## Phase 1 — Benchmark & Baseline: 작업 분해

순서와 의존 관계를 정리했다. 규모(S/M/L)는 상대값이다. ⚠는 승인이 필요한 항목이다.

| ID | 작업 | 의존 | 규모 | 산출물 |
|---|---|---|---|---|
| P1-01 | PDF loader (pypdfium2): 페이지 렌더링, 텍스트와 문자 bbox 추출, 페이지·픽셀 상한, subprocess 격리와 타임아웃 | – | M | `core/ingest/pdf.py`, `adapters/native/pdfium.py` |
| P1-02 | 이미지 loader (Pillow): PNG/JPEG/TIFF 멀티페이지, EXIF 회전 보정, 디컴프레션 폭탄 가드 | – | S | `core/ingest/image.py` |
| P1-03 | PDF 유형 분류기 (규칙 기반) + 단위 테스트 (합성 PDF 픽스처) | P1-01 | M | `core/ingest/classify.py` |
| P1-04 | 모델 레지스트리와 lock 파일 (`configs/models.lock`: repo, revision, sha256, license). 다운로드 스크립트는 safetensors/ONNX만 허용 | – | S | `runtime/registry.py`, `scripts/fetch_model.py` |
| P1-05 | ⚠ OCR Adapter: PP-OCRv5 det + korean rec (ONNX Runtime CPU/CUDA) | P1-04 | M | `adapters/ocr/ppocr_onnx.py` |
| P1-06 | OCR Adapter: Tesseract kor/eng (CLI subprocess) | – | S | `adapters/ocr/tesseract.py` |
| P1-07 | ⚠ Layout Adapter: Docling heron (ONNX) + RegionType 매핑 | P1-04 | M | `adapters/layout/docling_heron.py` |
| P1-08 | ⚠ Layout Adapter: PP-DocLayout (ONNX) | P1-04 | M | `adapters/layout/pp_doclayout.py` |
| P1-09 | ⚠ VLM Adapter: PaddleOCR-VL 0.9B (transformers, 8GB). 출력 스키마 파싱 + grounding 실패 시 `uncertain` 처리 | P1-04 | L | `adapters/vlm/paddleocr_vl.py` |
| P1-10 | 순차 파이프라인 v0: ingest → layout → rule router → recognizer → UDR. Trace 기록 포함 | P1-01..07 | L | `core/pipeline/sequential.py`, `sdk/engine.py` (`DocumentEngine.parse`) |
| P1-11 | 지표: TEDS 재구현 (apted + rapidfuzz), GriTS vendoring, mAP (faster-coco-eval), reading order | – | M | `evaluation/metrics/*` |
| P1-12 | 성능 계측: cold/warm, P50/95/99, Peak RAM/VRAM (psutil + NVML) | – | S | `evaluation/perf.py` |
| P1-13 | Bench CLI: run / report / compare + Regression Gate | P1-11, P1-12 | M | `cli/bench.py`, `evaluation/regression/` |
| P1-14 | 데이터셋 manifest와 다운로드: KDoc-OCRBench-V2, DocLayNet test, PubTabNet val (샘플 규모는 승인 후) | – | S | `evaluation/datasets/*/manifest.json` |
| P1-15 | ⚠ 비교 파이프라인: Docling E2E (benchmark profile, 별도 venv) | P1-13 | M | `benchmarks/third_party/docling/` |
| P1-16 | 자체 KO/EN 평가셋 v0: 50페이지, 공공누리 1유형 문서와 합성 문서. 라벨 가이드 포함 | – | L | `evaluation/datasets/internal_v0/` |
| P1-17 | Baseline Report v1 (실측) | 전체 | M | `evaluation/reports/baseline_v1.md` |
| P1-18 | 의존 규칙 자동 검사 (core가 외부 ML 라이브러리를 import하지 않음) | – | S | 테스트 |

**Phase 1 종료 조건:** P-A부터 P-D까지 4개 파이프라인의 실측 리포트를 동일 조건에서 확보하고, Regression Gate를 CI에서 실행할 수 있는 상태.

## Phase 2 — Intelligence Core

- 라우터 임계값 튜닝: 평가셋 기반. Optuna 사용 가능.
- Reading order: XY-cut과 컬럼 검출.
- 표 구조 정규화와 페이지 간 표 연결.
- Verification Engine과 Selective Retry. Budget(재시도 횟수·시간·GPU)을 적용한다.
- Grounding 검증과 cross-model agreement.
- Confidence calibration (isotonic / temperature).
- E2E 평가와 신뢰성 지표 측정.

## Phase 3–5

명세 §15를 따른다. Phase 3 진입 조건은 Phase 2 실측에서 DocRouter·DocLayout 학습이 필요하다는 근거가 확인되는 것이다.

## Phase 1 진행 현황 (2026-11-30)

| Milestone | 상태 | 비고 |
|---|---|---|
| M1 Foundation Correction | ✅ | ADR-0007~0010. Runtime 실측 완료, License Gate v2, Capability Registry, Git 체크포인트 |
| M2 Document Input | ✅ | PDF/이미지 loader, Page Analyzer, Native Fast Path, 좌표 변환 검증, 입력 제한, 격리 실행과 timeout |
| M3 Benchmark Infrastructure | ✅ | 합성 생성기, manifest, 지표(parity 검증), harness, 자원 측정, 리포트, Regression Gate |
| M4 Fast OCR & Layout | ⏭ 다음 | 순서: PP-OCRv5 ONNX(det + ko/en rec) → Docling heron → PP-DocLayoutV3. Tesseract는 시스템 설치 승인 후 진행 |
| M5 Local VLM | ⏭ | PaddleOCR-VL v1 (transformers ≥5.0 네이티브, bf16). 가용 VRAM 약 5.3GB 기준으로 실측 |
| M6 Minimal E2E | ⏭ | |

P1-01~P1-03, P1-11~P1-13, P1-18은 완료했다(원래 작업 분해 기준). P1-04(모델 lock)는 `configs/models/*.toml`로 대체했다.
