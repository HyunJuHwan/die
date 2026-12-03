# Roadmap

## Phase 0 — Research & Foundation (현재, 체크포인트 대기)

| 항목 | 상태 |
|---|---|
| 환경 분석 | ✅ (Windows 11 / i7-14700F / 32GB (31.8GB 사용 가능, 2026-11-30 정정) / RTX 3050 8GB / Py 3.13 / uv 0.13.10) |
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
| M4 Fast OCR & Layout | 🚧 진행 | **DocOCR v0.1 완료 (2026-11-30, ADR-0012)**: PP-OCRv5 ONNX det + ko/en rec 독립 실행, 전·후처리·CTC 직접 구현, 공식 PaddleOCR·Tesseract 비교, 실측 리포트(docs/research/OCR_BASELINE_REPORT.md). 남은 순서: Docling heron → PP-DocLayoutV3 |
| M5 Local VLM | ⏭ | PaddleOCR-VL v1 (transformers ≥5.0 네이티브, bf16). 가용 VRAM 약 5.3GB 기준으로 실측 |
| M6 Minimal E2E | ⏭ | |

P1-01~P1-03, P1-11~P1-13, P1-18은 완료했다(원래 작업 분해 기준). P1-04(모델 lock)는 `configs/models/*.toml`로 대체했다.

## 연구 트랙 추가 (2026-11-30, ADR-0011)

Phase 1–5 구조는 유지한다. 그 위에 두 연구 트랙을 병행한다. 트랙의 각 항목은 **구현 + 실측 + 연구 노트**를 산출물로 한다.

### R-OCR: OCR Core Research

| 단계 | 내용 | 시점 | 전제 |
|---|---|---|---|
| R-OCR-1 | ✅ (DocOCR v0.1) PP-OCRv5 ONNX 통합 과정에서 전·후처리를 **직접 구현**한다: 입력 정규화와 리사이즈, DB 확률 맵 → 폴리곤과 unclip, 회전 crop, CTC greedy/beam 디코딩. 노트 R-003~R-007 | Phase 1 M4 | 모델 다운로드 (승인 범위 내) |
| R-OCR-2 | 알고리즘 해부와 재현: DBNet / DBNet++, CRAFT(검출), CRNN+CTC, SVTR(인식). ONNX 그래프와 논문 구조를 대조하고, 각 구성요소의 기여를 Ablation으로 확인 | Phase 2와 병행 | R-OCR-1 |
| R-OCR-3 | 한국어 인식 개선 연구: 오류 분석(음절 vs 자모 CER, 유사 글자 혼동 행렬), 사전·디코딩 개선, 합성 학습 데이터 생성기(자체 폰트 라이선스 클린) | Phase 2–3 | 평가셋 (KDoc + 자체) |
| R-OCR-4 | 파인튜닝: PP-OCRv5 recognizer 또는 SVTR 계열을 한국어·도메인에 맞춰 조정. Loss·구조 변경 실험 (학습 프레임워크는 실측 후 결정) | Phase 3 | GPU 학습 환경 (현재 RTX 3050에서 가능한 범위부터) |
| R-OCR-5 | 자체 DocOCR 모델: 경량 검출+인식 또는 E2E 구조 연구, 지식 증류(Teacher 라이선스 검증 필수) | Phase 3+ | R-OCR-2~4 결과 |

### R-NAT: Native Runtime Research

| 단계 | 내용 | 시점 | 전제 |
|---|---|---|---|
| R-NAT-0 | **툴체인 구축**: MSVC Build Tools(C++17/20), CMake, Ninja, ONNX Runtime C++ 패키지(GPU), OpenCV C++ | M4 이후 | ⚠ **시스템 설치 승인 필요**. 현재 환경에는 C++ 툴체인이 없음 (2026-11-30 확인) |
| R-NAT-1 | C++ OCR 추론 코어 v0: ORT C++ API 세션, DB 후처리, CTC 디코딩, OpenCV 전처리. 결과는 **Python 구현과 비트 단위 또는 허용오차 내에서 일치**해야 함 (parity 테스트) | Phase 2 | R-NAT-0, R-OCR-1 |
| R-NAT-2 | pybind11 바인딩. 기존 `TextRecognizer`/`LayoutDetector` Protocol을 구현하는 Adapter로 노출하고, 같은 harness에서 Python과 C++를 동일 조건으로 벤치마크 | Phase 2 | R-NAT-1 |
| R-NAT-3 | 성능 연구: 메모리 풀과 버퍼 재사용, 배치, 멀티스레딩(전처리·추론 파이프라이닝), CPU/GPU 메모리 관리, 프로파일링 | Phase 4 | R-NAT-2 |
| R-NAT-4 | Windows/Linux 빌드 매트릭스, 정적·동적 링크 정책, 배포 패키징 (NVIDIA 런타임 재배포 조건 검토 포함) | Phase 4–5 | R-NAT-3 |

### 우선순위 조정 원칙

- 우선순위는 실측 결과로 조정한다. 예: R-NAT-2에서 C++ 전·후처리가 E2E 지연의 일정 비율 이상을 줄이지 못하면 R-NAT-3의 범위를 축소한다. 기준 비율은 R-NAT-1 측정 후 정한다.
- Phase 1(M4–M6)은 중단하지 않는다. M4의 PP-OCR 통합이 R-OCR-1을 겸한다.

### 추가 결정 필요

| # | 사항 |
|---|---|
| A6 | C++ 툴체인 설치 (MSVC Build Tools 또는 WSL2 Linux). 둘 다 시스템 수준 변경이다. MSVC Build Tools 사용 조건(개인 개발자 / Community 조건)은 설치 전에 확인한다 |

## 장기 연구 트랙 확장 (2026-11-30, 주인 지시 Item #11)

DocOCR v0.1 이후의 연구 방향이다. **지금은 계획만 있고 착수하지 않았다.** 착수하려면 별도 지시가 필요하다. 각 항목의 근거는 docs/research/COMPETITIVE_RESEARCH.md §7과 OCR_BASELINE_REPORT.md에 있다.

| 트랙 | 연구 항목 | v0.1 실측 근거 |
|---|---|---|
| **DocOCR** | Adaptive Crop · Adaptive Resolution · Selective Recognition Retry · Script-aware Recognition · Korean Jamo Error Analysis | 1–2 px crop 차이로 줄 텍스트 5.7–11.2% 변동. 검출 해상도와 속도의 곡선(E5). KDoc 실패의 54%가 띄어쓰기, 15%가 사전 미포함 문자 |
| **DocRuntime** | Python/C++ Numerical Parity · CPU/GPU Execution Parity · Low-resource Native Inference | parity 도구(`docintel ocr parity`). TF32 on/off 실측. RapidOCRLite의 bit-exact 포팅 사례 |
| **DocSemantic** | Word Sense Disambiguation · Korean Natural-language Number Parsing · Typed Value Normalization · NER · Entity Linking · Semantic Relation Extraction · Locale-aware Normalization | Recognizers-Text의 한국어 DateTime은 Specs-only |
| **DocVerifier** | Source Grounding · Mathematical Consistency Verification · Cross-model Verification · Confidence Calibration · Uncertainty-aware Selective Retry | 기존 verification primitives. OCR confidence는 `model_raw` 상태 |
| **DocIndex** | Structure-aware Chunking · Contextual Embedding · Dense/Sparse Hybrid Retrieval · Numeric and Date Metadata Filtering · Source Provenance | UDR provenance와 bbox |

DocOCR v0.1 Baseline은 2026-11-30에 고정했다(OCR_BASELINE_REPORT.md). v0.2 최적화, 모델 학습, C++ 런타임은 시작하지 않았다.

## DocOCR v0.2 — Adaptive OCR Research & Optimization (2026-12-01 승인, 진행 중)

기준 문서는 `docs/plans/`의 요구서·실행 계획서·승인 및 보완사항이다. 승인 문서가 계획서보다 우선한다. 장기 아키텍처(Core Research: DocOCR, DocRuntime, DocOCR Custom Model, DocLayout, DocStructure / Semantic Intelligence: DocSemantic, DocRouter, DocVerifier, DocVLM / Retrieval & Productization: DocIndex, Document Intelligence SDK)는 그대로 유지한다. 이번 Milestone에서 신규 모듈은 본격 구현하지 않는다.

| 단계 | 내용 | 상태 |
|---|---|---|
| A. Baseline Freeze & 인프라 | v0.1 재측정(깨끗한 커밋), 데이터 5역할 분할(ADR-0013), 프로토콜 v0.2 지표·그룹 bootstrap, 캐시·resume·측정 락, GT-crop 인식 평가, 실험 레지스트리, 오류 분석, 경쟁 조사 보강, 원자료 백업 | 🚧 → 체크포인트 `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, 독립 리뷰 대기 |
| B. 정확도 | EXP-003 crop 경계·parity → EXP-004 디코딩·공백 → EXP-009 Adaptive Resolution → EXP-002(축소). EXP-001은 조건부 | ✅ 완료 → 체크포인트 `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`. EXP-004 V2′(한글 줄 공백 bias) **채택**(ADR-0014, 기본값 변경 `5e11287`), 새 기준선 v0.2-B(R-015). EXP-003·009·002 Rejected(EXP-009 영역 단위 재검출 Deferred), 선택적 beam Optional |
| C. 런타임 | EXP-007 ORT → EXP-008 FP16/INT8 → EXP-005+006(통합·축소) | ✅ 완료 → 체크포인트 `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`(R-016). 기본값 변경 후보 없음: EXP-007 CPU 12스레드 Optional(하드웨어 종속), VRAM 원인 옵션·출력 축소·FP16·INT8·배치/버킷 Rejected |
| D. 적응형 | EXP-010 Confidence Calibration → EXP-011 Selective Retry | ✅ 완료 → 체크포인트 `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md`(R-017). 기본값 변경 후보 없음: 인식 줄 calibrator Optional(실문서 ECE −75~−85%, 합성 효과 없음), 검출 calibration·selective retry Rejected |
| E. 통합 | 채택 항목 통합, Combined Benchmark, 회귀, 라이선스 감사, v0.2 RC(로컬 태그), C++ 이식 노트 | ✅ RC1 → `docs/DOCOCR_V02_FINAL_REPORT.md`, 체크포인트 E. 기본값 고정 `02fd392`, Final Blind KDoc +15.6pt [+9.6, +24.0], 로컬 태그 `v0.2.0-rc1`(push 안 함), RC 독립 리뷰 대기 |

- 실험 순서는 승인 D13을 따른다. Stage A 오류 분석 결과로 조정할 수 있고, 조정하면 근거를 `experiments/registry.yaml`과 체크포인트에 남긴다.
- 읽기 순서 문제와 다단 문서의 높은 page CER은 DocLayout / DocStructure 과제로 관리한다(v0.2 범위 밖).
- 사전에 없는 문자(「」 ○ ■ 원문자 등)의 근본 해결은 v0.3 모델 연구 후보다(Korean Document Character Coverage, Recognition Head Expansion, CTC Vocabulary Design, Synthetic Text Data, Domain Fine-tuning). v0.2에서는 상한 효과만 계산한다.
- 향후 연구 과제(주인 결정 2026-12-01, `docs/plans/DocOCR v0.2 주인 결정 2026-12-01.md`): KDoc 활용 확대(보정 학습·confidence calibration·INT8 calibration은 이번 Milestone에서 하지 않음), 영어 실문서 평가셋(특히 Final Blind) 보강(추가 다운로드는 별도 승인). EXP-004 β_ko 후보 범위 확장(주인 결정 2026-12-02: 지금은 하지 않음, 하게 되면 새 버전 사전 등록·KDoc 미사용). FP16·TensorRT 재검토(이번 Milestone에서는 하지 않음, TensorRT 미승인). CPU 12스레드는 이 PC 하드웨어 종속 권장값(EXP-007 B, 기본값 아님).
