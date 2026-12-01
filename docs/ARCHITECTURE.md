# Architecture

- 상태: Draft v0.1 (2026-11-27). 구현된 부분과 설계만 된 부분을 구분해 표시한다.
  - ✅ 구현 + 테스트 완료
  - 🧩 인터페이스만 있음
  - 📐 설계만 있음

## 1. 계층 구조

```
            ┌───────────────────── Evaluation Harness (독립 측정) ─────────────────────┐
Input ─▶ Ingest ─▶ Preprocess ─▶ Layout ─▶ Router ─▶ { Native | FastOCR | Table | Formula | VLM }
  ✅guard   📐        📐          🧩       ✅rules          🧩 adapters (Phase 1)
                                                    │
                     ┌──────────────────────────────┘
                     ▼
          Reconstruction ─▶ Verification ⇄ Selective Retry (Router.attempt>0) ─▶ UDR ─▶ Exporters
               📐            ✅numeric/table              ✅retry rules             ✅     ✅json/md/txt
```

학습·최적화 계층(`training/`, `research/`)은 런타임 패키지 `document_intelligence`를 import할 수 있다. 반대 방향(런타임이 학습 계층을 import)은 금지한다.

## 2. 의존 규칙 (강제 대상)

| From \ To | schemas | core | adapters | exporters | evaluation | cli/sdk |
|---|---|---|---|---|---|---|
| schemas | – | ✗ | ✗ | ✗ | ✗ | ✗ |
| core | ✓ | – | ✗ | ✗ | ✗ | ✗ |
| adapters | ✓ | ✓ (interfaces only) | – | ✗ | ✗ | ✗ |
| exporters | ✓ | ✓ (verification utils) | ✗ | – | ✗ | ✗ |
| evaluation | ✓ | ✓ | ✓ | ✓ | – | ✗ |
| cli/sdk | ✓ | ✓ | ✓ | ✓ | ✓ | – |

- `core`는 외부 모델 라이브러리(paddle, torch, onnxruntime, transformers…)를 import하지 않는다.
- 이 규칙은 Phase 1에서 import-linter 또는 테스트로 자동 검사한다.
- Adapter는 반드시 UDR 타입으로 변환해서 반환한다. 외부 라이브러리 객체가 Core로 새어 나가면 안 된다.

## 3. 모듈

### 3.1 Ingest ✅(guard) / 📐(loaders)

- `core/ingest/guard.py`
  - Magic-byte로 형식을 판별한다. 확장자는 무시한다.
  - 크기 제한과 스트리밍 SHA-256을 적용한다. SHA-256이 문서 ID가 되며, 파일 경로는 저장하지 않는다.
- 📐 PDF loader (pypdfium2)
  - 페이지 수 제한, 페이지별 렌더링 픽셀 상한, 타임아웃을 적용한다.
  - PDF 유형을 분류한다: `native_text` / `scanned` / `hybrid` / `image_heavy` / `complex_layout`.
  - 분류 근거(페이지별):
    - 텍스트 객체 수, 이미지 커버리지 비율
    - 폰트 ToUnicode 유무
    - 텍스트 레이어와 렌더 이미지 간 OCR 샘플 일치도 (중복 OCR 방지)

### 3.2 Preprocessing 📐

각 단계는 `PreprocessStep` 프로토콜(입력 이미지 → 출력 이미지 + 메트릭)로 만든다. 단계를 켜고 끈 Ablation이 Evaluation Harness에서 바로 가능해야 한다.

단계 목록: deskew, orientation, perspective, denoise, contrast, blur score, quality score.

### 3.3 Layout 🧩

- `LayoutDetector.detect(PageInput) -> list[Region]`
- 모델별 클래스 체계(DocLayNet 11종, PP-DocLayout 20여 종 등)는 Adapter 안에서 `RegionType`으로 매핑한다.
- 매핑 표는 Adapter 옆에 버전과 함께 둔다.

### 3.4 Adaptive Router ✅(rule baseline)

- `core/routing/rule_router.py`
- 입력: `RegionFeatures`, `RoutingContext`. 출력: `RoutingDecision(route, rule_id, reason, fallbacks)`.
- 1차 규칙:

  | 규칙 | 조건 | 경로 |
  |---|---|---|
  | R00 | 텍스트 없는 그림 | SKIP |
  | R01 | 신뢰할 수 있는 Native 텍스트 (표·수식 제외) | NATIVE |
  | R02 | 표 | TABLE_MODEL |
  | R03 | 수식 | FORMULA_MODEL |
  | R04 | 차트 | VLM |
  | R05 | Fast OCR 미지원 스크립트 | VLM |
  | R06 | 저화질 | VLM |
  | R07 | 고복잡도 | VLM |
  | R10 | 그 외 | FAST_OCR |

- 재시도 규칙:
  - X10: 에스컬레이션 사다리 `NATIVE → FAST_OCR → VLM`를 따른다. TABLE/FORMULA 경로에서 실패하면 VLM으로 간다.
  - X01: 재시도 한도(기본 2회)를 넘으면 `UNCERTAIN`.
  - X02: 처리 예산(budget)이 소진되면 `UNCERTAIN`.
  - X03: 더 올라갈 경로가 없으면 `UNCERTAIN`.
- 하드웨어나 설정 때문에 쓸 수 없는 경로는 fallback으로 대체한다. fallback도 없으면 `UNCERTAIN`이다.
- **임계값은 아직 보정되지 않은 placeholder다.** Phase 2에서 평가셋으로 튜닝하고, 그 과정을 ADR로 기록한다.
- 모든 결정은 `TraceStep(action="route", decision, reason, details.rule_id)`로 기록한다. 이 기록이 DocRouter 학습 데이터가 된다 (Phase 3).

### 3.5 Recognition Adapters 🧩

- Native, Fast OCR, Table, Formula, VLM 경로를 각각 Adapter로 둔다.
- 모든 Adapter는 `ModelCard`를 가진다: 코드 라이선스, 가중치 라이선스, Base Model, 검증일, `CommercialStatus`.
- 공통 요구사항:
  - 지연 로딩 (`load()`는 idempotent)
  - 외부 라이브러리 import는 Adapter 모듈 안에서만, 함수 내부(lazy)에서 수행
  - 실패한 영역을 버리지 않는다. `status=failed`로 반환한다.

### 3.6 License Gate ✅

- `AdapterRegistry(profile)`
  - `product` profile: `allowed` / `conditional`만 등록할 수 있다.
  - `benchmark` profile: 여기에 `benchmark_only`가 추가로 허용된다.
  - `review` / `excluded`는 어느 profile에도 등록할 수 없다.
- 이것이 명세 §3.1의 "벤치마크 전용 모델과 상업용 모델 분리"의 논리적 구현이다.
- 물리적 분리는 Phase 1에서 한다: 벤치마크 전용 Adapter는 별도 패키지(`benchmarks/third_party/`)와 별도 가상환경에 두고, product wheel에는 포함하지 않는다.

### 3.7 Reconstruction 📐

| 기능 | 접근 방식 |
|---|---|
| Reading order | 규칙 기반(XY-cut + 컬럼 검출)을 Baseline으로 삼고, 이후 학습 모델과 비교한다 |
| Paragraph grouping, heading hierarchy | 폰트 크기·위치·번호 패턴을 사용한다 |
| Table | 구조 인식 결과를 셀 그리드로 정규화한다. 셀 병합과 페이지 간 연결(`RelationType.CONTINUES`)을 처리한다 |
| Figure–Caption, Footnote 연결 | 거리·방향 규칙을 쓰고, 결과는 Relationship으로 기록한다 |

물리 구조(Page → Region → TextSpan)와 논리 구조(Relationship graph)를 분리해 표현한다.

### 3.8 Verification ✅(primitives) / 📐(engine)

구현된 Validator:

- `numeric.check_sum`
  - 금액 파싱이 모호하면 `UNCERTAIN`을 반환한다.
  - 로케일 소수점 구분자는 명시적으로 받는다.
- `table.check_table_structure`
  - 그리드 겹침과 빈칸을 검출한다.

📐 엔진 동작 방식:

1. Validator 집합을 실행한다.
2. 실패한 element ID를 모은다.
3. Router에 `attempt+1`로 재라우팅을 요청한다.
4. 새 결과와 원본을 `Correction`으로 기록한다. 원본은 보존한다.
5. 재시도 한도나 예산을 넘으면 `ElementStatus.UNCERTAIN`으로 둔다.

추가 원칙:

- LLM Judge는 신호 중 하나로만 쓴다. 단독 판정 기준이 아니다.
- Cross-model agreement는 정규화된 텍스트의 CER 기반 합의율로 측정한다. 모델 간 raw confidence는 서로 비교하지 않는다.

### 3.9 Exporters ✅

- `to_json`, `to_markdown`, `to_text`
- 병합 셀이 있거나 구조가 유효하지 않은 표는 Markdown 대신 HTML `<table>`로 출력한다.
- `uncertain` / `failed` 요소는 `<!-- status: … -->` 주석으로 표시한다. 숨기지 않는다.
- 📐 이후 추가: HTML, RAG chunks, KV export.

## 4. 런타임 및 하드웨어 전략 (ADR-0002)

| 계층 | 1순위 | 대안 |
|---|---|---|
| CPU 추론 | ONNX Runtime (CPU EP) | OpenVINO |
| Windows GPU (개발) | ONNX Runtime CUDA EP, PyTorch CUDA | DirectML EP |
| Linux GPU 서버 | PyTorch/ONNX Runtime CUDA → TensorRT | vLLM (VLM 서빙) |
| Apple Silicon | ONNX Runtime CoreML EP / PyTorch MPS | MLX |

- PaddlePaddle 런타임은 product 경로의 필수 의존성으로 두지 않는다.
  - 근거: Paddle v3.4.0이 Windows를 지원하는 마지막 릴리스다 (RESEARCH.md §2).
  - Paddle 계열 모델(PP-OCRv5, PP-DocLayout, SLANeXt)은 ONNX로 변환해 실행한다(RapidOCR 방식). 변환 후에도 원본 Apache-2.0 고지 의무는 유지된다.
  - VLM(PaddleOCR-VL)은 transformers 또는 vLLM 경로로 실행한다.

## 5. 저장소 구조 (현재)

```
src/document_intelligence/
  schemas/udr.py            ✅ UDR
  core/interfaces.py        ✅ Protocols, ModelCard, AdapterRegistry (license gate)
  core/ingest/guard.py      ✅
  core/routing/rule_router.py ✅
  core/verification/        ✅ numeric, table
  exporters/basic.py        ✅
  evaluation/metrics/text.py ✅ CER/WER/EM (syllable & jamo)
  cli/main.py               ✅ version / schema / inspect / eval-text
evaluation/                 데이터셋 manifest·리포트 (데이터 자체는 git 제외)
docs/, docs/adr/            문서·ADR
.claude/agents/             역할별 subagent 정의
```

- 평가 지표 **코드**는 import와 테스트를 위해 `src/document_intelligence/evaluation/`에 둔다.
- 데이터 manifest와 리포트는 최상위 `evaluation/`에 둔다.
- 명세 §11의 구조와 다르며, 이 선택은 ADR-0001에 기록했다.

## 6. 2026-11-30 갱신 (Phase 0 Correction, M1–M3)

이 절은 §1 계층도와 §5 저장소 구조를 갱신한다. §2 의존 규칙에 계층이 추가됐다.

```
Input ─▶ guard ✅ ─▶ PDFium reader ✅ ─▶ Page Analyzer ✅ ─┬─ native_fast_path ─▶ native regions ✅ ──────┐
                    (image loader ✅)                      ├─ native_plus_layout ─▶ [Layout 🧩 M4] + native text
                                                          ├─ hybrid ─▶ native text + [OCR/VLM 🧩 M4/M5]
                                                          └─ vision ─▶ [Layout + Router + OCR/VLM 🧩]
                     Language Router ✅ (script/hint → 모델 후보)   ×   Model Router ✅ (영역 유형 → 경로)
                                        Capability Registry + License Gate v2 ✅ (configs/models)
                                                          ▼
                       Verification ✅ (categories, grounded resolution) ─▶ UDR 0.2.0 ✅ ─▶ Exporters ✅
Evaluation Harness ✅: synthetic generator, manifests, CER/WER/mAP/TEDS/RO/fields, resources, report, regression gate
```

### 6.1 계층과 의존 규칙

규칙은 `tests/unit/test_architecture_rules.py`가 자동으로 강제한다.

| 패키지 | 역할 | 의존 가능 대상 |
|---|---|---|
| `schemas/` | UDR, 스냅샷, 호환성 검사 | 표준 라이브러리, pydantic |
| `core/` | 순수 로직: guard, page_analyzer, language, routing, verification, model_registry, interfaces | `schemas`. **ML·이미징 라이브러리(pypdfium2, PIL 포함) import 금지** |
| `adapters/` | 외부 라이브러리를 UDR로 변환 (`native/pdfium_reader`, `native/image_reader`, M4 이후 ocr/layout/vlm) | `core`, `schemas`, 해당 외부 라이브러리 |
| `runtime/` | ONNX 세션(실제 선택된 EP 보고), doctor, 프로세스 격리 | ML 런타임 import 가능. 단 **함수 내부 lazy import만** 허용 |
| `pipeline/` | 구성요소 조립 (`native.parse_native`) | `adapters`, `core`, `runtime` |
| `evaluation/` | GT, 데이터셋, 생성기, 지표, harness, 리포트 | 모두 |
| `cli/`, `devtools/` | CLI, 라이선스 감사 | 모두 |

- ML 런타임(torch, onnxruntime, onnx, numpy, cv2 등)은 패키지 어디에서도 모듈 최상위에서 import하지 않는다. 그래서 core 환경에서도 패키지 전체를 import할 수 있다.
- `benchmarks`, PyMuPDF, ultralytics, pdf2image, `distance`는 패키지 전체에서 import를 금지한다.

### 6.2 환경

ADR-0007.

| 환경 | Python | 내용 | 용도 |
|---|---|---|---|
| `.venv` | 3.13 | core 의존성 + dev 도구 | 단위 테스트, 린트, 타입 검사 |
| `.venv-ml` | 3.12 | `ml` extra (torch cu132, ORT GPU 등) | GPU, 모델 작업 |

두 환경은 같은 `uv.lock`을 공유한다.

## 7. 독립 공개 가능한 모듈 경계 (2026-11-30, ADR-0011)

지금은 논리적 경계다. 필요해지면 별도 패키지로 분리한다. 각 모듈은 아래 표의 "의존 가능" 대상에만 의존하고, 자체 테스트를 가진다.

| 모듈 (예정 패키지명) | 내용 | 의존 가능 | 공개 시나리오 |
|---|---|---|---|
| `udr` (`schemas/`) | 문서 표현 스키마, 스냅샷, 호환성 검사 | – | 표준 포맷으로 공개 |
| `ocr-algorithms` (`ocr/`, M4 신설 예정) | 모델 독립 알고리즘: DB 후처리, unclip, CTC 디코딩, crop·정렬, 전처리 | `udr` (선택) | 오픈소스 공개 또는 상위 프로젝트 기여 후보 |
| `core` | Page Analyzer, 라우팅, 언어, 검증, 라이선스 게이트 | `udr` | Open Core의 핵심. 공개 여부 미정 |
| `adapters` | 외부 모델과 라이브러리를 UDR로 변환 | `core`, `ocr-algorithms` | 모델별로 분리 가능 |
| `eval` (`evaluation/`) | 지표, harness, 합성 생성기, 리포트 | `udr` (+ 실행 시 `pipeline`) | 독립 벤치마크 도구로 공개 후보 |
| `native` (`native/`, R-NAT 예정) | C++17/20 추론 코어 (CMake). 공개 C API 또는 C++ API와 pybind11 바인딩 | ONNX Runtime, OpenCV | 상용 SDK의 핵심 후보 |
| 모델 가중치 (`models/`, git 외부) | 자체 학습 가중치와 model card | 학습 데이터·Teacher 라이선스 | 판매·공개를 분리해 결정 |

### 7.1 Native 계층 배치

```
Python 패키지                                    C++ (native/)
core.interfaces.TextRecognizer  ◀── adapter ──  pybind11 module ── docintel_native (C++ lib)
        ▲                                                         ├─ ort_session (EP 선택 + 실제 EP 보고)
        │ 동일 Protocol, 동일 UDR 출력                              ├─ preprocess (OpenCV)
adapters.ocr.ppocr_onnx (Python 참조 구현)                          ├─ db_postprocess / ctc_decode
                                                                  └─ thread pool / buffer pool
```

- Python 구현은 **참조 구현(oracle)**이다. C++ 구현은 parity 테스트(동일 입력 → 허용 오차 내 동일 출력)를 통과해야 채택한다.
- C++ 코어는 Python 없이도 쓸 수 있는 라이브러리로 설계한다 (SDK·온프레미스용). Python 바인딩은 얇게 유지한다.
- 런타임 정보(실제 선택된 EP, fallback 여부)는 C++에서도 `RuntimeInfo`와 같은 의미로 보고한다.

## 8. 2026-11-30 갱신: DocOCR v0.1 (ADR-0012)

`ocr-algorithms` 경계를 `src/document_intelligence/ocr/`로 만들었다.

```
pipeline/dococr.py  DocOCREngine ── license gate(AdapterRegistry) + SHA-256 검증 ── load
   ├─ adapters/ocr/ppocr_onnx.py   PPOCRDetector / PPOCRRecognizer (ORT 세션, 텐서 분석, 디코더 판별)
   │      └─ runtime/onnx_session.py (실제 EP 보고, strict CUDA, TF32 off, profiler)
   ├─ ocr/preprocess.py   리사이즈(÷32), 정규화, ImageTransform(원본↔모델 좌표)
   ├─ ocr/detection.py    DB 후처리 ── ocr/geometry.py (hull, min-area rect, unclip, IoU)
   ├─ ocr/crop.py         DLT homography, 회전 보정, 역사상
   ├─ ocr/ctc.py, charset.py   greedy / prefix beam / forward, 사전 검증
   └─ ocr/postprocess.py  NFC, 중복 억제, 읽기 순서 → OCRLine → UDR(Region type UNKNOWN, TextSpan)
adapters/ocr/tesseract_cli.py   Baseline B1 (CLI subprocess, TSV)
evaluation/ocr_data.py · ocr_bench.py · metrics/ocr.py · ocr_parity.py · ocr_profile.py · ocr_report.py
devtools/ocr_debug.py           디버그 이미지 01–08
benchmarks/third_party/paddleocr_ref/   공식 PaddleOCR (.venv-ref 전용)
```

의존 규칙: `ocr/`는 `schemas` 외의 프로젝트 계층과 추론 런타임을 import하지 않는다(`test_ocr_algorithms_are_model_and_runtime_independent`).


## 9. 장기 연구 모듈 배치 (계획만, 2026-11-30)

ROADMAP의 장기 트랙을 모듈 경계(§7)에 어떻게 놓을지 정리했다. **아직 구현하지 않았다.**

| 연구 트랙 | 위치 (예정) | 의존 | 비고 |
|---|---|---|---|
| DocOCR (Adaptive Crop/Resolution, Selective Retry, Script-aware) | `ocr/` 알고리즘 + `pipeline/dococr.py` 정책 | `ocr` ← `adapters/ocr` | 재시도 정책은 core verification의 retry 규칙(§3.4)과 연결한다 |
| DocRuntime (parity, native) | `native/` (C++), `evaluation/ocr_parity.py` | ONNX Runtime | Python 구현을 oracle로 둔다(§7.1) |
| DocSemantic (수·날짜 정규화, NER, 관계) | `core/semantic/` (순수 로직), 모델은 `adapters/` | `schemas` (UDR `SemanticField`, `Relationship`) | ML 런타임 import 금지 규칙 유지 |
| DocVerifier (grounding, 일관성, 보정) | `core/verification/` 확장 | `schemas` | 기존 Correction/Candidate 규칙 유지 |
| DocIndex (chunking, 검색 메타데이터) | `exporters/` 또는 별도 패키지 | `schemas` | 서비스·Web UI는 범위 밖이다 |
