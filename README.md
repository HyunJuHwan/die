# DIE — Document Intelligence Engine

한국어·영어를 먼저 지원하는 다국어 문서 이해 엔진(Document Intelligence Engine)을 직접 만드는 개인 장기 R&D 프로젝트다.
PDF·이미지 문서를 읽어 텍스트, 레이아웃, 표 같은 구조를 하나의 표준 표현(UDR)으로 바꾸고, 그 결과를 같은 기준으로 측정한다.

> **현재 상태: Phase 1, Milestone 1–3 완료** (`docs/CHECKPOINT_PHASE1_M3.md`)
> - 지금 동작하는 것: 보안 가드가 있는 PDF·이미지 입력, PDF 텍스트를 그대로 쓰는 Native Fast Path와 Page Analyzer, UDR 0.2.0,
>   License Gate v2와 Capability Registry, 언어 라우팅, 벤치마크 harness(합성 smoke 데이터셋), Regression Gate, GPU runtime doctor.
> - 아직 붙이지 않은 것: OCR·레이아웃·VLM Adapter(Milestone 4–5). 스캔 페이지는 `vision_pending`으로 표시하고 내용을 추측하지 않는다.

## 목적과 배경

이 프로젝트는 개인 장기 R&D 프로젝트이고, 네 가지 목표를 함께 가진다 (ADR-0011).

1. OCR·AI 코어 엔지니어링 역량을 기른다.
2. Document AI 알고리즘과 모델을 직접 연구·개발한다.
3. 오픈소스를 만들고 기존 생태계에 기여한다.
4. 나중에 상용화(SDK, API, 온프레미스)할 수 있는 여지를 남긴다.

그래서 특정 OCR 도구나 LLM API 하나를 감싸는 래퍼가 아니라 **코어 엔진 + SDK**를 목표로 한다. 외부 모델은 Adapter로 연결하고, 모든 결과는 UDR로 변환해 같은 harness에서 비교한다.
허용적(permissive) 라이선스의 구성요소만 사용한다. AGPL·GPL·SSPL·비상업(NC)·연구 전용은 제품 코드에 넣지 않는다 (`docs/LICENSE_POLICY.md`).

연구 우선순위는 OCR 알고리즘 → CV 모델 → 학습 → 추론 최적화 → C++ 코어 → 문서 구조 → 평가 → SDK 순이다. 웹 UI나 서비스 개발은 범위에 없다.

## 주요 구성

| 구성 | 내용 |
|---|---|
| UDR (Universal Document Representation) | 페이지·영역·텍스트·표·좌표·신뢰도·검증 상태를 담는 문서 표현 스키마. 확인할 수 없는 값은 `uncertain`으로 남긴다 |
| 입력과 Page Analyzer | 파일 크기·시그니처·해시 가드, PDFium 기반 PDF 렌더링과 텍스트 추출, 이미지 loader, 페이지별 처리 경로 결정(native / layout / hybrid / vision) |
| 라우팅 | 언어 라우터(스크립트·힌트 → 모델 후보)와 모델 라우터(영역 유형 → 처리 경로) |
| License Gate · Capability Registry | `configs/models/*.toml`의 모델 정보와 라이선스를 코드에서 검사해, 허용되지 않은 모델은 제품 경로에 등록되지 않게 한다 |
| Verification | 숫자·표 검증, 근거(grounding) 기반 판정 |
| Exporters | UDR → Markdown 등 |
| Evaluation Harness | 합성 문서 생성기, 데이터셋 manifest, CER/WER(음절·자모), mAP, TEDS, reading order 지표, 자원 측정, 리포트, Regression Gate |
| Runtime | ONNX Runtime 세션(실제 선택된 Execution Provider 보고), 프로세스 격리와 timeout, GPU doctor |

## 디렉터리 구조

```
src/document_intelligence/
  schemas/      UDR, 스냅샷, 호환성 검사
  core/         순수 로직: ingest guard, page analyzer, language, routing, verification, model registry, interfaces
  adapters/     외부 라이브러리 → UDR 변환 (현재 native/pdfium_reader, native/image_reader)
  runtime/      ONNX 세션, doctor, 프로세스 격리 (ML 런타임은 함수 안에서만 lazy import)
  pipeline/     구성요소 조립 (native 경로)
  evaluation/   GT, 데이터셋, 합성 생성기, 지표, harness, 리포트
  exporters/    출력 변환
  cli/          docintel CLI
  devtools/     라이선스 감사
configs/models/ 모델별 메타데이터·라이선스 (Capability Registry 입력)
evaluation/     데이터셋 manifest와 벤치마크 리포트 (데이터 자체는 git에서 제외)
scripts/        자산 받기, wheel 격리 검사, 라이선스 감사
tests/unit/     단위 테스트 (아키텍처 의존 규칙 검사 포함)
licenses/       서드파티 라이선스 관련 파일
docs/           설계·연구·정책 문서, docs/adr/ 결정 기록, docs/research/ 연구 노트
```

`core`와 `schemas`는 Adapter나 ML 런타임(torch, onnxruntime, cv2 등)을 import하지 않는다. 이 규칙은 `tests/unit/test_architecture_rules.py`가 자동으로 검사한다.

## 설치와 실행

개발 환경은 Windows 11 + Python 3.13 + [uv](https://docs.astral.sh/uv/)다 (지원 범위는 Python ≥3.11).

```powershell
python -m pip install --user uv                                  # 한 번만
$env:Path = "$env:APPDATA\Python\Python313\Scripts;$env:Path"   # uv를 PATH에 (Windows)
uv sync                                                          # .venv 생성 (core + dev 도구)
```

CLI (`docintel`):

```powershell
uv run docintel version
uv run docintel schema --out udr.schema.json          # UDR JSON Schema
uv run docintel inspect some.pdf                      # 크기·시그니처·sha256 가드 + 페이지 분석
uv run docintel parse some.pdf --format markdown --languages ko,en   # 현재는 native fast path만
uv run docintel eval-text --ref ref.txt --hyp hyp.txt # CER/WER
uv run docintel models list
uv run docintel license audit
```

ML·GPU 환경(`.venv-ml`, Python 3.12)과 벤치마크 실행은 `docs/DEVELOPMENT.md` §5를 따른다 (ADR-0007).

## 테스트와 검사

```powershell
uv run pytest                              # 단위 테스트 (gpu·model·network·slow 마커는 기본 제외)
uv run ruff check .                        # 린트
uv run mypy                                # strict 타입 검사
uv run python scripts/check_wheel.py       # 제품 wheel 격리 검사
```

## 로드맵

| 단계 | 내용 | 상태 |
|---|---|---|
| Phase 0 | 조사, 라이선스 정책, UDR 스키마, 코어 골격 | ✅ |
| Phase 1 M1 | Foundation Correction (환경 분리, License Gate v2, Capability Registry) | ✅ |
| Phase 1 M2 | Document Input (PDF/이미지 loader, Page Analyzer, Native Fast Path) | ✅ |
| Phase 1 M3 | Benchmark Infrastructure (합성 생성기, 지표, harness, Regression Gate) | ✅ |
| Phase 1 M4 | Fast OCR & Layout (PP-OCRv5 ONNX → Docling heron → PP-DocLayoutV3) | 다음 |
| Phase 1 M5–M6 | Local VLM (PaddleOCR-VL), Minimal E2E | 예정 |
| Phase 2 | Intelligence Core: 라우터 튜닝, reading order, 표 정규화, 검증·재시도, confidence calibration | 예정 |
| Phase 3–5 | 학습, 최적화, 제품화 | 예정 |

Phase와 함께 두 연구 트랙을 병행한다.

- **R-OCR (OCR Core Research)**: PP-OCR 전·후처리 직접 구현(DB 후처리, CTC 디코딩) → DBNet·CRNN·SVTR 재현과 ablation → 한국어 인식 개선 → 파인튜닝 → 자체 DocOCR 모델.
- **R-NAT (Native Runtime Research)**: C++ 추론 코어(ONNX Runtime C++, OpenCV) → pybind11 바인딩 → 성능 연구 → 빌드·배포. C++ 툴체인 설치는 아직 하지 않았다.

자세한 작업 분해는 `docs/ROADMAP.md`에 있다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/PRD.md](docs/PRD.md) | 요구사항과 범위 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 계층, 모듈 경계, 라우터 |
| [docs/UDR_SCHEMA.md](docs/UDR_SCHEMA.md) | UDR 스키마 |
| [docs/RESEARCH.md](docs/RESEARCH.md) | 조사 결과 (2026-11-27) |
| [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md) | 후보 모델, 라이선스, 판정 |
| [docs/LICENSE_POLICY.md](docs/LICENSE_POLICY.md) | 라이선스 규칙 |
| [docs/LICENSE_INVENTORY.md](docs/LICENSE_INVENTORY.md) | 의존성·모델·데이터셋별 라이선스 상태 |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | 평가 harness, 지표, 데이터셋, Regression Gate |
| [docs/SECURITY.md](docs/SECURITY.md) | 신뢰할 수 없는 문서 입력에 대한 위협 모델 |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 개발 환경, 도구, 규칙, 커밋 규칙 |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Phase와 작업 분해, 연구 트랙 |
| [docs/DOWNLOAD_LEDGER.md](docs/DOWNLOAD_LEDGER.md) | 다운로드 예산 기록 |
| [docs/research/](docs/research/) | 연구 노트 (템플릿과 목록) |
| [docs/adr/](docs/adr/) | 아키텍처 결정 기록 (ADR) |

## 라이선스

**미정.** 프로젝트 라이선스와 공개 범위는 아직 정하지 않았다 (ADR-0011). 정해지기 전까지는 어떤 권리도 부여하지 않는다.
서드파티 구성요소의 라이선스는 [docs/LICENSE_INVENTORY.md](docs/LICENSE_INVENTORY.md)에서 관리한다.
