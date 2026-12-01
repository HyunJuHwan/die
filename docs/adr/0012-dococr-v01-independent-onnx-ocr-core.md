# ADR-0012: DocOCR v0.1 — PP-OCRv5를 ONNX Runtime으로 직접 실행하는 OCR Core

- Status: Accepted (DocOCR v0.1)
- Date: 2026-11-30
- 관련: ADR-0002 (런타임), ADR-0007 (환경 분리), ADR-0008 (라이선스 게이트), ADR-0011 (모듈 경계)

## Context

- Phase 1 M4의 첫 항목은 PP-OCRv5 det + ko/en rec 통합이다(ROADMAP, R-OCR-1).
- 요구사항은 PaddleOCR API 래퍼가 아니라 독립적으로 실행되는 OCR Core다. 검출과 인식은 ONNX Runtime으로 따로 실행하고, 전처리·후처리·디코더는 직접 구현한다.
- Windows용 PaddlePaddle 휠(2026-11-30 확인): **PyPI** CPU 휠은 3.3.1이 최신이다. **Paddle 공식 인덱스**(`paddlepaddle.org.cn/packages/stable/<cu>/`)에는 GPU 3.3.1(cu118/cu126/cu129/cu130)과 3.4.0(cu129/cu130) cp312 win 휠이 있다. GPU 휠은 CUDA/cuDNN을 pip `nvidia-*` 패키지 의존성으로 가져오므로 시스템 CUDA Toolkit 없이 동작할 수 있다. 어느 경우든 Paddle 런타임은 product 경로에 두지 않는다(ADR-0002). 공식 구현체는 비교 기준(oracle)으로만 쓴다.

## Decision

1. **계층**
   - 모델 독립 알고리즘은 `document_intelligence/ocr/`에 둔다(ARCHITECTURE §7의 `ocr-algorithms`). numpy/cv2만 lazy import하고, 추론 런타임과 다른 프로젝트 계층은 import하지 않는다. 이 규칙은 테스트로 강제한다.
   - 모델 실행은 `adapters/ocr/`, 조립과 UDR 변환은 `pipeline/dococr.py`가 맡는다.
2. **인식 디코더를 가정하지 않는다.** `inspect_recognizer`가 다음을 모두 확인해야 CTC 디코더를 연결한다. 아니면 거부한다.
   - yml의 `PostProcess.name`
   - 출력 rank와 클래스 수
   - 프레임별 확률 합 = 1
3. **좌표는 float으로 유지한다.** 공식 구현의 정수화(pyclipper, int16)는 재현하지 않는다. parity 차이의 원인이 정수화라는 것을 측정으로 확인했다(TEXT_DETECTION §6.1).
4. **기본값은 공식 파이프라인을 따른다.** 검출 `min:64`(원본 해상도), DB 임계값(yml), 인식 배치 6 + 종횡비 정렬, greedy 디코딩. 성능 개선 설정(`max:1280`, 8 스레드)은 측정 결과로 제안만 하고 기본값은 바꾸지 않는다. 정확도 기준선을 공식과 같게 유지하기 위해서다.
5. **CUDA TF32는 끈다** (`use_tf32=0`). 측정 비용은 2–5%다. 대신 GPU와 CPU 결과가 일치한다(prob map 최대 차 0.35 → 1.3e-3, 박스 동일).
6. **라이선스 게이트와 해시 검증은 세션 생성 전에 한다.**
   - 어댑터 공통 로더 `_OnnxModel.load()`가 세션을 만들기 전에 프로필 게이트와 카드에 있는 모든 파일의 SHA-256 검증(`verify_model_files`)을 강제한다. 엔진, parity, profile, cold start, CLI가 모두 이 로더를 거친다(2026-12-01 리뷰 1차 수정).
   - 검증을 끄는 옵션은 `skip_artifact_verification` 하나다. 쓰면 결과 meta에 `"skipped"`로 남는다.
   - `DocOCREngine.load()`는 추가로 `AdapterRegistry(profile)`에 등록해 게이트 결정을 기록한다.
   - 기본 profile은 `benchmark`다. PP-OCR ONNX 카드는 결정 A1 전까지 `partial` 상태이므로 `product` profile은 막힌다. 테스트로 고정했다.
7. **공식 참조 구현은 격리한다.**
   - `.venv-ref` (Py3.12, paddlepaddle 3.3.1 CPU + paddleocr 3.7.0)와 `benchmarks/third_party/paddleocr_ref/`에 둔다. git과 product에는 포함하지 않는다. LGPL 전이 의존성 2개가 있다(LICENSE_INVENTORY §H.2).
   - oneDNN 경로는 이 버전에서 충돌하므로 끈다(4가지 조건에서 재현, OCR_BASELINE_REPORT §2.2). 그래서 공식 CPU의 지연 수치는 공식 CPU의 대표 성능이 아니다.
   - GPU 참조 환경은 `.venv-ref-gpu`다(paddlepaddle-gpu 3.3.1 cu126 + pip CUDA/cuDNN 런타임, 주인 승인 Item #11). 시스템 CUDA 없이 GPU 실행을 검증했다(OCR_BASELINE_REPORT §2.3).
   - 같은 조건 비교용으로 RapidOCR 3.10을 `.venv-rapid`에 두었다.
8. **UDR 스키마는 바꾸지 않는다.** 줄 단위 OCR 결과는 `RegionType.UNKNOWN` region(1줄 = 1 region)으로 표현한다. `text_line` 유형을 추가할지는 레이아웃 통합 때 따로 결정한다.

## Consequences

- C++ 이식(R-NAT-1)의 기준 구현과 테스트 벡터가 생겼다. parity 측정 도구(`docintel ocr parity`)를 재사용할 수 있다.
- 현재 기본값에서 CPU 지연은 det와 rec가 반반이다. 개선은 실험 목록(OCR_BASELINE_REPORT §8)으로 관리한다.
- `.gitignore`가 데이터셋 manifest를 무시하던 기존 버그를 이번에 고쳤다(`evaluation/datasets/*/manifest.json`만 추적).
