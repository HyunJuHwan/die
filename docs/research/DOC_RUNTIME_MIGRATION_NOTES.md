# DOC_RUNTIME_MIGRATION_NOTES: DocRuntime v0.1(C++) 이식 계획 — DocOCR v0.2 기준

- 상태: 계획(Next Milestone). 요구서 §27 "DOC_RUNTIME_MIGRATION_NOTES", §32 Next Milestone
- 이번 Milestone에서 C++ 전체 전환은 시작하지 않는다. 이 문서는 이식 범위·기준·요구사항을 정한다.
- 기준 구현(Python Reference): 고정 커밋 `02fd392`(DocOCR 0.2.0rc1, `docs/DOCOCR_V02_FREEZE.md`)
- 작성일: 2026-12-03

## 1. 이식 대상 알고리즘과 Python Reference

| # | 단계 | Python Reference (모듈 · 함수) | 입력 → 출력 | 비고 |
|---|---|---|---|---|
| 1 | 검출 전처리 | `ocr/preprocess.py` `resize_for_detection`, `normalize_to_chw`(fused) | u8 H×W×3 BGR → f32 [1, 3, H', W'] (32 배수, `min:64`, 최대 4000) | cv2 INTER_LINEAR. fused 정규화(uint8 transpose → float 1회 → in-place) |
| 2 | 검출 추론 | `adapters/ocr/ppocr_onnx.py` `PPOCRDetector.infer` | → f32 [1, 1, H', W'] sigmoid 맵 | ORT C++ API, CUDA EP(TF32 끔) / CPU EP |
| 3 | DB 후처리 | `ocr/detection.py` `binarize`, `find_text_contours`, `box_score_fast`, `db_postprocess`; `ocr/geometry.py` `min_area_rect`, `offset_convex_polygon`, `unclip_distance`, `order_quad` | 맵 → quads [K, 4, 2] f32(페이지 좌표, **float 유지**) | `geometry.py`는 OpenCV·pyclipper 없이 직접 구현했다(볼록 오프셋 = 둥근 결합 offset의 최소 사각형). findContours만 OpenCV |
| 4 | crop | `ocr/crop.py` `homography_from_quad`(DLT, float64), `crop_quad` | quad → u8 h×w×3 | warpPerspective INTER_CUBIC, BORDER_REPLICATE, 세로 1.5 이상이면 90° 회전 |
| 5 | 인식 전처리 | `ocr/preprocess.py` `rec_batch_width`, `resize_norm_rec` | crops → f32 [N, 3, 48, W_b] | 종횡비 안정 정렬, 배치 6, 오른쪽 0 패딩, 최대 폭 3200 |
| 6 | 인식 추론 | `PPOCRRecognizer.infer` | → f32 [N, W_b/8, 11947] softmax | 로드 시 출력이 확률 분포인지 검증(합 1) |
| 7 | CTC 디코딩 | `ocr/ctc.py` `greedy_decode`, `biased_greedy_line`(정식 정의), `_path_hypothesis` | → 인덱스·문자 확률·프레임 구간 | 공백 bias β_ko 2.0(한글 줄만). 한글 판정은 `charset.contains_hangul`(음절 + 자모 범위) |
| 8 | 후처리 | `ocr/postprocess.py` `normalize_text`(NFC + 공백), `suppress_duplicates`(IoU 0.5 / 포함 0.9), `sort_reading_order` | → 줄 목록 | 원시 텍스트(`text_raw`, `text_greedy`)와 정규화 텍스트를 분리 보존 |
| 9 | UDR 변환 | `pipeline/dococr.py` `page_to_regions`, `build_document`, `parse_file` | → UDR Document | confidence `model_raw`, UNCERTAIN 상태 규칙 |

이식하지 않는 것(Python 유지):
- 평가 하네스
- 실험 경로(crop 정책, 2단계 검출, beam/selective, 출력 축소, 정밀도 변형, retry)
- calibration

beam은 Optional이라 2단계로 미룬다.

## 2. Golden Tensor와 Golden Output

| 자산 | 위치 | 내용 |
|---|---|---|
| Golden Artifact (EXP-003-A) | `evaluation/reports/raw/golden/v02-exp003a/page0–8.npz` + SHA-256 manifest(git 제외, 로컬 백업) | 9페이지(데이터셋당 3): det 입력, 확률 맵, 우리·공식 박스, crop, 배치 1 rec 입력, 프레임 top-5(인덱스+값), greedy 텍스트, 입력 이미지 해시 |
| Golden Output (end-to-end) | v0.2-B Baseline·Stage E run의 `pages.jsonl` | legacy 112페이지 줄 텍스트·quad. CPU·CUDA 각각 |
| 디코딩 Golden | `tests/unit/test_stage_b_review_fixes.py` `spec_biased_greedy` + 무작위·동률 행렬 | 공백 bias 정식 정의 테스트 벡터(C++ 단위 테스트로 그대로 이식) |
| 검증 명령 | `docintel ocr crop-parity --verify` | 단계별 최대 오차 재계산 |

- **할 일**: Golden Artifact를 v0.2 기본값(공백 bias 포함)으로 다시 만든다. 지금 파일은 greedy(v0.1 디코딩) 기준이다.
- C++ 테스트가 읽을 수 있게 npz 대신 raw binary + JSON 메타데이터 형식으로 내보낸다.

## 3. Numerical Parity 요구사항

`OCR_NUMERICAL_PARITY.md` §4의 허용 오차를 따른다.

- 좌표는 float를 유지하고 정수화를 금지한다.
- DLT는 float64로 계산한다.
- 공백 bias 레이블은 정식 정의와 비트 단위로 같아야 한다(정규화 전 가중치의 float64 비교, 동률은 낮은 인덱스).
- 문자 확률은 `float32(p·w / Z)`, `Z = Σ_c p_c(float64 누적) + p_s(e^β−1)`로 계산한다. 누적 순서 차이는 1e-7 이내면 허용한다.
- 최종 판정: Golden 461줄 텍스트 100%, legacy 112페이지 텍스트 100%가 같아야 한다(같은 장치·같은 배치 구성).

## 4. 메모리 소유권 (제안)

| 객체 | 소유 | 수명 |
|---|---|---|
| 입력 페이지 이미지 | 호출자(SDK 사용자) → `ImageView`(비소유 view) | 호출 동안 |
| det 입력 텐서 | `DetSession`이 재사용 버퍼로 소유(최대 크기로 자라고 줄지 않음) | 세션 |
| 확률 맵 | ORT 출력 `Ort::Value`(세션 할당자) | 페이지 처리 동안 |
| quads / crops | 페이지 결과 구조체(소유, move) | 페이지 |
| rec 배치 버퍼 | `RecSession` 재사용 버퍼 | 세션 |
| rec 출력 | ORT 출력(배치 단위). 디코딩 후 즉시 해제 | 배치 |
| 결과 줄 | `PageResult`(소유, UTF-8 문자열) | 호출자에게 반환 |

- ORT arena는 세션 단위로 둔다. 2의 거듭제곱 확장은 초기 단계 메모리를 30–39% 부풀린다(EXP-007 A2). peak는 바꾸지 않으므로 기본값을 유지한다.
- C++에서 arena를 공유할지는 측정 후 정한다.

## 5. 스레딩 요구사항

- **세션 스레드**: ORT intra-op은 설정값으로 둔다. 하이브리드 CPU에서는 기본값(물리 코어 전부)이 느리다(EXP-007 B). SDK 옵션으로 노출하고 기본은 ORT 기본값을 유지한다.
- **페이지 파이프라이닝**: CPU 전후처리(DB 후처리·crop·디코딩·후처리)와 GPU 추론을 페이지 단위로 겹친다. 큐 2단으로 시작한다.
- **재진입성**: `DetSession`·`RecSession`은 스레드당 하나 또는 mutex로 보호한다. 사전·설정은 불변 공유다.
- **결정성**: 배치 구성이 텍스트를 바꿀 수 있다(1–2%). 그래서 병렬화해도 배치 구성 규칙(정렬·배치 6)은 바꾸지 않는다.

## 6. 런타임 병목 (측정 기준, v0.2-B)

| 경로 | 비중이 큰 단계 | 수치 |
|---|---|---|
| CUDA | rec_infer(Conv) | 페이지 시간의 약 60%. FP16은 이 GPU에서 오히려 느림(EXP-008) |
| CUDA | Python 후처리(DB 박스 루프 + 디코딩 + 후처리) | 약 16% + 공백 bias 디코딩 KDoc +48 ms/page → **C++ 이식의 1차 이득 대상** |
| CPU | det_infer / rec_infer | 각 약 45%. 스레드 12에서 −20% |
| CPU | 공백 bias 디코딩 | KDoc +98 ms/page(float64 행 합이 ORT 스레드와 경합한다는 추정) → C++ SIMD 행 합으로 줄일 대상 |

## 7. C++ SDK 설계 후보

- 공개 API 최소안:
  - `Engine::create(Config)`
  - `Engine::ocr(ImageView) → PageResult`
  - `Engine::describe() → JSON`(baseline 메타데이터·`config_sha256` 호환)
- 설정 구조체: `DocOCRConfig`의 기본 필드(실험 필드 제외)와 JSON 직렬화 호환.
- 결과 구조체: 줄(quad, text_raw, text, text_greedy, det_score, char_scores, flags, corrections) — Python `OCRLine`과 1:1.
- 의존성: ONNX Runtime C++ API, OpenCV(core/imgproc: resize, warpPerspective, findContours), ICU 또는 utf8proc(NFC). 각각 라이선스를 검토해야 한다(LICENSE_POLICY).
- 바인딩: pybind11로 Python Reference와 같은 테스트를 C++ 엔진에 돌린다(parity 테스트 재사용).

## 8. 이식 순서 제안

1. 디코딩(7)과 후처리(8): 순수 알고리즘이고 Golden 테스트 벡터가 이미 있다.
2. DB 후처리(3)와 geometry: 의존성 없이 구현된 Python이 있다.
3. crop(4), 전처리(1, 5)
4. ORT 세션(2, 6)과 파이프라인 결합, legacy 112페이지 parity
5. 스레딩·파이프라이닝, 지연 비교(같은 세션 짝 비교, 교차 반복)
