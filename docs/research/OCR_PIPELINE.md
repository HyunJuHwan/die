# R-005 OCR_PIPELINE: DocOCR v0.1 파이프라인 해부

- 트랙: R-OCR
- 상태: 완료 (v0.1)
- 관련 코드: `pipeline/dococr.py` (조립과 UDR 변환), `ocr/*` (알고리즘), `adapters/ocr/*` (모델 실행), `devtools/ocr_debug.py` (디버그 이미지), `cli/ocr.py`
- 관련 문서: TEXT_DETECTION.md (R-003), TEXT_RECOGNITION.md, CTC_DECODING.md (R-004), ONNX_RUNTIME.md (R-006), OCR_BASELINE_REPORT.md
- 작성일: 2026-11-30

## 1. 문제 정의

PaddleOCR API 없이, 검출 모델과 인식 모델을 **ONNX Runtime으로 각각 실행**한다. 그 사이의 전처리, 후처리, 디코딩은 모두 직접 구현한다. 목표는 독립 실행 가능한 OCR Core다. 이 Python 구현은 이후 C++ 런타임(R-NAT)과 비교할 기준 구현(oracle)이 된다.

## 2. 전체 흐름과 텐서

```
입력 파일 ─ guard(magic, 크기) ─ PDFium 렌더(200 DPI) / Pillow(EXIF, 폭탄 가드)
   │ PIL RGB → ensure_bgr_u8 → uint8 [H, W, 3] BGR                         (ocr/preprocess.py)
   ▼
[검출 전처리] det_target_size: H, W → 32의 배수 (min64 / max / resize_long), 축별 배율 sx, sy
   │ cv2.resize(linear) → normalize_to_chw: (x/255 − mean)/std (fused affine) → float32 [1,3,H',W']
   ▼
[검출 추론] ORT session det: x[1,3,H',W'] → fetch_name_0[1,1,H',W'] (sigmoid)    (adapters/ocr/ppocr_onnx.py)
   ▼
[검출 후처리] P>0.3 → findContours → minAreaRect → box score ≥ 0.6 → unclip(D=A·1.5/L)
   │ → minAreaRect → ImageTransform.to_original → quad (TL,TR,BR,BL) 원본 px    (ocr/detection.py, geometry.py)
   ▼ filter_degenerate (변 ≤ 3 px 제거)
[Crop] quad → DLT homography → warpPerspective(cubic) → H/W ≥ 1.5면 rot90      (ocr/crop.py)
   ▼
[인식 전처리] 종횡비 정렬 → 6개씩 배치 → 폭 = 48·max(6.67, max w/h) ≤ 3200
   │ resize(h=48, 비율 유지) → x/255·2−1 → 0 패딩 → float32 [B,3,48,Wb]
   ▼
[인식 추론] ORT session rec: [B,3,48,Wb] → [B, Wb/8, C] (softmax)
   ▼
[디코딩] greedy (기본) | prefix beam search → indices, 문자별 확률, 프레임 구간  (ocr/ctc.py, charset.py)
   ▼
[후처리] NFC + 공백 정리 → 중복 억제 (IoU/포함+부분문자열) → 행 그룹 읽기 순서     (ocr/postprocess.py)
   ▼
OCRLine[] (quad, text_raw, text, det_score, rec_score, char_scores, flags)
   ▼
UDR: Page.regions[] (type=UNKNOWN: 레이아웃 미분석, 1 region = 1 줄), TextSpan(raw / normalized),
     BoundingBox(정규화 [0,1] + polygon), Confidence(kind=model_raw), Provenance(model_id, revision),
     TraceStep(단계별 timings_ms, 실제 EP)                                        (pipeline/dococr.py)
```

## 3. 좌표계

| 공간 | 원점과 단위 | 변환 |
|---|---|---|
| 원본 페이지 이미지 | 좌상단, px | – |
| 검출 입력 | 좌상단, px, 축별 배율 | `ImageTransform.to_model / to_original` (정확한 역함수, 테스트됨) |
| 확률 맵 | 검출 입력과 같다(DB 출력 stride 1) | `map_size_to_original` (stride가 다른 모델 대비) |
| crop | crop 좌상단 | `TextCrop.crop_to_page` = rot90 역변환 → `M⁻¹` |
| UDR | 표시 페이지 기준 정규화 [0,1] (ADR-0004) | `BoundingBox.from_absolute(…, W, H)` + polygon |

좌표 정확성 테스트:

- `test_transform_roundtrip_is_identity`: 1e-9 이내
- `test_transform_matches_pixel_content_after_resize`: 비등방 리사이즈 뒤 실제 픽셀 내용 기준, 1 px 이내
- `test_db_recovers_kernels_and_restores_original_coordinates`: 축 정렬 kernel이면 1e-6 px 이내
- `test_crop_rectifies_rotated_text_and_maps_back`
- `test_tall_crop_is_rotated_and_maps_back`

## 4. 모듈 경계 (ARCHITECTURE §7 `ocr-algorithms`)

| 패키지 | 의존 가능 | 강제 |
|---|---|---|
| `ocr/` | numpy, cv2 (함수 안 lazy import), `schemas` | `test_ocr_algorithms_are_model_and_runtime_independent`: 추론 런타임 import 금지, 다른 프로젝트 계층 import 금지 |
| `adapters/ocr/` | `ocr`, `core` (model_registry), `runtime` | ML 런타임은 lazy import (기존 규칙) |
| `pipeline/dococr.py` | adapters, ocr, core | 라이선스 게이트(`AdapterRegistry`)와 가중치 SHA-256 검증을 통과해야 세션을 만든다 |
| `benchmarks/third_party/paddleocr_ref/` | `.venv-ref` 전용 | product 패키지에서 import 금지(기존 규칙) |

## 5. 실행 방법

```powershell
.venv-ml\Scripts\python scripts\fetch_models.py ppocr.v5.mobile_det ppocr.v5.korean_mobile_rec ppocr.v5.en_mobile_rec
.venv-ml\Scripts\docintel ocr run page.png --device cuda --format text
.venv-ml\Scripts\docintel ocr run doc.pdf --format udr > doc.udr.json
.venv-ml\Scripts\docintel ocr run page.png --debug-dir out\dbg          # 01~08 디버그 이미지
.venv-ml\Scripts\docintel ocr inspect-models                           # 텐서·사전 분석
```

디버그 이미지(`devtools/ocr_debug.py`):

| 파일 | 내용 |
|---|---|
| `01_input` | 원본 |
| `02_det_input` | 리사이즈된 검출 입력 (역정규화) |
| `03_prob_map`, `03b_prob_overlay` | 확률 맵 |
| `04_binary_kernels` | 이진 맵과 unclip 전 kernel 사각형 |
| `05_polygons` | 최종 quad와 점수 |
| `06_crops` | 인식기에 들어간 crop + 결과 + confidence |
| `07_recognition` | confidence 색상 |
| `08_gt_compare` | GT 대조, 오류 목록 |
| `result.json` | 결과 데이터 |

## 6. 선택 이유와 대안

| 결정 | 이유 | 대안 |
|---|---|---|
| 검출 해상도 기본값 `min:64` (원본 해상도 유지) | 공식 파이프라인 기본값이다. parity와 정확도 기준을 맞추기 위해서다 | `max:960`: 빠르지만 작은 글자에서 recall이 떨어진다(E5 실측) |
| 인식 배치 6, 종횡비 정렬 | 공식 기본값. 패딩을 줄인다 | 배치 크기에 따른 시간은 E6 |
| greedy 기본 | 공식과 같다. beam은 KDoc 엄격 +4.1pt를 주지만 Python 구현이라 페이지당 +0.2–0.8 s가 든다(BASELINE §5.3) | beam (옵션 `--decoder beam`) |
| 레이아웃 없는 행 그룹 정렬 | 레이아웃 모델 통합 전 단계다 | XY-cut, 레이아웃 모델(M4 후속) |
| UDR region type `UNKNOWN` | 줄 단위 region 유형이 스키마에 없다. 스키마는 바꾸지 않았다 | UDR에 `text_line` 추가 (스키마 변경이므로 별도 결정 필요) |

## 7. 성능과 정확도에 영향을 주는 요소

ONNX_RUNTIME.md와 BASELINE에서 실측했다.

- 정확도: 검출 입력 해상도, `box_thresh`/`unclip_ratio`, 사전 커버리지(`○` 등 미포함), 띄어쓰기, 줄 방향(180°), GT 단위 차이(DocLayNet 셀 vs 줄).
- 성능: 검출 입력 크기(픽셀 수에 비례), CPU 스레드 수, 인식 배치 구성, TF32, CPU↔GPU 복사, 첫 실행(cuDNN 알고리즘 탐색).

## 8. 한계와 개선 방향

- 레이아웃과 읽기 순서: 다단 문서에서는 행 그룹 정렬이 단을 섞는다. Layout 어댑터(M4)를 붙인 뒤 해결한다.
- 줄 방향 분류기가 없다.
- 단일 페이지 동기 실행이다. 페이지 간 파이프라이닝(검출 n+1과 인식 n을 겹치기)은 R-NAT-3 과제다.
