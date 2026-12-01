# R-003 TEXT_DETECTION: DB 텍스트 검출 — 확률 맵에서 폴리곤까지

- 트랙: R-OCR
- 상태: 완료 (v0.1)
- 관련 코드: `src/document_intelligence/ocr/detection.py`, `ocr/geometry.py`, `ocr/preprocess.py`, `adapters/ocr/ppocr_onnx.py::PPOCRDetector`
- 관련 테스트: `tests/unit/test_ocr_geometry.py`, `tests/unit/test_ocr_detection_crop.py`, `tests/unit/test_ocr_preprocess.py`
- 관련 run: OCR_BASELINE_REPORT.md (det P/R/Hmean), `ocr parity`, `ocr profile` E5
- 작성일: 2026-11-30

## 1. 문제 정의

페이지 이미지에서 텍스트 줄의 위치를 **원본 이미지 좌표의 사각형(quad)** 으로 찾아야 한다. 인식기는 이 quad로 잘라 낸 줄 이미지만 보기 때문에, 검출 오류는 그대로 E2E 오류가 된다. 줄을 놓치면 텍스트가 빠지고, 줄이 쪼개지면 순서가 깨지고, 경계가 잘리면 글자가 깎인다.

## 2. 동작 원리

### 2.1 DBNet (Liao et al., AAAI 2020 "Real-time Scene Text Detection with Differentiable Binarization")

- 네트워크는 줄 전체가 아니라 **줄의 축소된 중심부(kernel)** 를 예측한다.
- 학습 라벨 kernel은 GT 폴리곤을 Vatti clipping으로 `D = A(1−r²)/L`만큼 안쪽으로 줄여 만든다. A는 면적, L은 둘레, r = 0.4다.
- 인접한 줄이 붙어 보여도 kernel 사이에는 간격이 남는다. 그래서 줄이 분리된다.
- 학습 중에는 threshold map과 "differentiable binarization" `1/(1+e^{-k(P−T)})`를 함께 학습한다. 추론에서는 확률 맵 P와 고정 임계값만 쓴다.

**실측: export된 그래프에는 확률 분기만 있다** (`onnx` 그래프 끝 13개 노드):

```
FPN 출력(1/4) → Conv → BN → ReLU → ConvTranspose(×2) → BN → ReLU → ConvTranspose(×2) → Sigmoid → fetch_name_0
```

그래서 출력 맵은 **입력과 같은 해상도**다.

- 백본: HardSigmoid ×34, GlobalAveragePool ×10 (SE 블록). PP-LCNet/MobileNetV3 계열 경량 구조다.
- 넥: Resize ×6 (FPN 업샘플링).
- 파라미터: 1,171,745개 (initializer 합계, `onnx` 실측).

### 2.2 입출력 텐서 (실측, `docintel ocr inspect-models`)

| 텐서 | shape | dtype | 의미 |
|---|---|---|---|
| 입력 `x` | `[N, 3, H, W]`, H와 W는 32의 배수 | float32 | BGR, `(x/255 − mean)/std`, mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225) |
| 출력 `fetch_name_0` | `[N, 1, H, W]` | float32 | sigmoid 확률 (kernel일 확률) |

**ImageNet RGB 통계를 BGR 순서 채널에 그대로 적용한다.** 이것은 학습 설정에서 온 특성이다(`inference.yml`에서 `DecodeImage img_mode: BGR` 다음에 `NormalizeImage`). 바꾸면 입력 분포가 달라지므로 그대로 재현한다.

### 2.3 크기 조정 (`det_target_size`)

| `limit_type` | 비율 |
|---|---|
| `min` (PaddleX OCR 파이프라인 기본, limit 64) | 짧은 변이 64보다 작을 때만 확대한다. 그 외에는 **원본 해상도** 그대로 |
| `max` | 긴 변이 limit을 넘으면 축소한다 |
| `resize_long` | 긴 변을 limit에 정확히 맞춘다 (yml export 값 960) |

- 그다음 긴 변을 `max_side_limit = 4000` 이하로 제한한다.
- **각 변을 따로** `round(x/32)·32`(최소 32)로 맞춘다. 그래서 x와 y의 배율이 다를 수 있다(비등방). Python `round`는 banker's rounding이다. 예: 400/32 = 12.5 → 12 → 384. 테스트로 고정했다.
- 좌표 변환은 `ImageTransform(scale_x, scale_y, offset)`이 맡는다. `to_model`과 `to_original`은 서로 정확한 역함수이고, 출력 맵 크기가 입력과 다를 때(stride)를 위해 `map_size_to_original`도 둔다.

### 2.4 후처리 (`db_postprocess`)

```
P (H×W)
 │ 1. B = P > thresh (0.3)                     [선택: 2×2 dilation]
 │ 2. contours = findContours(B, RETR_LIST, CHAIN_APPROX_SIMPLE)   (Suzuki–Abe 경계 추적)
 │    상위 max_candidates(1000)개만 사용
 │ 3. R = minAreaRect(contour); 짧은 변 < min_size(3)이면 버림
 │ 4. s = mean(P | R 내부)                     (fast score: 4점 사각형으로 채움)
 │    s < box_thresh(0.6)이면 버림
 │ 5. D = area(R)·unclip_ratio(1.5)/perimeter(R);  R' = offset(R, +D)
 │ 6. R'' = minAreaRect(R'); 짧은 변 < min_size+2이면 버림
 ▼ 7. quad = order_quad( (R'' − offset)/scale ), [0,W]×[0,H]로 clip
```

직접 구현한 기하 알고리즘(`ocr/geometry.py`):

| 기능 | 알고리즘 | 복잡도 |
|---|---|---|
| convex hull | Andrew monotone chain (1979) | O(n log n) |
| 최소 면적 사각형 | 회전 캘리퍼스. 최적 사각형의 한 변은 hull의 한 변과 같은 직선 위에 있다(Freeman & Shapira 1975). hull의 각 변 방향 u와 법선 v로 투영해 폭×높이를 구하고 최솟값을 고른다 | O(h) (h개 방향을 벡터화) |
| unclip (볼록 다각형 offset) | 각 변 직선 `n·x = c`를 `c + D`로 평행 이동하고, 인접한 두 직선의 교점을 새 꼭짓점으로 삼는다 (miter join) | O(n) |
| 점 순서 | 중심 기준 각도로 정렬(화면 시계방향)하고, "위 변"이 가장 수평에 가깝고 오른쪽을 향하는 회전을 고른다 | O(1) |
| 볼록 다각형 IoU | Sutherland–Hodgman clipping + shoelace 면적 | O(nm) |

**miter offset이 공식 구현과 같은 결과를 내는 이유.**

- 공식 구현은 pyclipper `JT_ROUND`로 offset한다. 이것은 원판과의 Minkowski 합이다(모서리가 둥글다).
- 그 결과에 다시 minAreaRect를 씌운다. **입력이 직사각형이면** round offset의 최소 면적 사각형은 각 변을 D씩 넓힌 직사각형이고, 이것은 miter offset 결과와 같다.
- 테스트 `test_offset_equals_min_rect_of_round_join_for_rectangles`가 원판을 720각형으로 근사해 확인한다(상대오차 1e-4).
- DB의 unclip 입력은 항상 minAreaRect 결과(직사각형)이므로, quad 모드에서는 pyclipper가 필요 없다.

OpenCV는 경계 추적(`findContours`)과 다각형 래스터화(`fillPoly`, score 계산)에만 쓴다.

## 3. 기존 기술과 문제점

| 방법 | 특징 | 한계 |
|---|---|---|
| EAST (Zhou 2017) | 픽셀마다 회전 박스를 회귀 | 긴 줄에 약하다 |
| CRAFT (Baek 2019) | 문자 영역과 연결 영역 heatmap | 후처리가 복잡하다. 가중치 라이선스 확인이 필요하다 |
| PSENet (Wang 2019) | 여러 단계 kernel을 점진적으로 확장 | 느리다 |
| **DBNet / DBNet++** | kernel 맵 하나 + 간단한 후처리 | 휘어진 텍스트는 quad로 표현할 수 없다(poly 모드 필요). 공백이 넓은 줄은 쪼개진다 |

## 4. 검토한 대안과 선택 이유

| 대안 | 장점 | 단점 | 라이선스 | 결정 |
|---|---|---|---|---|
| pyclipper offset + cv2.minAreaRect (공식 방식) | 공식과 비트 단위로 같아질 가능성 | 정수 좌표 절삭. 의존성 추가 | MIT / Apache-2.0 | parity oracle로만 사용 (`.venv-ref`) |
| **직접 구현한 hull + calipers + miter offset** | 연속 좌표, 의존성 없음, C++ 이식 기준 | 공식과 1–2 px 차이(§6.1) | – | **채택** |
| 직접 구현한 contour tracing (Suzuki–Abe) | 완전한 자체 구현 | 구현 비용 대비 얻는 학습 효과가 작다. Python으로는 느리다 | – | 보류. R-NAT C++에서 재검토 |

## 5. 구현

- `DBParams`: 기본값은 `inference.yml`의 `PostProcess`에서 읽는다(thresh 0.3, box_thresh 0.6, unclip_ratio 1.5, max_candidates 1000).
- `DBStats`: contour 수, 단계별 탈락 수, 단계별 시간(binarize, contours, boxes).
- `filter_degenerate`: 원본 좌표에서 폭이나 높이가 3 px 이하인 quad를 버린다. 공식 `filter_tag_det_res`와 같은 규칙이다.
- **좌표는 float으로 유지한다.** 공식 구현은 출력 좌표를 `round().astype(int16)`으로 정수화한다.
- 외부 코드: 복사하지 않았다. PaddleX `DBPostProcess`와 `DetResizeForTest`(Apache-2.0)는 동작 사양을 확인하려고 읽었다. 참고한 사양: 크기 규칙, fast score 정의, unclip 거리 공식, `filter_tag_det_res` 규칙.

## 6. 실험

### 6.1 공식 구현과 parity (같은 배열 입력, `docintel ocr parity`, 9페이지: smoke 3 / DocLayNet 3 / KDoc 3)

| 비교 | 결과 (실측) |
|---|---|
| 검출 전처리 텐서 (우리 vs `DetResizeForTest`+`NormalizeImage`) | shape 9/9 일치. 최대 절대차: 초기 run 4.8e-7, 최종 run(in-place 정규화 구현) 0.0 |
| 같은 확률 맵에서 DB 후처리: 박스 수 | 9/9 페이지 일치 (12–98개) |
| 같은 확률 맵에서 DB 후처리: 페이지별 평균 IoU | 0.931–0.973 |
| 같은 확률 맵에서 DB 후처리: 꼭짓점 차이 | 중앙값 0.57–1.13 px, 최대 2.73 px (최종 run `ocr_parity.json`) |
| 가설 검증: 공식의 정수화(kernel을 int로 절삭한 뒤 offset, 출력 반올림)를 흉내 내서 재비교 | 평균 IoU 0.986–1.000. 1페이지는 완전히 일치 |

해석: 남은 차이의 대부분은 pyclipper의 정수 좌표 처리와 최종 반올림에서 온다(가설을 측정으로 확인함). 흉내 낸 뒤에도 남는 작은 차이는 원판을 64각형으로 근사한 것과 cv2 float32 정밀도 차이로 추정한다. 이 부분은 **미검증**이다. 우리 구현은 정수화를 하지 않으므로 더 연속적인 좌표를 낸다.

### 6.2 런타임과 네트워크 출력 (같은 입력 텐서)

| 비교 | prob map 최대 / 평균 절대차 | 최종 박스 |
|---|---|---|
| Paddle Inference CPU vs ORT CPU (같은 가중치, 같은 텐서) | 2.3e-4–6.3e-4 / ~2e-7 | 9/9 페이지에서 박스 수 같음, IoU 1.000 |
| ORT CUDA (TF32 켬, 기본값) vs ORT CPU | 최대 0.35, 픽셀의 0.4%가 0.01 넘게 다름 | KDoc 1페이지: 박스 69 = 69, 평균 IoU 0.994, 이진 맵 820픽셀 반전 |
| ORT CUDA (`use_tf32=0`) vs ORT CPU | 최대 1.3e-3 | IoU 1.000, 이진 맵 1픽셀 반전 |

결론: **런타임(Paddle → ONNX Runtime CPU) 차이는 무시할 수준**이다. GPU 결과 차이의 원인은 Ampere GPU의 TF32 matmul/conv다. 처리량 영향은 ONNX_RUNTIME.md E8에 있다.

### 6.3 정확도와 입력 해상도 (실측)

- **4개 경로 det Hmean(IoU 0.5)**:

  | 경로 | smoke (SYNTH) | DocLayNet |
  |---|---|---|
  | DocOCR CPU, CUDA | 74.5 | 78.8 |
  | 공식 CPU | 75.4 | 78.5 |
  | 공식 GPU | 77.2 | 78.5 |

  출처: OCR_BASELINE_REPORT §3.1.
- **IoU 0.3 진단**: smoke 98.4, DocLayNet 81.5. smoke의 낮은 IoU 0.5 수치는 GT 박스가 글자에 딱 맞기 때문이다. DB unclip이 짧은 단어(표 셀)를 상대적으로 크게 잡는다. 실제로 놓친 것은 아니다(`08_gt_compare` 시각 확인).
- **해상도 ablation** (`dococr-cuda-max960`):
  - DocLayNet det H는 81.6으로 오른다. 큰 해상도에서는 점선 리더가 줄을 쪼개기 때문이다.
  - smoke는 60.9로 내려간다. 가로 회전 페이지와 작은 글자에서 recall이 줄어든다.
  - KDoc 엄격 통과율은 47.4% → 43.1%로 내려간다.
  - 결론: 고정 해상도 하나로는 모든 문서를 만족시킬 수 없다. Adaptive Resolution이 연구 후보다.
- det_infer 시간과 해상도의 관계는 ONNX_RUNTIME E5에 있다.

## 7. 실패 원인과 한계

- 90° 회전 페이지(smoke `rotated_90`): 검출은 되지만 줄 방향 분류기(textline orientation)가 없다. 그래서 crop을 90° 반시계로만 돌리고, 180° 뒤집힌 경우는 바로잡지 못한다. 결과는 BASELINE §6.
- 점선 리더(`From file . . . . :`)나 넓은 공백이 있는 줄은 여러 박스로 나뉜다. DocLayNet GT 줄과 단위가 달라서, 같은 텍스트를 찾아도 IoU 매칭에서는 FP와 FN이 함께 생긴다(BASELINE §6).
- quad 모드라서 휘어진 텍스트를 표현할 수 없다(문서에서는 드물다).

## 8. 개선 가능성과 다음 단계

1. 줄 방향 분류기(PP-LCNet textline orientation, Apache-2.0) 추가. 또는 인식 confidence로 0°와 180°를 비교한다.
2. `limit_type=max`와 해상도별 정확도·속도 곡선으로 문서 유형별 기본값을 정한다(E5 결과 기반).
3. contour 추적과 후처리를 C++로 옮기고 parity를 검사한다(R-NAT-1).

## 9. 설명 체크리스트

- [x] 왜 필요한가: 인식기는 줄 이미지만 읽는다. 검출이 E2E 상한을 정한다.
- [x] 핵심 아이디어: 줄어든 kernel을 분할하고, 연결 요소마다 사각형을 맞춘 뒤 학습 때 줄인 만큼 되돌려 넓힌다.
- [x] 하이퍼파라미터: thresh(이진화), box_thresh(박스 평균 확률), unclip_ratio(확장량), 입력 해상도(limit).
- [x] 실패 입력: 회전된 페이지, 점선 리더, 극히 작은 글자, 휘어진 텍스트.
- [x] 대안 대비: 간단하고 빠르다. 대신 quad 표현의 한계와 줄 단위 분할 규칙에 의존한다.
