# R-005b TEXT_RECOGNITION: 텍스트 줄 crop과 인식 (PP-OCRv5 SVTR-LCNet + CTC)

- 트랙: R-OCR
- 상태: 완료 (v0.1)
- 관련 코드: `ocr/crop.py`, `ocr/preprocess.py` (`resize_norm_rec`, `rec_batch_width`), `ocr/charset.py`, `adapters/ocr/ppocr_onnx.py::PPOCRRecognizer`, `inspect_recognizer`
- 관련 테스트: `tests/unit/test_ocr_detection_crop.py` (crop/homography/회전), `test_ocr_preprocess.py` (rec 리사이즈·패딩), `test_ocr_ctc.py` (사전)
- 관련 run: OCR_BASELINE_REPORT.md, `ocr parity`, `ocr profile` E6/E9
- 작성일: 2026-11-30

## 1. 문제 정의

검출된 quad를 수평으로 바로 세운 줄 이미지로 만들고, 인식 모델로 문자열을 얻는다. 주 모델은 한국어 문서용이다. 같은 검출기 위에서 영어 등 다른 언어 인식기로 바꿔 끼울 수 있어야 한다. 모델 구조와 출력 형식은 가정하지 않고 확인한다.

## 2. 동작 원리

### 2.1 Crop (`crop_quad`)

1. 출력 크기: `W = max(|TL−TR|, |BL−BR|)`, `H = max(|TL−BL|, |TR−BR|)`.
2. Homography `M` (3×3, `M[2,2]=1`): 4쌍의 대응점에서 8×8 선형계를 세워 푼다(DLT).

   ```
   u = (m0 x + m1 y + m2)/(m6 x + m7 y + 1),  v = (m3 x + m4 y + m5)/(m6 x + m7 y + 1)
   ⇒ [x y 1 0 0 0 −ux −uy]·m = u,  [0 0 0 x y 1 −vx −vy]·m = v
   ```

   `cv2.getPerspectiveTransform`과 비교했을 때 원소 오차는 1e-6 이내다(테스트).
3. 리샘플링: `warpPerspective`(bicubic, `BORDER_REPLICATE`). 행렬은 우리가 계산하고, 리샘플러로만 OpenCV를 쓴다.
4. 회전 보정: `H/W ≥ 1.5`이면 `np.rot90`(반시계 90°)로 돌린다. 인식기는 가로 줄만 읽기 때문이다. 역변환 `TextCrop.crop_to_page()`는 회전을 먼저 되돌린 다음 `M⁻¹`를 적용한다. 문자 위치를 페이지 좌표로 되돌릴 때 쓴다. 테스트로 검증했다.
5. **180° 회전은 판별하지 않는다.** 공식 파이프라인은 선택 모듈인 textline orientation 분류기로 처리한다. v0.1에는 없다.

### 2.2 인식 입력 (`resize_norm_rec`, 가변 크기)

- 높이는 48로 고정하고 종횡비를 유지한다: `w' = ceil(48·w/h)`.
- 배치 폭은 `48·max(320/48, 배치 안의 최대 w/h)`이고 상한은 3200이다.
- 정규화: BGR 채널에 `x/255·2 − 1`을 적용해 [−1, 1] 범위로 만든다.
- 오른쪽 패딩 값은 0이다. 정규화 뒤의 0이므로 회색 0.5에 해당한다.
- **배치 전략**: 한 페이지의 crop을 종횡비로 정렬하고 6개씩 묶는다(PaddleX 기본값). 비슷한 폭끼리 묶여서 패딩 연산이 줄어든다. 효과는 E6에서 측정했다.

### 2.3 모델 구조와 텐서 (실측)

| 항목 | 값 |
|---|---|
| 입력 `x` | float32 `[N, 3, 48, W]`, W는 동적 |
| 출력 `fetch_name_0` | float32 `[N, W/8, C]` (W=320 → T=40). 프레임마다 softmax (합 = 1 확인) |
| C | 한국어 11,947 = 사전 11,945 + blank + space. 영어 438 = 436 + 2 |
| 그래프 (opset 7, 노드 1,019개) | Conv ×38, HardSigmoid ×30, BN ×6 → AveragePool → **SVTR 혼합 블록**(MatMul ×13, Softmax 2개는 self-attention, ReduceMean/Sub/Pow/Sqrt/Div ×5는 분해된 LayerNorm) → FC(MatMul) → Softmax |
| 가중치 저장 방식 | initializer 0개. 모든 가중치가 `Constant` 노드(330개)에 있다. Paddle opset 7 export의 특징이다 |

**해석.** PP-LCNetV3 백본이 높이 방향을 접어 1×T 시퀀스를 만든다. SVTR 블록이 줄 전체 문맥을 attention으로 섞고, CTC head가 프레임마다 문자 분포를 낸다. 학습 설정의 `MultiLabelEncode(gtc_encode: NRTRLabelEncode)`는 학습 때만 쓰는 GTC(NRTR attention) 보조 분기다. export 그래프에는 없다. 그래서 추론 디코딩은 CTC다.

### 2.4 어댑터 확장 구조

```
pipeline.dococr.REC_MODELS = {"ko": "ppocr.v5.korean_mobile_rec", "en": "ppocr.v5.en_mobile_rec"}
        │   (언어 힌트 → 모델 카드 id, configs/models/*.toml)
        ▼
PPOCRRecognizer(model_id) ── load() → inspect_recognizer(session, yml)
        │                              ├─ PostProcess.name == "CTCLabelDecode"?   (아니면 거부)
        │                              ├─ 출력 rank 3, C == len(dict)+2?          (Charset.check_classes)
        │                              └─ 프레임별 합 == 1?                        (softmax 확인)
        └─ RecognizerInfo(decoder="ctc", num_classes, time_stride, charset_stats, fingerprint)
```

새 언어를 추가하는 방법: 모델 카드(toml) 1개를 추가하고 `REC_MODELS`에 1행을 넣는다. CTC가 아닌 모델(attention/NRTR, VLM)은 `UnsupportedRecognizerError`로 거부한다. 그런 모델을 쓰려면 별도 디코더를 구현해야 한다. 이 확장 지점은 `RecognizerInfo.decoder`다.

## 3. 기존 기술과 문제점

| 계열 | 예 | 특징 |
|---|---|---|
| CRNN + CTC | Shi et al. 2015 | CNN + BiLSTM + CTC. 빠르다. 문맥 모델링이 약하다 |
| SVTR + CTC | Du et al. IJCAI 2022 | RNN 대신 mixing block(지역·전역 attention)을 쓴다. PP-OCRv3 이후 사용 |
| Attention/Transformer 디코더 | ASTER, NRTR, PARSeq, TrOCR | 자기회귀 디코딩. 정확하지만 느리다. 길이 오류가 생긴다 |
| VLM | PaddleOCR-VL 등 | 레이아웃까지 처리한다. 무겁다(M5) |

## 4. 검토한 대안과 선택 이유

| 대안 | 장점 | 단점 | 결정 |
|---|---|---|---|
| korean_PP-OCRv5_mobile_rec (13.4 MB) | 한글 11,172자와 조합형 자모, 라틴, 기호. Apache-2.0 | 한국어 데이터 출처 미공개 | **기본** |
| en_PP-OCRv5_mobile_rec (7.8 MB) | 라틴 전용. 사전이 작다(436) | 한글을 읽을 수 없다 | 영어 전용 비교 |
| PP-OCRv6 small rec | 최신 모델 | 사전에 한글 음절이 0개다(실측) | 한국어에는 쓸 수 없다 |
| Tesseract kor/eng (LSTM) | 독립적인 베이스라인 | 레이아웃 분석이 한국어 페이지에서 불안정하다(BASELINE §6) | B1 |

## 5. 구현과 공식 구현과의 차이

| 항목 | 우리 | PaddleX 3.7.2 | 영향 |
|---|---|---|---|
| 배치 최대 폭을 넘는 crop (종횡비 > 66.7) | 그 crop만 폭 3200으로 압축한다 | 배치의 **모든** crop을 폭 3200으로 늘린다 | 매우 긴 줄이 있는 배치에서만 다르다. 우리 쪽이 다른 crop의 왜곡을 피한다 |
| 아주 작은 이미지 (h + w < 64) | 32×32 패딩 없음 | det에서 0 패딩 | 실측 데이터에는 해당 사례가 없다 |
| 출력 좌표 | float | int16 | TEXT_DETECTION §6.1 |
| 공백 | 사전 끝 클래스(" ") | 동일 | – |

parity는 같은 crop 48개로 측정했다(`docintel ocr parity`, 실측):

| 비교 | 결과 |
|---|---|
| rec 입력 텐서 (우리 vs `OCRReisizeNormImg.resize_norm_img`) | 최대 절대차 1.2e-7 |
| Paddle Inference CPU vs ORT CPU (같은 배치 텐서) | 확률 최대 절대차 3.9e-4, greedy 결과 48/48 일치 |
| ORT CUDA (TF32) vs ORT CPU | 확률 최대 절대차 0.217, 텍스트 48/48 일치 |
| CTC 디코딩 (우리 vs `CTCLabelDecode`) | 텍스트 48/48, 점수 최대차 2.0e-7 |

## 6. 실험

| 지표 (DocOCR CUDA = CPU) | smoke ko | smoke en | smoke mixed | DocLayNet en |
|---|---|---|---|---|
| matched CER (검출 성공 줄만) | 15.21% | 0.07% | 1.44% | 2.70% |
| 문자 유형별 오류율 | 한글 0.41%, 공백 21.3%, 기호 15.8% | 라틴 0% | – | 라틴 0.27%, 숫자 4.6%, 기호 20.3%, 공백 1.6% |

- en 인식기(`dococr-en-*`): DocLayNet matched CER 2.66%, E2E 57.6. ko 인식기는 2.70%, 57.2다. 영어 전용 모델의 이점은 작다.
- 배치와 디코딩 비용은 ONNX_RUNTIME E6, E9에 있다.

## 7. 실패 원인과 한계

- **띄어쓰기 (가장 큰 오류원, 실측)**:
  - KDoc 실패의 54%는 공백만 고치면 통과한다.
  - smoke에서는 한글 문자 오류율이 0.41%인데 공백 오류율은 21.3%다. scanned, low_res, skewed 페이지에서는 글자는 맞고 공백만 빠진다.
  - crop 경계가 1 px만 바뀌어도 공백 판단이 뒤집힌다(BASELINE §7).
- **사전 미포함 (확인 완료)**: `○`(U+25CB)는 korean 사전에 **없다**. 그래서 모델은 `C`나 `O`로만 출력할 수 있다.
  - 같이 빠진 문자: `■`, `「」`, `『』`, `《》`, `【】`, `〈〉`, `△`, 원문자 ⑲–㉙, `㈜`, `℃`, `㎡`, 전각 `～`, `％`, U+3000
  - 들어 있는 문자: `●`, `□`, `①`, `※`, `ㆍ`
  - KDoc 실패 144건 중 21건(15%)이 이런 문자 때문이다(OCR_BASELINE_REPORT §6).
- 세로쓰기 한국어와 180° 회전된 줄은 지원하지 않는다.
- confidence는 보정되지 않았다(`model_raw`).

## 8. 개선 가능성과 다음 단계

1. 실패 문자와 사전의 대조 자동화: `Charset.covers()`로 GT 문자 중 사전에 없는 것을 집계한다. 모델 문제와 사전 문제를 구분하기 위해서다.
2. textline orientation 분류기 추가와 180° 판별 실험.
3. 한국어 문서 도메인 파인튜닝(R-OCR-4)의 기준선으로 이 결과를 쓴다.
