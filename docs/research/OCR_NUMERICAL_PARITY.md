# OCR_NUMERICAL_PARITY: DocOCR의 수치 동등성 검증 체계 (v0.2 통합 문서)

- 트랙: R-NAT / Evaluation
- 상태: 완료(v0.2). 요구서 §27의 "OCR_NUMERICAL_PARITY"를 여러 단계에서 만든 검증을 묶어 정리한다.
- 원 문서:
  - R-012 `OCR_CROP_SENSITIVITY.md` §3: 공식 구현과의 단계별 parity, Golden Artifact
  - R-010 `OCR_FROZEN_BASELINE_V01.md` §3: 커밋 재현성, CPU/GPU
  - R-013 `OCR_WHITESPACE_DECODING.md` §10: 공백 bias 정식 정의
  - R-016 `OCR_RUNTIME_OPTIMIZATION_V02.md`: 파생 모델, 출력 축소
- 관련 코드:
  - `evaluation/crop_parity.py`(`docintel ocr crop-parity [--verify]`)
  - `evaluation/ocr_parity.py`, `evaluation/ocr_compare.py`(`diff_runs`)
  - `adapters/ocr/model_variants.py`, `adapters/ocr/rec_reduced.py`
  - 테스트: `test_stage_b_review_fixes.py`, `test_rec_reduced.py`, `test_model_variants.py`
- 작성일: 2026-12-03

## 1. 왜 필요한가

- DocOCR은 공식 PaddleOCR과 같은 가중치를 쓰는 독립 구현이다(ADR-0012). 다음 단계인 DocRuntime은 C++ 이식이다.
- 그래서 세 가지를 수치로 답해야 한다.
  1. 공식 구현과 어디서 얼마나 다른가?
  2. 같은 코드가 커밋·장치·세션마다 같은 결과를 내는가?
  3. 구현을 바꿔도(빠른 경로, 파생 모델) 결과가 같은가?
- 정확도 회귀 판정은 "예측이 같다"는 사실 위에 서야 한다. 추론은 결정적이므로 run 간 정확도 변동은 0이어야 한다.

## 2. 데이터 흐름과 비교 지점 (Tensor shape)

```
page (H×W×3 u8 BGR)
 → det resize (min:64, 32배수) + normalize → x_det [1, 3, H', W'] f32
 → det ONNX → P [1, 1, H', W'] f32 (sigmoid 확률 맵)
 → DB: binarize(0.3) → contours → minAreaRect → box score(fast) → unclip(1.5) → 좌표 복원
      → quads [K, 4, 2] f32 (페이지 좌표, float)
 → crop: DLT homography + warpPerspective(cubic) → crops (h_k × w_k × 3 u8)
 → rec resize(높이 48) + normalize + right-pad(0), 종횡비 정렬 배치 6 → x_rec [N, 3, 48, W_b] f32
 → rec ONNX → Y [N, W_b/8, 11947] f32 (프레임별 softmax)
 → CTC greedy + 공백 bias(한글 줄 β=2.0) → 문자 인덱스·확률 → 텍스트(NFC·공백 정규화)
 → 중복 제거 → 읽기 순서
```

비교 지점은 6개다: `x_det`, `P`, quads, crops, `x_rec`, `Y`(top-5), 텍스트.

## 3. 검증 결과 요약

| 검증 | 방법 | 결과 | 근거 |
|---|---|---|---|
| 커밋 재현성 (v0.1) | 깨끗한 커밋에서 v0.1 예측 재측정, `diff_runs`(텍스트 + quad 1e-3 px) | 112/112페이지 동일, 좌표 차 0 | R-010 §3 |
| 기본값 불변 (v0.2 각 단계) | Stage B·C·D 코드로 다시 잰 기본 예측 vs Frozen | 112/112 동일(Stage B 4 run, Stage C 각 run) | R-013 §10, 체크포인트 B §6 |
| v0.1 동등 설정 | `v01_greedy`(β 0) → v0.1 `config_sha256` 재현 | CPU `341d4abf…` 동일 | `DOCOCR_V02_FREEZE.md` |
| CPU ↔ CUDA | 같은 run의 페이지 텍스트·좌표 | 텍스트 동일(legacy 112/112). 좌표 최대 3.04 px(13페이지, cuDNN 합산 순서 가설). validation 52페이지 중 3페이지는 박스 차이로 텍스트도 다름 | R-010, R-015 |
| 공식 PaddleOCR ↔ DocOCR | 같은 확률 맵의 공식 박스 461개를 4가지로 crop, 같은 ORT 인식기로 읽음 | 다른 줄 44(9.5%). 좌표 정수화 33 + int32·재적합 11 + crop 잔차 3 + 배치 구성 9(2%) | R-012 §3 |
| Golden Artifact 재현 | `crop-parity --verify`: 입력 이미지 해시, det 입력, 확률 맵, 박스, crop, rec 입력, top-5, 텍스트 | 모든 단계 최대 오차 0, 461/461 동일(같은 머신·ORT) | R-012 §3.1 |
| 공백 bias 빠른 경로 ↔ 정식 정의 | 무작위 + 정확한·근접 동률 행렬, 레이블·확률·log-prob | 비트 단위 동일(테스트) | R-013 §10.1 |
| 정식 정의 ↔ 첫 구현(float32 반올림 후 argmax) | 실데이터 약 100만 프레임 | 레이블·점수 차이 0. **합성 경계(반올림 동률) 사례에서는 비동치**다 | R-013 §10.1 |
| 출력 축소 파생 모델 ↔ 원본 | 459줄 CPU·CUDA, legacy 3라운드 | 텍스트·점수 비트 동일, 112/112 | R-016 §6.1 C |
| opset13 변환 ↔ 원본 | calibration 입력 8개 | det 차 0, rec 1.6e-6, argmax 100% | R-016 §6.2 |
| FP16 / INT8 ↔ FP32 | 같은 입력 | FP16 rec 프레임 argmax 99.84%, INT8 87–93% → 정확도 기준으로 Rejected | R-016 §6.2 |
| 배치 구성 | 배치 1 / 6 / 12 / 16 | 줄의 1–2% 텍스트가 바뀜(패딩 폭 효과), 정확도 영향 없음 | R-012, R-016 §6.3 |

## 4. 허용 오차 정책 (C++ 이식 기준, DocRuntime v0.1 제안)

| 단계 | 같은 런타임·같은 장치 | 다른 구현(C++)·같은 ORT 모델 |
|---|---|---|
| det 입력 `x_det` | 0 | ≤ 1e-6 (정규화 연산 순서) |
| 확률 맵 `P` | 0 | ≤ 1e-5, 이진화(0.3) 픽셀 반전 0 목표 |
| quads | 0 | ≤ 1e-3 px(float 좌표 유지, 정수화 금지 — R-012) |
| crops | 0 | 픽셀 차 ≤ 1(u8), DLT는 float64로 계산 |
| `x_rec` | 0 | ≤ 1e-6 |
| `Y` top-5 | 0 | 확률 ≤ 1e-5, 순위 동일 |
| 공백 bias 레이블 | 정식 정의와 비트 동일 | 정식 정의(정규화 전 가중치의 float64 argmax, 동률은 낮은 인덱스)와 비트 동일 |
| 텍스트 | 동일 | Golden 461줄 100% 동일, legacy 112페이지 동일 |

- CPU와 GPU를 비교할 때는 박스 좌표 3 px 이내 차이를 허용하고, 텍스트 동일률을 보고한다. GPU 합산 순서 때문에 비트 동치를 요구하지 않는다.
- 배치 구성은 결과를 바꿀 수 있다. 그래서 parity 비교는 같은 배치 구성(배치 1 또는 같은 정렬 배치)으로 한다.

## 5. 재현 방법

```
docintel ocr crop-parity --pages 3 --tag v02-exp003a          # Golden Artifact 생성(원자료, git 제외)
docintel ocr crop-parity --tag v02-exp003a --verify           # 단계별 최대 오차 재계산
docintel ocr bench --profile legacy_full --systems dococr-cuda,dococr-cuda@EXP-004/v01_greedy
python -c "from document_intelligence.evaluation.ocr_compare import diff_runs; ..."  # 페이지 diff
pytest tests/unit/test_stage_b_review_fixes.py tests/unit/test_rec_reduced.py tests/unit/test_model_variants.py
```

## 6. 한계

- Golden Artifact는 legacy 9페이지 461줄이다. 같은 머신·같은 ORT 1.32에서만 0 오차를 확인했다.
- 공식 crop을 비트 단위로 재현하지는 않았다(float32 `getPerspectiveTransform`을 쓰지 않음). 텍스트 기준으로 99.3%다.
- KDoc은 줄 박스가 없어 parity를 공식 박스 기준으로만 쟀다.
