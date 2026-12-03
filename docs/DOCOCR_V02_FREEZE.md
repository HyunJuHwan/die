# DocOCR v0.2 기본 설정 고정 (Freeze) — Stage E, Final Blind 개봉 전

- 일자: 2026-12-03
- 근거: 주인 결정(2026-12-03, Item #16) "기본 설정을 지금 상태(V2′만 채택)로 고정하고 Stage E를 진행한다"
  - 보정된 confidence 출력은 넣지 않는다. EXP-010은 Optional 연구 결과로만 남긴다(코디네이터 기본 처리).
- 패키지 버전: **0.2.0rc1**. 이 커밋에서 `pyproject.toml`, `__init__.__version__`, `uv.lock` 루트 항목을 0.1.0에서 0.2.0rc1로 올렸다. 메타데이터만 바뀌었다.
- 기계 판독 기록: `evaluation/freeze/dococr_v0.2.0rc1.json`(`scripts/freeze_record.py`가 생성)
  - 기본 CPU·CUDA와 v0.1 동등 설정의 `describe()`: 모델·사전 해시, 전체 config, `config_sha256`, 전처리·후처리, 실제 EP
- **고정 커밋 = 이 문서를 추가한 커밋.** 부모 커밋 `dd7ab7e`의 엔진에 버전 메타데이터만 더했다.
- 이후 Stage E 동안 **기본 설정과 알고리즘(엔진 경로 `src/document_intelligence/{ocr,adapters,pipeline,runtime}`)을 바꾸지 않는다.**
  - 바꿔야 할 문제가 생기면 멈추고 보고한다.
  - 그 경우 Final Blind는 더 이상 블라인드가 아님을 기록한다.

## 고정된 기본 설정

| 항목 | 값 |
|---|---|
| 검출 모델 | PP-OCRv5 mobile det `e6f4fa85`, onnx `a431985659dc…`, yml `98069072e1b6…` |
| 인식 모델 | korean PP-OCRv5 mobile rec `5c6f574b`, onnx `92f0b7785e64…`, yml `f757fa1c40e9…` |
| 사전 | SHA-256 `2adda93b03f5…`, 11,947 클래스(blank + inference.yml 순서 + space) |
| 검출 전처리 | `min:64`, 32 배수, 최대 변 4000, cv2 INTER_LINEAR, ImageNet 정규화(BGR) |
| DB 후처리 | thresh 0.3, box_thresh 0.6, unclip 1.5, max_candidates 1000, min_size 3, score fast |
| crop | DLT homography + warpPerspective INTER_CUBIC, 정책 없음(float 좌표), 세로 1.5 이상이면 90° 회전 |
| 인식 | 높이 48, 배치 6(종횡비 안정 정렬), 정확한 배치 폭, rec INTER_LINEAR |
| 디코딩 | greedy + **공백 bias β_ko +2.0(한글 줄만), β_lat 0** (ADR-0014). 정식 정의는 R-013 §10.1 |
| 후처리 | NFC + 공백 정규화, 중복 제거(IoU 0.5 / 포함 0.9), 읽기 순서 정렬 |
| 런타임 | onnxruntime-gpu 1.32.0, CUDA EP(TF32 끔, ORT 기본 CUDA 옵션) / CPU EP(기본 스레드), FP32 |
| 꺼져 있는 실험 경로 | `crop_policy`, `det_two_pass`, `cuda_ep_options`, `rec_output="reduced"`, `model_variant`, `rec_width_bucket`, `retry`, beam / selective 디코더 |
| `config_sha256` | CPU `c49a5fcf5fa9…`, CUDA `13274c7b8b4a…` (v0.2-B Baseline과 같음) |
| v0.1 동등 설정 | `experiments/EXP-004*/configs/v01_greedy.json`(β_ko 0) → CPU `341d4abfa106…`(Frozen v0.1과 같음), CUDA `870bc9e2a911…` |
| 출력 confidence | `model_raw`(평균 문자 확률). 보정값은 출력하지 않는다(EXP-010 Optional) |
