# R-006 ONNX_RUNTIME: 실행 경로, Execution Provider, 단계별 프로파일링

- 트랙: R-NAT (Python 기준선 측정)
- 상태: 완료 (v0.1 측정). C++ 이식 시 같은 실험을 반복한다
- 관련 코드: `runtime/onnx_session.py`, `adapters/ocr/ppocr_onnx.py`, `evaluation/ocr_profile.py`, `evaluation/resources.py`
- 원자료: `evaluation/reports/raw/ocr_profile.json` (git 제외), ORT trace `evaluation/reports/raw/ort_profile/`
- 실행: `.venv-ml\Scripts\docintel ocr profile --pages 6 --out evaluation\reports\raw\ocr_profile.json`
- 작성일: 2026-11-30

## 1. 문제 정의

OCR 파이프라인의 시간이 어디에 쓰이는지를 **측정으로** 확정한다. 측정 대상: 전처리, 추론, 후처리, 모델 로딩, CPU↔GPU 전송, 배치, 스레드, EP 배치. 그 결과로 C++ 이식(R-NAT)과 최적화의 우선순위를 정한다. 측정 전에는 병목을 단정하지 않는다.

## 2. 실행 경로와 원리

```
create_session(model, device)              runtime/onnx_session.py
  ├─ ort.set_default_logger_severity(3)    (변환 모델의 "unused initializer" 경고 억제)
  ├─ SessionOptions: graph_optimization=ALL, intra_op_num_threads, enable_profiling(선택)
  ├─ providers: cuda → [("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"]
  └─ sess.get_providers()[0]을 확인한다. cuda를 요청했는데 CPU로 내려가면 DeviceUnavailableError (strict)
session.run(None, {"x": np.ndarray})        → 입력 H2D, 실행, 출력 D2H가 run 안에서 일어난다
io_binding: 입력 OrtValue(cuda) + 출력 bind(cuda) → 전송을 빼고 계산만 측정 (E4)
```

ORT는 CUDA EP가 지원하지 않는 노드를 CPU EP에 배치하고, 그 사이에 Memcpy 노드를 넣는다. 실제 배치는 ORT profiler trace의 `args.provider`로 확인한다(E10).

## 3. 측정 환경

| 항목 | 값 |
|---|---|
| CPU | i7-14700F (20코어: 8 P-core + 12 E-core, 28 스레드) |
| RAM | 32 GB (31.8 GB 사용 가능) |
| GPU | RTX 3050 8 GB (WDDM, 디스플레이 겸용) |
| 드라이버 | 610.88 |
| 런타임 | Python 3.12, onnxruntime-gpu 1.32.0 (CUDA EP, 실제 선택 확인) |
| 측정 페이지 | 200 DPI 6장: smoke en ×2, DocLayNet ×2, KDoc ×2. 한 페이지에 12–98줄 |
| 반복 | 페이지마다 3회, 중앙값. 첫 실행(warm-up)은 별도 |

## 4. 결과 (모두 실측)

### E1 모델 로딩: 새 프로세스(spawn), 콜드 상태

| 모델·EP | `import onnxruntime` | 세션 생성 | 첫 실행 | 두 번째 실행 |
|---|---|---|---|---|
| det CPU | 96 ms | 51 ms | 95 ms | 72 ms |
| det CUDA | 52 ms | **477 ms** | **315 ms** | 17 ms |
| rec CPU | 58 ms | 243 ms | 23 ms | 20 ms |
| rec CUDA | 50 ms | **813 ms** | 139 ms | 16 ms |

- CUDA는 세션 생성과 첫 실행(CUDA 컨텍스트, cuDNN 초기화)에 약 1.7 s가 든다. 그래서 상주 프로세스로 모델을 재사용해야 한다.
- rec CPU 세션 생성 243 ms는 opset 7 그래프에 Constant 노드가 330개 있기 때문으로 **추정**한다. 원인은 검증하지 않았다.
- 측정 입력: det `[1,3,960,736]`, rec `[6,3,48,320]`. E1의 CUDA 세션은 어댑터 기본값(ORT 기본, **TF32 켬**)이었다. 파이프라인 기본값(TF32 끔)은 E8 이후에 정했다.

### E2 단계별 지연 (warm, 페이지당 중앙값)

| 단계 | CPU ms | CPU 비중 | CUDA ms | CUDA 비중 |
|---|---|---|---|---|
| det_preprocess (resize + normalize) | 19.9 | 0.9% | 16.9 | 3.6% |
| **det_infer** | **984.5** | **45.4%** | 80.5 | 17.2% |
| det_postprocess | 52.9 | 2.4% | 36.6 | 7.8% |
| crop | 4.4 | 0.2% | 4.3 | 0.9% |
| rec_preprocess | 19.2 | 0.9% | 9.9 | 2.1% |
| **rec_infer** | **998.6** | **46.0%** | **289.5** | **61.7%** |
| rec_decode (greedy) | 25.0 | 1.2% | 15.1 | 3.2% |
| postprocess (NFC, 중복, 정렬) | 42.8 | 2.0% | 22.8 | 4.9% |
| **합계** | **2169** | | **469** | |

DB 후처리의 내부 구성 (CPU / CUDA 실행 시, 단위 ms):

| 부분 | CPU | CUDA |
|---|---|---|
| binarize | 2.9 | 2.3 |
| findContours | 3.8 | 2.8 |
| 박스 단위 Python 루프 (minAreaRect, score, unclip) | 45.8 | 31.2 |

후처리 시간은 같은 코드인데 CPU 실행일 때 더 크다. ORT CPU 스레드와 경합하기 때문으로 **추정**한다.

### E3 전처리 메모리 복사

입력은 2386×1701 페이지, 검출 입력은 2400×1696, 텐서는 46.6 MB다.

| 구현 | 시간 | 피크 할당 (tracemalloc) |
|---|---|---|
| naive: `astype(float)/255 → (x−m)/s → transpose → contiguous` | 70.1 ms | 139.8 MB |
| **fused** (구현): uint8 transpose를 먼저 하고, float 변환 1회 뒤 in-place `*a`, `+b` | **20.3 ms** | **58.2 MB** |
| resize (cv2 linear) | 1.6 ms | – |

두 방식의 출력 차이는 7.2e-7이다. fused 방식은 3.5배 빠르고 임시 메모리를 58% 줄인다.

### E4 CPU↔GPU 전송 비용 (CUDA EP)

| 모델 | 입력 | 출력 | `run(numpy)` | IOBinding (장치 상주) | H2D | D2H | 전송 비중 추정 |
|---|---|---|---|---|---|---|---|
| det (1×3×2400×1696) | 46.6 MB | 15.5 MB | 85.0 ms | 78.9 ms | 4.2 ms | 2.6 ms | 7.2% |
| rec (6×3×48×960) | 3.2 MB | **32.8 MB** | 44.5 ms | 40.9 ms | 0.3 ms | 5.5 ms | 8.1% |

- 전송은 전체의 7–8%이고 병목이 아니다.
- **rec는 출력이 입력보다 10배 크다.** 원인은 프레임마다 11,947개 클래스의 확률을 전부 돌려받기 때문이다. GPU 안에서 argmax와 top-k를 하면 D2H를 줄일 수 있다(제안 §8).

### E5 검출 입력 해상도: 속도와 검출 정확도

64페이지(smoke 24 + DocLayNet 40)로 측정했다. det_infer는 페이지 중앙값이다.

| limit | CPU det_infer | CUDA det_infer | det P | det R | det Hmean |
|---|---|---|---|---|---|
| min:64 (원본 해상도, 공식 기본) | 606 ms | 81.4 ms | 0.730 | 0.840 | 0.781 |
| max:1600 | 251 ms | 39.2 ms | 0.742 | 0.832 | 0.785 |
| max:1280 | 142 ms | 25.8 ms | 0.750 | 0.823 | 0.784 |
| max:960 | 67 ms | 15.9 ms | 0.760 | 0.812 | 0.785 |
| max:736 | 38 ms | 10.3 ms | 0.780 | 0.790 | 0.785 |

- 검출 시간은 픽셀 수에 거의 비례한다.
- 해상도를 낮추면 recall은 떨어지고 precision은 오른다. 큰 해상도에서는 점선 리더나 넓은 공백에서 줄이 더 잘게 쪼개지기 때문으로 보인다. 이는 TEXT_DETECTION §7의 GT 단위 문제와 같은 현상으로 **추정**한다.
- 그래서 Hmean은 거의 그대로다.
- E2E 영향은 BASELINE §5.3(`dococr-cuda-max960`)에서 측정했다.

### E6 인식 배치 (307개 crop, 3회 중앙값)

| 설정 | CPU ms/crop | CUDA ms/crop | 패딩 포함 열 수 |
|---|---|---|---|
| bs 1 | 11.7 | 12.0 | 175,708 |
| **bs 6, 정렬** (기본) | 11.6 | 5.5 | 178,950 |
| bs 6, 정렬 안 함 | 19.6 | 8.1 | 266,715 (+49%) |
| bs 16, 정렬 | 20.1 | 5.2 | 186,424 |
| bs 32, 정렬 | 29.5 | 5.4 | 200,872 |

- **종횡비 정렬의 효과**: 정렬하지 않으면 패딩이 49% 늘고, CPU는 69%, CUDA는 48% 느려진다.
- **CPU에서는 배치를 키우면 오히려 느려진다** (bs32는 2.5배). 패딩 증가(+12%)만으로는 설명되지 않는다. 큰 텐서에서 캐시 효율이나 스레드 분할이 떨어지는 것으로 **추정**하며, 검증하지 않았다.
- CUDA는 bs6 이상에서 포화된다.

### E7 CPU intra-op 스레드 (가장 큰 페이지 1장, ms)

| 스레드 | det_infer | rec_infer | total |
|---|---|---|---|
| 기본값 (ORT 자동) | 925 | 870 | 2091 |
| 4 | 774 | 794 | 1728 |
| **8** | **673** | **627** | **1511 (−28%)** |
| 12 | 666 | 651 | 1533 |
| 16 | 820 | 814 | 1826 |
| 20 | 995 | 996 | 2247 |
| 28 | 1240 | 1361 | 2867 (+37%) |

하이브리드 CPU(8P+12E)에서는 P-core 수와 같은 8스레드가 가장 빠르다. 스레드가 E-core에 배정되면 느린 스레드가 전체를 기다리게 만드는 것으로 해석한다. 이는 측정에서 나온 해석이며 원인 분해는 하지 않았다. 벤치 시스템 `dococr-cpu-t8`로 전체 데이터셋에서도 확인했다(BASELINE §5).

### E8 CUDA TF32

| 설정 | det_infer | rec (307 crop) | 수치 차이 (vs CPU, TEXT_DETECTION §6.2) |
|---|---|---|---|
| TF32 켬 (ORT 기본) | 85.3 ms | 1680 ms | prob map 최대 0.35, 이진 픽셀 820개 반전, 박스 IoU 0.994 |
| **TF32 끔 (v0.1 기본으로 채택)** | 86.9 ms (+1.9%) | 1760 ms (+4.8%) | 최대 1.3e-3, 박스 IoU 1.000 |

결정: 2–5% 손해를 감수하고 CPU와 GPU 결과의 재현성을 택했다(`DocOCRConfig.cuda_tf32=False`). TF32를 켠 결과의 정확도는 `dococr-cuda-tf32`로 따로 측정했다.

### E9 CTC 디코딩 비용 (120줄)

| 디코더 | 줄당 ms | 결과 |
|---|---|---|
| greedy (numpy 벡터화) | 0.34 | – |
| prefix beam (폭 8, Python) | 10.5 (31배) | greedy와 119/120줄 동일 |

### E10 EP 배치 (ORT profiler, CUDA 세션, 3회 실행)

| 모델 | CUDA EP 커널 | CPU EP 커널 | Memcpy 커널 | 주요 연산 시간 |
|---|---|---|---|---|
| det | 840 (100%) | 0 | 0 | Conv 66.2 ms, Mul 15.6, Add 5.9, HardSigmoid 3.0 |
| rec | 2,072 | 56 (shape 계산, 합 1.2 ms) | 0 | **Conv 129.5 ms (71%)**, Mul 17.3, Add 12.8, BiasSoftmax 3.4, MatMul 3.3 |

- GPU EP는 실제로 쓰이고 있다. CPU로 내려간 연산은 shape 계산 노드뿐이다.

### 추가 실험: rec CUDA 병목의 원인 가설 검증

- **가설**: 배치마다 입력 폭이 달라서(307 crop에서 고유 폭 24개) cuDNN 알고리즘 탐색이 반복된다.
- **결과 (rec 307 crop, 같은 세션 3회)**:

  | `cudnn_conv_algo_search` | pass1 | pass2 | pass3 |
  |---|---|---|---|
  | EXHAUSTIVE (기본) | 1667 ms | 1652 ms | 1639 ms |
  | HEURISTIC | 1684 ms | 1643 ms | 1653 ms |
  | DEFAULT | 7252 ms | – | – (Fallback 모드 경고) |

- **판정**: 가설을 **기각**한다. 첫 실행 이후에도 줄지 않으므로 탐색 비용이 아니다. 정상 상태의 Conv 계산이 병목이다. depthwise conv가 많은 FP32 경량 모델은 RTX 3050에서 메모리 대역폭이나 커널 효율 한계에 걸리는 것으로 **추정**한다. 이를 검증하려면 FP16이나 TensorRT 실험이 필요하다(§8).

## 5. 선택과 대안

| 항목 | 선택 | 근거 |
|---|---|---|
| EP | CPU, CUDA (strict) | TensorRT EP는 설치되어 있지만 엔진 캐시와 빌드 시간 관리가 필요하다. 다음 실험으로 미룬다 |
| graph optimization | ALL | 기본 |
| TF32 | 끔 | E8 |
| CPU 스레드 | 기본값 유지(이식성). 이 PC에는 8을 권장 | E7. 하드웨어마다 다르다 |
| 전송 | `run(numpy)` | 전송 비중이 7–8%라서 IOBinding의 복잡도를 정당화하지 못한다(E4) |

## 6. 한계

- VRAM은 장치 전체의 증가분이다(NVML, WDDM에서는 프로세스별 측정 불가). 다른 프로세스의 변화도 섞인다.
- RSS는 프로세스 working set이다. ORT arena가 이미 확보한 메모리는 해제되지 않는다.
- 측정 페이지 6장은 지연 측정용이다. 정확도와 지연의 데이터셋 전체 수치는 BASELINE에 있다.
- 시스템 부하(디스플레이, 백그라운드)는 통제하지 않았다. 반복 측정의 중앙값으로 완화했다.

## 6.5 4개 경로 비교 (요약, OCR_BASELINE_REPORT §3.2)

| 지표 | 공식 CPU (oneDNN 끔) | 공식 GPU | DocOCR CPU | DocOCR CUDA |
|---|---|---|---|---|
| cold start (자식 측정) | 8.5 s | 3.0 s | 2.5 s | 1.9 s |
| repeat (페이지당) | 1 | 3 | 3 | 3 |
| KDoc warm P50 / P95 | 25.8 / 57.2 s | 0.66 / 1.72 s | 2.47 / 5.45 s | 0.80 / 3.59 s |
| Peak VRAM Δ KDoc (시스템 로드 전 기준) | – | 1.70 GB | – | 4.84 GB |

## 7. 가장 큰 병목 (측정 기준)

1. **CPU: det_infer(45%)와 rec_infer(46%)가 거의 같다.** det는 입력 해상도에 비례한다(E5). 지금은 원본 해상도로 돌리는 것이 비용의 원인이다. ORT 기본 스레드 수가 하이브리드 CPU에서 최적이 아닌 것도 원인이다(E7, −28%).
2. **CUDA: rec_infer가 62%다.** Conv 커널 계산이 원인이다(E10, 추가 실험). 전송(8%)이나 알고리즘 탐색은 원인이 아니다.
3. CUDA에서 Python 후처리(det_postprocess + postprocess + decode)가 16%다. GPU가 빨라질수록 비중이 커진다. C++ 이식(R-NAT-1)의 1차 대상이다.

## 8. 다음 실험

1. rec FP16 / TensorRT EP: Conv 병목에 대한 직접 실험. CPU 결과와의 CER 차이를 함께 측정한다.
2. rec 출력 축소: 그래프 끝에 ArgMax와 TopK(k=5)를 붙인다. D2H 32.8 MB가 0.1 MB 미만으로 줄고, 디코딩도 가벼워진다.
3. 검출 해상도 정책: `max:1280` + 작은 글자 감지 시 재검출. E2E CER을 기준으로 정한다.
4. 박스 단위 Python 루프(31–46 ms)를 벡터화하거나 C++로 옮긴다.
5. 페이지 간 파이프라이닝: CPU 전후처리와 GPU 추론을 겹친다.
