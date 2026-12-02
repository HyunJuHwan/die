# R-016: 런타임·메모리·정밀도 최적화 (Stage C: EXP-007 → EXP-008 → EXP-005+006)

- 트랙: R-NAT / R-OCR
- 상태: 완료(Stage C)
  - **기본값 변경 후보 없음.**
  - EXP-007 B(CPU 12스레드)만 Optional(하드웨어 종속).
  - 나머지는 Rejected다.
- 기준선: v0.2-B(R-015, ADR-0014). 사전 등록: `experiments/registry.yaml` preregistration_v2(`0936399`, 측정 전), EXP-008 v2(`b9dbe93`, v2 측정 전)
- 관련 코드:
  - `adapters/ocr/rec_reduced.py`, `ocr/ctc.py`(`ReducedFrames`, `decode_reduced_lines`)
  - `adapters/ocr/model_variants.py`, `evaluation/model_variants_build.py`
  - `evaluation/ocr_vram.py --config`
  - `pipeline/dococr.py`(`cuda_ep_options`, `rec_output`, `model_variant`, `rec_width_bucket` — 모두 기본값일 때 `config_sha256` 불변)
- 원자료(git 제외): `evaluation/reports/raw/v02-stageC/{exp007,exp008,exp005}/`, 파생 모델 `models/derived/*.onnx|json`
- 작성일: 2026-12-02

## 1. 문제 정의

v0.2-B의 비용 구조는 다음과 같다(R-006, R-015).

- CUDA: rec_infer가 페이지 시간의 약 60%다. VRAM은 공식 구현보다 1.7–3.3배 많다(legacy 전체 실행 peak Δ 약 4.8 GB).
- CPU: det_infer와 rec_infer가 반반이다. ORT 기본 스레드는 하이브리드 CPU(8P + 12E)에서 최적이 아니다.
- 디코딩: 공백 보정 뒤 KDoc 디코딩이 CUDA +48 ms/page, CPU +98 ms/page 늘었다.

질문:

1. VRAM 과다의 원인은 무엇인가(승인 §8: 검증 없이 확정 금지)?
2. 스레드·출력 축소·정밀도·배치로 정확도를 지키면서 빨라지는가?

## 2. 동작 원리와 구현

- **CUDA EP 옵션(A)**: `cuda_ep_options`로 옵션을 하나씩 바꿨다.
  - cuDNN 최대 workspace
  - arena 확장 전략(2의 거듭제곱 ↔ 요청 크기)
  - Conv 알고리즘 탐색(EXHAUSTIVE ↔ HEURISTIC)
  - `gpu_mem_limit`은 BFC arena만 제한하므로 쓰지 않았다.
- **출력 축소(C)**: 파생 ONNX가 프레임마다 다음만 돌려준다.
  - 돌려주는 값: argmax 클래스·값, 공백 외 최선 클래스·값, 공백 확률, float64 행 합. 공백 bias greedy에 필요한 정보는 이것뿐이다.
  - opset 7 노드만 추가했다.
  - greedy 전용 빠른 경로다. beam, selective, calibration, debug 경로는 원본을 쓰고, 다른 디코더로 쓰려 하면 거부한다(승인 §8 경로 구분).
- **정밀도(EXP-008)**:
  - FP16: `float16.convert_float_to_float16`(keep_io_types).
  - INT8: 원본 opset 7을 `onnx.version_converter`로 opset 13으로 올린 뒤 동적 양자화 / 정적 QDQ(MinMax, Percentile)를 적용했다. opset13 변환은 원본과 출력이 같다.
  - 원본 FP32는 그대로 두고 해시를 검증한다. 파생본마다 JSON 기록을 남긴다.
  - calibration 데이터는 Tuning의 DocLayNet·smoke뿐이다(KDoc 금지).
- **배치(EXP-005/006)**: 배치 크기 12/16과 폭 버킷(64 px 배수).

## 3. 기존 기술과 그 문제점 / 4. 검토한 대안

| 대안 | 기대 | 결정 |
|---|---|---|
| TensorRT EP | Conv 가속 | 사용 금지(이번 단계 지시). 향후 다른 GPU·TRT에서 재검토 |
| IOBinding | 전송 감소 | 전송 비중 7–8%(R-006 E4)라 제외 |
| TopK(k) 출력 축소 | 표준 연산 | 원본 opset 7의 TopK-1은 동률 순서를 정의하지 않는다. 그래서 ArgMax / 마스킹 ArgMax로 대체했다 |
| QAT / 더 큰 calibration | INT8 정확도 | 범위 밖(학습). 이번 결과(§6.2)가 상한을 보여 준다 |

## 6. 실험

모든 지연 판정은 교차 순서 반복 run으로 했다(Stage B에서 잰 run 간 변동이 근거). GPU 데스크톱 앱 23개가 켜져 있었다(D5-b). VRAM은 WDDM이라 장치 전체 NVML 값이다.

### 6.1 EXP-007 ORT 최적화

**A. VRAM 원인**

방법:

- 새 프로세스로 3회씩 단계를 분해했다(`ocr_vram`, 6페이지). 단위는 유휴 대비 MB다.
- legacy 전체 실행은 설정마다 새 프로세스로 돌렸고, 순서를 바꿔 3라운드 반복했다.

| 설정 | det 첫 실행 | det peak | rec warm | rec bs16 | legacy 전체 peak Δ (기본 대비) | 페이지 P50 (기본 대비) |
|---|---|---|---|---|---|---|
| 기본(EXHAUSTIVE, max workspace, 2^n arena) | 1,180 | 2,215 | 2,437 | 3,277 | 4,718–4,857 MB | – |
| A1 workspace 끔 | −8% | −4% | −4% | −4% | −0.0 ~ +0.5% | +0.1 ~ +0.5% |
| A2 arena kSameAsRequested | **−30%** | **−39%** | **−33%** | −9% | −2.1 ~ +5.1% | −0.7 ~ +0.8% |
| A3 HEURISTIC | ≈0 | ≈0 | ≈0 | ≈0 | −1.7 ~ +3.4% | −2.3 ~ +2.5% |

- 모든 설정·라운드에서 페이지 텍스트가 기본과 같았다(112/112).
- **판정**:
  - cuDNN workspace와 알고리즘 탐색은 VRAM 과다의 원인이 **아니다**.
  - 2의 거듭제곱 arena는 초기·중간 단계를 30–39% 부풀린다. 하지만 긴 실행의 peak는 그대로다.
  - 따라서 peak는 실제 최대 할당이 정한다. 큰 KDoc 페이지의 원해상도 det 입력과 rec 배치로 보인다(**가설**, 미검증).
  - 메모리 기준(−20%)을 넘는 설정이 없어 A4(조합)는 돌리지 않았다.

**B. CPU 스레드** (dev 2 run을 역순으로, legacy 1 run)

| 설정 | 페이지 P50 (기본 대비) | 짝 중앙값 | 텍스트 |
|---|---|---|---|
| 8 | −13.7 / −13.3 / −14.3% | −14.8 / −14.1 / −15.0% | 동일 |
| **12** | **−19.3 / −21.7 / −18.4%** | −23.4 / −19.8 / −15.4% | 동일 |

- 사전 등록 CPU 기준(−10%, 2 run 이상)을 충족한다.
- 이 PC의 하이브리드 CPU(8P + 12E)에 종속된 설정이다. 사전 등록 규칙대로 **Optional**이다(`dococr-cpu@EXP-007/b_t12` 또는 `intra_op_threads=12`).
- ORT 기본값은 물리 코어 전부(20)를 쓴다. 그래서 E-core가 끼어 느려진다.
- **이 PC(i7-14700F, 8P+12E)의 하드웨어 종속 권장값: `intra_op_threads=12`**(코디네이터 2026-12-02). 기본값은 바꾸지 않는다(이식성). 다른 CPU에서는 다시 재야 한다.

**C. 인식 출력 축소**

- **정보 보존을 확인했다.**
  - legacy 9페이지 459줄에서 CPU·CUDA 모두 텍스트와 점수가 비트 단위로 같았다.
  - legacy 전체 3라운드 112/112, dev CPU 51/51 페이지 텍스트가 같았다.
  - 추가 노드는 모두 CUDA EP에서 돌았고 Memcpy는 없었다.
- KDoc 디코딩은 79 → 10 ms/page(−87%)로 줄었다.
  - 하지만 그래프 안 float64 행 합(Cast(double))이 rec_infer를 +25 ms 늘렸다.
  - 결과: 페이지 P50 −1.9 ~ −2.7%(기준 −5% 미달), VRAM +10–12%, CPU에서는 오히려 느림(+2 ~ +7%).
- **Rejected**(기본값 아님). 경로는 opt-in(`rec_output="reduced"`)으로 남긴다.
- 점수 비트 동치를 포기하고 float32 행 합을 쓰면 더 싸질 수 있다. 그렇게 하려면 새 버전으로 사전 등록해야 한다.

### 6.2 EXP-008 FP16 / INT8

빌드 점검(원본 대비, calibration 입력 8개):

| 변형 | det 이진 픽셀 일치 | rec 프레임 argmax 일치 |
|---|---|---|
| opset13 (INT8의 바탕) | 100% (최대 차 0) | 100% (최대 차 1.6e-6) |
| FP16 | 98.9% | 99.84% |
| INT8 동적 | 78.7% | 90.2% |
| INT8 정적 MinMax | 95.4% | 87.2% |
| INT8 정적 Percentile | 98.9% | 93.0% |

dev 측정:

| 변형 | 장치 | 속도 (짝 중앙값) | 정확도 (dev, 기본 대비) | 판정 |
|---|---|---|---|---|
| FP16 rec | CUDA, 3 run | rec_infer **+5.4 / +13.3 / +5.4%**(느림) | 페이지 텍스트 25/51 동일, KDoc +0.38pt [−0.99, +1.74] | Rejected |
| FP16 det | CUDA | det_infer −32 ~ −36%, 페이지 P50 +2.4 ~ +8.9% | 페이지 텍스트 6/51 동일(박스가 바뀜), KDoc −1.92pt [−5.76, +3.65] | Rejected |
| FP16 둘 다 | CUDA | P50 +7.2 ~ +10.9% | KDoc −2.68pt [−7.18, +3.23] | Rejected |
| INT8 동적 | CPU, 2 run | P50 +51 / +57%(느림) | KDoc **−41.4pt** [−55.2, −28.3], smoke CER +89.6pt | Rejected |
| INT8 정적 v1 | CPU | – | 최종 Softmax까지 양자화돼 출력이 분포가 아니다 → 인식기 로드 검사가 거부(측정 불가) | 측정 불가(Rejected) |
| INT8 정적 v2 MinMax(출력 float) | CPU | P50 −55 / −49% | KDoc **−49.8pt**, GT-crop 줄 정확 0.709 → 0.045 | Rejected (출력이 대부분 틀려서 빠름) |
| INT8 정적 v2 Percentile | CPU | P50 −4.0 / −1.7% | KDoc **−28.7pt** [−39.9, −19.4], smoke CER +5.1pt | Rejected |

- FP16 실행 중 cuDNN frontend가 "No execution plans support the graph"를 보고했다. FP16 그래프 일부가 대체 커널로 돈 것으로 보이고, 이것이 FP16이 느린 이유로 추정된다.
- **공백 보정과의 상호작용**(GT-crop dev 623줄):
  - FP16 rec: 8줄이 바뀌었다(망가짐 1, 고침 0). 공백 재현율·정밀도는 그대로다.
  - INT8: 공백 재현율이 떨어진다(0.857 → 0.785, Percentile).

### 6.3 EXP-005+006 배치·폭 버킷 (legacy 전체, 설정마다 새 프로세스, 3라운드)

| 설정 | P50 (기본 대비) | peak VRAM | 기본 대비 바뀐 줄 (10,999줄 중) | 정확도 |
|---|---|---|---|---|
| bs12 | −5.0 / −1.7 / −0.6% | +10–11% | 98 | KDoc −0.73pt [−1.98, 0.0] |
| bs16 | −6.1 / +0.9 / +1.8% | **+26–33%** | 197 | 모두 CI 0 포함 |
| 폭 버킷 64 | −9.5 / +0.6 / −0.7% | −1 ~ 0% | 83 | 모두 CI 0 포함 |
| bs1(참조) | +69 ~ +75% | −8% | 202 (1.8%) | 모두 CI 0 포함 |

- 라운드 0에서는 기본도 라운드 1–2보다 8–9% 느렸다. 한 라운드에서만 본 이득은 잡음이다.
- 사전 등록 종료 규칙("EXP-007 이후 지연 차이 5% 이내면 효과 없음")에 따라 **Rejected**다.
- 배치 구성(패딩 폭)이 줄의 1–2% 텍스트를 바꾼다. EXP-003의 2%와 같은 크기이고, 정확도 효과는 측정되지 않는다.

## 7. 실패 원인과 한계

- VRAM peak의 실제 구성(어느 텐서가 peak를 만드는지)은 분해하지 못했다. ORT가 arena 내부를 노출하지 않고, WDDM에서는 프로세스별 측정이 안 된다.
- FP16과 INT8은 이 GPU(RTX 3050), ORT 1.32, 모바일 모델 조합에서 얻은 결론이다.
  - 다른 GPU나 TensorRT에서는 다를 수 있다.
  - INT8 calibration은 작았다(32페이지, Percentile은 det 6타일·rec 8배치). histogram calibration이 모든 활성화를 RAM에 보관해 32 GB가 부족했다.
- ORT 1.32 도구의 문제를 발견했다.
  - `CalibMaxIntermediateOutputs`는 상한에 닿으면 수집분을 버린다.
  - Percentile calibration은 입력 shape가 같아야 한다.
  - 둘 다 우회하고 기록했다.
- 모든 지연은 데스크톱 GPU 앱이 켜진 상태에서 재고 교차 반복으로 완화했다.

## 8. 결론

| 실험 | 상태 | 핵심 |
|---|---|---|
| EXP-007 A (CUDA EP 옵션) | Rejected | VRAM 과다 원인 가설 3개 중 2개 기각, arena는 초기 단계만 영향 |
| EXP-007 B (CPU 스레드) | **Optional** | 12스레드 −18 ~ −22%, 출력 동일, 하드웨어 종속 |
| EXP-007 C (출력 축소) | Rejected (opt-in 경로 유지) | 정보 보존·출력 동일, 그러나 −2%·VRAM +12% |
| EXP-008 FP16 / INT8 | Rejected | FP16은 느리고, INT8은 정확도가 붕괴한다 |
| EXP-005+006 | Rejected (효과 없음) | 5% 기준 미달, 배치 16은 VRAM +30% |

**기본 설정 변경 후보는 없다.** v0.2-B가 그대로 기준이다.

## 9. 설명 체크리스트

- [x] VRAM이 왜 많은가? cuDNN workspace·알고리즘 탐색 때문이 아니다. arena 확장 방식은 초기 단계만 부풀린다. peak는 실제 최대 할당이 정한다(가설).
- [x] 공백 보정에 필요한 정보만 받아 오면? 정보는 완전히 보존되지만, 그래프 안의 정확한 행 합 비용 때문에 전체 이득은 2%다.
- [x] FP16 / INT8은? 이 조합에서는 FP16이 느리고, INT8은 정확도가 무너진다.
- [x] CPU에서 쉽게 얻을 수 있는 것은? 스레드 12(이 PC)로 약 20%다.
