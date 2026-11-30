# Evaluation Harness & Benchmark Design

- 상태: 설계 v0.1. CER, WER, EM만 구현되어 있다 (✅ `evaluation/metrics/text.py`).
- **이 문서에는 아직 측정값이 없다.** 측정 결과는 `evaluation/reports/`에 실행 메타데이터와 함께 저장한다.

## 1. 원칙

1. 비교할 때는 문서, 하드웨어, 런타임 버전, 설정을 모두 동일하게 맞춘다.
2. 모든 실행에 다음을 기록한다. 기록이 빠진 결과는 리포트에 넣지 않는다.
   - `run_id`
   - git commit, config hash
   - 모델 ID와 리비전 해시
   - 하드웨어: CPU, GPU, 드라이버, RAM
   - OS, Python, 주요 패키지 버전
3. Cold(프로세스 시작과 모델 로드 포함)와 Warm(로드 이후)을 분리해 측정한다. Warm은 최소 3회 반복하고, 반복 횟수는 설정할 수 있다.
4. **실패한 문서는 평균에서 빼지 않는다.**
   - 텍스트 지표: 출력 전체를 삭제한 것으로 처리한다 (errors = ref length).
   - 구조 지표: 0점으로 처리한다.
   - Failure Rate는 별도 지표로 보고한다.
5. 모델마다 confidence의 척도가 다르므로 서로 직접 비교하지 않는다. calibration 이후 ECE로만 비교한다.
6. 결과는 데이터셋, 언어(ko / en / mixed), 문서 유형별로 따로 기록한다. 전체 평균은 참고용이다.
7. 실측값과 목표값을 다른 열로 구분한다.

## 2. 지표

| 분류 | 지표 | 구현 계획 | 상태 |
|---|---|---|---|
| 텍스트 | CER (음절 단위 NFC / 자모 단위 NFD), WER, Exact Match | 자체 구현 | ✅ |
| 레이아웃 | mAP50, mAP50:95, Precision, Recall | faster-coco-eval (Apache-2.0). 클래스 매핑 표를 버전 관리한다 | 📐 |
| 표 | TEDS, TEDS-S | **자체 재구현**: apted(MIT) + rapidfuzz(MIT). GPL `distance` 사용 금지 | 📐 |
| 표 | GriTS (Top / Con / Loc) | table-transformer의 MIT 코드를 vendoring | 📐 |
| 구조 | Reading Order (블록 순서 편집 거리, Kendall τ), Heading Hierarchy Accuracy | 자체 구현 | 📐 |
| 추출 | 필드 단위 EM, P / R / F1 | 자체 구현 | 📐 |
| 신뢰성 | Hallucination Rate, False Correction Rate, Error Detection P / R, ECE, Failure Rate | 자체 구현 (§4 정의 참조) | 📐 |
| 성능 | Cold/Warm latency, P50 / P95 / P99, pages/s, Peak RAM, Peak VRAM, GPU util, 모델 로딩 시간, E2E 시간 | psutil, NVML (pynvml, BSD), `time.perf_counter` | 📐 |
| 비용 | 페이지당 GPU 시간, 재시도 비용, 모델 호출 횟수 | Trace에서 집계 | 📐 |

## 3. 평가 데이터셋 (1차)

| 세트 | 용도 | 언어 | 라이선스 상태 |
|---|---|---|---|
| **KDoc-OCRBench-V2** (849 PDF, 56k tests) | 한국어 텍스트, 표, 헤더/푸터 | ko | COND (CC BY 4.0) |
| DocLayNet test (4,999) | 레이아웃 mAP | 주로 en | ALLOW |
| PubTabNet val / PubTables-1M test | 표 TEDS / GriTS | en | ALLOW / COND |
| olmOCR-bench | 영어 E2E 단위 테스트 | en | COND (ODC-BY) |
| **자체 KO/EN 세트** (구축 예정) | 공공·금융·계약·영수증, 혼합 언어, 스캔·카메라 촬영, 읽기 순서와 KV 라벨 | ko / en / mixed | 자체 소유. 공공누리 1유형 문서와 합성 문서로 구성 |
| OmniDocBench, MORE | 다국어 E2E 참고용 | zh / en / multi | **REVIEW**. 법무 승인 전에는 실행하지 않는다 |

데이터 위생 규칙:

- 평가셋과 학습셋을 `evaluation/datasets/<name>/manifest.json`에 SHA-256 목록으로 고정한다.
- 학습 파이프라인은 평가셋 해시 목록과 겹치는지 검사해 오염을 차단한다.
- 데이터셋 원본은 git에 넣지 않는다. manifest와 다운로드 스크립트만 버전 관리한다.

## 4. 신뢰성 지표 정의 (초안)

- **Hallucination Rate**: 출력 토큰(또는 필드) 중 정답에도 원본 OCR 근거에도 없는 비율.
  - 정렬 기반으로 측정한다. 정규화된 텍스트를 정렬한 뒤, 정답에 대응하지 않는 삽입만 센다.
- **False Correction Rate**: 검증 엔진이 수정한 항목 중, 수정 전에는 맞고 수정 후 틀린 비율.
- **Error Detection P/R**: 검증기가 `failed` / `uncertain`으로 표시한 요소와 실제 오류 요소(정답 비교)의 일치도.
- **ECE**: calibrated confidence 10-bin 기준.

## 5. Harness 구조 (Phase 1 구현)

```
docintel bench run   --suite configs/bench/<suite>.yaml   # pipeline × dataset × hardware
docintel bench report --run <run_id>                      # md/json 리포트
docintel bench compare --base <run_id> --head <run_id>    # regression gate
```

- Suite: 파이프라인 설정 목록 × 데이터셋 manifest × 반복 횟수.
- 실행 단위: 문서. 문서별 UDR, 지표, Trace를 `evaluation/reports/raw/<run_id>/`에 저장한다 (git 제외).
- Adapter는 `AdapterRegistry(profile=BENCHMARK)`로 등록한다. 경쟁사 클라우드 API는 공개 데이터셋에서만 실행한다.

## 6. Regression Gate

| 항목 | 기본 기준 (초기값, 조정 가능) |
|---|---|
| 정확도 (CER, TEDS, mAP 등) | 데이터셋·언어별로 base 대비 악화가 noise band를 넘으면 실패. noise band는 Warm 반복 측정의 95% CI로 정한다 |
| 처리 시간 P95 | +10% 초과 시 실패 |
| Peak RAM / VRAM | +10% 초과 시 실패 |
| 스키마 | `Document.model_json_schema()` diff가 breaking이고 MAJOR 버전을 올리지 않았으면 실패 |
| 다국어 | 언어별 지표 중 하나라도 실패하면 전체 실패 (평균으로 가리지 않는다) |
| 자가수정 부작용 | False Correction Rate 증가 시 실패 |

- 실패하면 자동 승인하지 않는다. 원인 분석 노트를 PR에 첨부해야 한다.

## 7. 첫 Baseline 계획 (Phase 1)

| 후보 파이프라인 | 구성 |
|---|---|
| P-A | pypdfium2 Native + PP-OCRv5-ko (ONNX) + Docling heron |
| P-B | Docling E2E (RapidOCR ko) |
| P-C | PaddleOCR-VL 0.9B (transformers, RTX 3050) |
| P-D (CPU 참고) | Tesseract kor + Docling heron |

- 1차 대상: KDoc-OCRBench-V2와 DocLayNet test의 샘플 하위셋(규모는 승인 후 결정)과 자체 세트 50페이지.

## 8. 구현 현황 (2026-11-30, Milestone 3)

| 구성요소 | 상태 | 검증 |
|---|---|---|
| CER/WER/EM (음절·자모) | ✅ | 단위 테스트 |
| mAP50, mAP50:95 (COCO bbox, area all, maxDets 100) | ✅ 자체 구현 | **pycocotools와 parity** (무작위 8케이스, 1e-6 이내) |
| TEDS / TEDS-S | ✅ 자체 구현 (Zhang–Shasha) | 수기 계산 케이스, **apted와 트리 편집 거리 parity** (무작위 15케이스) |
| Reading order (edit score, Kendall τ, block match) | ✅ | 단위 테스트 |
| Field EM / P / R / F1 | ✅ | 단위 테스트 |
| Latency P50/P95/P99, pages/s, cold start(새 프로세스), model load | ✅ | percentile은 numpy와 parity |
| Peak RAM (working set 샘플링), Peak VRAM (NVML 장치 사용량 증가분, 측정 방식 기록) | ✅ | WDDM 환경에서는 프로세스별 VRAM을 알 수 없어 장치 증가분으로 측정함 |
| Failure rate, 실패 문서를 평균에 포함 | ✅ | 테스트 (`test_benchmark_harness`) |
| 합성 smoke 데이터셋 (12종 × 2, tuning/eval 분리, 바이트 결정적, GT bbox 잉크 정합 검증) | ✅ | 테스트 |
| 공개 데이터셋 manifest (KDoc / DocLayNet / PubTabNet) | ✅ 메타데이터만 | 다운로드는 M4 |
| Multi-model region 기록 + DocRouter 레이블 유도 | ✅ 스키마·로직 | 실제 데이터 수집은 M4 이후 |
| CLI: `benchmark run/report`, `regression check`, `dataset build-smoke/verify` | ✅ | 통합 실행 |

현재 실측값은 B0(Native) 1개 시스템의 **합성 smoke** 결과뿐이다. 수치는 `docs/CHECKPOINT_PHASE1_M3.md`와 `evaluation/reports/`에 있다.
