# DocOCR v0.2.0-rc1 라이선스 감사 — Product Profile(D6) 근거와 미해결 사항

- 일자: 2026-12-03
- 대상: 고정 커밋 `02fd392`(0.2.0rc1) 기준. 원장은 `docs/LICENSE_INVENTORY.md`, 정책은 `docs/LICENSE_POLICY.md`
- 결론:
  - RC는 **benchmark 프로필**로 낸다.
  - Product License Gate는 그대로 두었다(우회·완화 없음). PP-OCRv5 ONNX 카드가 결정 A1 전까지 `partial`이라 **product 프로필은 계속 막혀 있다**(테스트로 고정, ADR-0012).
- 이번 프로젝트의 라이선스 정책은 미정이다(CLAUDE.md). "proprietary"나 "open source"로 표기하지 않는다.

## 1. 자동 감사 (실측)

| 환경 | 결과 |
|---|---|
| core env (`uv run python -m document_intelligence.cli.main license audit`) | 25 배포판, 플래그 0, unknown 0 |
| ML env (`.venv-ml`) | 63 배포판, 플래그 0, unknown 0 |
| `scripts/check_wheel.py` | OK (product wheel에 ML 런타임·benchmark 의존성 없음) |
| `.venv-ref`(공식 PaddleOCR 참조 실행 전용, git 제외, 제품 미포함) | 73 배포판 중 플래그 2(python-bidi LGPL, crc32c LGPLv2+, 둘 다 전이 의존성). product 패키지는 import하지 않는다(architecture test). 재배포하지 않는다 |
| NVIDIA CUDA/cuDNN 런타임 DLL | 자동 감사에 나타나지 않는다(패키지 메타데이터에 NVIDIA 항목 없음). 근거는 아래 두 행이다 |

**NVIDIA 런타임: benchmark 전용, 재배포 제외**

- ML env의 CUDA EP는 `onnxruntime.preload_dlls()`로 pip 패키지(torch 포함)의 NVIDIA DLL을 찾는다.
  - `docs/LICENSE_INVENTORY.md` §G.1의 **torch 2.15.0+cu132 행**: COND. Windows CUDA wheel이 NVIDIA CUDA/cuDNN 런타임 DLL을 내장한다. NVIDIA 라이선스를 따르고, 재배포는 Phase 5 패키징 검토 대상이다.
- 공식 GPU 참조 환경(`.venv-ref-gpu`):
  - LICENSE_INVENTORY의 **nvidia-cuda-runtime-cu12 / nvidia-cudnn-cu12 외 행**: "NVIDIA Proprietary Software", COND(benchmark), **재배포 안 함**.
- 두 런타임 모두 product wheel에 들어가지 않는다(`scripts/check_wheel.py` OK). 이 RC는 이들을 배포하지 않는다.
- product 배포에 GPU 런타임을 포함하려면 NVIDIA SLA 재배포 조건을 따로 검토해야 한다.
- **A1(가중치)과 별개로 product 프로필 차단은 그대로 유지한다.**

Stage E 게이트 로그: `evaluation/reports/raw/v02-stageA/gate-stageE-final/`

## 2. 구분별 정리 (D6: 코드 / 가중치 / 원천 학습 데이터 / 배포 조건 / 파생 아티팩트)

| 구분 | 항목 | 라이선스 | 상태 | 근거·미해결 |
|---|---|---|---|---|
| 코드 | DocOCR 엔진(ADR-0012 독립 구현) | 프로젝트 라이선스 미정 | – | 외부 코드를 복사하지 않았다. PaddleX/RapidOCR은 사양만 참고(Apache-2.0)했고 출처를 문서에 적었다 |
| 코드 | 런타임 의존성: onnxruntime(-gpu) MIT, numpy BSD, opencv-python-headless Apache-2.0, onnx Apache-2.0 | 허용형 | ALLOW | 자동 감사 플래그 0 |
| 가중치 | PP-OCRv5 mobile det `e6f4fa85`, korean mobile rec `5c6f574b`(PaddlePaddle HF ONNX 배포본) | Apache-2.0(카드 메타데이터) | ALLOW(benchmark), **product: `partial` 차단** | 카드 표기만으로 상업 이용 조건을 확정하지 않는다(D6). **미해결 A1**: 원천 학습 데이터 조건, ONNX 변환본의 배포 조건 확인 |
| 원천 학습 데이터 | PP-OCRv5 학습 데이터 | 비공개(카드에 명시 없음) | 미확인 | **미해결**: Paddle 측 학습 데이터 구성·제한. 확인 전까지 product 승인 근거가 부족하다 |
| 파생 아티팩트 | 출력 축소 rec(`inference.reduced.v1.*`), opset13·FP16·INT8 변형(EXP-007/008) | 원본과 같다(Apache-2.0) | 실험 전용, 기본 경로에서 쓰지 않음 | `models/derived/`(git 제외), 원본·출력 SHA-256과 변환 설정을 JSON으로 기록. 재배포하지 않음 |
| 평가 데이터 | KDoc-OCRBench-V2 @e94ba5be(legacy 48 + pool 178) | annotation CC BY 4.0 © ONTHEIT. 문서: 이용허락범위 제한없음 / 공공누리 1유형(출처 표시) | COND(평가·튜닝 전용) | 학습·calibration 적합에 쓰지 않았다(주인 결정 2026-12-01). 이미지·원문은 저장소에 없다(D9). 외부 전송 없음 |
| 평가 데이터 | DocLayNet v1.2 test shard @0daf9310 | CDLA-Permissive-1.0 © IBM | ALLOW | 평가·Tuning·calibration 적합(EXP-010)에 사용 |
| 평가 데이터 | smoke / smoke_calib(합성, 생성기 docintel-synth) | internal(생성), 폰트 NanumGothic SIL OFL 1.1 | ALLOW | 합성 데이터임을 모든 보고에 표기 |
| 모델 산출물 | EXP-010 calibrator(`experiments/EXP-010-confidence-calibration/calibrators.json`) | 숫자 파라미터만(원문 없음) | 실험 전용 | KDoc 미사용 적합. 기본 출력에 쓰지 않음 |

## 3. Product Profile 승인에 필요한 것 (미해결)

1. **A1 결정**: PP-OCRv5 ONNX 가중치의 상업 이용 근거. 다음 셋을 확인하고 문서 근거를 남긴다.
   - 카드 라이선스(Apache-2.0)와 원 저장소(PaddleOCR) 라이선스가 일치하는지
   - 학습 데이터 제한이 가중치 이용에 미치는지
   - ONNX 변환 배포본의 조건
2. **NOTICE·attribution 묶음**: Apache-2.0 고지, 공공누리 1유형 출처(평가에만 쓰므로 배포물에는 포함하지 않음).
3. **파생 모델 배포 정책**: 지금은 실험 전용이다. 배포하려면 원본 고지 유지와 변경 표시가 필요하다.
4. **프로젝트 라이선스 결정**(주인): 공개 범위가 정해지지 않았다.

이 항목들은 RC 시점의 별도 보고 대상이다(D6). 코디네이터 리뷰 후 주인이 결정한다.
