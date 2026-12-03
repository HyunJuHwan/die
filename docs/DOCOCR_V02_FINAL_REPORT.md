# DocOCR v0.2 Final Report — Adaptive OCR Research & Optimization

- 일자: 2026-12-03
- 버전: **0.2.0rc1**. 로컬 태그 `v0.2.0-rc1`이고 push하지 않았다. 기본 설정은 커밋 `02fd392`에서 고정했다(`docs/DOCOCR_V02_FREEZE.md`).
- 요구서 §32 구조를 따른다. 근거 문서:
  - `docs/research/OCR_PERFORMANCE_COMPARISON.md`(Final Blind·Combined)
  - `OCR_EXPERIMENT_REPORT.md`(실험 표)
  - `OCR_OPTIMIZATION_RESEARCH.md`(주제별 설명)
  - `OCR_NUMERICAL_PARITY.md`, `OCR_FAILURE_CASES.md`, `DOC_RUNTIME_MIGRATION_NOTES.md`
  - 단계별 체크포인트 A–E, 라이선스 감사 `docs/LICENSE_AUDIT_DOCOCR_V02_RC1.md`
- RC 전 독립 리뷰(D8)는 코디네이터가 붙인다.

## 0. 한 줄 요약

- **v0.2는 같은 모델·같은 속도로 한국어 실문서의 원문 재현을 크게 올렸다.**
  - 개발 중 한 번도 열지 않은 Final Blind KDoc에서 엄격 presence가 0.431에서 **0.586(+15.6pt, 95% CI [+9.6, +24.0])**이 됐다.
  - 영어 출력은 v0.1과 같다.
  - 페이지 지연 차이는 legacy_full repeat 3 run(같은 run, 같은 페이지 짝 중앙값) 기준 CUDA −0.0%, CPU +0.7%다(KDoc 페이지 +2–3%). dev·validation(repeat 1)은 지연 근거로 쓰지 않는다.
  - 부작용: legacy 한글 줄 3,318개 중 602줄이 바뀌었다(공백만 592). **10줄은 문자가 1–2개 빠졌다**(한 프레임 문자가 공백 프레임으로 바뀜, `OCR_FAILURE_CASES.md` §1).
- 지표 정의: KDoc **엄격 presence** = 사람이 검증한 `text_present` test 중, test 문자열이 페이지 출력(줄을 개행으로 이은 텍스트)에 정규화 후 부분문자열 편집 거리 `max_diffs` 이하로 나타나는 비율(공백 포함, Myers 근사 매칭). **공백 무시 presence**는 양쪽에서 공백을 지운 같은 계산.
- 이득은 한국어 띄어쓰기 보정 하나(EXP-004 V2′)에서 온다. 나머지 10개 최적화 실험은 사전 등록 기준을 넘지 못했고, 그 원인을 기록했다.

## 1. Baseline Summary

| 시스템 | KDoc 엄격 presence (legacy 48p) | 같은 가중치 대비 | KDoc P50 (ms) | 비고 |
|---|---|---|---|---|
| 공식 PaddleOCR GPU (paddle 3.3.1) | 47.4% | 기준 | 642 | R-007 / R-010, repeat 3. **별도 세션(2026-12-01) 참고값** |
| 공식 PaddleOCR CPU | 47.4% | 같음 | 25,769 | oneDNN 꺼짐(버전 충돌), repeat 1 — 속도 비교 제외 |
| RapidOCR 3.10 CPU (같은 ONNX) | 48.2% | 같은 수준 | 3,097 | R-007 §5.1 |
| **DocOCR v0.1** CUDA / CPU | 47.4% | 같음(텍스트 93–94% 줄 일치, 차이는 좌표 정수화) | 823 / 2,596 | Frozen v0.1, 깨끗한 커밋에서 비트 단위로 재현(R-010) |

v0.1의 결론은 "같은 가중치, 같은 정확도, 독립 구현"이다. 남은 차이의 원인은 좌표 정수화(EXP-003)로 확인했다.

## 2. Optimization Summary (실험별)

자세한 내용은 `OCR_EXPERIMENT_REPORT.md`에 있다. 모든 실험은 결과 전에 사전 등록했고, Tuning에서 탐색하고 Validation에서 판정했다.

| 실험 | 가설 (요약) | 결과 | 개선량 | 실패 원인 | 채택 |
|---|---|---|---|---|---|
| EXP-004 V2′ 공백 bias | 한국어 공백 누락을 CTC 공백 클래스 bias로 고친다 | validation +12.46pt [+7.29, +18.15], blind +15.56pt | KDoc +12–16pt, 비용 +2–3% | – (영어 Inconclusive, β 격자 끝) | **Adopted** |
| EXP-004 선택적 beam | 불확실한 줄만 beam | +5.9pt, +0.6 s/page | – | 비용 | Optional |
| EXP-003 crop 경계 | 정수화가 불일치 원인, 여백으로 불안정 −30% | 원인 확인, 정책 −25% | – | 여백 효과가 GT 관례에 따라 반대 | Rejected(정책) |
| EXP-009 적응형 해상도 | CPU −30%, 정확도 유지 | −28%, smoke 악화 | – | 국소적인 작은 글자 | Rejected / 영역 단위 Deferred |
| EXP-002 DB 격자 | E2E 개선 | validation 개선 없음, DocLayNet 악화 | – | winner's curse | Rejected |
| EXP-007 ORT | VRAM 원인 검증, 스레드, 출력 축소 | 원인 2개 기각, CPU 12스레드 −20%, 출력 축소 −2% | CPU −20% | 하드웨어 종속 / 행 합 비용 | Optional(스레드), Rejected |
| EXP-008 FP16/INT8 | rec −30% / 정확도 유지 | FP16 느림, INT8 −29 ~ −50pt | – | cuDNN 계획 없음 / CTC 마진 손실 | Rejected |
| EXP-005+006 배치 | 지연·VRAM 개선 | 기준 미달 | – | – | Rejected |
| EXP-010 calibration | 과신을 2-파라미터 보정으로 | 실문서 ECE −75 ~ −85%, 합성 효과 없음 | ECE | 사전 등록 Adopted 조건 미충족 | Optional(출력에 넣지 않음, 주인 결정 대기) |
| EXP-011 selective retry | 낮은 confidence 줄만 다시 읽기 | 고친 것 없음, 오수정 | – | confidence가 변형 비교 기준이 못 됨 | Rejected |
| EXP-001 품질 적응 전처리 | – | 실행 조건 미충족 | – | – | Deferred |

## 3. Final Comparison (실측, 고정 커밋)

| 비교 | v0.1 | v0.2 | 근거 |
|---|---|---|---|
| **Final Blind KDoc 엄격 (44그룹)** | 0.431 | **0.586** (+15.56pt [+9.62, +24.00], MDE 10.45) | 1회 개봉 |
| Final Blind 영어(1문서) | CER 0.0020 | 0.0020(출력 동일) | 결론 불가 |
| validation KDoc 엄격 (43그룹) | 0.393 | 0.518 (+12.46pt [+7.29, +18.15]) | |
| legacy KDoc 엄격 / 숫자 | 0.475 / 0.300 | 0.602 / 0.491 | |
| legacy DocLayNet aligned CER | 0.1809 | 0.1809(동일) | |
| legacy smoke CER (합성) | 0.117 | 0.082 (−3.47pt [−6.93, −1.00]) | |
| **CPU vs CPU** 지연 (짝 중앙값) | – | +0.7% (KDoc +2.0%) | legacy_full repeat 3 run `c3f205`만 |
| **GPU vs GPU** 지연 (짝 중앙값) | – | −0.0% (KDoc +3.4%) | legacy_full repeat 3 run `c3f205`만 |
| Accuracy vs Latency | KDoc 47.4% @ 823 ms (CUDA) | **60.2% @ 886 ms** | 같은 지연대에서 +12.8pt |
| RAM / VRAM | RSS 2.2 GB(CUDA) / 4.1 GB(CPU), VRAM Δ 4.8 GB | 같은 수준 | 장치 전체 측정(WDDM) |
| 언어별 | 한국어 실문서·합성·혼합 개선, 영어 동일 | | §3 표 |
| 문서 유형별 | KDoc Reports +18.9pt, Statistics +17.9pt, Manuals +15.8pt, Notices +5.7pt. 합성 scanned·low_res CER −23 ~ −26pt | | `OCR_PERFORMANCE_COMPARISON.md` §3 |

재현성:
- v0.1 동등 설정은 Frozen v0.1을 텍스트·좌표 112/112 그대로 재현한다.
- v0.2 기본값은 v0.2-B Baseline을 112/112 재현한다.
- CPU와 CUDA는 정확도 지표가 같다.

## 4. Independent Research Results (분류)

| 분류 | 항목 |
|---|---|
| **기존 경쟁 기술과 같은 구현** | PP-OCRv5 파이프라인(DB 검출, 원근 crop, CTC greedy), ORT 실행 경로, prefix beam search(Hannun et al.), Platt / isotonic calibration, FP16 / INT8 변환(ORT 도구) |
| **기존 알고리즘을 개선한 구현** | float 좌표 유지(정수화 제거, 공식 대비 불일치 원인 규명), OpenCV·pyclipper 없는 볼록 오프셋 unclip과 min-area-rect, fused 전처리(3.5배, 메모리 −58%), 공백 bias greedy의 빠른 경로와 정식 정의(정규화 전 가중치 argmax, 출력 비트 동일 증명), 출력 축소 파생 그래프(공백 보정 정보 보존을 증명한 greedy 전용 경로) |
| **자체 설계한 알고리즘·방법** | 문자 체계 조건부 공백 bias(bias 없는 greedy의 한글·자모 여부로 분기, KDoc 없이 β 선택), 평가 프로토콜 v0.2(5역할·봉인 blind·문서 그룹 bootstrap·MDE·사전 등록 레지스트리), 줄 박스가 없는 실문서의 calibration 평가용 presence-test proxy, 단계별 Golden Artifact·parity 체계 |
| **신규성이 확인되지 않은 연구 후보** | CTC 출력의 클래스별 log-prior 보정(ASR의 blank penalty·LM prior와 유사, 한국어 OCR 공백에 적용한 선행 사례는 조사하지 않음), crop 불일치를 오류 신호로 쓰기(test-time augmentation 불확실성 계열), 변형 간 비교 가능한 confidence(EXP-011 실패가 보여준 과제) |

## 5. 오픈소스 기여 후보

기존 목록 `OSS_CONTRIBUTION_CANDIDATES.md`(OSS-01 ~ OSS-11)에 v0.2 결과를 더한다.

- **OSS-12** PaddleOCR / RapidOCR: 한국어 공백 bias 옵션(1 파라미터, greedy 경로, 출력 비트 동일한 빠른 경로). 근거는 R-013과 Final Blind +15.6pt.
- **OSS-13** onnxruntime.quantization:
  - `CalibMaxIntermediateOutputs`가 상한에 닿으면 범위를 계산하지 않고 수집분을 버린다.
  - Percentile calibration이 shape가 다른 입력에서 실패한다.
  - 둘 다 재현 코드를 만들어 Issue로 낸다(1.32에서 관찰, 최신 버전 확인 필요).
- **OSS-14** 평가 방법: 줄 박스가 없는 presence-test 벤치마크에서 confidence calibration을 평가하는 proxy. 문서·도구로 공개한다(라이선스 결정 후).
- 외부 활동은 하지 않았다. 모두 주인 승인이 필요하다.

## 6. Next Milestone — DocRuntime v0.1

`docs/research/DOC_RUNTIME_MIGRATION_NOTES.md`에 있다.

| 항목 | 요약 |
|---|---|
| C++로 이식할 알고리즘 | det 전처리, DB 후처리, geometry, crop(DLT), rec 전처리·배치, CTC greedy + 공백 bias(정식 정의), 후처리(NFC, 중복 제거, 읽기 순서) |
| Python Reference | 고정 커밋 `02fd392`의 모듈·함수(표로 1:1 대응) |
| Golden Tensor / Output | EXP-003-A 9페이지 Golden Artifact(v0.2 디코딩으로 재생성 필요), legacy 112페이지 줄 출력, 디코딩 테스트 벡터 |
| Numerical Parity | 단계별 허용 오차(`OCR_NUMERICAL_PARITY.md` §4). float 좌표, float64 DLT, 공백 bias 레이블 비트 동일 |
| Memory Ownership | 호출자 이미지 view, 세션 소유 재사용 버퍼, 페이지 결과 move, ORT arena는 세션 단위 |
| Threading | intra-op 설정 노출(하이브리드 CPU 주의), 페이지 파이프라이닝, 배치 구성 규칙 고정(결정성) |
| Runtime Bottlenecks | CUDA rec_infer 약 60%, Python 후처리 약 16% + 공백 디코딩, CPU det·rec 각 약 45%, CPU 공백 디코딩 +91 ms/page(KDoc) |
| C++ SDK 후보 | `Engine::create / ocr / describe`, 설정·결과 구조체가 Python과 1:1, pybind11로 parity 테스트 공유 |

## 7. 향후 과제

- **KDoc 활용 확대**(보정 학습·calibration). 이번에는 주인 결정으로 하지 않았다.
- **영어 실문서 평가셋 보강**: Final Blind 영어가 1문서다. 추가 다운로드는 별도 승인이 필요하다.
- **β_ko 범위 확장**: +2.0이 격자 끝이다. 새로 사전 등록하고 KDoc은 쓰지 않는다.
- **FP16·TensorRT 재검토**: 다른 GPU 또는 TRT EP에서 한다. 이번 Milestone에서는 하지 않았다.
- **retry 재설계**: crop 불일치 트리거, 변형 간 비교 점수.
- **한국어 실문서 줄 단위 GT(소량)**: calibration·retry 평가의 한계를 없앤다.
- 사전 밖 문자(「」 ○ 원문자 등) → v0.3 모델 연구(Character Coverage, Head Expansion, CTC Vocabulary, Synthetic Data).
- 영역 단위 재검출(EXP-009 Deferred), KDoc 누락 7건의 사람 검토.

## 8. 완료 조건 (요구서 §31) 점검

| 조건 | 상태 | 근거 |
|---|---|---|
| 재현 가능한 v0.1 Baseline | ✅ | R-010, Stage E 112/112 재현 |
| 공식 PaddleOCR·경쟁 구현 비교 | ✅ | R-007, R-008, §1 |
| 실제 OCR 오류 분석 | ✅ | R-011, `OCR_FAILURE_CASES.md` |
| Crop Boundary 원인 분석 | ✅ | R-012 |
| Numerical Parity 검증 체계 | ✅ | `OCR_NUMERICAL_PARITY.md`, Golden Artifact |
| 단계별 Profiling | ✅ | R-006, R-010 §4.2, R-016 |
| 실험별 정확도·성능 비교 | ✅ | `OCR_EXPERIMENT_REPORT.md` |
| 검증된 개선 알고리즘 | ✅ | EXP-004 V2′(validation + Final Blind) |
| Adaptive OCR 연구 결과 | ✅ | R-014(적응 해상도), R-017 |
| Confidence·Retry 연구 결과 | ✅ | R-017 |
| 다국어 Regression Test | ✅ | §3, `OCR_PERFORMANCE_COMPARISON.md` §2–3 |
| 전체 테스트 통과 | ✅ | Stage E 체크포인트 QG |
| 라이선스 감사 | ✅ (product 프로필 미해결 사항 별도 보고) | `LICENSE_AUDIT_DOCOCR_V02_RC1.md` |
| 실행 가능한 DocOCR v0.2 | ✅ | `docintel ocr run`, 0.2.0rc1 |
| 기술 연구 보고서 | ✅ | R-009 ~ R-017 + §27 문서 |
| 오픈소스 기여 후보 | ✅ | §5 |
| C++ Native Runtime 이식 계획 | ✅ | §6 |
