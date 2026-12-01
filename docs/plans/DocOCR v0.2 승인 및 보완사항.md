# DocOCR v0.2 — Execution Plan Approval & Research Amendments

2026-12-01 작성된 DocOCR v0.2 실행 계획서와 Item #15의 내용을 검토하였다.

실제 저장소 및 v0.1 측정 결과를 기반으로 작성한 실행 계획의 기본 방향을 승인한다.

기존 DocOCR v0.2 요구서 §1~32와 실행 계획서를 유지하고, 아래 승인 결정 및 보완사항을 반영하여 Stage A부터 실제 개발을 시작한다.

계획서를 처음부터 재작성하거나 이미 구현된 기능을 다시 구현하지 않는다.

## 1. Decision Approval

### D1 — KDoc 추가 데이터 및 튜닝 활용

조건부 승인한다.

- 기존 원본 문서와 겹치지 않는 KDoc PDF 150~200페이지 추가 다운로드
- 예상 다운로드 용량 약 50~70MB
- 기존 다운로드 예산 내에서 진행
- 파일별 라이선스 및 출처 확인
- 기존 평가 전용 정책을 승인 범위에 맞게 수정
- LICENSE_INVENTORY 및 Dataset Manifest 갱신
- 원본 문서 단위 중복 검사

승인 범위는 OCR 파이프라인의 파라미터 튜닝 및 평가까지다.

모델 파인튜닝, 학습 데이터 재배포, 원본 문서의 외부 전송은 승인하지 않는다.

Confidence Calibration, 공백 logit bias 학습 및 INT8 Calibration은 단순 평가와 다른 데이터 활용에 해당할 수 있으므로 해당 용도가 라이선스와 내부 정책상 허용되는지 각각 확인한다.

허용 여부가 불명확하면 해당 용도에 KDoc을 사용하지 않는다.

### D2 — RapidOCR GPU

이번 Milestone에서 보류한다.

- 기존 RapidOCR CPU 결과 유지
- GPU 결과는 미측정 및 보류 사유 기록
- 가상환경 간 CUDA/cuDNN DLL 공유 방식은 사용하지 않음
- RapidOCR 및 RapidOCRLite의 코드와 알고리즘 분석은 계속 진행

동일 ONNX 모델과 동일 Execution Provider를 사용하더라도 전후처리, Runtime 설정, 배치 처리 및 메모리 관리가 다를 수 있다는 점을 유지한다.

DocRuntime 또는 후속 성능 검증 단계에서 GPU 비교를 다시 검토한다.

### D3 — Download Budget

기존 남은 다운로드 예산 약 1.2GB를 유지한다.

- 승인된 KDoc 추가 데이터
- 기존 작업에 필요한 소형 도구
- 라이선스 및 용량 확인 후 다운로드
- DOWNLOAD_LEDGER 갱신

다음은 승인하지 않는다.

- TensorRT 설치
- 불필요한 PaddlePaddle 버전 추가 설치
- 기존 가상환경 재구축
- 대규모 모델 및 데이터 다운로드
- 예산 초과 다운로드

### D4 — Official CPU Benchmark

공식 PaddleOCR CPU repeat 3 재측정은 생략한다.

기존 결과를 참고 자료로 활용하되 다음 제한을 명시한다.

- Repeat 1
- oneDNN 비활성화
- 최적화된 공식 CPU 성능을 대표하지 않음
- 동일 조건의 공정한 속도 우위 주장에 사용할 수 없음

### D5 — Smart App Control

현재 Windows 보안 설정을 유지한다.

- 최초 실패 결과 보존
- 실제 오류 로그 저장
- SAC 차단이 의심되는 경우 1회 재실행
- 최초 실패 및 재실행 결과 모두 기록
- SAC 외의 실패는 정상적인 테스트 실패로 처리

재실행 성공을 근거로 최초 실패 이력을 삭제하거나 무조건 정상으로 판정하지 않는다.

SAC 비활성화, Windows 보안 설정 변경, 시스템 전역 설정 변경은 승인하지 않는다.

### D5-b — GPU Desktop Applications

GPU 사용 앱과 백그라운드 부하를 기록한다.

Full Benchmark 전 사용자에게 필요한 앱 종료를 요청할 수 있다.

사용자 승인 없이 Chrome, Slack, IDE, Orca 등 실행 중인 사용자 앱을 강제 종료하지 않는다.

앱 종료가 어려운 경우 동일 조건에서 반복 측정하고 제한사항을 기록한다.

### D6 — Product Profile

RC 전까지 benchmark 프로필을 유지한다.

기존 Product License Gate를 우회하거나 완화하지 않는다.

코드 라이선스, 모델 가중치 라이선스, 원천 학습 데이터 관련 제한, 모델 배포 조건 및 파생 아티팩트 조건을 구분한다.

Hugging Face 모델 카드의 라이선스 표기만으로 모든 상업적 이용 조건이 검증되었다고 간주하지 않는다.

RC 시점에 Product Profile 승인에 필요한 근거와 미해결 사항을 정리하여 별도로 보고한다.

### D7 — External Language Model

이번 Milestone에서는 CTC 내부 디코딩 및 공백 보정 연구에 집중한다.

- Greedy Decoding
- Prefix Beam Search
- Selective Beam Search
- Space Logit Bias
- Blank/Space 관련 디코딩 연구

외부 띄어쓰기 LM, 한국어 교정 모델, 외부 사전 기반 문장 변경은 구현하지 않는다.

관련 기술 및 라이선스 조사는 허용한다.

### D8 — Git / Review / Backup

계획서 §5.3 및 §5.4의 작업 단위 로컬 커밋과 독립 리뷰 정책을 승인한다.

- Stage A 종료 후 독립 리뷰
- Stage B 채택 결정 전 독립 리뷰
- Stage E RC 전 독립 리뷰
- 작업 단위 로컬 커밋
- 실험 구현과 결과 기록 커밋 분리
- 기본 설정 변경은 별도 커밋
- Push는 기존 승인 정책 유지

원자료는 Git에 포함하지 않는다.

기존 v0.1 raw 결과 약 56.3MB 및 신규 Baseline 결과에 대해 파일별 SHA-256 목록을 생성한다.

원자료의 별도 로컬 백업을 구성하고 복사 후 해시 검증을 수행한다.

백업 경로는 저장소 외부의 사용자 로컬 영역을 사용하되, 실제 경로와 디스크 상태를 확인하여 기록한다.

원본 문서 및 데이터셋을 OneDrive 등 외부 동기화 폴더나 외부 서비스에 사용자 승인 없이 업로드하지 않는다.

### D9 — Failure Case Images

기존 추천 방향을 승인한다.

- 합성 이미지: 사용 가능
- DocLayNet Crop: 해당 파일의 재배포 조건 및 출처 표시 의무 확인 후 사용
- KDoc: 저장소에는 원본 ID 및 내부 참조 정보만 기록

KDoc 이미지 및 원본 문서의 공개 저장소 재배포는 승인하지 않는다.

실패 사례의 원문, 좌표, 이미지 및 결과 연결은 내부 연구 아티팩트에서 유지한다.

### D10 — UDR text_line

이번 Milestone에서는 보류한다.

기존 UDR 및 core/interfaces.py를 불필요하게 변경하지 않는다.

DocLayout 및 DocStructure 단계에서 재검토한다.

### D11 — ePapyrus Comparison

공개 자료 및 공개 기술 문서 분석만 허용한다.

외부 API 호출, 원본 문서 외부 전송, 상용 서비스 비교 실험은 별도 승인 없이 진행하지 않는다.

### D12 — LGPL Benchmark Policy

기존 벤치마크 전용 정책 및 제품 의존성 분리 정책을 유지한다.

### D13 — Research Priority

계획서 §0.3의 변경된 연구 순서를 승인한다.

1. EXP-003 Crop Boundary Sensitivity
2. EXP-004 Recognition Decoding & Whitespace
3. EXP-009 Adaptive Resolution
4. EXP-002 Detection Optimization — 축소
5. EXP-007 ONNX Runtime Optimization
6. EXP-008 FP16 / INT8
7. EXP-005 + EXP-006 — 통합 및 축소
8. EXP-010 Confidence Calibration
9. EXP-011 Adaptive Selective Retry
10. Combined Benchmark & Integration

EXP-003과 EXP-004의 원인 분석 및 코드 작업은 독립적인 범위에서 병렬 진행할 수 있다.

EXP-001은 Stage A 품질 분석 결과에 따라 조건부 실행한다.

Stage A 결과에서 더 큰 문제나 병목이 발견되면 실제 근거를 기록하고 우선순위를 조정한다.

## 2. Dataset Integrity Amendment

기존 실행 계획의 원본 문서 단위 분할 방향을 유지한다.

다만 기존 v0.1 데이터셋은 이미 오류 분석 및 알고리즘 개선 방향 결정에 사용되었으므로 완전히 독립적인 Blind Test Dataset으로 간주하지 않는다.

다음 역할을 구분한다.

### Legacy Regression Set

- 기존 KDoc 48페이지
- 기존 DocLayNet 40페이지
- 기존 smoke 24페이지
- v0.1과 v0.2 직접 비교 및 회귀 평가
- 기존 Baseline의 112페이지 Full Profile 유지

### Tuning Set

- 신규 KDoc 및 DocLayNet 원본 문서
- 알고리즘 탐색
- 파라미터 선택
- Dev Profile 구성

### Calibration Set

- Tuning과 원본 문서가 겹치지 않는 세트
- Confidence Calibration
- 라이선스가 허용된 경우 Quantization Calibration

### Validation Set

- 실험 후보의 채택 여부 평가
- Tuning 데이터와 원본 문서 분리
- 반복 평가 이력 기록

### Final Blind Test

- 신규 확보 데이터 중 별도 보존한 원본 문서
- 실험 결과 분석 및 파라미터 탐색에 사용하지 않음
- 모든 기본 설정과 통합 알고리즘을 고정한 후 최종 평가에만 사용

추가 KDoc 150~200페이지의 실제 원본 문서 수와 범주 분포를 확인한 후 Tuning, Calibration, Validation, Final Blind Test의 분할 비율을 결정한다.

DocLayNet도 기존 shard에서 가능한 범위 내에서 독립적인 문서 그룹을 추가 확보한다.

새로운 영어 Blind Test가 확보되지 않는 경우 해당 제한을 보고한다.

분할 시 다음을 적용한다.

- KDoc: source_url 기반 그룹
- DocLayNet: original_filename 기반 그룹
- 동일 원본 그룹 교차 금지
- 정확한 이미지 중복 검사
- 근접 중복 및 문서 양식 중복 조사
- 범주 및 언어별 분포 기록
- 고정 Dataset Manifest
- 문서 그룹 단위 통계 분석

Smoke/Dev 및 Full/Regression처럼 의도적으로 포함 관계를 갖는 프로필의 중복은 허용한다.

누수 검사 0건 기준은 서로 독립적이어야 하는 Tuning, Calibration, Validation, Final Blind Test 간에 적용한다.

Final Blind Test의 결과를 보고 알고리즘이나 설정을 다시 변경하는 경우 해당 세트를 더 이상 독립적인 Blind Test로 간주하지 않는다.

표본 부족으로 모든 역할의 독립 세트를 구성할 수 없다면 무리하게 분할하지 말고 통계적 제한과 대안을 기록한다.

## 3. Baseline Freeze

실행 계획서 A-1~A-11을 기반으로 평가 인프라를 구축한다.

현재 커밋 e337daa의 v0.1 구현과 신규 평가 인프라 변경을 명확하게 구분한다.

평가 인프라를 변경하면서 OCR 알고리즘, 기본 추론 설정 및 출력 정규화가 의도치 않게 변경되지 않도록 한다.

Baseline 기록에는 다음 두 개를 모두 포함한다.

- OCR Engine Baseline Commit
- Evaluation Harness Commit

Baseline 메타데이터 15항목을 기록한다.

깨끗한 커밋 상태에서 CPU, CPU-t8, CUDA 재측정을 수행한다.

공식 GPU도 실행 계획서에 따라 동일한 측정 환경에서 다시 평가한다.

다음 조건을 명확하게 기록한다.

- Model 및 Dictionary Hash
- Runtime Version
- Precision
- TF32 설정
- cuDNN 관련 설정
- Detection Resolution
- Recognition Batch Size
- Warm-up / Repeat
- GPU 및 CPU 부하
- 실제 Execution Provider
- 평가 지표 및 정규화 규칙

공식 GPU의 TF32 또는 cuDNN 수학 모드를 확인할 수 없는 경우 미확인으로 표시한다.

기존 v0.1 raw predictions와 신규 결과를 비교한다.

새로 추가한 평가 지표는 동일한 raw prediction을 기존 및 신규 평가 프로토콜로 재계산할 수 있도록 한다.

기존 평가 기준과 신규 평가 기준의 차이를 알고리즘 성능 개선으로 보고하지 않는다.

기존 OCR_BASELINE_REPORT.md는 수정하지 않고 Frozen Baseline 보고서를 별도로 작성한다.

## 4. Statistical Acceptance Policy Amendment

계획서 §3.0의 통계적 채택 기준을 실험 목적에 따라 구분한다.

모든 실험에서 정확도 개선 CI 하한 > 0을 일괄 요구하지 않는다.

### Accuracy Optimization

- 사전 등록된 주 지표 개선
- 문서 그룹 단위 paired bootstrap
- 개선 효과의 신뢰구간
- 언어별 및 데이터셋별 성능 회귀 확인
- 추가 처리 비용 보고

### Runtime Optimization

- 정확도 비열등성 또는 출력 Parity 충족
- 지연 또는 처리량 개선
- 메모리 사용량 개선
- 기존 기능 회귀 없음

### Memory Optimization

- Peak VRAM 또는 RAM 개선
- 정확도 비열등성
- 처리 시간 회귀 허용 범위 충족

### Numerical Parity

- 입력 및 중간 Tensor의 허용 오차
- 출력 텍스트 일치율
- 좌표 허용 오차
- CPU/GPU 및 향후 Python/C++ 일관성

### Confidence Calibration

- ECE
- Brier Score
- Risk-Coverage Curve
- 오류 판별력
- Calibration과 Test 분리

### Adaptive Retry

- 실제 수정 성공률
- False Correction Rate
- 정확한 결과를 잘못 변경한 비율
- 수정 후 정확도
- 추가 처리 비용
- UNCERTAIN 처리율

각 실험의 채택 기준과 Regression Threshold는 해당 실험의 평가 결과를 보기 전에 등록한다.

표본 부족으로 유의한 차이를 확인하지 못한 경우 다음 상태를 구분한다.

- Adopted
- Optional
- Rejected
- Inconclusive
- Deferred
- Blocked

통계적으로 유의하지 않다는 이유만으로 효과가 없다고 확정하지 않는다.

Paired Bootstrap과 Minimum Detectable Effect를 계산하되, 작은 원본 문서 수로 인한 신뢰구간의 제한도 명시한다.

## 5. Whitespace & Korean Recognition Research

EXP-003 및 EXP-004를 핵심 초기 연구 과제로 유지한다.

KDoc 실패 중 띄어쓰기 54%의 정확한 산정 기준을 기록한다.

다음 지표를 추가하거나 기존 구현을 확장한다.

- Strict CER
- Whitespace-insensitive CER
- Whitespace Precision
- Whitespace Recall
- Whitespace F1
- Jamo CER
- Character Type Error Rate
- Numeric Exact Match
- Line Exact Match
- KDoc Strict Presence
- KDoc Whitespace-insensitive Presence

공백 위치 비교는 문자열 정렬을 기반으로 수행하며 단순 공백 개수 비교로 대체하지 않는다.

KDoc Presence 실패율과 OCR 문자 오류율을 동일한 지표로 해석하지 않는다.

띄어쓰기 실패 원인을 다음과 같이 분석한다.

- Ground Truth Annotation
- Crop Boundary
- Coordinate Rounding
- Character Truncation
- Neighboring Text Contamination
- Perspective Transform
- Resize / Interpolation
- Recognition Output
- CTC Blank / Space
- Dictionary
- Unicode Normalization

CTC Beam Search 및 공백 보정 실험에서 현재 Recognition 모델이 출력하는 값이 Logit인지 Probability인지 먼저 확인한다.

실제 출력 형식에 맞는 방식으로 확률 보정 및 디코딩을 수행한다.

원시 Greedy 결과, 최종 Recognition 결과 및 평가용 정규화 텍스트를 구분하여 보존한다.

숫자, 금액, 고유명사, 혼합 언어에서 잘못된 문맥 보정이 발생하는지 확인한다.

공백을 일괄 제거하여 정확도가 개선된 것처럼 보고하지 않는다.

향후 DocSemantic의 한국어 숫자 파싱 및 의미 정규화 연구에 활용할 수 있도록 금액, 수량 및 자연어 숫자 인식 실패 사례를 분류한다.

이번 Milestone에서 DocSemantic 자체를 구현하지 않는다.

## 6. Crop Sensitivity & Numerical Parity

EXP-003의 Golden Artifact 구축 계획을 승인한다.

다음을 단계별로 비교한다.

- Detection Probability Map
- Bounding Polygon
- Rectification Matrix
- Crop Image
- Resized Image
- Recognition Input Tensor
- Recognition Output
- Decoded Text

동일 Crop과 동일 Recognition Input Tensor를 비교 구현체에 전달하여 원인을 분리한다.

좌표 정수화, Crop 차이, Resize 차이 및 Runtime 자체의 수치 차이를 구분한다.

공식 구현체와 동일하다는 것과 Ground Truth에 더 정확하다는 것을 독립적으로 평가한다.

다음 두 실행 모드를 검토한다.

- Reference Parity Mode
- Optimized Mode

실제 필요한 경우에만 별도 모드를 구현한다.

Crop Jitter 실험의 표본은 동일 문서 및 동일 텍스트 줄에 속한 반복 측정이라는 점을 고려한다.

Jitter 변형을 각각 독립적인 원본 데이터처럼 계산하지 않는다.

Golden Artifact는 향후 C++ Runtime의 회귀 및 수치 일치성 테스트에 재사용 가능한 형태로 저장한다.

## 7. Adaptive Resolution Research

EXP-009를 Stage B로 앞당기는 것을 승인한다.

저해상도 1차 Detection 결과를 활용하는 전략 외에도 다음 실패 가능성을 분석한다.

- 저해상도 Detection에서 작은 문자가 완전히 누락됨
- 탐지되지 않은 문자 영역의 존재를 박스 높이만으로 판단할 수 없음
- 표와 그림에 의한 글자 크기 추정 오류
- 영역 재검출 과정에서 중복 박스 발생
- 페이지 경계 및 Crop 경계에서 문자 잘림
- 회전 문서 및 세로쓰기 문제

저해상도 Detection에서 이미 누락된 문자를 복구할 수 있는 보완 신호를 연구한다.

정확도와 처리 비용의 Pareto Frontier를 데이터셋 및 언어별로 작성한다.

합성 저품질 문서와 실제 저품질 문서의 결과를 구분한다.

## 8. GPU Runtime & Memory Optimization

EXP-007과 EXP-008의 우선순위를 승인한다.

DocOCR의 VRAM 사용량이 공식 구현보다 1.7~3.3배 높은 원인을 검증한다.

다음을 구분해서 측정한다.

- Device-wide VRAM
- Process VRAM, 측정 가능한 경우
- Model Loading VRAM
- Idle VRAM
- Peak VRAM
- Reserved Memory
- Detection Memory
- Recognition Memory
- Runtime Arena
- Session Count
- Batch-dependent Memory
- Post-inference Memory
- CPU/GPU Transfer

Windows WDDM에서 프로세스별 VRAM이나 실제 할당량을 정확히 구분할 수 없는 경우 측정 도구의 제한을 기록한다.

ORT Arena 전략이 VRAM 과다 사용의 원인이라는 가설을 검증 없이 확정하지 않는다.

gpu_mem_limit 등의 설정은 해당 메모리 관리 범위를 확인한 후 사용한다.

### Recognition Output Reduction

GPU에서 ArgMax 또는 TopK를 수행하여 D2H 전송량을 줄이는 연구를 승인한다.

단, 다음 경로를 구분한다.

- Greedy-only Fast Path
- Prefix Beam Search Path
- Confidence Calibration Path
- Debug / Numerical Parity Path

ArgMax만 반환할 경우 CTC Beam Search 및 Confidence Calibration에 필요한 확률 정보가 손실될 수 있다.

TopK에 의해 잘린 확률 분포를 사용하는 경우 디코딩 및 신뢰도에 미치는 영향을 별도로 검증한다.

실험별로 필요한 출력 정보가 보존되는지 확인한다.

모든 그래프 수정은 파생 모델로 관리한다.

### FP16 / INT8

- 원본 FP32 모델 유지
- 파생 모델별 Hash
- 모델 변환 설정 기록
- 라이선스 및 Attribution 유지
- 실제 실행 EP 확인
- CPU Fallback 조사
- 정확도, 속도, 메모리 동시 평가
- CTC 공백 보정과의 상호작용 검증

FP16 및 INT8을 적용했다는 이유만으로 성능이 개선되었다고 판단하지 않는다.

## 9. Vocabulary Limitation & Future Model Research

KDoc 실패 중 사전 밖 문자에 의한 오류를 독립적으로 분석한다.

다음을 기록한다.

- 누락 문자 목록
- 문자별 발생 빈도
- 문서 유형별 분포
- 해당 문자의 실제 OCR 실패 기여도
- 사전 밖 문자 문제를 해결할 경우의 이론적 성능 상한

현재 모델이 출력할 수 없는 문자를 단순 매핑이나 문맥 추측으로 복원하지 않는다.

문자 사전 목록만 변경해서 모델이 해당 문자를 인식할 수 있다고 간주하지 않는다.

다음 DocOCR v0.3 모델 연구 후보로 기록한다.

- Korean Document Character Coverage
- Recognition Head Expansion
- Character Dictionary Expansion
- CTC Vocabulary Design
- Korean Syllable vs Jamo Recognition
- Synthetic Text Data Generation
- Domain-specific Fine-tuning
- Mixed-script Recognition
- Script-aware Model Architecture

실제 모델 학습은 이번 Milestone에서 수행하지 않는다.

## 10. Competitive Research

계획서 A-10을 승인한다.

다음 경쟁 기술을 장기 연구 대상으로 유지한다.

- PaddleOCR
- RapidOCR
- RapidOCRLite
- OpenOCR
- Docling Ecosystem
- Recognizers-Text
- LangExtract
- PyMuPDF / PyMuPDF4LLM
- ePapyrus TextSense
- Upstage Document AI
- Reducto

공개 기능, 코드에서 확인한 구현, 자체 재현 실험, 미확인 내용을 구분한다.

특히 RapidOCRLite의 수치 일치성 연구가 현재 Crop Boundary 문제에 어떻게 적용될 수 있는지 분석한다.

OpenOCR의 SVTR 계열, CTC Decoder, Script-aware Recognition 및 Synthetic Text Data 연구는 후속 DocOCR v0.3와 연결한다.

경쟁 제품의 내부 구현이 공개되지 않은 경우 추측을 사실처럼 기록하지 않는다.

코드, 모델, 데이터셋 및 의존성 라이선스를 각각 검토한다.

제품에 사용할 수 없는 라이선스의 코드는 독립 연구 및 격리된 비교 대상으로만 관리한다.

## 11. Benchmark Infrastructure

계획서 Stage A의 평가 인프라 구축을 승인한다.

기존 구현을 우선 재사용한다.

- 평가 프로필
- 고정 Manifest
- Prediction Cache
- Resume
- Checkpoint
- Experiment Registry
- GT-crop Evaluation
- Jamo CER
- Paired Bootstrap
- Numerical Parity Artifacts
- Error Taxonomy
- Measurement Lock

GT-crop Evaluation에서 smoke의 정확한 Quad와 DocLayNet의 자동 생성 직사각형 GT를 구분한다.

KDoc은 문자 영역 Ground Truth가 없으므로 GT-crop 평가를 수행한 것으로 보고하지 않는다.

Cache는 정확도 평가에서만 활용한다.

Resume으로 결합된 run의 측정 환경이 서로 다를 경우 하나의 동일 조건 Latency 결과로 무조건 합치지 않는다.

캐시 키에는 모델, 사전, 이미지, Runtime, EP, Precision, 코드 버전 및 전체 추론 설정을 포함한다.

측정 락의 비정상 종료 및 stale lock 처리도 테스트한다.

성능 측정 중에는 다른 벤치마크, 테스트, 빌드 등 자원 경쟁 작업을 실행하지 않는다.

## 12. Agent Execution Strategy

기존 AGENTS.md와 실행 계획서의 파일 소유권 규칙을 유지한다.

독립적으로 수행할 수 있는 작업은 병렬 에이전트를 활용한다.

- 논문 및 경쟁 기술 조사
- 평가 프로필 구현
- 지표 및 통계 구현
- 실험 코드 작성
- 오류 분석
- 테스트 작성
- 연구 문서 작성

공통 파일 변경과 실제 성능 측정은 순차적으로 관리한다.

독립 리뷰는 구현 에이전트와 분리한다.

가능하면 Claude가 작성한 핵심 평가 인프라 및 알고리즘을 Codex 또는 별도 Reviewer Agent가 검토하도록 한다.

리뷰 지적사항은 재현 테스트를 작성한 후 수정한다.

중요한 리뷰 지적사항이 해결되지 않은 상태에서 실험 결과를 확정하지 않는다.

## 13. Long-term Architecture & Roadmap

기존 장기 로드맵을 유지하고 ROADMAP에 DocOCR v0.2 연구 단계를 추가한다.

### Core Research
- DocOCR
- DocRuntime
- DocOCR Custom Model
- DocLayout
- DocStructure

### Semantic Intelligence
- DocSemantic
- DocRouter
- DocVerifier
- DocVLM

### Retrieval & Productization
- DocIndex
- Document Intelligence SDK

DocSemantic의 다음 요구사항을 유지한다.

- Korean Word Sense Disambiguation
- Natural-language Number Parsing
- Money / Currency Normalization
- Date / Duration Normalization
- Unit Normalization
- Named Entity Recognition
- Entity Linking
- Semantic Relation Extraction

DocIndex의 다음 요구사항을 유지한다.

- Structure-aware Chunking
- Contextual Embedding
- Dense / Sparse Hybrid Search
- Typed Metadata
- Numeric and Date Range Filtering
- Original Source Provenance
- Optional Vector DB Adapter

원본 OCR 텍스트를 의미 분석 결과로 덮어쓰지 않는다.

이번 v0.2에서 신규 모듈을 본격 구현하지 않는다.

읽기 순서 문제 및 다단 문서의 높은 Page CER는 후속 DocLayout / DocStructure 연구 과제로 관리한다.

## 14. Stage A Quality Gate

Stage A 완료 후 다음 결과를 확보한다.

1. 재현 가능한 v0.1 Frozen Baseline
2. 기존 run과 신규 run의 차이 분석
3. 고정 모델 및 데이터셋 Hash
4. 문서 단위 데이터 분할 결과
5. 독립 데이터셋 누수 검사
6. 새로운 평가 지표 및 통계 검증
7. Cache / Resume / Measurement Lock 테스트
8. 실제 OCR Error Distribution
9. Whitespace Error Analysis
10. GT-crop Recognition Evaluation
11. CPU/GPU Stage-level Profiling
12. VRAM Measurement
13. Competitive Research
14. Experiment Registry
15. 원자료 백업 및 해시 검증
16. 최종 연구 우선순위
17. 독립 Reviewer 검토 결과
18. 라이선스 및 다운로드 원장 갱신

기존 실행 계획서 §5.2의 Quality Gate를 유지한다.

이번 읽기 전용 점검에서 실행하지 않은 core pytest, ruff, mypy, model/gpu 테스트, license audit 및 모델 무결성 검사를 실제 수행한다.

Baseline의 정확도 차이, 데이터 누수, 라이선스 문제 또는 평가 인프라의 치명적인 오류가 발견되면 Stage B를 시작하기 전에 해결한다.

## 15. Execution Authorization

위 내용으로 Item #15의 실행 계획을 승인한다.

기존 실행 계획서에 필요한 변경사항만 반영하고 즉시 Stage A부터 실제 구현, 실험 및 테스트를 시작한다.

독립적으로 수행 가능한 작업은 승인 범위 안에서 매번 추가 승인을 요청하지 않고 진행한다.

Stage A 종료 시 Checkpoint 및 독립 리뷰를 수행하고 결과를 보고한다.

Stage A의 Quality Gate를 충족하고 중요한 미해결 문제가 없다면 승인된 순서에 따라 Stage B 이후 연구를 계속 진행할 수 있다.

각 Stage 종료 시 다음 정보를 남긴다.

- 실제 완료 작업
- 코드 변경 내역
- 테스트 결과
- 실험 결과
- 채택 및 보류 결정
- 실패 원인
- 연구 문서
- 로컬 Git Commit
- 다운로드 예산
- 다음 Stage 작업

외부 Push, Issue/PR 생성, 신규 비용, 승인 범위를 벗어난 데이터 활용, 라이선스 정책 완화, 시스템 변경이 필요한 경우에만 별도 승인을 요청한다.

예상 작업일을 달성하기 위해 연구 정확도나 검증 절차를 생략하지 않는다.

문서 작성만으로 작업을 종료하지 않는다.

이번 Milestone의 최종 목표는 재현 가능한 DocOCR v0.2와 실제로 검증된 성능 개선 연구 결과를 확보하는 것이다.
