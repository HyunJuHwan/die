# OSS_CONTRIBUTION_CANDIDATES: 오픈소스 기여 후보 목록

- 트랙: Research / Open source (요구서 §28, 실행 계획서 A-10 부속)
- 상태: 후보 정리만 함 (2026-12-01). **외부 Issue, Pull Request, 댓글은 하나도 만들지 않았다**
- 관련: COMPETITIVE_RESEARCH.md §9, OCR_BASELINE_REPORT.md, TEXT_DETECTION.md, TEXT_RECOGNITION.md, CTC_DECODING.md, LICENSE_INVENTORY.md

## 0. 원칙

1. **외부 Issue, PR, 댓글은 주인 승인 없이 만들지 않는다**(요구서 §28). 아래 모든 항목의 상태는 "후보"다.
2. 외부에 올리는 재현 자료에는 문서 원본, 문서 텍스트, 파일 경로를 넣지 않는다(CLAUDE.md 규칙 5·6). KDoc 이미지는 이용 조건(승인 D1)이 확인되기 전에는 공유하지 않는다. 공유 후보는 버전 정보, 오류 메시지, 집계 통계, 라이선스가 확인된 합성 이미지뿐이다.
3. **이 프로젝트 코드의 라이선스와 공개 범위는 아직 정하지 않았다**(CLAUDE.md). 우리 코드를 PR로 내면 그 부분을 상대 프로젝트의 라이선스(Apache-2.0, MIT 등)로 내놓게 된다. 그래서 코드 기여는 모두 주인의 별도 결정이 필요하다. 이슈 보고나 재현 정보 공유는 이 제약이 작다.
4. 독립 구현과 외부 코드 활용을 구분해 적는다. 아래 후보의 우리 쪽 구현은 모두 독립 구현이다(외부 코드를 복사하지 않음).
5. 표기는 COMPETITIVE_RESEARCH §9.0을 따른다: [실측], [코드 확인], [공개], 미확인. 외부 상태는 2026-12-01에 공개 REST API로 조회했다.

## 1. 요약

| ID | 후보 | 대상 | 형태 | 우리 근거 | 가능성 |
|---|---|---|---|---|---|
| OSS-01 | oneDNN PIR 오류 Windows 재현 정보 | PaddlePaddle / PaddleOCR | 기존 Issue에 재현 정보 추가 | [실측] BASELINE §2.2 | 높음 (정보 제공) |
| OSS-02 | Windows GPU 설치·cuDNN 경고 | PaddlePaddle | 문서 또는 Issue | [실측] BASELINE §2.3 | 중간. 장기 가치 낮음 |
| OSS-03 | RapidOCR 한국어 처리 | RapidOCR | Issue → 테스트 동반 PR | [코드 확인] COMPETITIVE §9.1.4 | 중간 |
| OSS-04 | RapidOCR 배치 정렬 결정성 | RapidOCR | Issue (논의) | [코드 확인] §9.1.4, §9.2 | 낮음–중간 |
| OSS-05 | RapidOCRLite parity 관련 관찰 공유 | RapidOCRLite | Discussion/Issue | [실측] TEXT_DETECTION §6.2, BASELINE §7 | 낮음–중간 |
| OSS-06 | OCR 전후처리 개선 (quad 순서, clip 기준) | RapidOCR / PaddleOCR | 재현 후 Issue | 가설만 | 낮음 (재현 필요) |
| OSS-07 | CTC prefix beam search 옵션 | PaddleOCR / RapidOCR | Issue → PR | [실측] CTC_DECODING §6.2 | 중간. 속도가 선결 조건 |
| OSS-08 | korean PP-OCRv5 사전 누락 문자 | PaddleOCR | Issue (데이터·모델 요청) | [실측] BASELINE §6, TEXT_RECOGNITION §7 | 높음 (보고) |
| OSS-09 | Benchmark harness, 공백 진단 지표 | RapidOCR 평가 도구 등 | 도구 공개 또는 PR | [실측] 하네스 | 라이선스 결정 후 |
| OSS-10 | 다국어(한국어) 평가 | Recognizers-Text, OpenOCR, RapidOCR | spec·테스트·평가 기여 | [공개] COMPETITIVE §4 | 중간 |
| OSS-11 | 테스트·문서 개선 | RapidOCR / RapidOCRLite | 작은 문서 PR | [코드 확인] | 높음 (작음) |

## 2. 후보별 상세

### OSS-01 PaddlePaddle oneDNN PIR 오류 (Windows CPU)

- **재현 정보 (우리 저장소)**: OCR_BASELINE_REPORT §2.2 [실측].
  - 환경: Windows 11, i7-14700F, Python 3.12, Paddle 3.3.1(PyPI CPU 휠), PaddleOCR 3.7.0 / PaddleX 3.7.2, 모델 PP-OCRv5_mobile_det + korean_PP-OCRv5_mobile_rec.
  - 오류: `NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]`
  - 4가지 조건(기본, `FLAGS_enable_pir_in_executor=0`, `FLAGS_enable_pir_api=0`, GPU 휠의 CPU 모드)에서 모두 재현했다.
  - 재현 스크립트: 공식 참조 실행기 `benchmarks/third_party/paddleocr_ref/run_ref.py` (BASELINE §11). 외부 공유용 최소 스크립트는 아직 없다.
- **upstream 상황 [공개]**:
  - https://github.com/PaddlePaddle/Paddle/issues/77340 "NotImplementedError in oneDNN PIR conversion breaks CPU inference in PaddlePaddle 3.3.0" — **open**, 2026-01-13 생성, 댓글 13개.
  - https://github.com/PaddlePaddle/PaddleOCR/issues/17539 — **open**, 2026-01-23 생성, 댓글 14개(같은 오류 메시지라는 것은 검색 결과 요약 기준. 본문은 읽지 않았다).
  - 따라서 **새 Issue가 아니라 기존 Issue에 Windows 재현 조건을 더하는 형태**가 맞다.
- **개선안**: (1) Windows + 3.3.1 + PIR 플래그 2종으로도 재현된다는 정보 제공. (2) Paddle 3.2.2(PyPI)와 3.4.0(Paddle 인덱스) CPU에서 재현 여부 확인. 이 확인에는 약 0.7 GB 다운로드가 필요하다(CHECKPOINT O1, 승인 D3의 남은 예산 안).
- **라이선스**: Paddle, PaddleOCR 모두 Apache-2.0. 정보 제공에는 라이선스 문제가 없다.
- **기여 가능성**: 정보 제공은 높다. 원인 수정은 Paddle C++ PIR/oneDNN 내부라 우리 범위 밖이다.
- **상태**: 외부 활동 없음. 승인 필요.

### OSS-02 PaddlePaddle Windows GPU 호환성

- **재현 정보**: OCR_BASELINE_REPORT §2.3 [실측]. paddlepaddle-gpu 3.3.1 cu126(Paddle 공식 인덱스) + pip `nvidia-*` CUDA 12.6 / cuDNN 9.5.1 런타임으로, **시스템 CUDA Toolkit 없이** Windows에서 GPU 추론이 동작했다(CPU fallback 없음, 근거 3가지). 경고 "compiled with CUDNN 9.9, runtime 9.5": 휠이 cuDNN 9.5.1.17로 고정되어 있다. CPU와 정확도가 같아 실측 영향은 없었다.
- **upstream 상황**: 같은 경고에 대한 기존 Issue 여부는 **미확인**(검색하지 않음).
- **개선안**: (1) Windows에서 pip CUDA 런타임만으로 설치하는 방법의 문서화. (2) 빌드 cuDNN과 고정 의존성 cuDNN의 불일치 보고.
- **라이선스**: Paddle Apache-2.0. NVIDIA 런타임은 NVIDIA 독점 EULA(LICENSE_INVENTORY §G). 재배포가 아니라 정보 제공이므로 문제가 없다.
- **기여 가능성**: 중간. Paddle v3.4.0이 Windows를 지원하는 마지막 릴리스라서(RESEARCH F1, ADR-0002) 장기 가치는 낮다.
- **상태**: 외부 활동 없음. 승인 필요.

### OSS-03 RapidOCR 한국어 처리

- **근거 [코드 확인, rapidocr 3.10.0 설치본]**:
  - `utils/utils.py::is_chinese_char`는 U+4E00–9FFF, U+3000–303F, U+FF00–FFEF만 CJK로 본다. 한글(U+AC00–D7A3)은 단어 박스(`ch_ppocr_rec/utils.py::CTCLabelDecode.get_word_info`)에서 `EN_NUM`으로 묶인다. 한국어 단어 박스와 단일 문자 박스 결과가 의도한 동작인지는 **미확인**이다. 영향도 **미측정**이다.
  - 기본 모델 PP-OCRv6 small rec에는 한글 음절이 0개다(COMPETITIVE §3, [실측]). 한국어는 `lang_type: korean`을 지정해야 하고, 그러면 `korean_PP-OCRv5_rec_mobile`로 연결된다(`default_models.yaml`, [코드 확인]).
  - docling의 `standard` 설치는 `rapidocr>=3.9.1,<4`를 기본 OCR로 넣는다(COMPETITIVE §9.4, [코드 확인]). RapidOCR의 한국어 처리가 docling의 한국어 결과로 이어진다.
- **재현에 필요한 것**: 라이선스가 확인된 한국어 합성 이미지(smoke 세트 중 공유 가능한 것. 폰트 라이선스 확인 필요)와 단어 박스 기대값. **아직 없다.**
- **개선안**: (1) 한국어 단어 박스 동작에 대한 테스트 추가. (2) 필요하면 문자 분류에 한글 범위를 넣는 방안 논의(단어 분리 규칙이 바뀌므로 maintainer 판단이 필요하다). (3) 한국어 사용 문서(`lang_type`, 모델 선택) 보강.
- **라이선스**: RapidOCR 코드 Apache-2.0. 모델은 PaddleOCR 유래(Apache-2.0, RapidOCRLite README §License 기준 [공개]).
- **기여 가능성**: 중간. 먼저 동작을 재현으로 확인해야 한다.
- **상태**: 외부 활동 없음. 기존 Issue 중복 여부 **미확인**. 승인 필요.

### OSS-04 RapidOCR rec 배치 정렬의 결정성

- **근거**: RapidOCR `TextRecognizer.__call__`은 `np.argsort(w/h)`(기본 quicksort, unstable)로 배치 순서를 정한다 [코드 확인]. 같은 비율의 줄들의 순서가 NumPy의 SIMD 정렬 경로에 따라 달라질 수 있다. RapidOCRLite는 이것을 재현하려고 AVX-512, AVX2, scalar 경로별 fuzz CI(`argsort-fuzz.yml`)를 두고 있다 [코드 확인]. 그리고 배치 폭이 바뀌면 페이지 텍스트가 바뀐다(RapidOCRLite fast mode: 113/212장, [공개]).
- **재현 정보**: 우리 측정은 없다. EXP-003에서 배치 구성을 통제하는 실험을 하면 생긴다(COMPETITIVE §9.6).
- **개선안**: `kind="stable"` 정렬 같은 결정적 정렬. 단, 이렇게 바꾸면 기존 출력과 RapidOCRLite의 비트 일치 참조가 깨진다. 그래서 PR보다 Issue 논의가 먼저다.
- **라이선스**: Apache-2.0.
- **기여 가능성**: 낮음–중간. 하위 호환 비용이 있다.
- **상태**: 외부 활동 없음. 승인 필요.

### OSS-05 RapidOCRLite 수치 parity 관련 관찰 공유

- **우리 근거 [실측]**:
  - ORT CUDA에서 TF32를 켜면 CPU 대비 이진 맵이 820픽셀 바뀌고, 끄면 1픽셀만 바뀐다(TEXT_DETECTION §6.2).
  - 같은 가중치에서 박스 꼭짓점이 1 px 안팎 움직이면 줄 텍스트가 5.7–11.2% 달라진다. 차이는 주로 공백과 문장부호다(BASELINE §7).
- **RapidOCRLite 쪽 상황 [공개]**: CPU ISA에 따른 1 px 박스 차이와 rec 배치 이동을 이미 보고했고 CI 게이트로 관리한다. GPU 경로는 front end를 CPU와 공유해 결과를 맞춘다. ORT CUDA EP의 TF32 영향에 대한 언급은 README에서 찾지 못했다(ORT GPU를 쓰지 않는 구조라 관련이 적을 수 있다).
- **개선안**: (1) "ORT CUDA TF32가 DB 이진 맵을 바꾼다"는 관찰을 RapidOCR(ORT CUDA 경로가 있는 쪽)에 공유하는 것이 더 적절할 수 있다. RapidOCR `config.yaml`의 CUDA EP 설정에는 `use_tf32` 항목이 없다 [코드 확인]. (2) 한국어 모델(korean PP-OCRv5)로 parity 세트를 넓히는 제안. RapidOCRLite는 PP-OCRv6 중심이라 적용 여부는 **미확인**이다.
- **라이선스**: 코드 Apache-2.0. lite 가중치는 수정 OpenRAIL-M(EXCL). 우리는 lite 가중치를 쓰지 않는다.
- **기여 가능성**: 낮음–중간. 우리 쪽 C++ 구현이 없어서 코드 기여는 어렵다. 관찰 공유가 현실적이다.
- **상태**: 외부 활동 없음. 승인 필요.

### OSS-06 OCR 전후처리 개선 (가설 단계)

- **후보 [코드 확인 + 가설]**:
  - `order_points_clockwise`(imutils 방식)는 x 정렬 후 좌우를 나눈다. 45° 근처 박스에서 순서가 뒤바뀔 수 있다. 그러면 crop의 W와 H가 바뀌어 90° 회전 판정에 영향을 줄 수 있다.
  - `DBPostProcess`는 `[0, w]`로 clip한 뒤 `filter_det_res`에서 다시 `[0, w−1]`로 clip한다. 경계 처리가 두 번 다르게 일어난다.
  - crop 목표 사각형이 픽셀 중심 좌표를 바깥 모서리 `W`, `H`에 대응시킨다(COMPETITIVE §9.1.3).
- **재현 정보**: **없다.** 실제 문서에서 문제가 되는 사례를 찾지 못했다. EXP-003-B, EXP-003-G 결과가 나오면 다시 판단한다.
- **라이선스**: Apache-2.0.
- **기여 가능성**: 낮음. 재현 사례와 정확도 개선 측정이 먼저 있어야 한다. 사례 없이 Issue를 내지 않는다.
- **상태**: 외부 활동 없음.

### OSS-07 CTC 디코더 (prefix beam search 옵션)

- **재현 정보 [실측]**: CTC_DECODING §6.2. 같은 crop에서 디코더만 바꿨을 때 beam 폭 8은 KDoc 엄격 통과율을 47.4% → 51.5%(+4.1pt)로, 공백-only 실패를 78 → 68건으로 줄였다. 비용은 Python 구현에서 줄당 0.34 → 10.5 ms(31배)다. run `ocr-20261130T082805Z-e0fb9e` vs `ocr-20261130T050820Z-e157b0`.
- **upstream 상황 [코드 확인]**: RapidOCR 3.10.0 `CTCLabelDecode`, OpenOCR `ctc_postprocess.py`는 greedy만 있다. PaddleX `CTCLabelDecode`는 우리 parity 대상이었고 greedy 결과와 48/48 일치했다(CTC_DECODING §6.1). PaddleOCR 저장소 전체에 beam 구현이 있는지는 **미확인**이다.
- **개선안**: LM 없는 CTC prefix beam search를 선택 옵션으로 제안. 기본값은 greedy를 유지한다. 근거 데이터(공백 개선)를 함께 낸다.
- **선결 조건**: (1) 빠른 구현(벡터화나 C++). Python 31배 비용으로는 받아들여지기 어렵다. (2) 우리 코드 라이선스 결정(§0-3). 우리 구현은 Graves 2006, Hannun 2014 논문 정의에서 독립 구현했다.
- **라이선스**: 대상 Apache-2.0.
- **기여 가능성**: 중간.
- **상태**: 외부 활동 없음. 승인 필요.

### OSS-08 korean PP-OCRv5 사전 누락 문자

- **재현 정보 [실측]**: OCR_BASELINE_REPORT §6, TEXT_RECOGNITION §7.
  - korean_PP-OCRv5 사전(11,945자)에 없는 문자: `「」` `『』` `《》` `【】` `〈〉` `○` `■` `△`, 원문자 ⑲–㉙, `㈜` `℃` `㎡`, 전각 `～` `％`, U+3000.
  - 있는 문자: `●` `□` `①` `※` `ㆍ`.
  - KDoc 실패 144건 중 21건(15%)이 이 문자들 때문이다(`「」` 21회 등).
  - 2026-12-01 사전 파일 재검사 [코드 확인]: 한글 음절 11,172자 전체가 있다. 위 누락 목록도 다시 확인했다. 비교로 OpenOCR `korean_dict.txt`와 `mlt_dict.txt`는 `「」` 등을 갖지만 한글 음절이 1,758자뿐이다(COMPETITIVE §9.3.3).
- **개선안**: 한국어 문서용 기호를 사전에 넣고 다시 학습해 달라는 요청을 문자별 빈도 통계와 함께 보고한다. **사전만 바꾸면 모델이 그 문자를 출력할 수 없다**(승인 §9). 그래서 PR이 아니라 Issue(데이터·모델 요청)가 맞다.
- **공유 제한**: KDoc 원문과 이미지는 공유하지 않는다. 문자별 빈도 같은 집계만 낸다. 집계 공유도 KDoc 이용 조건(D1) 확인이 필요하다.
- **upstream 상황**: 같은 요청의 기존 Issue 여부는 **미확인**(검색하지 않음).
- **라이선스**: PaddleOCR 코드와 모델 Apache-2.0.
- **기여 가능성**: 보고는 높다. 반영 여부는 upstream 학습 계획에 달려 있다. 우리 v0.3 연구(Korean Document Character Coverage)와 겹친다.
- **상태**: 외부 활동 없음. 승인 필요.

### OSS-09 Benchmark harness와 공백 진단 지표

- **우리 근거**: `evaluation/ocr_bench.py`(시스템별 반복, warm-up, 완전성 표시), `docintel ocr parity`(component parity), `crop_boundary.json` 분석, KDoc presence 정확 매칭과 공백 무시 진단 지표(COMPETITIVE §4), 승인 §5의 공백 Precision/Recall/F1(구현 예정).
- **대상 후보**: RapidOCR의 평가 방식은 외부 지표 패키지(`text_det_metric`, `text_rec_metric`, RapidOCRLite README [공개])를 쓴다. 공백과 한국어 진단 지표를 추가 제안할 수 있다.
- **선결 조건**: 우리 코드의 라이선스 결정(§0-3). 평가 데이터 라이선스(KDoc D1, DocLayNet 등 LICENSE_INVENTORY).
- **기여 가능성**: 라이선스 결정 전에는 진행하지 않는다.
- **상태**: 외부 활동 없음.

### OSS-10 다국어(한국어) 평가

- **Recognizers-Text**: README가 한국어 기여를 요청한다. 한국어 DateTime은 Specs-only다(COMPETITIVE §4, [공개]). 마지막 릴리스는 dotnet-v1.8.12(2025-02-13), 마지막 push는 2026-04-17이다(COMPETITIVE §9.4). 기여해도 릴리스 반영 시점은 **미확인**이다. DocSemantic 연구(이번 Milestone 범위 밖)와 함께 진행하는 것이 맞다.
- **OpenOCR / RapidOCR**: 한국어 **문서** 인식 평가셋이 없다. OpenOCR의 한국어 수치는 장면 텍스트(TextMuSS-Bench Korean 679장)다(COMPETITIVE §9.3.2). 라이선스가 확인된 한국어 문서 평가 하위셋을 만들 수 있다면 기여 가치가 크다. 지금은 KDoc 이용 조건 때문에 불가하다.
- **라이선스**: Recognizers-Text MIT, OpenOCR Apache-2.0, RapidOCR Apache-2.0.
- **기여 가능성**: 중간. 데이터 라이선스가 병목이다.
- **상태**: 외부 활동 없음.

### OSS-11 테스트와 문서 개선 (작은 항목)

- **RapidOCR 3.10.0 [코드 확인]**: DB 후처리 기본값이 세 곳에서 다르다. 클래스 기본값(box_thresh 0.7, unclip 2.0, dilation 끔), `TextDetector` fallback(0.5, 1.6, 켬), `config.yaml`(0.5, 1.6, 켬). 동작에는 영향이 없지만(config가 항상 값을 넘김) 코드를 읽는 사람에게 혼동을 준다.
- **RapidOCRLite @9c87690 [코드 확인]**: README 상단에 "ONNX Runtime 3.x line (latest tag `v3.9.2`)"이라고 적혀 있다. 그러나 RapidOCR GitHub 최신 릴리스는 v3.10.0(2026-10-08)이고, 같은 README의 정확도 절도 3.10.0과 비교한다.
- **개선안**: 문서 한 줄 수정 수준.
- **기여 가능성**: 높음(작음). 우리 코드가 들어가지 않으므로 라이선스 제약도 작다.
- **상태**: 외부 활동 없음. 승인 필요.

## 3. 다음 단계

1. 주인이 항목별로 승인할 때까지 외부 활동을 하지 않는다.
2. 승인 전에 할 수 있는 내부 작업: OSS-01의 최소 재현 스크립트(문서 없이 공개 샘플 이미지로), OSS-03의 라이선스 확인된 합성 한국어 이미지 준비, OSS-08의 문자별 빈도 집계(EXP-004 / OCR_ERROR_ANALYSIS와 함께).
3. 중복 확인(기존 Issue 검색)은 Issue를 낼 때 다시 한다. 이번에 확인한 것은 OSS-01의 Paddle#77340, PaddleOCR#17539뿐이다.
