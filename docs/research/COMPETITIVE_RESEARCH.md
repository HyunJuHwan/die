# R-008 COMPETITIVE_RESEARCH: 경쟁·참고 프로젝트 조사와 비교 설계

- 트랙: Research / Evaluation
- 상태: v0.1 조사 (2026-11-30)
- 범위: 주인 지시 Item #11의 참고 저장소 10개와 상용 제품 1개
- 관련: OCR_BASELINE_REPORT.md(실측), LICENSE_POLICY.md, ROADMAP.md(장기 연구 트랙)

## 0. 표기 규칙

| 표기 | 의미 |
|---|---|
| **[공개]** | 해당 프로젝트가 README나 웹페이지에 적은 내용. 우리가 검증하지 않았다 |
| **[실측]** | 이 저장소의 하네스로 같은 조건에서 측정한 결과. run id를 함께 적는다 |
| **[코드 확인]** | 공개 소스를 읽고 확인한 구현 사실. 코드는 복사하지 않았다 |

경쟁 기술보다 낫다는 주장은 같은 조건에서 재현 가능한 실측이 있을 때만 한다(§6).

라이선스 확인 기준:

- GitHub API `license.spdx_id`와 저장소 LICENSE (2026-11-30 조회)
- 가중치, 데이터셋, 의존성 라이선스는 따로 적는다

## 1. 프로젝트별 요약

| 프로젝트 | 코드 라이선스 | 성격 | 이 프로젝트와의 관계 |
|---|---|---|---|
| RapidAI/RapidOCR | Apache-2.0 | PP-OCR 모델을 ONNX Runtime 등 여러 엔진에서 돌리는 Python/다국어 툴킷 (PyPI `rapidocr` 3.10.0) | DocOCR과 같은 계열(ONNX + 자체 전후처리). **같은 가중치 비교 대상**(§3) |
| RapidAI/RapidOCRLite | Apache-2.0 (가중치는 별도, 아래) | C++ PP-OCRv6 전용 인터프리터. C ABI와 Python 바인딩. ORT·OpenCV 비의존 | **R-NAT(C++ 런타임)와 parity 연구의 직접 참고 대상**(§2) |
| Topdu/OpenOCR | Apache-2.0 | 복단대 FVL 연구 툴킷. SVTRv2, UniRec-0.1B, OpenDoc-0.1B, ScriptMoE 등 | 인식 모델 연구(R-OCR-2~5) 참고 |
| docling-project/docling | MIT | 다형식 문서 변환, 레이아웃, 표, OCR 엔진 플러그인, VLM | Phase 1 P-B 비교 파이프라인(기존 계획), 레이아웃 모델(heron) |
| docling-project/docling-core | MIT | `DoclingDocument`(Pydantic) 데이터 모델, 직렬화, chunking | UDR 설계 비교. DocIndex chunking 참고 |
| docling-project/docling-graph | MIT | 문서 → Pydantic 검증 → 지식 그래프. LLM/VLM 추출과 bbox provenance | DocSemantic과 DocVerifier(grounding) 참고 |
| docling-project/docling-pipelines | MIT | RAG용 수집·정제·임베딩 파이프라인 (Kafka, PII 등) | DocIndex 참고 (범위 밖 기능이 많음) |
| pymupdf/PyMuPDF | **AGPL-3.0** (상용 이중 라이선스) | PDF 엔진 | **제품 사용 금지(기존 제외 목록)**. 읽기만 허용, 코드 복사 금지 |
| pymupdf/pymupdf4llm | **AGPL-3.0** | PyMuPDF 기반 LLM용 Markdown 추출 | 동일하게 제외 |
| microsoft/Recognizers-Text | MIT | 숫자, 단위, 날짜·시간 인식과 정규화(.NET 주력, Python alpha) | DocSemantic의 한국어 수·날짜 정규화 참고 |
| ePapyrus TextSense | 상용 제품 | 한국어 AI OCR 서버 제품 | 상용 경쟁 제품. 공개 정보만 기록 |

## 2. RapidOCRLite 조사 (v0.1 핵심)

조사 범위:

- 커밋 `9c8769008c07e13867c173c786fdc66c7fb314b4` (2026-11-17), README와 디렉터리 구조
- 저장소는 `data/third_party/research/`(git 제외)에 읽기 전용으로 받았고, 코드는 복사하지 않았다

### 2.1 공개 및 코드 확인 사항

| 주제 | RapidOCRLite | DocOCR v0.1 | 관련성 |
|---|---|---|---|
| DB 후처리 | `cv2.minAreaRect`와 `cv2.fillPoly` 산술을 C++로 포팅했다 [공개]. unclip은 Clipper 6.4.2를 vendoring해서 그대로 쓴다 [공개] | hull, calipers, miter offset을 직접 구현했다. float 좌표 | 공식과 같은 결과를 내려면 **정수 산술까지 재현해야 한다**. 우리는 정수화를 흉내 낸 실험으로 같은 결론을 얻었다 [실측, TEXT_DETECTION §6.1: IoU 0.93–0.97 → 0.99–1.0] |
| 좌표 반올림 | 공식(PaddleX/RapidOCR 3.x)과 같은 정수화를 따른다 [공개] | float 유지 | 좌표의 연속성(우리)과 공식과의 비트 일치(Lite) 중 어느 쪽을 택하느냐의 문제 |
| Perspective crop | `getPerspectiveTransform`과 `warpPerspective INTER_CUBIC / BORDER_REPLICATE`를 **플랫폼별 float/fp16 bicubic 산술까지** 포팅했다 [공개] | DLT homography(직접 구현)와 cv2 `warpPerspective` | **crop 경계 민감도(§2.2)와 직접 관련된다** |
| Resize·보간 | `cv2.resize INTER_LINEAR`의 고정소수점 산술을 포팅했다. Apple arm64에서는 KleidiCV 경로를 쓴다 [공개] | cv2.resize | 같은 이미지라도 보간 구현이 다르면 rec 입력이 달라진다 |
| Padding·정규화 | rec 리사이즈, 패딩, 정규화를 포팅했다 [공개] | 직접 구현. 공식 대비 최대차 1.2e-7 [실측] | – |
| 수치 parity | RapidOCR 3.10 대비 text_det 212장에서 전체 텍스트 차이 0/212, text_rec 310개 crop에서 0/310 [공개]. det 박스는 x86에서 211/212 동일. 남은 1장은 확률 맵 차이 [공개] | 공식 PaddleX 대비 component parity [실측, BASELINE §4] | 측정 방식이 비슷하다. 우리도 기준 데이터셋을 고정하고 CI 게이트로 만들 수 있다 |
| CPU/GPU·크로스 플랫폼 parity | **"확률 픽셀 하나가 0.3 이진화 경계에 걸리면, 같은 rapidocr 커밋에서도 CPU 종류(AVX2/AVX-512)에 따라 박스가 1 px 달라진다. 그러면 crop이 이동하고, rec 배치와 이웃 줄의 word box까지 바뀐다"** [공개]. AVX2 경로의 결과 일치를 CI 게이트로 쓴다 | TF32가 켜진 CUDA 결과는 CPU와 이진 맵 820픽셀이 달랐고, 끄면 1픽셀만 달랐다 [실측] | **같은 현상을 각자 독립적으로 관찰했다.** 런타임 커널 선택이 경계 픽셀을 바꾼다 |
| GPU | Vulkan/Metal 백엔드. 검출 입력, DB, crop은 CPU 포트를 공유해서 결과가 같다 [공개] | ORT CUDA EP | 전후처리를 CPU 공통 코드로 두는 설계가 parity에 유리하다 |
| lite 모델 | Indra OCR 가중치. **수정 OpenRAIL-M**: 매출 또는 투자 2천만 달러 초과 기업은 연구용만 허용, 경쟁 서비스 금지, 출력물에도 적용 [공개] | – | **제품 사용 불가 (LICENSE_POLICY: 사용 제한 조항이 있는 가중치)**. 참고만 한다 |

### 2.2 DocOCR의 crop 경계 민감도와의 관계 [실측]

- 같은 가중치와 같은 입력을 썼다. 공식 PaddleOCR CPU와 DocOCR CPU의 박스는 꼭짓점 중앙값 0.75–0.97 px 차이다.
- 그런데 인식 결과가 줄 단위로 다른 비율이 smoke 11.2%, DocLayNet 5.7%, KDoc 6.2%다(`evaluation/reports/raw/crop_boundary.json`).
- 차이 대부분은 공백과 문장부호다.
- GT가 있는 smoke에서 판정한 결과: DocOCR이 맞은 경우 9, 공식이 맞은 경우 2, 둘 다 틀린 경우 28. 한쪽이 체계적으로 낫지 않다.
- 해석: RapidOCRLite가 보고한 "1 px → crop 이동 → rec 변화"와 같은 계열이다. 인식 모델이 경계 1–2 px에 민감하다. 공백 판단이 특히 불안정하다.
- 개선 연구 후보: Adaptive Crop. 여러 경계로 crop해서 합의를 보거나, confidence 기반으로 재시도한다. v0.1에서는 기록만 하고 구현하지 않는다.

## 3. RapidOCR 비교 설계와 결과

- **같은 조건이 가능한가**: 가능하다. RapidOCR 3.x는 `Det.model_path`, `Rec.model_path`, `Rec.rec_keys_path`로 임의의 ONNX와 사전을 받는다 [공개, config.yaml].
- 그래서 DocOCR과 **같은 ONNX 파일(SHA-256 동일), 같은 `inference.yml` 사전**을 넘기고 파라미터를 맞췄다(`benchmarks/third_party/rapidocr_ref/run_rapid.py::same_condition`):

  | 항목 | 설정 |
  |---|---|
  | 분류기 | 끔 |
  | text_score 필터 | 0 |
  | 이미지 사전 리사이즈와 패딩 | 끔 |
  | det | min:64, ImageNet mean/std, thresh 0.3, box 0.6, unclip 1.5, dilation 끔 |
  | rec | 배치 6 |

- 남는 차이는 RapidOCR의 전후처리 구현과 ORT 세션 기본값뿐이다. 즉 이 비교는 **런타임과 구현 비교**이고, 모델 비교가 아니다.
- RapidOCR 기본 모델(PP-OCRv6 small ch)은 **한글 사전이 없어서** 한국어 모델 비교는 할 수 없다. PP-OCRv6 small 사전의 한글 음절 수는 0이다(configs/models/ppocr_v6_small_rec.toml의 기존 실측).
- GPU 비교는 하지 않았다. `.venv-rapid`에 CUDA pip 런타임(약 2.3 GB)을 더 설치해야 하는데, 다운로드 예산 10 GB에 거의 다다랐기 때문이다. **미측정**.
- **결과 [실측, run `ocr-20261130T083619Z-6916e5`, repeat 3]**:

  | 지표 | RapidOCR CPU | DocOCR CPU | 공식 PaddleOCR CPU |
  |---|---|---|---|
  | smoke det H / E2E H | 75.4 / 56.6 | 74.5 / 56.9 | 75.4 / 55.8 |
  | DocLayNet det H / E2E H / aligned CER | 78.8 / 57.2 / 18.14% | 78.8 / 57.2 / 18.09% | 78.5 / 57.1 / 18.15% |
  | KDoc 엄격 / 공백 무시 | 48.2% / 81.4% | 47.4% / 81.0% | 47.4% / 81.0% |
  | KDoc P50 / P95 | 3,097 / 7,478 ms | 2,474 / 5,447 ms | 25,769 / 57,209 ms (oneDNN 끔) |

  - 세 구현의 정확도는 같은 수준이다.
  - 줄 텍스트 일치율은 DocOCR vs RapidOCR 89.7–94.4%, DocOCR vs 공식 88.8–94.3%다. 같은 crop 경계 현상이다.
  - 같은 ORT 1.32.0인데 RapidOCR이 DocOCR보다 12–25% 느리다. 원인은 분해하지 않았다. **"DocOCR이 더 빠르다"는 이 한 PC, 한 설정에서의 측정일 뿐이다.**

## 4. 직접 구현할 가치가 있는 기술 / 오픈소스 활용 / 기여 후보

| 분류 | 항목 | 근거 |
|---|---|---|
| 직접 구현 (R-OCR, R-NAT) | DB, crop, CTC 전체 경로의 **결정론적(bit-exact) 모드**. 정수 산술과 보간 산술을 고정한다 | RapidOCRLite가 이것이 가능하고 유용함을 보였다 [공개]. 우리 parity 도구를 재사용할 수 있다 |
| 직접 구현 | Adaptive Crop / Adaptive Resolution / Selective Retry | crop 민감도 [실측]. 해상도와 속도의 관계(E5) [실측] |
| 직접 구현 | 한국어 띄어쓰기 오류 분석과 보정 | KDoc 실패의 54%가 공백 [실측] |
| 오픈소스 활용 (허용 라이선스) | Docling heron 레이아웃 (MIT/Apache) | 기존 M4 계획 |
| 오픈소스 활용 | Recognizers-Text (MIT) | 한국어는 Number/Ordinal/Percentage 지원. DateTime과 Boolean은 Specs-only, 일부 Unit은 Partial/Extraction-only [공개, README 표]. DocSemantic에서 비교 기준선으로 쓸 수 있다 |
| 기여 후보 | Recognizers-Text 한국어 DateTime spec 구현 | README가 한국어 기여를 명시적으로 요청한다 [공개] |
| 기여 후보 | RapidOCR / PaddleOCR 한국어 사전 누락 기호 보고 | `○`, `■`, 「」, 『』, 《》, ㈜, ℃, ㎡ 등이 korean_PP-OCRv5 사전에 없다 [실측] |
| 기여 후보 | KDoc-OCRBench 측정 도구 | presence 정확 매칭(Myers)과 공백 무시 진단 지표 |
| 사용 금지 | PyMuPDF / pymupdf4llm (AGPL), Indra OCR lite 가중치(제한형 OpenRAIL-M) | LICENSE_POLICY |

## 5. 상용 제품: ePapyrus TextSense

출처는 `https://www.epapyrus.com/kor/product/server/textsense.php` 공개 페이지(2026-11-30 조회)다. 아래는 모두 **[공개]** 내용이고 검증하지 않았다.

- 제품 설명: "문맥을 이해하는 AI OCR", "대용량 문서 이미지 텍스트 변환 솔루션"
- 기술 주장: "인공지능이 문장 단위로 학습한 데이터를 바탕으로 문맥을 파악해 텍스트를 인식"
- 문서 처리 기능:
  - 비정형 레이아웃 지원
  - "우수한 한글 인식"
  - 표를 찾아 엑셀로 변환
  - 구겨지거나 훼손된 문서에서도 높은 정확도 유지
  - 멀티스레드 대용량 처리
  - Searchable PDF 변환
- 응용 기능:
  - 문서 자동 분류
  - 신분증, 청구서류, 처방전, 팩스 문서 자동 인식
  - 문서 정합성 검사
- 시스템 요구사항 표기: 4코어 또는 8코어 (AVX2 명령어 지원), Linux 32bit 미지원
- 같은 회사 제품군에 PyMuPDF Office와 MuPDF WebViewer가 있다. MuPDF 계열 상용 라이선스를 판매하는 것으로 **보인다**(공개 메뉴 기준).
- 정확도 수치와 비교 기준은 공개 페이지에서 찾지 못했다. **비교 불가.**

차별성을 검증하려면 같은 문서셋(예: KDoc 공개 하위셋)에서 제품 데모 결과를 얻어야 한다. 이는 외부 서비스로 문서를 보내는 일이므로 별도 승인이 필요하다(CLAUDE.md 규칙 5).

## 6. 비교 벤치마크 설계 원칙 (기술적 차별성 검증 방법)

1. **같은 가중치 비교**(런타임과 구현): SHA-256이 같은 ONNX, 같은 사전, 같은 파라미터를 쓴다. 지표는 정확도(det, E2E, aligned CER, presence)와 지연, 자원이다. 대상: 공식 PaddleOCR, RapidOCR, DocOCR.
2. **모델 비교**: 같은 데이터셋과 같은 평가 코드로 비교하되, 지원 기능과 언어가 다른 모델은 한 점수로 합치지 않는다(BENCHMARK 원칙).
3. **parity 게이트**: 고정된 입력 텐서에서 component별 최대 오차와 박스 IoU를 본다. 런타임과 정밀도(TF32 등)가 바뀔 때마다 다시 측정한다.
4. **우위 주장 조건**: 같은 조건, 재현 명령어, run id, 반복 수, 분산이 모두 있어야 한다. 1회 측정이나 공개 수치끼리의 비교로는 주장하지 않는다.

## 7. 독자 기술 연구 후보 (ROADMAP 장기 트랙과 연결)

| 트랙 | 후보 | 우리 데이터 근거 |
|---|---|---|
| DocOCR | Adaptive Crop, Adaptive Resolution, Selective Recognition Retry, Script-aware Recognition, Korean Jamo Error Analysis | crop 민감도, E5, 공백 54%, 사전 미포함 15% |
| DocRuntime | Python/C++ 수치 parity, CPU/GPU 실행 parity, 저자원 네이티브 추론 | parity 도구, TF32 실측, RapidOCRLite 사례 |
| DocSemantic | WSD, 한국어 자연어 수 파싱, typed value 정규화, NER, entity linking, 관계 추출, locale 정규화 | Recognizers-Text 한국어 공백 영역 |
| DocVerifier | source grounding, 수학적 일관성, cross-model 검증, confidence 보정, 불확실성 기반 재시도 | 기존 verification primitives, model_raw confidence |
| DocIndex | 구조 기반 chunking, contextual embedding, dense/sparse hybrid, 수·날짜 메타데이터 필터, provenance | docling-core chunking 참고 |

## 8. 한계

- 저장소 조사는 README, 공개 문서, 디렉터리 구조, 일부 소스를 읽는 데서 그쳤다. 빌드하거나 실행한 것은 RapidOCR(Python 3.x)뿐이다.
- 별(star) 수와 최근 활동일은 조회 시점 기준이며 품질 지표가 아니다.
