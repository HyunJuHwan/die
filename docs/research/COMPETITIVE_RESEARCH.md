# R-008 COMPETITIVE_RESEARCH: 경쟁·참고 프로젝트 조사와 비교 설계

- 트랙: Research / Evaluation
- 상태: v0.1 조사 (2026-11-30). **v0.2 Stage A 보강 (2026-12-01, §9)**: RapidOCR 코드 수준 비교, RapidOCRLite parity 체계, OpenOCR, docling 계열·LangExtract, Upstage·Reducto
- 범위: 주인 지시 Item #11의 참고 저장소 10개와 상용 제품 1개. v0.2 요구서 §6의 목록 전체(§9)
- 관련: OCR_BASELINE_REPORT.md(실측), LICENSE_POLICY.md, ROADMAP.md(장기 연구 트랙), OSS_CONTRIBUTION_CANDIDATES.md(기여 후보, v0.2 신규)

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

---

## 9. v0.2 Stage A 보강 (2026-12-01)

작업 항목: 실행 계획서 A-10 (문서만). 요구서 §6, 승인 문서 §1 D2·D11, §10을 따른다.

### 9.0 표기와 조회 기준

§0의 표기에 하나를 더한다.

| 표기 | 의미 |
|---|---|
| **[공개]** | README, 공식 문서, 논문, 모델·데이터 카드에 적힌 내용. 검증하지 않았다 |
| **[코드 확인]** | 소스(로컬 설치본, 읽기 전용 clone, raw 파일)를 읽고 확인한 동작. 코드는 복사하지 않고 동작만 서술한다 |
| **[실측]** | 이 저장소가 이미 측정한 결과. 출처 문서와 절을 적는다. **이번 A-10에서는 새로 측정하지 않았다**(측정 잠금) |
| **[vendor-reported]** | 상용 제품의 자체 주장. 같은 조건의 비교가 아니다 |
| **미확인 / 확인 불가** | 근거를 찾지 못했다. 기억으로 채우지 않았다 |

- 조회일은 모두 **2026-12-01**이다. GitHub 메타데이터는 인증 없는 공개 REST(`api.github.com/repos/...`, `.../releases/latest`), 모델·데이터 카드는 Hugging Face 공개 API(`huggingface.co/api/...`)로 조회했다.
- 외부 서비스로 문서를 보낸 적이 없다. 상용 API를 호출하지 않았다(D11).
- 큰 파일을 받지 않았다. 사전 텍스트 파일 2개(OpenOCR `mlt_dict.txt` 78 KB, `korean_dict.txt` 14 KB)와 소스 파일 몇 개만 scratchpad에 받아서 읽었다. 저장소에는 넣지 않았다.

### 9.1 RapidOCR 3.10.0 코드 수준 비교 [코드 확인]

- 대상: `.venv-rapid\Lib\site-packages\rapidocr\` (PyPI `rapidocr` 3.10.0, `_version.py`. GitHub 릴리스 v3.10.0, 2026-10-08 게시). 코드 Apache-2.0 (https://github.com/RapidAI/RapidOCR, 2026-12-01 조회).
- 같은 환경의 관련 의존성: onnxruntime 1.32.0, opencv-python-headless 5.1.0.95, numpy 2.5.5, pyclipper 1.4.0, shapely 2.2.0 (dist-info 기준).
- 아래 경로는 패키지 루트 기준이다.

#### 9.1.1 DB 후처리 (`ch_ppocr_det/utils.py::DBPostProcess`)

| 단계 | RapidOCR 동작 [코드 확인] | 위치 |
|---|---|---|
| 기본값 | 세 곳이 서로 다르다. 클래스 기본값 thresh 0.3 / box_thresh 0.7 / unclip 2.0 / dilation 끔, `TextDetector`의 fallback 0.5 / 1.6 / dilation 켬, `config.yaml` 0.5 / 1.6 / dilation 켬 / `score_mode: fast`. 실제로는 config 값이 쓰인다 | `DBPostProcess.__init__`, `ch_ppocr_det/main.py::TextDetector.__init__`, `config.yaml` |
| 이진화 | `pred > thresh`. dilation이 켜지면 2×2 커널 `cv2.dilate` | `DBPostProcess.__call__` |
| contour | `cv2.findContours(bitmap*255, RETR_LIST, CHAIN_APPROX_SIMPLE)`, 최대 `max_candidates`(1000)개 | `boxes_from_bitmap` |
| 최소 박스 | `cv2.minAreaRect`(float32) → `cv2.boxPoints`. 짧은 변 < `min_size`(3, 고정값)이면 버린다. unclip 뒤에는 < 5(`min_size + 2`)이면 버린다 | `get_mini_boxes`, `boxes_from_bitmap` |
| polygon scoring `fast` | 박스 4점의 bbox를 floor/ceil로 잘라 맵 경계로 clip한다. 점을 **int32로 절삭**해 `cv2.fillPoly`로 마스크를 만들고, `cv2.mean(맵, 마스크)`를 점수로 쓴다 | `box_score_fast` |
| polygon scoring `slow` | 원래 contour(정수 좌표)의 bbox와 `fillPoly` 마스크 평균. 곡선 텍스트에서만 fast와 차이가 크다 | `box_score_slow` |
| unclip 거리 | `D = area × unclip_ratio / perimeter`. shapely `Polygon`으로 float 박스의 면적과 둘레를 구한다 | `unclip` |
| unclip 실행 | `pyclipper.PyclipperOffset`에 `JT_ROUND`, `ET_CLOSEDPOLYGON`으로 넣고 `Execute(D)`한다. pyclipper는 입력 점을 C 정수 `IntPoint`로 바꾼다(`_to_clipper_point`, fonttools/pyclipper master의 `_pyclipper.pyx` 926행, 2026-12-01 조회). 출력도 정수 polygon이다. 기본 `ArcTolerance` 0.25. 설치본 1.4.0의 소스는 따로 대조하지 않았다 | `unclip` |
| 재적합 | 정수 polygon에 다시 `get_mini_boxes`(minAreaRect) | `boxes_from_bitmap` |
| 좌표 복원과 정수화 | `x / map_w × src_w`를 **`np.round`** 후 `[0, src_w]`로 clip하고 `astype(int32)` | `boxes_from_bitmap` |
| 2차 정리 | `order_points_clockwise`(x 정렬 후 좌·우 쌍을 y로 정렬하는 imutils 방식, float32로 반환) → `clip_det_res`가 각 좌표를 `int()`로 `[0, w−1]`, `[0, h−1]`에 clip → 변 길이를 `int(norm)`로 계산해 3 이하면 버린다 | `filter_det_res` |
| 읽기 순서 | 왼쪽 위 y로 stable 정렬한 뒤, 인접 y 차이가 10 px 이상일 때마다 줄 번호를 올리고 줄 안에서 x로 정렬한다 | `ch_ppocr_det/main.py::TextDetector.sorted_boxes` (`_BOX_SORT_Y_THRESHOLD = 10`) |
| polygon 출력 | quad만 낸다. PaddleX의 `det_box_type: poly`에 해당하는 경로는 3.10.0에 없다 | 검색 결과 |

#### 9.1.2 검출 입력, 이미지 사전 처리

| 항목 | RapidOCR 동작 [코드 확인] | 위치 |
|---|---|---|
| det 리사이즈 | `int(h×ratio)` 후 32의 배수로 `round`. `cv2.resize` 기본 보간(INTER_LINEAR) | `DetPreProcess.resize` |
| det 정규화 | `img.astype(float32) × (1/255) − mean`에서 mean과 std가 float64 배열이라 **연산이 float64로 승격**되고, 마지막에 float32로 바꾼다 | `DetPreProcess.normalize`, `__call__` |
| 페이지 사전 리사이즈 (기본 켬) | `use_preprocess_img: true`, `max_side_len: 2000`, `min_side_len: 30`. 긴 변이 2000을 넘으면 32의 배수로 줄인다. **crop도 줄인 이미지에서 잘라 인식한다.** 원본 크기로 되돌리는 것은 박스(`map_boxes_to_original`)와 출력용 crop(`map_img_to_original`)뿐이다 | `main.py::preprocess_img`, `utils/process_img.py::resize_image_within_bounds`, `RapidOCR.build_final_output` |
| 세로 패딩 (기본 켬) | 높이가 30 이하이거나 폭/높이가 8을 넘으면 위아래에 검은 letterbox를 붙여 검출한다 | `utils/process_img.py::apply_vertical_padding` |

- 우리 같은 조건 비교(§3)는 사전 리사이즈와 세로 패딩을 껐다(`run_rapid.py::same_condition`). **RapidOCR 기본 설정으로 고해상도 스캔을 비교하면 인식 입력 해상도부터 달라진다.** EXP-009(Adaptive Resolution)에서 기본 설정 비교를 할 때 주의해야 한다.

#### 9.1.3 Crop (`utils/process_img.py::get_rotate_crop_image`)

| 항목 | RapidOCR 동작 [코드 확인] |
|---|---|
| 입력 좌표 | 위의 정수화된 quad(float32 배열이지만 값은 정수) |
| crop 크기 | W = int(max(norm(p0−p1), norm(p2−p3))), H = int(max(norm(p0−p3), norm(p1−p2))) (절삭) |
| 목표 사각형 | `[0,0], [W,0], [W,H], [0,H]` (float32) |
| 변환 | `cv2.getPerspectiveTransform(points, pts_std)` → `cv2.warpPerspective(img, M, (W, H), borderMode=BORDER_REPLICATE, flags=INTER_CUBIC)` |
| 세로 회전 | `H/W ≥ 1.5`이면 `np.rot90` |

- quad 꼭짓점(픽셀 중심 좌표계)을 출력 사각형의 **바깥 모서리 `W`, `H`**에 대응시킨다. 그래서 마지막 열과 행은 출력 범위(0…W−1) 밖으로 나간다. 이 관례는 PaddleOCR과 DocOCR `crop_quad`도 같다. 세 구현 사이의 차이를 설명하지는 않지만, EXP-003-B(좌표 관례)에서 따로 비교할 후보다. 효과는 **미측정**이다.

#### 9.1.4 인식 입력과 배치 (`ch_ppocr_rec/main.py::TextRecognizer`)

| 항목 | RapidOCR 동작 [코드 확인] |
|---|---|
| 정렬 | crop의 `w/h`를 `np.argsort`로 오름차순 정렬한다. 기본 kind는 quicksort라 **stable이 아니다**. 같은 비율의 줄들 사이 순서는 NumPy의 정렬 경로에 따라 달라질 수 있다(RapidOCRLite가 이 때문에 argsort를 fuzz 테스트한다, §9.2) |
| 배치 | `rec_batch_num`(6)개씩 묶는다. 배치 폭 = `int(48 × max(320/48, 배치 안 최대 w/h))`. **폭 상한이 없다**(PaddleX는 3200, DocOCR도 3200) |
| 리사이즈 | 높이 48, 폭 `ceil(48 × w/h)`(배치 폭을 넘으면 배치 폭). `cv2.resize` 기본 INTER_LINEAR (`resize_norm_img`) |
| 정규화 | float32로 바꾼 뒤 `/255`, `−0.5`, `/0.5`를 차례로 한다 |
| 패딩 | 0으로 채운 `[3, 48, 배치 폭]` 배열의 왼쪽에 붙인다(오른쪽 패딩, 정규화 뒤 0 = 중간 회색) |
| 사전 | ONNX 메타데이터에 `character`가 있으면 그것을, 없으면 `rec_keys_path` 파일을 쓴다. 맨 앞에 `blank`, **맨 뒤에 `" "`를 항상 붙인다** (`CTCLabelDecode.get_character`) |
| CTC 디코딩 | **greedy만 있다**: 프레임별 argmax와 max, 반복 제거, blank(0) 제거. confidence는 문자별 max 확률을 소수 5자리로 반올림한 뒤 평균한다. 입력이 확률인지 logit인지 검사하지 않는다 (`ch_ppocr_rec/utils.py::CTCLabelDecode.__call__`, `decode`) |
| 단어 박스 | `get_word_info`가 문자를 `CN`(한자, U+3000–303F, U+FF00–FFEF)과 `EN_NUM`으로 나눈다. **한글(U+AC00–D7A3)은 `is_chinese_char`에 없어서 `EN_NUM`으로 묶인다** (`utils/utils.py::is_chinese_char`). 한국어 단어 박스 품질에 주는 영향은 **미측정** |

#### 9.1.5 세션과 메모리 (`inference_engine/onnxruntime/main.py::OrtInferSession._init_sess_opts`, `provider_config.py`, `config.yaml`)

| 항목 | RapidOCR [코드 확인] | DocOCR [코드 확인] |
|---|---|---|
| graph optimization | `ORT_ENABLE_ALL` 고정 | 기본 `all`, 설정 가능 (`runtime/onnx_session.py::create_session`) |
| 스레드 | intra/inter 기본 −1이면 ORT 기본값. 1..cpu_count일 때만 설정 | `intra_op_threads` 지정 시에만 설정 |
| CPU arena | `enable_cpu_mem_arena: false`, CPU EP `arena_extend_strategy: kSameAsRequested` | ORT 기본값(arena 켬) |
| CUDA EP | `arena_extend_strategy: kNextPowerOfTwo`, `cudnn_conv_algo_search: EXHAUSTIVE`, `do_copy_in_default_stream: true`. `use_tf32`은 설정하지 않으므로 ORT 기본값을 따른다 | `cuda_options={"use_tf32": …}` 명시 |
| 세션 수 | det, cls, rec 각각 하나 | det, rec 각각 하나 |

- RapidOCR이 DocOCR보다 CPU에서 12–25% 느렸다(§3, [실측]). arena 꺼짐이 원인 후보 중 하나지만 **분해하지 않았다**.
- RapidOCR GPU는 D2에 따라 보류했다. 위 설정만 보면 TF32는 ORT 기본값(켬)을 따를 것으로 **추정**한다. 우리는 TF32가 켜진 경우 이진 맵이 820픽셀 바뀌는 것을 측정했다(TEXT_DETECTION §6.2, [실측]). `cudnn_conv_algo_search: EXHAUSTIVE`가 실행마다 같은 알고리즘을 고르는지도 **미확인**이다.

#### 9.1.6 비교표: crop 경계 민감도 관점

| 항목 | RapidOCR 3.10.0 [코드 확인] | DocOCR v0.1 [코드 확인] | crop 경계 민감도에 대한 예상 영향 |
|---|---|---|---|
| det 리사이즈 | 32 배수 round, INTER_LINEAR | 같은 규칙, INTER_LINEAR 명시 (`preprocess.py::det_target_size`, `resize_for_detection`) | 없음. 공식 PaddleX 대비 텐서 최대차 0.0 [실측, BASELINE §4] |
| det 정규화 | float64로 계산 후 float32 | fused float32 affine (`normalize_to_chw`) | 입력 텐서에 float32 1 ulp 수준 차이가 생길 수 있다. 확률이 0.3 경계에 걸린 픽셀만 영향을 받는다. **미측정** (RapidOCR 대비 텐서 비교는 하지 않았다) |
| 이진화·contour | `>thresh`, RETR_LIST, CHAIN_APPROX_SIMPLE | 같다 (`binarize`, `find_text_contours`) | 없음 |
| min-area rect | cv2 float32 | 자체 rotating calipers float64 (`geometry.py::min_area_rect`) | 1e-4 px 수준으로 예상. 최소 크기 필터 경계에서만 의미가 있다 |
| box score | fast: int32 절삭 fillPoly + cv2.mean / slow: contour | 같은 규칙. slow는 contour를 같은 함수에 넣는다 | box_thresh 경계의 박스 채택 여부만 바뀔 수 있다 |
| unclip | pyclipper 정수 좌표, JT_ROUND, 정수 출력 → minAreaRect | 정확한 miter offset(사각형에서는 round offset의 최소 사각형과 같다), float (`offset_convex_polygon`) | **꼭짓점 차이의 주원인.** 공식 대비 중앙값 0.57–1.13 px. 정수화를 흉내 내면 IoU 0.986–1.000 [실측, TEXT_DETECTION §6.1] |
| 좌표 정수화 | `np.round` → int32, 다시 `int()`로 `[0, w−1]` clip | float 유지, `[0, w]` clip (`ImageTransform.to_original`) | 꼭짓점마다 최대 0.5 px 양자화. 페이지 오른쪽·아래 끝에서는 clip 기준이 1 px 다르다 |
| quad 순서 | `get_mini_boxes` 규칙 + imutils `order_points_clockwise` | 중심각 정렬 + 가장 수평인 윗변 선택 (`order_quad`) | 수평 줄에서는 같다. 45° 근처에서는 시작점이 달라져 W/H가 바뀌고, 1.5배 회전 판정까지 바뀔 수 있다. 문서에서는 드물다. **미측정** |
| crop 크기 | `int(max 변 길이)` | 같다 (`crop_quad`) | 좌표가 0.5 px만 움직여도 W나 H가 1 바뀔 수 있다. 그러면 rec 리사이즈 배율이 바뀐다 |
| homography | `cv2.getPerspectiveTransform` (float32 입력) | 자체 DLT `np.linalg.solve` float64 (`homography_from_quad`) | 같은 정수 quad면 차이는 1e-6 px 이하로 예상(**미측정**). 차이는 입력 좌표에서 온다 |
| warp | INTER_CUBIC, BORDER_REPLICATE | 같다 | 없음 (같은 OpenCV 호출). 단 OpenCV bicubic 산술은 플랫폼마다 다르다(RapidOCRLite가 플랫폼별로 포팅, §9.2) |
| rec 정렬 | `np.argsort` (quicksort, unstable), 입력 순서 = `sorted_boxes` 순서 | Python `list.sort` (stable), 입력 순서 = contour 순서 (`ppocr_onnx.py::PPOCRRecognizer.recognize`) | **같은 비율의 줄들이 다른 배치에 들어갈 수 있다.** 배치 폭이 바뀌면 패딩이 바뀌고, 그러면 결과가 바뀔 수 있다(아래 9.2의 fast mode 근거). **미측정** |
| rec 배치 폭 상한 | 없음 | 3200 (`RecResizeSpec.max_width`) | 종횡비 66.7 초과 줄이 있는 배치에서만 다르다 |
| rec 리사이즈·정규화·패딩 | INTER_LINEAR, `/255 −0.5 /0.5`, 오른쪽 0 패딩 | INTER_LINEAR, `×2/255 −1`, 오른쪽 0 패딩 | PaddleX 대비 1.2e-7 [실측, TEXT_RECOGNITION §5]. RapidOCR 대비는 미측정이지만 같은 수준으로 예상 |
| CTC | greedy, 공백 = 마지막 클래스 | greedy 기본, beam 선택 가능 (`ctc.py`) | 디코더 자체는 같다. 차이는 입력 확률에서 온다 |
| 중복 제거 | 없음 | `suppress_duplicates` | crop과 무관. 줄 수 비교에 영향 |

**정리.** RapidOCR은 PaddleOCR 계열의 정수화 경로(pyclipper 정수 offset, `np.round`, int32)를 그대로 따른다. DocOCR과 RapidOCR의 줄 텍스트 불일치(5.6–10.3%, §3)는 공식 PaddleOCR과의 불일치(5.7–11.2%)와 같은 크기다. 이는 "좌표 정수화 → 0.5–1 px crop 이동 → 인식 변화"라는 BASELINE §7의 해석과 맞는다. 새로 찾은 경로가 하나 있다. **rec 배치 구성(정렬 안정성, 배치 폭)도 줄 텍스트를 바꿀 수 있다.** EXP-003의 원인 분리에서 이것을 따로 통제해야 한다(§9.6).

### 9.2 RapidOCRLite의 수치 parity 체계와 crop 경계 문제에의 적용

- 대상: 읽기 전용 clone `data/third_party/research/RapidOCRLite` @ `9c8769008c07e13867c173c786fdc66c7fb314b4` (2026-11-17). GitHub API의 `pushed_at`도 2026-11-17이라 최신이다(2026-12-01 조회). 코드 Apache-2.0. GitHub 릴리스는 없다(`releases/latest` 404). README 기준 PyPI `RapidOCRLite` 5.0.0a6.
- lite 모델(Indra OCR 가중치)은 수정 OpenRAIL-M이다. 이미 LICENSE_INVENTORY에 **EXCL**로 기록했다. 아래는 **설계 아이디어만** 참고하며, 코드와 가중치는 가져오지 않는다.

#### 9.2.1 parity 검사가 실제로 하는 일 [코드 확인 + 공개]

| 장치 | 내용 | 허용 오차 |
|---|---|---|
| 정확도 세트 parity (README "Accuracy" 절) | SWHL text_det 212장, text_rec 310 crop에서 rapidocr 3.10.0과 비교. 같은 PP-OCRv6 small ONNX(SHA256 동일) | 결과: 전체 텍스트 0/212, rec 0/310 차이. det 박스는 x86에서 211/212 동일(1장은 확률 맵 차이), M4에서 212/212 [공개] |
| `word-box-parity.yml` (CI, push/PR마다) | rapidocr main을 커밋 `558f5660`에 고정해 pip 설치. main의 단어 박스 테스트 이미지, SWHL det 페이지(단어, 단일 문자 모드), SWHL rec crop에서 Lite와 main 출력을 비교 | `tools/word_parity/compare_words.py`: 줄 텍스트, 줄 박스, 단어 텍스트, 단어 박스는 **완전 일치**. 단어 confidence만 `--conf-tol` 기본 1e-2(main이 소수 5자리로 반올림하므로). `--max-word-diffs 4`(CTC argmax 근소차 단어 허용 수). `--det-1px-pages N`: 텍스트가 같고 박스 차이가 좌표당 1 px 이하인 페이지를 N장까지 허용 |
| CPU 독립 기준 | **hard gate는 "Lite를 AVX2로 강제한 결과 vs main의 AVX2 결과"**다. AVX-512 러너에서는 고정 참조 파일 `tools/word_parity/ref/main_avx2.json.gz`(AMD EPYC 7763에서 생성)를 쓴다. 네이티브 AVX-512 결과는 보고만 하고, 1 px 페이지는 2장까지 허용한다 | 위와 같다 |
| `argsort-fuzz.yml` | rec 배치 순서를 만드는 `np.argsort(w/h)`를 네이티브로 재현한 것을 NumPy와 fuzz 비교한다. AVX-512, AVX2(x86-simd-sort), scalar 경로를 각각 같은 경로로 강제한 NumPy와 비교한다. 길이 1..2000, 동률이 많은 양자화 비율, 상수·정렬·역순·±0.0·inf·NaN | 불일치 1건이면 실패 (`tools/argsort_fuzz/fuzz.py`, 기본 20,000 케이스, seed 20261022) |
| `cls-parity.yml` | 방향 분류기 출력을 main과 비교 | – |
| `omnidoc50-windows.yml` (수동 실행) | Windows MSVC x64/x86 × ISA auto/avx2/scalar × 1·4 스레드로 lite 모델 50페이지 회귀. OmniDocBench 페이지는 실행 시 받아 SHA256을 확인하고 저장하지 않는다 | `tools/omnidoc50/compare.py`: 텍스트 완전 일치, 박스 float32 완전 일치, 점수는 최대차를 보고 |
| LoongArch QEMU, Vulkan(lavapipe), Metal | 같은 텍스트, GPU 경로는 CPU와 완전 일치 | LoongArch는 점수가 x86 대비 약 4e-5 이내, 텍스트 동일 [공개] |
| `tests/cross/compare.py` | 재생(replay) 출력을 `expected_cpu_texts.json`과 비교 | 텍스트 일치 |

- README가 밝힌 비트 일치의 조건 [공개]: DB 후처리(`cv2.minAreaRect`, `cv2.fillPoly` 산술 포팅, Clipper 6.4.2 vendoring), `sorted_boxes`, det 리사이즈, crop(`getPerspectiveTransform` + `warpPerspective` INTER_CUBIC/BORDER_REPLICATE의 **플랫폼별 float/fp16 bicubic 산술**), rec 리사이즈·패딩·정규화(`cv2.resize` INTER_LINEAR 고정소수점, Apple arm64에서는 KleidiCV 경로)를 모두 포팅했다(`src/cv_compat.cpp`). 남은 차이의 원인은 네트워크 산술(Lite 커널 vs ORT)뿐이라고 적었다.
- GPU 경로 [공개]: Metal과 strict Vulkan은 검출 입력, DB, crop, rec 배치를 CPU 포트와 공유하고 그래프만 GPU에서 돌린다. 그래서 CPU와 결과가 같다. 이전의 장치 전용 front end(bilinear 축 정렬 crop)는 SWHL 100장 중 67장을 다르게 읽었다고 적었다.
- **rec 배치 폭이 텍스트를 바꾼다는 근거** [공개]: "fast mode"는 crop, 리사이즈, 정규화를 그대로 두고 배치 폭만 줄마다 자기 폭(x86은 32 단위 올림)으로 바꾼다. 그 결과 rapidocr 3.10 대비 rec 9/310줄(x86), 4/310줄(M4)이 달라졌고, **전체 페이지 기준으로는 113/212장(x86), 116/212장(M4)의 텍스트가 달라졌다**. 정확도는 Exact 0.8419 → 0.8355(x86), 0.8452(M4)로 한쪽으로 치우치지 않았다. 또 GPU 폭 배치에서는 "폭 방향으로 섞는 연산 전에 패딩 열을 0으로 만들고, SE 평균을 crop 자기 면적으로 나누고, 각 crop의 자기 CTC step만 디코딩"해야 단일 폭 결과와 같아졌다고 적었다. 즉 **SVTR 계열 rec의 출력은 패딩 폭에 의존한다.**

#### 9.2.2 우리 crop 경계 문제(EXP-003)에 적용할 수 있는 것

승인 §10이 요구한 분석이다. 아래는 **선행 사례**이므로 우리의 독자 기술로 주장하지 않는다.

1. **"Reference Parity Mode / Optimized Mode" 분리는 이미 있다.** RapidOCRLite의 exact(기본) / fast 모드가 그것이다. 승인 §6의 두 모드는 이 선례를 인용해서 설계한다.
2. **허용 오차를 종류별로 나눈다.** 텍스트와 박스는 완전 일치, confidence는 수치 허용, CTC argmax 근소차 단어는 개수 상한, 확률 픽셀이 이진화 경계에 걸린 페이지는 "텍스트 동일 + 좌표당 1 px 이하"일 때만 개수 상한으로 허용한다. 우리 EXP-003 Golden Artifact 비교기도 같은 분류를 쓰면 "공식과 같다"와 "GT에 더 정확하다"(승인 §6)를 분리해서 보고할 수 있다.
3. **CPU 독립 기준을 고정한다.** 같은 ORT라도 CPU 커널 선택(AVX2/AVX-512)에 따라 박스가 1 px 달라진다는 것을 RapidOCRLite가 관찰했다(det/75 사례). 우리 Golden Artifact에는 CPU 모델, ISA, ORT 버전, 스레드 수, TF32 여부를 함께 기록하고, 참조 실행 하나를 고정 파일로 둔다. ORT에서 ISA를 강제하는 공식 옵션이 있는지는 **이번에 확인하지 않았다(미확인)**.
4. **배치 구성을 Golden Artifact에 넣는다.** "같은 crop, 같은 입력 텐서를 양쪽에 넣는다"(요구서 §11)만으로는 부족하다. 배치 구성원과 배치 폭(패딩)까지 같아야 rec 출력이 같다(9.2.1의 fast mode 근거). 그래서 저장 항목에 `batch_id`, `batch_width`, `valid_width`를 더하고, EXP-003 비교는 (a) 같은 배치 재현, (b) batch=1 고정의 두 조건으로 한다. 이것은 EXP-005(동적 배치)와 EXP-006(종횡비 bucketing)의 정확도 회귀 조건이기도 하다.
5. **정렬의 결정성.** RapidOCR과 PaddleX 계열은 unstable `np.argsort`를 쓴다. DocOCR은 stable 정렬이다. 동률 처리 방식이 다르면 같은 박스에서도 배치가 갈린다. RapidOCRLite는 이것을 fuzz로 검증할 만큼 중요하게 다룬다. Reference Parity Mode에서는 공식의 정렬을 그대로 재현하고, Optimized Mode에서는 stable 정렬을 쓴다.
6. **CPU front end 공유.** GPU 경로에서도 det 입력, DB, crop, rec 배치를 CPU 공통 코드로 두면 CPU/GPU 차이를 네트워크 산술로 좁힐 수 있다. DocOCR CUDA 경로도 이미 후처리는 CPU(numpy/cv2)에서 한다. 남는 차이는 TF32 등 네트워크 산술이다(TEXT_DETECTION §6.2, [실측]).
7. **C++ 런타임(R-NAT)에 주는 시사점.** OpenCV `warpPerspective`의 bicubic 산술과 `resize`의 고정소수점 산술이 플랫폼마다 다르다는 것 자체가 RapidOCRLite의 보고다. 우리가 C++로 옮길 때 비트 일치를 목표로 하면 이 산술까지 재현해야 하고, 그렇지 않으면 허용 오차 기반 게이트를 써야 한다. 어느 쪽인지는 R-NAT 단계에서 결정한다.

**적용되지 않는 부분.** RapidOCRLite의 parity는 "같은 구현을 다른 플랫폼에서 재현"하는 문제다. 우리의 EXP-003-B~H는 "어느 crop이 GT에 더 정확한가"라는 정확도 문제를 포함한다. 비트 일치를 달성해도 정확도는 나아지지 않는다(BASELINE §7: 판정 결과 한쪽이 체계적으로 낫지 않음). 두 목표는 따로 평가한다.

### 9.3 OpenOCR (Topdu/OpenOCR)

- 저장소: https://github.com/Topdu/OpenOCR (2026-12-01 조회). 코드 **Apache-2.0**(GitHub API `license.spdx_id`). 마지막 push 2026-09-21. README가 PaddleOCR, PytorchOCR, MMOCR 위에 만들었다고 밝힌다 [공개].
- 확인 방법: README, 저장소 파일 트리(`git/trees/main?recursive=1`, 493개 항목, 잘림 없음), 아래 raw 파일을 읽었다.

#### 9.3.1 연구 주제별 정리

| 주제 | 논문 (arXiv) | 저장소에 실제 코드가 있는가 [코드 확인] | 모델 지원 범위 [공개] | 코드 / 가중치 / 학습 데이터 라이선스 |
|---|---|---|---|---|
| CTC 인식 | Graves 2006 (기존 노트 CTC_DECODING) | 있다. `openrec/modeling/decoders/ctc_decoder.py`, `rctc_decoder.py`, `openrec/postprocess/ctc_postprocess.py`, `openrec/losses/ctc_loss.py` | SVTR, SVTRv2, FocalSVTR, ConvNeXtV2, ResNet+Trans, ViT 백본의 CTC/RCTC 설정이 `configs/rec/svtrs/`, `configs/rec/svtrv2/`에 있다 | 코드 Apache-2.0 |
| SVTR | 2205.00159 (IJCAI 2022) | 있다. `openrec/modeling/encoders/svtrnet.py` | – | 코드 Apache-2.0 |
| SVTRv2 | 2411.15858 (ICCV 2025). 구성요소 [공개, arXiv 초록]: multi-size resizing, feature rearrangement module, semantic guidance module(학습 때만 쓰고 추론 때 제거) | 있다. `encoders/svtrv2.py`, `svtrv2_lnconv.py`, `svtrv2_lnconv_two33.py`, 설정 `configs/rec/svtrv2/*.yml` (`svtrv2_ch.yml`은 `ppocr_keys_v1.txt` 사전, `use_space_char: True`, `CTCDecoder`) | 영어(Union14M-L-Filter 학습)와 중국어 벤치마크. **한국어 모델은 공개 목록에 없다** | 가중치: Google Drive 링크만 있고 **라이선스 표기가 없다(확인 불가 → review)**. HF `topdu/OpenOCR`(svtrv2_ch `.pth`, ONNX)도 카드에 라이선스가 없다. 학습 데이터 Union14M의 라이선스는 **확인 불가** |
| UniRec-0.1B | 2512.21095 (README 링크) | 있다. `openrec/modeling/unirec_modeling/`, `configs/rec/unirec/`, `openrec/postprocess/unirec_postprocess.py` | 중·영 텍스트와 수식, 0.1B. AR 디코더 | HF `topdu/unirec-0.1b`, `topdu/unirec_0_1b_onnx` 카드 **apache-2.0**. 데이터 HF `topdu/UniRec40M` 카드 **apache-2.0**. 단 하위셋 이름(`HWDB2Train`, `hiertext_lmdb`, `ch_pdf_lmdb`, `en_pdf_lmdb`, docs/unirec.md)이 외부 원천을 가리킨다. **원천별 라이선스는 확인하지 않았다 → review** |
| 디코더 선택지 | 각 방법의 논문 | 있다. `openrec/modeling/decoders/`에 CTC, RCTC, NRTR, ABINet, ASTER, SAR, SRN, VisionLAN, PARSeq, CPPD, IGTR, SMTR, LISTER, LPV, MGP, CDistNet, DAN, RobustScanner, MATRN, BUS, CAM, OTE, MDiff4STR(확산), ScriptMoE | – | 코드 Apache-2.0 |
| CTC 디코딩 방식 | – | `ctc_postprocess.py::CTCLabelDecode`는 **argmax greedy만** 한다(반복 제거, blank 0 제거). 파일 트리에 이름에 `beam`이 들어간 파일이 없다. `RCTCDecoder`는 추론 때 softmax를 적용해 **확률**을 낸다 | – | – |
| Script-aware / 다국어: **ScriptMoE** (존재 확인) | **2609.24058** ("All-in-One Multilingual Scene Text Recognition with Script-aware Mixture-of-Experts", 2026-09-21 제출, arXiv abs 페이지 확인) | **OpenOCR 안에 있다.** `configs/rec/scriptmoe/svtrv2_scriptmoe_mlt.yml`, `openrec/modeling/decoders/scriptmoe_decoder.py`, `openrec/losses/scriptmoe_loss.py`, `openrec/postprocess/scriptmoe_postprocess.py`, `openrec/preprocess/scriptaware_ar_label_encode.py`. 별도 저장소 `YesianRohn/ScriptMoE`도 있다 | [공개, scriptmoe/readme.md] SVTRv2 인코더 공유. 디코더 FFN을 sparse MoE로 바꾼다. 이미지 단위 router가 top-2 script expert와 shared expert에 보낸다. 4-way script 분류 head가 보조 감독한다. **CTC가 아니라 AR 디코더**다(BOS/EOS/PAD, 후처리가 `ARLabelDecode` 상속). 10개 문자 체계, 통합 사전 19,684자 + 특수 토큰 3 = 19,687 | 코드: OpenOCR 안은 Apache-2.0. `YesianRohn/ScriptMoE` 저장소는 GitHub API가 라이선스를 감지하지 못했다(**확인 불가**). 가중치: HF Space `Yesianrohn/MultilingualOCR-Demo`에 `model.safetensors`(191 MB)가 있고 Space 카드가 apache-2.0이다. 가중치 전용 라이선스 문서는 찾지 못했다 → review |
| 합성 텍스트 데이터 | TextSSR (ICCV 2025, 확산 기반 합성. arXiv id **확인 불가**). TextMuSS-10M (ScriptMoE 논문) | TextSSR 코드는 이 저장소 트리에서 찾지 못했다(README에 이름만 있다). 합성용 dataset 설정 `configs/dataset/rec/mjsynth.yaml`, `synthtext.yaml`은 있다 | TextMuSS-10M [공개]: 10개 문자 체계 × 100만, 229개 언어, UnionST 합성 엔진. 문자열 구성: 실제 어휘 40%, 문자 셔플 20%, 희귀 문자 확장 20%, News Crawl 문장 20%. SynthText 배경 8천 장 | HF `Yesianrohn/TextMuSS-10M`, `TextMuSS-Bench` 카드 **apache-2.0**. 구성 원천(News Crawl, SynthText 배경, 폰트)의 라이선스는 **확인 불가 → review**. MLT2019, BCTR, Union14M(ScriptMoE 실제 학습 혼합)도 **확인 불가** |
| 그 밖 | MDiff4STR 2512.01422, CMER 2512.13731 (README 링크) | 있다 (`mdiff_decoder.py`, `configs/rec/cmer/`) | – | 코드 Apache-2.0 |

- 관련 HF 모델 `Yesianrohn/OpenOCRv2`(카드 apache-2.0): det, `rec_ctc`(ConvNeXt + 2D-RoPE 인코더 + 선형 CTC head), `rec_ar`를 묶었다. 문자 수 19,685 / 19,687 [공개, 모델 카드]. 지원 언어와 학습 데이터는 카드에 없다(**확인 불가**). OpenOCR 및 ScriptMoE와의 관계는 카드에 적혀 있지 않다.

#### 9.3.2 저자 보고 수치 (한국어 관련) [공개, 저자 보고]

모두 **장면 텍스트(scene text)** 벤치마크이고 우리 문서 데이터와 조건이 다르다. 비교 근거로 쓰지 않는다.

- TextMuSS-Bench Korean(679장) word accuracy: ScriptMoE 87.19, SVTRv2-AR 85.86, SVTRv2(CTC) 85.86, PP-OCRv5 MLT(zero-shot) 75.85.
- CC-OCR 다국어 E2E, PP-OCRv5 검출기를 고정하고 인식기만 교체: Korean F1 92.33(ScriptMoE) vs 78.58(PP-OCRv5 MLT).
- 모델 크기 45.85 M(활성 41.13 M), V100 batch 256 지연 541 ms.

#### 9.3.3 사전 비교: 한국어 문서 문자 커버리지 [코드 확인: 사전 파일 검사, 2026-12-01]

OCR_BASELINE_REPORT §6과 TEXT_RECOGNITION §7의 누락 문자 목록으로 세 사전을 검사했다. **사전에 문자가 있다고 모델이 그 문자를 인식할 수 있는 것은 아니다**(승인 §9). 아래는 출력 공간의 가능성만 본 것이다.

| 사전 | 항목 수 | 한글 음절 | 문서 기호 있음 | 문서 기호 없음 |
|---|---|---|---|---|
| korean_PP-OCRv5 (`data/third_party/paddlex_cache/.../inference.yml`, 우리 현재 모델) | 11,945 | **11,172 (전체)** | □ ● ① ※ ㆍ | 「」『』《》【】〈〉○■△ ⑲⑳㉑㉙ ㈜ ℃ ㎡ ～ ％ |
| OpenOCR `tools/utils/dict/korean_dict.txt` (ScriptMoE readme의 "Korean 3,687"과 같은 크기, 공백 포함 3,688줄) | 3,688 | **1,758** | 「」 | 나머지 전부 |
| OpenOCR `tools/utils/mlt_dict.txt` (ScriptMoE 통합 사전) | 19,683줄 (공백 항목 없음, readme는 공백 포함 19,684라고 적음) | **1,758** | 「」『』《》〈〉■□●※ | 【】○△ ①⑲⑳㉑㉙ ㈜ ℃ ㎡ ～ ％ ㆍ |

- 해석: **어느 공개 사전도 "한글 음절 전체 + 문서 기호"를 함께 갖고 있지 않다.** PP-OCRv5 korean은 음절을 다 갖고 문서 기호가 빠져 있다. OpenOCR 계열은 문서 기호 일부가 있지만 음절이 1,758자뿐이다(전체 11,172자의 약 16%). 어떤 음절 집합인지(예: 빈도 기반인지)는 대조하지 않았다.
- ScriptMoE 통합 사전은 한글 음절이 1,758자라서 저빈도 음절이 나오는 한국어 행정 문서에는 그대로 쓰기 어렵다. 단, 실제 문서에서 1,758자 밖 음절이 얼마나 나오는지는 **미측정**이다.

#### 9.3.4 DocOCR v0.3 후보와의 연결 (승인 §9, §10)

| v0.3 후보 | OpenOCR에서 참고할 것 | 주의 |
|---|---|---|
| Korean Document Character Coverage / Character Dictionary Expansion | §9.3.3의 사전 비교. 음절 전체 + 문서 기호의 합집합 사전이 필요하다 | 사전만 바꾸면 안 된다. head 재학습이 필요하다 |
| Recognition Head Expansion | SVTRv2 CTC 설정에서 사전과 `use_space_char`만 바꿔 재학습하는 구조. `Yesianrohn/OpenOCRv2`의 CTC head 구조 | 가중치 라이선스가 확인된 백본만 쓴다(review 항목 제외) |
| CTC Vocabulary Design / Syllable vs Jamo | ScriptMoE는 문자 단위 AR이고 음절 사전을 쓴다. 자모 분해 출력 사례는 OpenOCR에서 찾지 못했다 | – |
| Script-aware Model Architecture / Mixed-script | ScriptMoE: 이미지 단위 script router + top-2 expert + 보조 script 분류 head | AR 디코더라 CTC 대비 지연이 크다. 문서 줄 단위에서 혼합 문자(한·영·숫자)가 한 이미지에 섞이므로, 이미지 단위 routing이 맞는지는 별도 검증이 필요하다 |
| Synthetic Text Data Generation | TextMuSS-10M의 문자열 구성 비율(실어휘/셔플/희귀 문자 확장/문장), UnionST 엔진, TextSSR(확산 합성) | 폰트와 배경 이미지의 라이선스를 따로 검토해야 한다(ROADMAP R-OCR-3 "폰트 라이선스 클린") |
| CTC 디코더 연구(EXP-004) | OpenOCR도 CTC는 greedy만 제공한다. SVTRv2의 semantic guidance는 학습 단계에서 언어 정보를 넣는다(추론 비용 0) | prefix beam search는 OpenOCR에서 가져올 것이 없다 |

### 9.4 문서 지능·의미 처리 계열 (기존 §1 보충)

§1의 설명을 반복하지 않고, 이번에 새로 확인한 것만 적는다.

| 프로젝트 | 최신 릴리스 (GitHub API, 2026-12-01) | 라이선스 | 새로 확인한 내용 | 관련성 |
|---|---|---|---|---|
| docling | v2.155.0 (2026-11-30) | MIT | `pyproject.toml`의 `standard` 묶음에 `feat-ocr-rapidocr`(`rapidocr>=3.9.1,<4.0.0`)가 들어 있다. 즉 **RapidOCR이 docling 기본 설치의 OCR 엔진**이다 [코드 확인]. 선택 OCR: easyocr, tesserocr, ocrmac(macOS), nemotron-ocr(Linux x86_64, Py 3.12). README: "For individual model usage, please refer to the model licenses found in the original packages" [공개] | RapidOCR의 한국어 처리 개선은 docling 사용자에게도 전달된다(기여 가치, OSS_CONTRIBUTION_CANDIDATES). 모델 라이선스는 엔진별로 따로 봐야 한다 |
| docling-core | v2.108.0 (2026-11-20) | MIT | – | §1과 같다 |
| docling-graph | v1.9.2 (2026-11-08) | MIT | – | §1과 같다 |
| docling-pipelines | v2.1.0 (2026-11-04) | MIT | – | §1과 같다 |
| google/langextract | v1.7.2 (2026-11-07) | Apache-2.0 | [공개, README] LLM으로 비정형 **텍스트**에서 구조화 정보를 뽑는다. 추출마다 원문 위치(`char_interval`)를 붙이고, 위치를 못 찾으면 `None`이다. 제공자: Gemini(클라우드, 권장 기본), OpenAI(extra), Ollama(로컬), 플러그인. OCR은 하지 않는다. "This is not an officially supported Google product." 다국어·한국어 언급은 없다 | DocSemantic·DocVerifier의 **source grounding 설계 참고**(추출값 → 문자 offset). 클라우드 LLM을 쓰면 문서 텍스트가 외부로 나가므로 CLAUDE.md 규칙 5의 승인 대상이다. 로컬 모델을 쓸 때는 그 모델의 라이선스를 따로 확인해야 한다 |
| microsoft/Recognizers-Text | dotnet-v1.8.12 (2025-02-13). 마지막 push 2026-04-17 | MIT | 저장소 설명: "Partial support for JA, KO, AR, SV" [공개] | §4와 같다. 릴리스 간격이 길어 기여 반영 속도는 **미확인** |
| pymupdf4llm | v0.3.4 (2026-02-14) | **AGPL-3.0** | – | 제외 유지(조사만) |

### 9.5 상용 제품 (공개 정보만, D11)

모든 수치는 **[vendor-reported]**이다. 같은 조건의 비교가 아니며 우리 수치와 나란히 놓지 않는다. 내부 구현은 공개되지 않았으므로 추측하지 않는다. API를 호출하거나 문서를 올리지 않았다.

#### Upstage Document AI

| 구분 | 내용 | 출처 (2026-12-01 조회) |
|---|---|---|
| 공개 기능 | Document Parse: 단락, 표, 이미지 등 레이아웃 요소 검출, 읽기 순서 직렬화, HTML/Markdown 출력. 모드 `standard` / `enhanced`(복잡한 표, 차트) / `auto`(페이지별 자동 분류, `document-parse-260128` 이후). 동기 100페이지/요청, 비동기 최대 2,000페이지 | https://console.upstage.ai/docs/capabilities/document-parse |
| 공개 기능 | 입력: PDF, 스캔, 스프레드시트, 슬라이드, 손글씨. "Element coordinates", "Chart recognition". 배포: REST API, AWS·Azure·Snowflake Marketplace. 온프레미스는 "Contact us"로 안내하지만 해당 문구가 Document Parse에 대한 것인지 불분명하다 | https://www.upstage.ai/products/document-parse |
| vendor-reported | "0.6 seconds per page on average", "Processes 100 pages in under a minute", 경쟁사 대비 "5–10x faster"(경쟁사 미명시), DP-Bench에서 "5%+ higher", "TEDS: 93.48", "TEDS-S: 94.16"(데이터셋 명시 없음), "$0.01/page", "SOC2 & ISO 27001 certified" | 같은 페이지 |
| 벤치마크 데이터 | DP-Bench: HF `upstage/dp-bench`, 카드 라이선스 **mit** | https://huggingface.co/api/datasets/upstage/dp-bench |
| 확인 불가 | Document OCR 문서 페이지(`console.upstage.ai/docs/capabilities/document-ocr`)는 스크립트로 렌더링되어 내용을 읽지 못했다. 검색 결과 요약에 "영어·한국어 특화"라는 문구가 있었지만 원문을 확인하지 못해 **미확인**으로 둔다. 모델 구조, 학습 데이터, 공백 처리 방식은 공개되지 않았다 | – |

#### Reducto

| 구분 | 내용 | 출처 (2026-12-01 조회) |
|---|---|---|
| 공개 기능 | Parse, Split, Extract(인용과 bounding box가 붙은 typed JSON), Classify, Edit, Studio. API, Python/Node/Go SDK, CLI, hosted MCP. "30+ file types". Parse 모델 이름 "r-1", "r-1 mini" | https://reducto.ai/, https://docs.reducto.ai/ |
| 공개 기능 | 배포: SaaS(AWS), Hybrid VPC(데이터는 고객 VPC, 처리는 Reducto GPU), Full VPC(AWS/GCP/Azure). "VPC and on-premise deployments are available exclusively for Enterprise customers". air-gapped는 언급만 있다. SOC 2 Type II, HIPAA(BAA), Zero Data Retention(Growth/Enterprise). 문서 메뉴에 "OCR provider configuration" 항목이 있다(내용은 읽지 않음) | https://docs.reducto.ai/enterprise/enterprise-readiness |
| vendor-reported | "combines custom models with frontier models" | https://reducto.ai/ |
| vendor-reported | RD-TableBench 평균 90.2%("reported the top average score"). 같은 페이지가 이 벤치마크를 "vendor-created", "run at a point in time"이라고 적는다 | https://reducto.ai/guides/best-table-extraction-software-complex-pdfs |
| 벤치마크 | RD-TableBench: 사람이 주석한 표 1,000개, 수정 Needleman-Wunsch + Levenshtein 계층 정렬 점수. "only a subset of the evaluation framework is publicly released". 코드와 데이터의 **라이선스 표기가 없다**(확인 불가) | https://github.com/reductoai/RD-TableBench (README) |
| 확인 불가 | 사용하는 OCR 엔진과 VLM, 한국어 지원 범위. 검색 결과 요약에 "layout + OCR + VLM + agentic 검수"라는 설명이 있었지만 공식 원문으로 확인하지 못했다 | – |

#### ePapyrus TextSense (§5 갱신)

2026-12-01에 같은 페이지(https://www.epapyrus.com/kor/product/server/textsense.php)를 다시 읽었다. §5에 더해 새로 확인한 시스템 요구사항이다 [vendor-reported]:

- OS: Ubuntu 20.04 LTS 64-bit 이상, CentOS 8.0 이상
- CUDA 12.1 이상, NVidia-docker2, NVIDIA 드라이버 525.60 이상
- 최소: AVX2 4코어, "GTX 1080 Ti 이상(GPU 메모리 16GB)", RAM 16 GB, 디스크 128 GB. 권장: 8코어, "RTX 2080 Ti 이상(16GB)", RAM 32 GB, 디스크 512 GB. 표기 그대로 옮겼다
- "한국어가 모국어"라는 표현 외에 지원 언어 목록은 없다. 정확도 수치는 여전히 없다

시사점: GPU와 Docker가 필수인 서버 제품이다. CPU 단독 실행이 가능한 DocOCR과는 배포 조건이 다르다. 정확도 비교는 여전히 할 수 없다(§5).

### 9.6 EXP-003 / EXP-004에 대한 시사점

**EXP-003 (crop 경계 민감도)**

1. 원인 후보에 **"rec 배치 구성"**을 더한다. 근거는 두 가지다. RapidOCRLite fast mode는 배치 폭만 바꿨는데 페이지의 53–55%(113–116/212장)에서 텍스트가 달라졌다 [공개]. 그리고 DocOCR(stable 정렬)과 RapidOCR/PaddleX(unstable `np.argsort`)는 정렬 방식이 다르다 [코드 확인]. 기존 BASELINE §7의 불일치에는 crop 이동 효과와 배치 효과가 섞여 있을 수 있다. **분해하지 않았다.**
2. Golden Artifact에 배치 정보(`batch_id`, `batch_width`, `valid_width`, 정렬 키)와 실행 환경(CPU ISA, ORT 버전, 스레드, TF32)을 함께 저장한다.
3. 허용 오차는 RapidOCRLite 방식으로 종류별로 나눈다(§9.2.2-2).
4. EXP-003-B(좌표 반올림) 후보에 공식의 실제 경로를 그대로 넣는다: pyclipper 정수 입력과 출력, `np.round`, `[0, w−1]` clip, `int()` 크기. 그리고 픽셀 중심과 모서리 관례(§9.1.3)도 후보로 둔다.
5. "공식과 같다"(parity)와 "GT에 더 정확하다"(accuracy)는 독립적으로 평가한다. 비트 일치 선례(RapidOCRLite)는 parity만 해결한다.

**EXP-004 (CTC 디코딩과 공백)**

1. RapidOCR, OpenOCR, (기존 측정 기준) PaddleX의 CTC 후처리는 모두 greedy다 [코드 확인; PaddleX는 CTC_DECODING §6.1의 parity 대상]. prefix beam search를 가져올 오픈소스 구현은 이번 조사 범위에서 찾지 못했다. 우리 구현(Graves 2006, Hannun 2014 기반)을 유지한다.
2. 공백은 세 구현 모두 "사전 끝의 별도 클래스"다. RapidOCR은 사전 파일에 상관없이 `" "`를 항상 끝에 붙인다. 공백 판단을 바꾸는 구조적 장치는 어느 오픈소스에도 없다.
3. RapidOCRLite parity 도구는 "CTC argmax near-ties" 단어를 허용 개수로 따로 다룬다(`--max-word-diffs`). 근소차 프레임이 구현 간 차이의 알려진 원천이라는 뜻이다. 이는 우리 실측과 맞는다: beam이 바꾸는 줄은 주로 공백과 글자가 확률을 나누는 프레임이다(CTC_DECODING §6.2, [실측]). Confidence-based Selective Beam의 트리거로 "top-1과 top-2 차이가 작은 프레임 존재"를 검토할 근거가 된다.
4. SVTRv2의 semantic guidance(학습 때만 언어 정보 주입)는 디코더를 바꾸지 않고 CTC 정확도를 올리는 방향이다. v0.3 모델 연구 후보로 기록한다(이번 Milestone에서는 학습하지 않음).
5. rec 출력이 확률인지 logit인지 먼저 확인하라는 승인 §5와 관련해: RapidOCR은 검사하지 않는다. OpenOCR `RCTCDecoder`는 추론 때 softmax를 적용한다 [코드 확인]. DocOCR은 `check_distribution`이 있다(`ctc.py`).

### 9.7 이번 보강의 한계와 확인 불가 목록

- 새로 측정한 것은 없다(측정 잠금). §9.1.6의 "예상 영향"은 실측으로 확인된 행(출처 표기)을 빼면 모두 가설이다.
- pyclipper의 float → 정수 변환이 절삭인지 반올림인지는 Cython 변환 규칙에 달려 있다. 소스(`IntPoint(py_point[0], py_point[1])`)만 확인했고 설치본 1.4.0으로 실행 확인은 하지 않았다. TEXT_DETECTION §6.1은 절삭을 가정한 흉내 실험으로 IoU 0.986–1.000을 얻었다.
- 확인 불가: TextSSR의 arXiv id, SVTRv2 공개 가중치의 라이선스, Union14M·MLT2019·BCTR·News Crawl·SynthText 배경의 라이선스, UniRec40M 하위 원천의 라이선스, `YesianRohn/ScriptMoE` 저장소 라이선스, `Yesianrohn/OpenOCRv2`의 학습 데이터와 지원 언어, Upstage Document OCR 문서 내용, Reducto의 OCR/VLM 구성과 한국어 지원, RD-TableBench 라이선스, ORT의 ISA 강제 옵션 유무.
- RapidOCRLite README의 수치(정확도, 속도, fast mode 차이)는 그 프로젝트의 측정이다. 우리는 재현하지 않았다.
- OpenOCR의 TextMuSS-Bench와 CC-OCR 수치는 장면 텍스트 기준 저자 보고다.
