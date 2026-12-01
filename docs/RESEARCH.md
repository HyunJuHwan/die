# Research Findings (Phase 0)

- **확인일: 2026-11-27.** 모델별 상세 내용과 URL은 MODEL_COMPARISON.md, 데이터셋은 BENCHMARK.md §3, 라이선스는 LICENSE_INVENTORY.md를 본다.
- 이 문서의 모든 성능 수치는 **실측값이 아니다.** 벤더나 논문이 보고한 값이다.

## 1. 핵심 발견

| # | 발견 | 영향 | 근거 |
|---|---|---|---|
| F1 | PaddlePaddle v3.4.0이 Windows를 지원하는 **마지막 릴리스**다 | product 런타임에서 Paddle을 배제한다. Paddle 모델은 ONNX로 변환해 실행한다 | github.com/PaddlePaddle/Paddle/releases/tag/v3.4.0 |
| F2 | PP-OCRv6에는 **한국어가 없다** | 한국어는 `korean_PP-OCRv5_mobile_rec`로 고정한다 | paddleocr.ai PP-OCRv6 문서, HF 모델 카드 |
| F3 | PaddleOCR-VL 1.0은 한국어를 명시하지만, 1.5/1.6 카드에는 한국어가 없다 | 1.0을 Baseline으로 두고, 1.5/1.6은 실측한 뒤 채택한다 | HF PaddlePaddle/PaddleOCR-VL* |
| F4 | **DEIMv2가 2026-08-24에 비상용 라이선스로 변경**됐다 | EXCL. DEIM v1이나 D-FINE을 쓴다 | github.com/Intellindust-AI-Lab/DEIMv2 LICENSE |
| F5 | RF-DETR은 모델 크기에 따라 라이선스가 갈린다 (PML 1.0) | `rfdetr` N–L만 허용한다. `[plus]` 설치를 금지한다 | github.com/roboflow/rf-detr |
| F6 | MinerU가 AGPL에서 자체 라이선스로 바뀌었다 (MAU·매출 상한, 표기 의무). 단 2509 가중치는 여전히 AGPL이다 | COND. Pro-2605 가중치만 사용한다 | github.com/opendatalab/MinerU LICENSE.md |
| F7 | Surya/Marker 코드는 Apache-2.0으로 바뀌었지만 가중치는 OpenRAIL-M(매출 상한)이다 | BENCH | github.com/datalab-to/* |
| F8 | HunyuanOCR 라이선스의 적용 지역에 **한국이 포함되지 않는다** | EXCL | HF tencent/HunyuanOCR LICENSE |
| F9 | 국내 VLM 중 바로 상용 가능한 것이 없다. EXAONE 4.5는 NC, Kanana는 온프레미스·API 재판매에 별도 라이선스가 필요하다. HyperCLOVA X SEED는 경쟁 금지와 MAU 상한이 있다 | 한국어 VLM은 Qwen3.5 / Qwen3-VL / PaddleOCR-VL / Gemma 4 계열에서 고른다 | 각 HF LICENSE |
| F10 | KETI HAECHI-27B는 Apache-2.0이지만 학습 데이터를 공개하지 않았다. CorpusClassifier는 **주제 분류기**이며 문서 유형 분류기가 아니다 | HAECHI는 COND(KETI 문의 필요). 분류기는 보조 신호로만 쓴다 | HF KETI-NLP/* |
| F11 | OmniDocBench·MORE 데이터는 "research only / non-commercial"이다 | 내부 평가에 쓸 수 있는지 법무 판단이 필요하다. 판단 전까지 REVIEW로 분리한다 | 각 데이터셋 카드 |
| F12 | 상업 조건이 명확한 한국어 문서 평가셋은 **KDoc-OCRBench-V2**(annotation CC BY 4.0, 문서는 공공누리 1유형 또는 제한 없음)가 사실상 유일하다 | 한국어 1차 평가셋으로 삼는다. 자체 데이터셋을 구축해야 한다 | HF ONTHEIT/KDoc-OCRBench-V2 |
| F13 | AI Hub 데이터는 내국인만 신청할 수 있고, 국외 반출과 상업 판매는 별도 협의가 필요하다. 학습한 모델의 상용화 가능 여부는 명시되어 있지 않다 | 사용 여부는 사업 주체와 법무가 결정한다 | aihub.or.kr 이용정책 |
| F14 | PubTabNet TEDS 코드가 GPL 패키지 `distance`를 import한다 | TEDS는 apted(MIT)와 rapidfuzz(MIT)로 재구현한다 | PubTabNet src/metric.py, PyPI Distance |
| F15 | vLLM은 Windows를 기본 지원하지 않는다. onnxruntime-directml은 유지보수 모드로 전환됐다 (WinML로 이전) | Windows VLM은 transformers나 llama.cpp로 실행한다. 서빙은 Linux에서만 한다 | docs.vllm.ai, onnxruntime.ai |
| F16 | 명세의 개발 환경(M5 / 48GB)과 실제 환경(Windows / 32GB (2026-11-30 정정: 최초 16GB 표기는 오류) / RTX 3050 8GB)이 다르다 | 로컬 VLM은 ≤4B(또는 Q4)로 제한한다. 대형 모델은 원격 GPU를 쓴다 (승인 필요) | 실측 (`nvidia-smi`, CIM) |

## 2. 경쟁 기술 현황

출처별로 측정 조건이 달라 순위는 매기지 않는다.

| 제품 | 출력 | 한국어 (공식) | 배포 | 공개 수치 |
|---|---|---|---|---|
| Upstage Document Parse | HTML·MD, 레이아웃, 좌표 | Hangul·Hanja OCR | API, 마켓플레이스, 온프레미스 | DP-Bench (벤더 측정, MIT 데이터) |
| Azure Document Intelligence v4 | Read, Layout, KV, prebuilt | 예 (인쇄·필기) | Cloud, 컨테이너 | 1st-party 수치 없음 |
| Google Document AI | OCR, Layout, Form | 예 | Cloud | 없음 |
| AWS Textract | Text, Tables, Layout, Forms, Queries | 텍스트·표·레이아웃만 지원. **Forms·Queries는 한국어 미지원** | Cloud | 없음 |
| NAVER CLOVA OCR | General, Template, Document | 확인 불가 | Ncloud | 없음 |
| Mistral OCR 4 | MD, bbox, 블록, confidence | 한국어 미명시 | API, 엔터프라이즈 셀프호스팅 | 벤더 수치: olmOCR-bench 85.2 ("directional") |
| Reducto / LlamaParse / Unstructured | parse, extract, chunk | 확인 불가 | SaaS / VPC | – |

**차별화 지점 (가설이며, 검증은 Phase 2–3에서 한다)**

1. 영역 단위 적응형 라우팅으로 비용과 지연을 줄인다.
2. Grounding 검증과 `Uncertain` 상태 명시로 hallucination을 통제한다.
3. 처리 과정 전체를 추적할 수 있다 (Trace).
4. 상용 라이선스가 보증된 온프레미스 배포.
5. 한국어 공공·금융 문서에 특화한다.

## 3. 미해결 연구 질문

- 한국어 Fast OCR(PP-OCRv5 korean)과 로컬 VLM(PaddleOCR-VL 0.9B) 사이의 CER·속도 트레이드오프. 실측이 필요하다.
- Docling heron과 PP-DocLayout 간 클래스 체계 차이, 그리고 한국어 공공문서에서의 mAP.
- KDoc-OCRBench-V2에는 읽기 순서 테스트가 없다. 읽기 순서를 평가하려면 자체 라벨이 필요하다.
- 영역 단위 confidence calibration을 하려면 held-out 세트가 얼마나 커야 하는가.

## 4. 연구 의제 (2026-11-30, ADR-0011)

아래 표는 공부와 실험의 대상이다. 논문 서지는 원문으로 재확인하고, **참고 구현의 코드와 가중치 라이선스는 채택 전에 확인**한다 (지금은 미확인).

### 4.1 OCR Core

| 주제 | 대표 문헌 | 핵심 질문 | 연결 |
|---|---|---|---|
| DBNet / DBNet++ | Liao et al., AAAI 2020; TPAMI 2022 | 미분 가능한 이진화가 후처리를 얼마나 단순하게 만드는가? unclip ratio와 box threshold가 한글 받침이나 작은 글자에 주는 영향은? | PP-OCRv5 det가 DB 계열 (R-003) |
| CRAFT | Baek et al., CVPR 2019 | 문자 단위 region/affinity 방식은 곡선·불규칙 텍스트에서 DB 대비 어떤 장단점이 있는가? | 비교 연구 |
| CRNN + CTC | Shi et al., TPAMI 2017; Graves et al., ICML 2006 | CTC의 조건부 독립 가정이 한국어 음절 인식에 어떤 한계를 주는가? | R-004 |
| SVTR | Du et al., IJCAI 2022 | RNN 없는 단일 비전 모델이 지역·전역 mixing으로 문맥을 어떻게 대체하는가? | PP-OCRv5 rec 계열 구조 분석 |
| Transformer / Attention OCR | TrOCR (Li et al.), PARSeq (Bautista & Atienza, ECCV 2022), ABINet (Fang et al., CVPR 2021) | 언어 모델 결합(autoregressive, permuted, iterative)이 정확도와 지연에 주는 trade-off는? | R-OCR-5 |
| 한국어 특화 | (자체 분석) | 음절 11,172자 대 자모 분해 출력 공간, 혼동 행렬, 희귀 음절 처리 | R-OCR-3 |
| 전처리·후처리 | (자체) | deskew, 대비 보정, 해상도 정규화가 CER에 주는 효과 (합성 low_res/skew 셋으로 Ablation) | Phase 1 M4–M6 |

### 4.2 Native Runtime

| 주제 | 핵심 질문 | 참고 (라이선스는 채택 시 재확인) |
|---|---|---|
| ONNX Runtime C++ API | 세션 옵션, IOBinding, 메모리 arena, EP 선택과 fallback 탐지를 Python과 동일하게 보장할 수 있는가? | ONNX Runtime (MIT) |
| 전·후처리의 C++ 이식 | Python(numpy/OpenCV) 대비 이득은 어디서 나오는가 (복사 제거, 벡터화, 스레딩)? | OpenCV (Apache-2.0) |
| 바인딩 | pybind11 대 nanobind: 호출 오버헤드, 버퍼 프로토콜, 빌드 복잡도 | pybind11 / nanobind (BSD 계열) |
| 빌드·배포 | CMake + vcpkg/conan 대 수동, Windows MSVC 대 Linux GCC ABI | CMake (BSD-3) |
| 동일 조건 벤치마크 | 같은 모델·입력·EP·스레드 수에서 Python과 C++의 E2E·구간별 지연 비교 방법론 | 기존 harness 확장 |
