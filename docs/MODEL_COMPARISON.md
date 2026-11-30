# Model Comparison

- **확인일: 2026-11-27.** 출처는 공식 GitHub(LICENSE, README, releases), Hugging Face 모델·데이터셋 카드 및 API, arXiv, PyPI JSON, 공식 문서다. 모델 다운로드나 성능 실측은 하지 않았다.
- **아래 벤치마크 수치는 모두 벤더가 자체 보고한 값이다.** 데이터셋 버전(OmniDocBench v1.5/v1.6 등), 모드, 하드웨어가 서로 달라 **직접 비교할 수 없다**. 우위 판단은 자체 Harness로 실측한 뒤에 한다 (BENCHMARK.md).
- 판정 기준은 LICENSE_POLICY.md를 따른다. `확인 불가`는 공식 근거를 확인하지 못했다는 뜻이다.
- 약어
  - ALLOW = allowed, COND = conditional, BENCH = benchmark_only, REVIEW = review, EXCL = excluded
  - VRAM 적합성 = 로컬 RTX 3050 8GB 기준의 추정치이며, 측정값이 아니다.

## 1. OCR / Document Parsing

| 후보 | 버전·일자 | 파라미터 | 한국어 | 주요 기능 | 코드 | 가중치 | Base | 판정 | 비고 |
|---|---|---|---|---|---|---|---|---|---|
| PaddleOCR / PP-OCRv5 | PaddleOCR 3.7.0 (2026-06-11) | mobile 수 M | **예** (`korean_PP-OCRv5_mobile_rec`, 공식 Korean set 라인 정확도 88.0%) | det·rec·방향 분류 | Apache-2.0 | Apache-2.0 | – | **ALLOW** | 1차 Fast OCR 후보 |
| PP-OCRv6 | 3.7.0 | 1.5M–34.5M | **아니오** (지원 50개 언어에 ko 없음) | det·rec | Apache-2.0 | Apache-2.0 | – | ALLOW (한국어 부적합) | 기본값으로 쓰면 한국어 CER이 크게 악화된다는 비공식 보고가 있다. `lang="korean"`(v5)을 고정해야 한다 |
| PaddleOCR-VL | 1.0 (2025-10-16), 1.5 (2026-01-29), 1.6 (2026-05-28) | 0.9B | 1.0: **예** (109개 언어). 1.5/1.6: 카드에 한국어 미기재 | 텍스트·표·수식·차트·읽기 순서 | Apache-2.0 | Apache-2.0 | ERNIE-4.5-0.3B (Apache-2.0). NaViT 계열 인코더 라이선스 확인 불가 | **ALLOW** | 로컬 VLM 1순위. 1.5/1.6은 한국어를 실측한 뒤 채택한다. 벤더 수치: VL-1.6 OmniDocBench v1.6 96.33% |
| PP-StructureV3 / PP-DocLayout(L, plus-L, V2, V3) / SLANeXt / PP-FormulaNet | PaddleX 3.7.2 | – | 인식기를 통해 지원 | 레이아웃·표·수식 | Apache-2.0 | Apache-2.0 (HF PaddlePaddle 12개 리포, ONNX 변형 포함) | – | **ALLOW** | PP-Chart2Table은 Base Model 확인 불가로 **REVIEW** |
| PaddlePaddle 프레임워크 | v3.4.0 | – | – | – | Apache-2.0 | – | – | **COND** | **v3.4.0이 Windows를 지원하는 마지막 릴리스**다. product 경로에서는 ONNX를 사용한다 (ADR-0002) |
| RapidOCR | 확인 불가 | PP-OCR ONNX | 예 (PP-OCR korean) | det·rec (ONNX) | Apache-2.0 | Apache-2.0 (PaddleOCR 변환) | PP-OCR | **ALLOW** | Windows·CPU에서 Paddle 없이 실행할 수 있는 경로 |
| Tesseract 5 + tessdata_best | 5.5.5 | – | 예 (`kor`, `kor_vert`) | rec (CPU) | Apache-2.0 | Apache-2.0 | – | **ALLOW** | 보조 Baseline |
| IBM Docling | 2.154.0 | – | RapidOCR 또는 Tesseract 경유 | 파이프라인·읽기 순서·표 | MIT | 모델은 Apache-2.0 / CDLA-P-2.0 | – | **ALLOW** | PyMuPDF에 의존하지 않는다 (pypdfium2, docling-parse 사용). E2E 비교 대상 |
| granite-docling-258M | 2025-09 | 258M | **아니오** (영어 중심) | E2E 변환 | – | Apache-2.0 | SigLIP2 + Granite-165M (라이선스 확인 불가) | ALLOW (한국어 부적합) | |
| MinerU | 4.2 | VLM 1.2B | 파이프라인은 PP-OCRv5 경유. VLM은 zh/en만 지원 | E2E | **MinerU Open Source License** (Apache-2.0 + MAU 1억·월매출 2천만 달러 상한 + 사용 사실 표기 의무) | 2509 버전: **AGPL-3.0**. Pro-2605 버전: Apache-2.0 | – | **COND** (비교용 BENCH) | AGPL인 2509 가중치는 사용 금지 |
| DeepSeek-OCR-2 | 2026-01 | 3B | 확인 불가 | E2E | Apache-2.0 | Apache-2.0 | 확인 불가 | ALLOW (한국어 실측 필요) | |
| LightOnOCR-2-1B | 2026-01 | 1B | 확인 불가 | E2E | 확인 불가 | Apache-2.0 | 확인 불가 | ALLOW (실측 필요) | |
| dots.ocr / dots.mocr | 2026-03 | 3B | 미기재 | E2E | MIT + 별도 "dots.ocr LICENSE AGREEMENT"(본문 확인 실패) | MIT | Qwen2.5-VL | **REVIEW** | |
| Surya / Marker | – | – | 예 | OCR·E2E | Apache-2.0 | **수정 OpenRAIL-M** (펀딩·매출 500만 달러 이상이면 유료) | – | **BENCH** | 비교 대상으로만 사용 |
| Chandra OCR 2 | 2026-03 | ~5B | 예 | E2E | Apache-2.0 | 수정 OpenRAIL-M + **Datalab API와 경쟁 금지** | Qwen3.5 | **EXCL** | |
| olmOCR-2 | 2025-10 | 7B | **아니오** (영어만) | E2E | Apache-2.0 | Apache-2.0 | Qwen2.5-VL-7B | EXCL (요건 미충족) | |
| Nanonets-OCR2-3B | 2025-10 | 3B | 예 | E2E | – | 라이선스 미기재 | **Qwen2.5-VL-3B (Qwen Research License, 비상용)** | **EXCL** | |
| HunyuanOCR | 2026-07 | 1B | 미기재 | E2E | – | Tencent Hunyuan Community License: **적용 지역에서 EU·영국·한국 제외** | – | **EXCL** | |
| EasyOCR | 1.7.2 (2024-09) | – | 확인 불가 | rec | Apache-2.0 | 확인 불가 | – | ALLOW (유지보수 저조) | 후순위 |
| GOT-OCR2.0 | 2024-09 | 0.7B | 확인 불가 | E2E | 확인 불가 | Apache-2.0 | – | ALLOW (후순위) | |

## 2. Vision Language Models

| 후보 | 생성일 | 파라미터 | 한국어 | 문서 벤치(벤더 보고) | 3050 적합성 | 코드 / 가중치 | Base | 판정 |
|---|---|---|---|---|---|---|---|---|
| **KETI-NLP/Qwen3.5-KETI-HAECHI-27B** | 2026-09-04 | 27B dense | 예 | 한국어 OCR exact-match: outdoor 36.13→41.41 (튜닝 전→후) | 불가 (서버 필요) | Apache-2.0 / Apache-2.0 | Qwen3.5-27B (Apache-2.0) | **COND**: 학습 데이터를 공개하지 않았고, 카드에 "제3자 데이터·출력은 추가 조건이 있을 수 있음"이라고 적혀 있다. KETI 문의가 필요하다 |
| KETI-NLP/HyperCLOVA-X-KETI-HAECHI-32B | 2026-09-04 | 33B | 예 | – | 불가 | HyperCLOVA X SEED License | HyperCLOVAX-SEED-Think-32B | **REVIEW** (경쟁 제품 조항, MAU 1천만 상한) |
| Qwen3.5 (0.8B–397B) | 2026-02 | dense / MoE | 201개 언어 (한국어 명시 여부 확인 불가) | 27B: OmniDocBench1.5 88.9, OCRBench 89.4. 4B: 86.2 / 85.0 | 0.8B·2B·4B 가능 | Apache-2.0 / Apache-2.0 | Qwen3.5-Base | **ALLOW** |
| Qwen3-VL (2B–235B) | 2025-09~10 | – | OCR 39개 언어 (한국어 명시 여부 확인 불가) | 크기별 수치 확인 불가 | 2B·4B 가능, 8B는 Q4로 가능 | Apache-2.0 | Qwen3 | **ALLOW** |
| Qwen2.5-VL-7B / 32B | 2025 | – | 다국어 | 7B: DocVQA 95.7, OCRBench 864 | 7B는 Q4로 가능 | Apache-2.0 | – | ALLOW |
| Qwen2.5-VL-3B | 2025-01 | 3B | – | – | – | **Qwen Research License** | – | **EXCL** |
| Qwen2.5-VL-72B | 2025-01 | 72B | – | – | 불가 | Qwen License (MAU 1억 상한, "Built with Qwen" 표기) | – | COND |
| PaddleOCR-VL (0.9B) | 2025-10 | 0.9B | **예 (명시)** | olmOCR-bench 80.0 | 가능 | Apache-2.0 | ERNIE-4.5-0.3B | **ALLOW** |
| Gemma 4 (E2B / E4B / 12B / 26B-A4B / 31B) | 2026-03~05 | – | 140개 이상 (한국어 명시 여부 확인 불가) | OmniDocBench1.5 edit distance: E4B .181, 31B .131 | E2B·E4B 가능 | **Apache-2.0** | – | **ALLOW** |
| Gemma 3 / 3n | 2025 | – | 140개 이상 | – | 4B 가능 | Gemma Terms of Use (금지 사용 정책 승계, 증류 결과도 파생물로 간주) | – | COND |
| MiniCPM-V 4.5 / 4.6 / 4.7 | 2025-08~2026-10 | 1B–35B | 미기재 | 차트만 공개 | 1B 가능 | Apache-2.0 (카드 기준. 전체 모델 라이선스 본문 확인 불가) | Qwen3 / 3.5 | COND (리비전 고정, LICENSE 보관) |
| InternVL3.5 (Qwen3 기반 크기) | 2025-08 | 1B–241B | 확인 불가 | 확인 불가 | 1–4B 가능 | Apache-2.0 | Qwen3 | ALLOW (GPT-OSS 기반 변형은 REVIEW) |
| InternVL3 1B–38B / 78B | 2025-04 | – | – | – | – | MIT / Apache 표기 상충 | Qwen2.5 계열 | 1–38B ALLOW, 78B COND |
| Florence-2-large | 2023-11 | 0.77B | 확인 불가 | – | 가능 | MIT | – | ALLOW (한국어 미검증) |
| Phi-4-multimodal | 2025-02 | 5.6B | 비전은 영어만 | DocVQA 93.2 | Q4로 가능 | MIT | – | ALLOW (한국어 이미지 처리에 약함) |
| Kimi-VL-A3B | 2025-04 | 16B / 2.8B active | 확인 불가 | OCRBench 867 | 경계선 | MIT | Moonlight (MIT) | ALLOW |
| GLM-4.1V-9B / 4.5V | 2025 | – | zh/en만 | – | Q4로 가능 | MIT | – | ALLOW (한국어 약함) |
| Llama 3.2 Vision 11B | 2024-09 | 10.6B | 이미지+텍스트는 영어만 | DocVQA 88.4 | 경계선 | Llama 3.2 Community (EU 법인 제한) | – | COND |
| EXAONE 4.5 33B | 2026-04 | 33B | 예 | OmniDocBench1.5 81.2 | 불가 | **EXAONE NC** | – | **EXCL** |
| Kanana-1.5-v-3b / Kanana-2-v | 2025-07 / 2026-10 | 3.6B | 예 | KoOCRBench 85.93 (자체 벤치) | 가능 | Kanana License: **API·SI·온프레미스 재판매 시 별도 라이선스 필요, 가중치 수정 금지** | – | **REVIEW → 사실상 EXCL** |
| HyperCLOVAX-SEED-Vision-3B | 2025-04 | 3.2B | 예 | – | 가능 | HyperCLOVA X SEED (MAU 1천만 상한, 경쟁 금지, 명칭 표기 의무) | – | REVIEW |
| Upstage TFLOP | 2025-11 | – | – | – | – | CC BY-NC 4.0 | – | EXCL |

## 3. Document Classification / DocRouter 백본

| 후보 | 라이선스 | 한국어 | 판정 | 비고 |
|---|---|---|---|---|
| KETI-NLP/Qwen3.5-2B-CorpusClassifier | 코드 Apache-2.0. KETI 구성요소(LoRA·head·taxonomy)는 **CC BY 4.0** | ko/en | **COND** (출처 표기) | **문서 유형이 아니라 주제 도메인(33 root, 1,029 subject)과 텍스트 상태를 분류한다.** 문서 유형 라우터의 주 신호로는 부적합하고 보조 신호로만 쓴다. `trust_remote_code`가 필요하다 |
| Qwen3.5-0.8B / 2B 파인튜닝 | Apache-2.0 | 예 | ALLOW | 자체 문서 유형 분류기 후보 |
| xlm-roberta / multilingual-e5-base | MIT | 예 | ALLOW | e5-large-instruct는 학습 데이터 출처 문제로 REVIEW |
| mmBERT-base | MIT | 한국어 명시 여부 확인 불가 | ALLOW | |
| Donut (donut-base) | MIT | 예 (SynthDoG-ko) | ALLOW | 이미지 기반 분류·파싱 |
| DiT (rvlcdip) | MIT | 영어 | COND | 자체 클래스로 재학습이 필요하다 |
| LiLT-infoxlm | MIT | 다국어 | COND | InfoXLM 라이선스 확인이 필요하다 |
| LayoutLMv3 | **CC BY-NC-SA 4.0** | – | **EXCL** | |
| ModernBERT | Apache-2.0 | 영어만 | ALLOW (한국어 부적합) | |

## 4. Layout Detection

| 후보 | 최신 | 코드 | 가중치 | Ultralytics 의존 | NMS-free | Export | 판정 |
|---|---|---|---|---|---|---|---|
| **Docling heron / egret** (RT-DETRv2 / D-FINE, 17개 문서 클래스) | docling-ibm-models 4.0.5 (2026-11-25) | MIT | Apache-2.0 | 없음 | 예 | 공식 ONNX (heron) | **ALLOW**. 문서 레이아웃 시작점으로 가장 유력하다 |
| **PP-DocLayout** (L / plus-L / V2 / V3) | PaddleX 3.7.2 | Apache-2.0 | Apache-2.0 (ONNX·safetensors 리포 포함) | 없음 | L은 예 | ONNX, transformers 포트 | **ALLOW** |
| RT-DETR / RT-DETRv2 (lyuwenyu) | 2026-10 커밋 | Apache-2.0 | Apache-2.0 (HF PekingU) | 없음 | 예 | ONNX, TRT, OpenVINO | **ALLOW**. 파인튜닝 베이스 후보 |
| D-FINE | 2026-08 커밋 | Apache-2.0 | HF ustc-community: Apache-2.0 | 없음 | 예 | ONNX, TRT | **ALLOW**. 파인튜닝 베이스 후보 |
| DEIM v1 | 2026-03 | Apache-2.0 | 별도 표기 없음 (Apache로 추정) | 없음 | 예 | D-FINE 계열 | ALLOW (커밋 고정) |
| **DEIMv2** | 2026-10 | **비상용 (2026-08-24 변경)** | 비상용. L/X는 DINOv3 License 적용 | 없음 | 예 | – | **EXCL** |
| RF-DETR | 1.12.1 (2026-11-12) | Apache-2.0 | N/S/M/L: Apache-2.0. **Atto/Femto/Pico/XL/2XL: PML 1.0** | 없음 | 예 | ONNX, OpenVINO, TRT, CoreML | **ALLOW (`rfdetr` N–L만)**. `rfdetr[plus]`는 EXCL |
| YOLOX | 0.3.0 (2022) | Apache-2.0 | 별도 표기 없음 | 없음 | 아니오 | ONNX, TRT, OpenVINO | COND (유지보수 중단 상태) |
| MultimediaTechLab/YOLO (v9) | v1.0 (2025-12) | MIT | GPL-3.0 리포(WongKinYiu/yolov9) 가중치에서 파생되었는지 확인 불가 | 없음 | 아니오 | ONNX, TRT | **REVIEW** |
| YOLOv9-E2E (LibreYOLO 기여) | – | MIT | MIT로 표기했으나 원본 승계 가능성 있음 | 없음 | 예 | 확인 불가 | **REVIEW** |
| LW-DETR | 2025-02 (정체) | Apache-2.0 | Apache-2.0 | 없음 | 예 | TRT | COND |
| DETR / Deformable / Conditional (HF) | transformers 5.24.1 | Apache-2.0 | Apache-2.0 | 없음 | 예 | Optimum | ALLOW (구세대) |
| **DocLayout-YOLO** | 0.0.4 | **AGPL-3.0** (ultralytics) | Apache 표기지만 실행에 AGPL 코드 필요 | **있음** | 아니오 | – | **EXCL** |
| ultralytics 계열 DocLayNet 파인튜닝 모델 (yolo11n, yolov8x 등) | – | AGPL / GPL | – | 있음 | – | – | **EXCL** |
| `Aryn/deformable-detr-DocLayNet`, `avbiswas/dfine-nano-doclaynet` | – | – | Apache-2.0 | 없음 | 예 | – | ALLOW (카드를 개별 확인한 뒤 사용) |

## 5. 초기 후보 선정 (ADR-0006)

| 역할 | 1순위 | 비교·대안 | 제외 사유가 기록된 주요 후보 |
|---|---|---|---|
| PDF 처리 | pypdfium2 (렌더·텍스트), pypdf (구조) | pdfplumber (문자 단위) | PyMuPDF (AGPL), pdf2image (Poppler GPL), Ghostscript (AGPL) |
| Fast OCR | PP-OCRv5 det + `korean_PP-OCRv5_mobile_rec` (ONNX, RapidOCR 방식) | Tesseract 5 `kor` | PP-OCRv6 (한국어 미지원) |
| Layout | Docling heron (ONNX) | PP-DocLayout plus-L / V3 (ONNX) | DocLayout-YOLO, DEIMv2 |
| 레이아웃 파인튜닝 베이스 (Phase 3) | RT-DETRv2, D-FINE | RF-DETR N–L, DEIM v1 | YOLO 계열 (가중치 출처, AGPL) |
| Table | SLANeXt (PP) | TableFormer (Docling) | – |
| 로컬 VLM (8GB) | PaddleOCR-VL 0.9B | Qwen3-VL-2B / 4B (Q4), Qwen3.5-2B / 4B, Gemma 4 E4B | Qwen2.5-VL-3B, EXAONE, Kanana |
| 서버 VLM | Qwen3.5-27B / Qwen3-VL-32B | KETI HAECHI-27B (데이터 출처를 확인한 뒤) | HyperCLOVA X 계열 (REVIEW) |
| E2E 비교 대상 | Docling, PP-StructureV3, PaddleOCR-VL | MinerU (Pro-2605 가중치), Marker (BENCH) | Chandra, HunyuanOCR |
| 문서 분류 | 자체 학습 (Qwen3.5-0.8B 또는 xlm-r) | KETI CorpusClassifier (보조 주제 신호) | LayoutLMv3 |

## 6. 재검토 (2026-11-30, ADR-0008)

Phase 0에서는 "ALLOW" 판정과 "확인 불가" 항목이 함께 붙은 모델들이 있었다. 이를 리스크 축별로 다시 분류했다. **§1~§4 표의 판정보다 이 표가 우선한다.**

- 학습 데이터 미공개는 상업적 이용 금지와 같은 것으로 보지 않는다. 별도 리스크(`data_provenance`)로만 관리한다.

| 모델 | 이전 판정 | 새 판정 | 사유 |
|---|---|---|---|
| PP-OCRv5 / v6 ONNX, PP-DocLayout ONNX | ALLOW | **allowed / verification=partial** (benchmark 허용, product 차단) | HF 리포에 LICENSE 파일이 없다. 근거는 카드 메타데이터 `apache-2.0`과 상위 PaddleOCR 리포의 Apache-2.0 LICENSE뿐이다 |
| Docling heron ONNX | ALLOW | **allowed / partial** | LICENSE 파일이 없고 카드 메타데이터만 있다. 학습 데이터 라이선스는 미확인이다 |
| PaddleOCR-VL v1 | ALLOW | **allowed / partial** | LICENSE 파일(Apache-2.0)은 확인됐다. 비전 인코더의 초기화 출처가 미확인이다 |
| Tesseract + tessdata_best | ALLOW (근거 일부가 기억에 의존) | **allowed / verified** | LICENSE 파일 두 개를 직접 확인했다. Windows 바이너리에 번들된 DLL의 라이선스는 미확인이다 (runtime 리스크) |
| granite-docling-258M | ALLOW | **REVIEW** | Base Model(SigLIP2, Granite-165M) 라이선스 미확인 |
| DeepSeek-OCR-2 | ALLOW | **REVIEW** | Base Model 미확인 |
| LightOnOCR-2-1B | ALLOW | **REVIEW** | 코드 라이선스와 Base Model 미확인 |
| GOT-OCR2.0 | ALLOW | **REVIEW** | 코드 라이선스 미확인 |
| EasyOCR | ALLOW | **REVIEW** | 가중치 라이선스 미확인 |
| InternVL3 1B–38B | ALLOW | **REVIEW** | 카드 본문(MIT)과 메타데이터(Apache) 표기가 충돌 |
| GLM-4.1V-9B | ALLOW | **REVIEW** | Base Model(GLM-4-9B-0414) 라이선스 미확인 |
| YOLOX | COND | **REVIEW** (가중치) | 가중치에 별도 라이선스 표기가 없다 |
| DEIM v1 | ALLOW | **REVIEW** (가중치) | 가중치 라이선스가 추정일 뿐이다 |
| D-FINE | ALLOW | allowed: **HF `ustc-community/dfine-*` 가중치만** | GitHub storage 가중치는 라이선스가 표기되지 않았다 |
| Qwen3-VL-2B | ALLOW | **allowed / partial** | 카드 메타데이터만 있고 LICENSE 파일이 없다. Qwen3.5-2B는 LICENSE 파일이 있다 |

모델별 리비전, 파일, 용량, 증거는 `configs/models/*.toml`에 있다. 현재 상태는 `docintel models list`로 확인한다.
