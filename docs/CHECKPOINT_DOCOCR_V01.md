# DocOCR v0.1 완료 체크포인트 (Phase 1 M4 · R-OCR-1)

- 일자: 2026-11-30
- 기준: `6b8e49d` 위의 작업 트리. **커밋하지 않았다**(커밋 제안은 §8).
- 범위:
  - 주인 요구사항 "Next Milestone — DocOCR v0.1"
  - Item #11의 공식 GPU 벤치마크와 RapidOCR·경쟁 연구
- **v0.1 Baseline을 고정했다.** v0.2 최적화, 모델 학습, C++ 런타임은 시작하지 않았다.
- 상세 근거:
  - `docs/research/OCR_BASELINE_REPORT.md` (수치, 원인, 재현 명령)
  - `evaluation/reports/OCR-BASELINE-v0.1.md` (자동 생성 표)

## 1. 완료 기준 충족 여부

| 기준 | 충족 | 근거 |
|---|---|---|
| 실제 한국어 문서 인식 성공 | ✅ | KDoc-OCRBench-V2 실문서 48장, text_present 274건. 통과율 47.4% (엄격) / 81.0% (공백 무시). 공식 PaddleOCR과 같다 (BASELINE §3.1) |
| 실제 영어 문서 인식 성공 | ✅ | DocLayNet v1.2 영어 40장. det H 78.8, E2E H 57.2, BoW F1 89.7, aligned CER 18.09% |
| Detection·Recognition의 독립 ONNX 실행 | ✅ | `adapters/ocr/ppocr_onnx.py`: 세션 2개를 따로 실행. PaddleOCR import 없음. `test_ocr_algorithms_are_model_and_runtime_independent` |
| 직접 구현한 전처리·후처리 | ✅ | `ocr/`: 리사이즈와 좌표 변환, DB(hull, 회전 캘리퍼스, miter unclip, IoU), DLT crop, CTC(greedy, prefix beam, forward, forced alignment), NFC, 중복 억제, 읽기 순서 |
| Decoder 테스트 | ✅ | `tests/unit/test_ocr_ctc.py`: 3^5 경로 전수 열거와 forward 일치, beam = 전수 argmax, greedy ≠ beam 반례, confidence 정의 |
| 좌표 변환 정확성 테스트 | ✅ | `test_transform_roundtrip_is_identity`(1e-9), `test_transform_matches_pixel_content_after_resize`(실제 픽셀 내용, 1 px), `test_db_recovers_kernels_and_restores_original_coordinates`(1e-6 px), crop 역사상 테스트 2개 |
| CPU 및 CUDA 실행 검증 | ✅ | 실제 EP: CPUExecutionProvider / CUDAExecutionProvider, fallback 없음(strict). `test_cuda_ep_is_really_used_and_matches_cpu_text`. ORT profiler 기준 det 커널 840/840개가 CUDA, rec는 shape 노드 56개만 CPU |
| 공식 참조 구현체와 결과 비교 | ✅ | component parity(BASELINE §4): 박스 수 9/9, 정수화를 흉내 내면 IoU 0.986–1.0, 텍스트 48/48. 4개 경로 E2E 비교와 RapidOCR 같은 조건 비교 |
| 실제 Benchmark Report | ✅ | 실측 run 6개(§3). `OCR_BASELINE_REPORT.md` |
| 단계별 Profiling | ✅ | E1–E10과 추가 가설 검증(`ONNX_RUNTIME.md`). 벤치마크의 단계별 P50/P95 |
| 라이선스 검증 | ✅ | `LICENSE_INVENTORY §H`. license audit 결과 core 25, ML 63 배포판에서 플래그 0. 참조 venv의 LGPL 2건과 NVIDIA 런타임은 benchmark 전용으로 기록했다. 모델 SHA-256 8/8 검증 |
| 기존 품질 검사 통과 | ✅ | §2 |
| 연구 문서 6종 (+경쟁 연구) | ✅ | `docs/research/`: OCR_PIPELINE, TEXT_DETECTION, TEXT_RECOGNITION, CTC_DECODING, ONNX_RUNTIME, OCR_BASELINE_REPORT, COMPETITIVE_RESEARCH |
| 디버그 시각화 | ✅ | `docintel ocr run --debug-dir`: 이미지 01–08(전처리, prob map, kernel, 폴리곤, crop, 인식, confidence, GT 대조) + `result.json` |
| GPU 공식 참조 환경 (Item #11) | ✅ | `.venv-ref-gpu`: paddlepaddle-gpu 3.3.1 cu126. 런타임 검증 8개 항목을 모두 실제로 실행했다 (BASELINE §2.3) |

## 2. 품질 검사 (리뷰 1차 수정 후 최종 실행, 2026-12-01)

| 검사 | 결과 |
|---|---|
| `ruff check .` | All checks passed |
| `mypy` (strict) | 76 files, no issues |
| pytest (core env, Py 3.13) | **186 passed, 9 skipped** (cv2, onnxruntime이 필요한 테스트). 3회 연속 통과. 그 전 1회 실행은 1 failed이고 평소 5.5 s가 24.7 s 걸렸다. 테스트 이름은 확보하지 못했고 재현되지 않았다(§11) |
| pytest (ML env, Py 3.12) | **201 passed** (리뷰 재현 테스트 10개 포함) |
| pytest `-m "model or gpu"` (실제 가중치와 CUDA) | **6 passed** |
| license audit | core 25 / ML 63 배포판, 플래그 0, unknown 0 |
| `scripts/check_wheel.py` | OK (82 files) |
| `scripts/fetch_models.py --verify` | 8/8 ok |

테스트 수는 기존 122개에서 ML 환경 191개 + 모델 테스트 6개로 늘었다.

## 3. 측정 run (원자료는 `evaluation/reports/raw/`, git 제외)

| run | 내용 |
|---|---|
| ocr-20261130T050820Z-e157b0 | DocOCR CPU / CPU 8스레드 / CUDA / en rec (repeat 3) |
| ocr-20261130T070848Z-52ea58 | 공식 PaddleOCR CPU (oneDNN 끔, repeat 1) |
| ocr-20261130T082301Z-9c9144 | 공식 PaddleOCR GPU (repeat 3) |
| ocr-20261130T083619Z-6916e5 | RapidOCR 3.10 CPU, 같은 ONNX와 사전 (repeat 3) |
| ocr-20261130T081005Z-85850c | Tesseract psm3 / psm6 |
| ocr-20261130T082805Z-e0fb9e | ablation: beam / max960 / TF32 |
| ocr-20261201T002554Z-a072bb | 리뷰 1차: DocOCR CUDA 재측정 (VRAM 기준 수정). 같은 run의 공식 GPU는 Smart App Control의 DLL 차단으로 실패했다(기록됨) |
| ocr-20261201T003325Z-18c757 | 리뷰 1차: 공식 PaddleOCR GPU 재측정 (재시도 성공) |
| `ocr_profile.json`, `ocr_parity.json`, `ocr_coldstart.json`, `crop_boundary.json`, `ocr_analysis.json`, `det_iou03.json` | profiling, parity, cold start, crop 경계, 오류 분석, IoU 0.3 진단 |

중간에 2시간 제한으로 중단된 공식 CPU run은 `partial-…-killed`로 따로 보관했다. 보고서에는 쓰지 않았다.

## 4. 핵심 수치 (4개 경로, ko 인식기)

| 지표 | Official CPU† | Official GPU | DocOCR CPU | DocOCR CUDA |
|---|---|---|---|---|
| DocLayNet det P / R / H | 72.6 / 85.4 / 78.5 | 72.7 / 85.4 / 78.5 | 73.2 / 85.4 / 78.8 | 73.2 / 85.4 / 78.8 |
| DocLayNet E2E H / aligned CER | 57.1 / 18.15% | 56.9 / 18.04% | 57.2 / 18.09% | 57.2 / 18.09% |
| smoke (SYNTH) det H / E2E H / page CER / WER | 75.4 / 55.8 / 23.06% / 43.47% | 77.2 / 57.3 / 23.02% / 42.24% | 74.5 / 56.9 / 23.17% / 40.20% | 동일 |
| KDoc text_present 엄격 | 47.4% | 47.4% | 47.4% | 47.4% |
| cold start (import + load + 1p) | 8.5 s | 3.0 s | 2.5 s | 1.9 s |
| repeat (페이지당) | **1** | 3 | 3 | 3 |
| KDoc warm P50 / P95 | 25.8 / 57.2 s | 0.66 / 1.72 s | 2.47 / 5.45 s | 0.80 / 3.59 s |
| 처리량 smoke / DLN / KDoc (p/s) | 0.14 / 0.04 / 0.03 | 3.87 / 1.49 / 1.26 | 0.55 / 0.38 / 0.34 | 3.80 / 1.29 / 0.85 |
| Peak RAM | 1.5–2.7 GB | 1.8–2.0 GB | 1.6–3.1 GB | 1.6–2.1 GB |
| Peak VRAM Δ (시스템 로드 전 기준, smoke / DLN / KDoc) | – | 0.84 / 1.09 / 1.70 GB (allocator 예약 1.39 GB) | – | **2.79 / 2.82 / 4.84 GB** |
| 단계별 시간 (KDoc, CUDA) | – | 미노출 (raw det 13.9 ms, rec 13.2 ms) | det_infer 865 / rec_infer 1,149 ms | det_infer 83 / rec_infer 463 / Python 후처리 151 ms |

† oneDNN 꺼짐 (Paddle 3.3.1 Windows에서 4가지 조건 모두 충돌). 공식 CPU의 대표 지연이 아니다. 공식 CPU의 P50/P95는 페이지당 1회 측정이고, 나머지 경로는 3회다(BASELINE §3.2 주의).

## 5. 가장 큰 성능 병목과 정확도 저하 원인

- **성능**
  - CPU: det와 rec 추론이 반반이다(45% / 46%).
    - det는 원본 해상도로 돌리는 것이 비용의 원인이다. max960이면 9배 빨라지지만 정확도 효과가 데이터셋마다 반대다.
    - ORT 기본 스레드는 하이브리드 CPU에서 비효율이다. 8스레드에서 −15–47%.
  - CUDA: rec 추론(40–62%)이 Conv 커널(71%)에서 막힌다. 전송과 알고리즘 탐색이 원인이 아님은 실측으로 확인했다.
  - GPU가 빨라질수록 Python 후처리(19%)의 비중이 커진다.
- **정확도**
  - ① 띄어쓰기: KDoc 실패의 54%. smoke에서 공백 오류율 21.3%, 한글 문자 오류율 0.41%.
  - ② 사전 미포함 문자: KDoc 실패의 15% (「」 ○ ■ 원문자 등).
  - ③ 기호와 숫자: DocLayNet 기호 오류율 20%.
  - ④ 레이아웃 없는 읽기 순서: multi_column page CER 59%.
  - ⑤ 180° 줄 방향 미지원.
  - smoke det IoU 0.5 수치(74.5)는 GT가 글자에 딱 맞는 데서 오는 착시다. IoU 0.3에서는 98.4다.
- **Crop 경계 민감도** (연구 후보로 기록만 함)
  - 박스가 1 px 달라지면 줄 텍스트의 6–11%가 달라진다(DocOCR vs 공식, RapidOCR).
  - 공식 CPU와 GPU 사이에서도 1.5–3%가 달라진다.
  - 차이는 대부분 공백과 기호다. 어느 쪽도 체계적으로 낫지 않다.
  - RapidOCRLite도 같은 현상을 보고했다.

## 6. 다음 개선 실험 (제안만, 착수하지 않음)

1. 띄어쓰기 복원: 공백 클래스 재보정, 한국어 띄어쓰기 LM, 빠른 beam(+4.1pt 실측).
2. Adaptive Crop / Selective Retry: 경계 jitter 합의, confidence 기반 재인식.
3. Adaptive Resolution: 글자 높이를 추정해 det 해상도를 정한다.
4. rec GPU: FP16/TensorRT EP, GPU 안에서 argmax/top-k(D2H 32.8 MB → 0.1 MB 미만), CPU 8스레드 고정.
5. 사전 확장(파인튜닝) 또는 Correction으로 기록하는 문자 매핑.
6. 줄 방향 분류기와 레이아웃 기반 읽기 순서.

## 7. 주인이 결정하거나 해야 할 일

| # | 사항 | 이유 |
|---|---|---|
| O1 | 다운로드 예산: 누적 약 8.8 GB / 10 GB (2026-12-01 휠 보관본 0.58 GB를 삭제했다. `uv cache prune`은 21 KiB만 회수했다. DOWNLOAD_LEDGER 참조) | Paddle 3.2.2·3.4.0 CPU의 oneDNN 확인(약 0.7 GB)은 남은 여유 1.2 GB 안에 들어간다. RapidOCR GPU(약 2.3 GB)는 여전히 예산을 넘는다 |
| O2 | A1 (기존): HF 리포에 LICENSE 파일이 없는 PP-OCR ONNX의 증거 기준 | 정해지기 전까지 DocOCR은 `benchmark` profile만 허용된다. product profile은 게이트에서 차단되며 테스트로 고정했다 |
| O3 | Tesseract 설치본 번들 DLL(LGPL)과 `.venv-ref`의 LGPL 전이 의존성 2건 | 모두 benchmark 전용이고 재배포하지 않는다. 제품에 넣으려면 별도 검토가 필요하다 |
| O4 | UDR `text_line` region 유형 추가 여부 | 지금은 `RegionType.UNKNOWN`으로 표현한다. 스키마 변경이 필요하므로 결정이 필요하다 |
| O5 | KDoc 공공누리 1유형 문서 11개의 출처 표시 | 보고서나 데이터를 외부에 공개할 때 필요하다 (`subset.json`의 attribution) |
| O6 | ePapyrus TextSense와의 비교 | 외부 서비스로 문서를 보내야 하므로 승인이 필요하다(규칙 5) |
| O7 | 커밋과 push | §8 제안대로 할지 결정 |
| O8 | Windows Smart App Control이 benchmark venv의 DLL을 간헐적으로 차단 (§11) | 측정 재현성. 설정 변경은 시스템 수준이므로 주인이 판단한다 |

## 8. 커밋 단위 제안 (DEVELOPMENT §6 형식, 적용 순서대로)

모든 커밋은 `git add <파일>`로 파일을 골라 stage하고, 커밋 전에 `git diff --cached`를 확인한다.

1. `repo · docs: 데이터셋 manifest가 git에서 무시되던 규칙을 고치고 개발 환경 RAM 표기를 32GB로 바로잡는다 — README는 manifest를 커밋한다고 적었으나 .gitignore가 디렉터리째 무시했다 · 실측 31.8GB 사용 가능 · 커밋 영역에 ocr 추가`
   - 파일: `.gitignore`, `evaluation/datasets/{smoke,pubtabnet_val}/manifest.json`, `docs/adr/0002-runtime-strategy-actual-hardware.md`, `docs/DEVELOPMENT.md`, `docs/PRD.md`, `docs/RESEARCH.md`, `docs/CHECKPOINT_PHASE0.md`
2. `ocr · tests: 모델 독립 OCR 알고리즘을 직접 구현한다 — R-OCR-1 · 전처리와 좌표 변환, DB 후처리(hull·회전 캘리퍼스·unclip), DLT crop, CTC greedy·prefix beam·forward, NFC·중복 억제·읽기 순서`
   - 파일: `src/document_intelligence/ocr/*`, `tests/unit/test_ocr_{geometry,preprocess,ctc,detection_crop}.py`, `tests/unit/test_architecture_rules.py`
3. `runtime · adapters · configs · scripts: PP-OCRv5 ONNX 검출·인식 어댑터와 Tesseract 어댑터를 추가하고 모델 파일을 해시로 고정한다 — 텐서와 디코더를 판별해 CTC가 아니면 거부 · TF32·profiler 옵션`
   - 파일: `src/document_intelligence/runtime/onnx_session.py`, `src/document_intelligence/adapters/ocr/*`, `configs/models/{ppocr_v5_*,tesseract_best}.toml`, `configs/models.lock.json`, `scripts/fetch_models.py`, `pyproject.toml`, `uv.lock`
4. `pipeline · eval · cli · tests: DocOCR 엔진과 OCR 평가·비교·프로파일링 도구를 추가한다 — 라이선스 게이트·해시 검증 후 로드 · 4경로(공식 CPU/GPU, DocOCR CPU/CUDA)와 RapidOCR·Tesseract 비교 · parity · cold start · 디버그 이미지`
   - 파일: `src/document_intelligence/pipeline/dococr.py`, `src/document_intelligence/cli/{ocr,extra}.py`, `src/document_intelligence/devtools/ocr_debug.py`, `src/document_intelligence/evaluation/{ocr_data,ocr_bench,ocr_parity,ocr_profile,ocr_coldstart,ocr_analysis,ocr_report,resources}.py`, `src/document_intelligence/evaluation/metrics/ocr.py`, `tests/unit/{test_metrics_ocr,test_dococr_models,test_ocr_review_regressions}.py`, `scripts/{fetch_kdoc_subset,prepare_doclaynet_ocr}.py`, `benchmarks/third_party/{paddleocr_ref/run_ref.py,rapidocr_ref/run_rapid.py}`, `evaluation/datasets/{kdoc_ocrbench_v2,doclaynet_v12_test}/manifest.json`, `evaluation/reports/OCR-BASELINE-v0.1.md`
   - 본문에 "큰 파일 변경 이유: resources.py에 자식 프로세스 RSS 측정과 고정 VRAM 기준선을 추가함"을 적는다.
   - 리뷰 1차 수정(공통 로더의 게이트와 해시 검증, VRAM 기준, repeat 표기, ICDAR don't-care 매칭, CTC 빈 입력, 실패 기록과 표본 완전성)은 이 커밋들에 포함된다. 아직 아무것도 커밋하지 않았으므로 별도 커밋으로 나누지 않는다. 어댑터 변경은 커밋 3, CTC 변경은 커밋 2, 나머지는 커밋 4에 들어간다.
5. `docs: DocOCR v0.1 연구 문서·ADR-0012·Baseline 리포트·경쟁 조사를 추가하고 로드맵과 라이선스 기록을 갱신한다 — 실측 수치와 한계, 미측정 항목, 장기 연구 트랙`
   - 파일: `docs/research/*` (신규 7개 + README), `docs/adr/0012-dococr-v01-independent-onnx-ocr-core.md`, `docs/{ARCHITECTURE,ROADMAP,LICENSE_INVENTORY,DOWNLOAD_LEDGER,CHECKPOINT_DOCOCR_V01}.md`, `CLAUDE.md`

## 9. Git 상태 (커밋 전 기록, 2026-11-30)

- 2026-12-01 주인 승인에 따라 이 변경은 §8의 5개 커밋으로 반영했다. 해시는 `git log`를 본다. 아래는 커밋 전 작업 트리의 기록이다.
- 브랜치: `main`, 당시 HEAD는 `6b8e49d`.
- 수정한 파일 22개:
  - `.gitignore`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`
  - `configs/models/*.toml` 4개
  - `docs/` 10개
  - `src/` 3개: `cli/extra.py`, `evaluation/resources.py`, `runtime/onnx_session.py`
  - `tests/unit/test_architecture_rules.py`
- 신규: 코드 5,473줄(src/tests), 전체 약 8,800줄.
- git이 무시하는 경로:
  - `models/` (가중치)
  - `data/` (데이터셋, 렌더 이미지, 참조 모델 캐시, 휠, 조사 clone)
  - `.venv-ref/`, `.venv-ref-gpu/`, `.venv-rapid/`
  - `evaluation/reports/raw/`
- 가중치, 문서, 데이터셋은 커밋 대상에 없다.

## 10. 추가한 의존성과 환경

| 항목 | 라이선스 | 위치 |
|---|---|---|
| PyYAML ≥6 (`vision` extra) | MIT | product ML 경로 (`inference.yml` safe_load) |
| `.venv-ref`: paddlepaddle 3.3.1 CPU, paddleocr 3.7.0, paddlex 3.7.2, pyarrow 26 | Apache-2.0 등. LGPL 전이 의존성 2건 | benchmark 전용 |
| `.venv-ref-gpu`: paddlepaddle-gpu 3.3.1 cu126 (sha256 `ad733bfe…`), nvidia CUDA 12.6 / cuDNN 9.5.1 pip | Apache-2.0 / NVIDIA 독점 EULA | benchmark 전용 (Item #11 승인) |
| `.venv-rapid`: rapidocr 3.10.0, onnxruntime 1.32.0 | Apache-2.0 / MIT | benchmark 전용 |
| Tesseract 5.4.0 (주인이 설치) + tessdata_best kor/eng | Apache-2.0 (번들 DLL 일부 LGPL) | benchmark B1 |
| 모델: PP-OCRv5 mobile det + korean/en rec ONNX (sha256 lock) | Apache-2.0 (카드 메타데이터, 검증 수준 partial) | `models/` |
| 데이터: KDoc 48 PDF, DocLayNet shard 4 (40 페이지 사용) | CC BY 4.0 + KOGL1 / CDLA-P-1.0 | `data/`, manifest에 해시 기록 |

## 11. 독립 리뷰(Codex) 1차 지적 수정 (2026-12-01)

각 항목은 **재현 테스트를 먼저 작성**했다(`tests/unit/test_ocr_review_regressions.py`). 수정 전 코드에서 실패하는 것을 확인한 뒤 고쳤고, 수정 후 10개 모두 통과한다.

| # | 지적 | 재현 (수정 전 결과) | 수정 | 수정 후 |
|---|---|---|---|---|
| 1 | [High] 모델 검증 우회 + load 원자성 | `test_direct_adapter_load_rejects_tampered_weights`: 변조된 해시로도 로드됨(DID NOT RAISE). `…enforces_license_profile`: 어댑터에 프로필 게이트가 없음. `…post_load_hook…`: 훅 실패 뒤 `is_loaded=True`로 남고 두 번째 `load()`가 훅을 건너뜀 (기존 시그니처로도 재현 확인) | `adapters/ocr/ppocr_onnx.py`: 공통 로더 `_OnnxModel.load()`가 `verify_model_files()`(프로필 게이트 + 카드에 있는 **모든 파일**의 SHA-256)를 세션 생성 전에 강제한다. 훅은 `_after_load(session, io, yml)`로 바꿨다. 검증이 모두 끝난 뒤에만 `_session`, `io`, `yml`을 공개한다. 우회 옵션은 `skip_artifact_verification` 하나만 남겼고, 쓰면 `verification`과 bench meta에 `"skipped"`로 기록된다. `pipeline/dococr.py`: `verify_hashes` 제거, profile과 skip 옵션을 어댑터에 전달, `describe()["verification"]` 추가 | 4 passed. parity, profile, coldstart, CLI도 같은 로더를 거친다 |
| 2 | [High] VRAM 기준 불일치 | `test_vram_peak_includes_model_load_for_in_process_systems`: 로드 포함 800 MB여야 하는데 100 MB로 측정됨 | `evaluation/resources.py`: `ResourceMonitor(vram_baseline_bytes=…)`, 절대 peak와 기준값을 기록. `evaluation/ocr_bench.py`: 시스템을 만들고 로드하기 **전에** 기준을 잡고, 로드 구간과 데이터셋 구간 모두 그 기준으로 측정. `vram_baseline` 필드 추가 | passed. GPU 경로만 재측정했다. DocOCR CUDA 2,540/117/2,171 → **2,790/2,822/4,840 MB**, 공식 GPU 786/961/1,775 → 837/1,092/1,702 MB |
| 3 | [High] repeat 혼합 | `test_report_marks_repeat_and_warmup_per_system`: 표에 repeat 열이 없음 | `evaluation/ocr_report.py`: Systems 표에 출처 run, repeat, warm-up, 오류 열을 추가하고 Latency 표에 repeat 열을 추가. BASELINE §3.2에 공식 CPU repeat 1 주의를 적음 | passed. 공식 CPU는 재측정하지 않았다 |
| 4 | [Medium] ignore GT가 매칭을 빼앗음 | `test_ignored_gt_does_not_steal_match_from_valid_gt`: (1,0,0,0). 유효 GT를 놓침 | `evaluation/metrics/ocr.py::score_page`: ICDAR 2015 방식. 유효 GT를 먼저 1:1 매칭하고, 남은 예측 중 면적의 50% 넘게 ignore 영역 안에 있는 것만 제외 | passed. 6개 run의 1,452행을 `docintel ocr rescore`로 점수만 재계산했고 **바뀐 지표는 0건**이다(데이터셋에 ignore GT가 없음) |
| 5 | [Medium] CTC 빈 입력 | `test_ctc_decoders_accept_zero_frames`: IndexError | `ocr/ctc.py`: `greedy_decode`(T=0이면 빈 hypothesis), `sequence_log_prob`(빈 라벨이면 0, 아니면 −∞), `forced_alignment`(빈 결과). beam은 원래 빈 입력을 처리했고 테스트로 확인했다 | passed |
| 6 | [Medium] 실패 처리와 표본 완전성 | `test_benchmark_records_failures_and_continues`: RuntimeError로 전체가 중단됨 | `evaluation/ocr_bench.py`: 시스템 × 데이터셋 단위로 try/except. 오류는 `run.json systems[*].errors`에 기록. `summarize_dataset()`이 `pages_expected/pages_processed/missing_ids`를 계산(언어 그룹별 포함). 표에 `done/expected`와 ⚠ 표시 | passed. 실제로 재측정 중 공식 GPU 실패가 기록된 뒤 실행이 계속됐다(run a072bb) |

**추가 관찰 (조치 안 함, 보고만)**:

- **Windows Smart App Control 켜짐** (`VerifiedAndReputablePolicyState=1`)
  - 2026-12-01 재측정 중에 `.venv-ref-gpu`의 DLL 로드(`libpaddle.pyd`, `cryptography _rust`, `pandas`)가 "응용 프로그램 제어 정책"으로 간헐적으로 차단됐다.
  - 직후에는 같은 DLL이 정상 로드됐다. 재시도로 측정을 마쳤다.
  - 같은 시각 core env의 `docintel.exe`도 한 번 "Permission denied"였다가 재시도에서는 정상이었다.
  - core pytest의 1회 실패(24.7 s)도 이 시점과 겹친다. 실패 테스트 이름은 확보하지 못했다. `.pytest_cache`의 lastfailed에 남은 항목 2개는 존재하지 않는 오래된 테스트를 가리킨다.
  - 시스템 설정은 바꾸지 않았다. **주인 확인 필요(O8)**: 재현 가능한 측정을 위해 SAC 정책을 그대로 둘지 결정.
- Tesseract 어댑터는 이번 수정 범위(ONNX det/rec 공통 로더) 밖이다. tessdata 해시는 `fetch_models --verify`로만 검증한다.
- 같은 VRAM 기준에서 DocOCR CUDA가 공식 GPU보다 1.7–3.3배 많이 쓴다. ORT arena 확장 전략이 원인이라는 가설은 **검증하지 않았다**(다음 실험 후보, BASELINE §10-4).

