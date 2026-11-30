# Phase 1 중간 체크포인트: Phase 0 Correction + Milestone 1–3

- 일자: 2026-11-30
- 기준 커밋: `c170f78`
- Git 이력 (모두 로컬, **push 안 함**):
  - `9828521` Phase 0
  - `b9b6a8c` Correction + M1 + M2
  - `c170f78` M3
- 상태: Milestone 4(모델 통합) 진행 전 검토 지점.

## 1. 실제 구현 내용

### Phase 0 Correction

| 항목 | 구현 | 위치 |
|---|---|---|
| 2.1 Multilingual-first | Script와 Language를 별도 개념으로 분리. Document / Page / Region 단위 `scripts[]` / `languages[]`. 모호한 경우 후보 목록 또는 `und`를 반환. Language Router(4개 전략)를 Model Router와 독립적으로 구성. Capability Registry가 supported와 validated를 구분 | `core/language/*`, `core/routing/language_router.py`, `configs/models/*.toml`, ADR-0009 |
| 2.2 License Gate 강화 | `ModelRecord`에 증거·조건·승인·허용 profile·해시를 기록하고, 리스크 5개 축을 분리. CONDITIONAL은 조건 충족과 승인 기록이 모두 있어야 허용. BENCHMARK_ONLY는 허용된 사용 범위 안에서만 실행. 제품 wheel 격리 검사 | `core/model_registry.py`, `scripts/check_wheel.py`, ADR-0008 |
| 2.3 Runtime Compatibility | Core(.venv, Py3.13)와 ML(.venv-ml, Py3.12)로 환경 분리. 실제 CUDA smoke test 수행. 실제 선택된 EP와 fallback 여부를 기록하며, CUDA 요청 후 CPU로 fallback되면 실패로 처리. `ModelSlot`으로 동시 로딩 모델을 1개로 제한 | `runtime/*`, `docintel doctor`, ADR-0007 |
| 2.4 PDF Fast Path | Page Analyzer가 text_source, layout_complexity, route를 각각 독립적으로 결정. 텍스트 레이어 신뢰성 검사(OCR 레이어 여부, unicode 오류, 글자 순서). PDFium 좌표를 표시 좌표로 변환하고 회전 4종을 검증 | `core/ingest/page_analyzer.py`, `adapters/native/pdfium_reader.py`, `pipeline/native.py`, ADR-0010 |
| 2.5 DocRouter 학습 데이터 설계 | `RegionEvalRecord`(요구 필드 전체). 문서 단위 split으로 final_eval을 분리. 레이블 = 품질 기준을 충족하는 모델 중 비용이 가장 낮은 모델. GT가 없으면 레이블을 만들지 않음 | `evaluation/records.py` |
| 2.6 Verification Integrity | `FindingCategory` 5종. 텍스트가 모두 native 레이어에서 온 경우 source_inconsistency로 분류. 근거 없는 수정은 채택 불가(validator). 개선이 입증되지 않으면 원본과 후보를 함께 보존하고 UNCERTAIN으로 표시 | `core/verification/resolution.py`, UDR 0.2.0 |

### Milestone 1–3

- **M1**
  - ADR-0007~0010 작성. MODEL_COMPARISON §6 재검토(ALLOW → partial/REVIEW 재분류 15건).
  - `docintel doctor`, `models list`, `license audit` 구현.
  - Git 체크포인트 3건.
- **M2**
  - PDF loader(페이지 상한), 이미지 loader(디컴프레션 폭탄 방어, EXIF 회전, 다중 페이지 TIFF, DPI 기록).
  - Native Fast Path, glyph fragment 병합, 다단 페이지 content 순서 사용.
  - spawn subprocess 격리와 timeout.
- **M3**
  - 합성 생성기: 12종, 정확한 GT bbox(회전·기울기 변환 포함), 바이트 단위 결정적.
  - manifest: smoke + 공개셋 3종(메타데이터만).
  - 지표: mAP / TEDS / reading order / field / percentile (참조 구현과 parity 확인).
  - 자원 측정, harness, 리포트, Regression Gate, CLI(`benchmark`, `regression`, `dataset`, `parse`).

### CLI 구현 상태

| 명령 | 상태 |
|---|---|
| `inspect`, `doctor`, `models list`, `license audit`, `benchmark run/report`, `regression check`, `dataset build-smoke/verify`, `schema`, `version`, `eval-text` | ✅ |
| `parse` | ⚠ **부분 구현**: PDF Native 경로만 지원. 스캔·이미지 영역은 `vision_pending`으로 표시하고 추출하지 않음. 이미지 파일 입력은 명시적 오류로 거부. `--device cuda`는 아직 효과 없음 |
| `benchmark run --models tesseract,ppocr,...` | ❌ 미구현: 알 수 없는 시스템으로 거부됨. M4에서 구현 |

## 2. 테스트 결과 (실제 실행 로그 기준)

| 검사 | 결과 |
|---|---|
| pytest (core env, Py 3.13) | **122 passed** |
| pytest (ML env, Py 3.12) | **122 passed** |
| ruff | All checks passed |
| mypy --strict | no issues, 54 files |
| Import boundary test | 통과. core/schemas는 ML·이미징 라이브러리를 import하지 않음. ML 런타임은 lazy import만 사용. 금지 패키지 import 0건 |
| Schema compatibility | 0.1.0 → 0.2.0: breaking 0, additive 23. 현재 스키마가 스냅샷과 일치 |
| License audit | core 25개, ML 63개 배포판. 플래그 0, unknown 0 |
| Wheel isolation | OK (60 files, 패키지 외부 경로·가중치·제외 의존성 없음) |
| Runtime smoke (`doctor`, ML env) | torch CUDA matmul이 CPU 결과와 일치 (err 4.6e-5). **ORT CUDAExecutionProvider 실제 실행, fallback 없음**. torch를 import하지 않은 상태에서도 동작. pdfium 정상. tesseract는 skip(미설치) |
| Metric parity | mAP: pycocotools와 8케이스 1e-6 이내 일치. 트리 편집 거리: apted와 15케이스 일치. percentile: numpy와 일치 |
| 합성 데이터 | 동일 seed로 두 번 생성 시 24/24 바이트 동일. GT line box 안에 잉크가 없는 경우 0건(6종 검사) |
| Integration | `docintel parse`(native / scanned / 이미지 거부), `benchmark run → report → regression check` 전 과정 실행 |

### 실측: B0 Native 기준선

> **SYNTHETIC smoke 데이터셋**이다. 기능 검증용이며 실제 문서 성능을 대표하지 않는다.

- run `20261130T023456Z-4ca450`, 커밋 `c170f78`, 24문서, repeat 5
- 환경: RTX 3050 / Py 3.12, CPU 실행

| 지표 | 값 |
|---|---|
| Failure rate | 0% |
| Cold start (새 프로세스, import·첫 문서 포함) | 66.6 ms |
| Warm latency P50 / P95 / P99 | 4.9 / 10.4 / 10.6 ms per doc |
| Throughput | 197 pages/s |
| Peak RSS | 75 MB |
| Peak VRAM Δ | 0 (GPU 미사용) |
| CER: native 텍스트 문서 (ko / en / mixed / table / invoice / receipt / multi_column) | 0.0–0.9% |
| CER: scanned / rotated / skewed / low_res | **100%** (OCR 미통합. 평균에서 제외하지 않음) |
| CER: hybrid | 63.8% (이미지 속 텍스트 미추출) |
| CER: 전체 | 42.6% |
| Reading order edit score / Kendall τ | 0.430 / 1.000 (block match 43%. 스캔 문서는 region이 0개) |

해석:
- native 경로는 텍스트 레이어를 정확하게 추출한다. 남은 오차의 대부분은 페이지 번호를 본문으로 포함한 데서 생긴다. GT는 페이지 번호를 furniture로 제외한다.
- 개선 효과가 측정됐다. 다단 문서 CER이 51.4%에서 0.3%로 내려갔고, Regression Gate는 개선 사항으로 note만 기록했다.

## 3. 기술적 결정사항

ADR-0007 ~ ADR-0010.

1. Core와 ML을 별도 venv로 분리하고 lock은 공유한다. ML 환경은 Py3.12, torch cu132 index를 쓴다.
2. GPU 성공 여부는 실제 추론 결과와 실제 선택된 EP로만 판정한다.
3. 좌표는 PDFium `FPDF_PageToDevice`로 변환한다. 실측 검증 결과 ±1px 이내다.
4. HF 리포에 LICENSE 파일이 없는 모델은 `verification=partial`로 둔다. benchmark에서는 허용하고 product에서는 차단한다.
5. 지표는 자체 구현하고, dev 전용 참조 구현(pycocotools, apted)과 parity를 검사한다.
6. 합성 데이터는 결정적으로 생성하고, tuning/eval split을 분리하며, "SYNTHETIC" 표기를 강제한다.

## 4. 남은 문제

| # | 문제 | 영향 / 계획 |
|---|---|---|
| R1 | 모든 Paddle ONNX 모델과 Docling heron이 product 게이트에 차단됨 (HF 리포에 LICENSE 파일 없음) | 기준 결정이 필요하다 (§6 A1) |
| R2 | 실가용 VRAM은 약 5.3GB (디스플레이가 2.8GB 점유) | PaddleOCR-VL bf16(~1.9GB 가중치)은 들어갈 것으로 예상하지만 실측 전이다 |
| R3 | 프로세스별 메모리 상한 미구현 (Windows Job Object) | 타임아웃만 있다. M6 전에 구현 예정 |
| R4 | Page Analyzer 임계값과 layout_complexity는 보정하지 않은 초기값 | tuning split과 KDoc으로 보정하고 ADR로 기록 |
| R5 | header/footer/page number 판별 없음 | Layout 모델 통합(M4) 후 해결 |
| R6 | native PDF의 표 구조 미복원 (table은 문단으로 출력됨) | M4 layout + table 모델 |
| R7 | 이미지 입력 단계의 script 검출 불가 (Unicode 기반만 가능) | 힌트 또는 multilingual 모델로 대응. 시각 기반 script detector는 Phase 2–3 |
| R8 | VRAM 측정이 장치 단위 증가분 (WDDM에서는 프로세스별 측정 불가) | torch allocator peak를 함께 기록할 예정 (M5) |
| R9 | Docling heron ONNX의 `do_rescale` 설정이 safetensors 버전과 다름 | torch 출력과 1장 대조 검증 필요 (M4) |
| R10 | 합성셋 규모가 작음 (24문서) | 기능 검증용으로만 사용. 실제 성능은 KDoc과 DocLayNet으로 평가 |

## 5. 다음 모델 통합 계획 (Milestone 4 → 5)

모델마다 9단계 절차를 따른다: 카드 확인 → 라이선스·리비전 → 용량 → 다운로드 → smoke → Adapter → UDR 검증 → Benchmark → 기록.

| 순서 | 모델 | 다운로드 | 검증 내용 |
|---|---|---|---|
| 1 | PP-OCRv5 mobile det + korean rec + en rec (ONNX) | 26.2 MB | DB 후처리와 CTC 디코딩(사전은 yml에 내장) 구현. 스캔 계열 smoke에서 ko/en CER 측정. **CPU EP와 CUDA EP 비교**(실제 선택된 EP 기록). Language Router가 Hangul이면 korean rec, Latin이면 en rec를 선택하는지 확인 |
| 2 | Docling heron ONNX | 171 MB | 전처리(`do_rescale`) 검증. 17개 클래스를 RegionType으로 매핑. smoke와 DocLayNet shard에서 mAP 측정 |
| 3 | PP-DocLayoutV3 ONNX | 131 MB | 동일한 harness에서 비교 (실측 전에는 우열을 판단하지 않음) |
| 4 | PP-OCRv6 small rec | 21 MB | Latin과 CJK 후보로 en CER 비교 |
| 5 | Tesseract kor/eng | 28 MB + 설치 | 승인 후에만 진행 (§6 A2) |
| 6 | PaddleOCR-VL v1 (M5) | 1.93 GB | transformers ≥5.0 네이티브 경로, bf16. 페이지·영역 단위 추론. Peak VRAM과 RAM 실측. 표·복잡 문서 테스트 |

- 데이터셋: KDoc-OCRBench-V2(tests + licenses.csv + PDF 하위셋), DocLayNet v1.2 test shard 4(266 MB).
- 다운로드 누적 예상치는 약 6.4 GB / 10 GB이다 (`docs/DOWNLOAD_LEDGER.md`).
- M4에 필요한 추가 의존성 예상:
  - pyclipper (BSL-1.0, 허용 라이선스): DB unclip용
  - PyYAML (MIT): yml 파싱용
  - 둘 다 LICENSE_INVENTORY에 추가한 뒤 사용한다.

## 6. 승인 또는 결정이 필요한 사항

| # | 사항 | 권고 |
|---|---|---|
| A1 | **HF 리포에 LICENSE 파일이 없는 모델의 증거 기준.** 카드 메타데이터 `apache-2.0`과 상위 공식 리포의 Apache-2.0 LICENSE를 product 증거로 인정할지 | 법무 확인 전까지 partial(product 차단)을 유지한다. 벤치마크와 개발은 그대로 진행한다 |
| A2 | Tesseract Windows 설치 (UB Mannheim installer, 시스템 전역 설치. 번들 DLL 라이선스 미확인) | 승인하면 B1 baseline으로 사용한다. 승인하지 않으면 B1을 제외하고 진행한다 |
| A3 | PubTabNet 소스: 공식 11.2 GB(예산 초과) 또는 비공식 apoidea 230 MB(출처 불명확) | 표 평가는 우선 합성 표와 KDoc tables 테스트로 하고, PubTabNet은 보류한다 |
| A4 | Qwen3-VL-2B (4.3 GB) 또는 Qwen3.5-2B (4.6 GB) 비교 후보. 하나만 받아도 예산(10 GB)을 초과한다 | PaddleOCR-VL을 실측한 뒤 별도로 승인받는다 |
| A5 | Git 원격 push | 승인 전에는 수행하지 않는다 |
