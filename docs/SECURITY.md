# Security

## 1. 위협 모델

입력 문서는 신뢰할 수 없는 외부 데이터다. 모델 가중치와 서드파티 패키지는 공급망 위험이다.

| 위협 | 대응 | 상태 |
|---|---|---|
| 형식 위장 (확장자 위조) | magic-byte 판별, 확장자 무시 | ✅ `core/ingest/guard.py` |
| 과대 파일 | `IngestLimits.max_file_bytes` (기본 200MB) | ✅ |
| 페이지 폭탄 | `max_pages` (기본 2000), 페이지 단위 스트리밍 | 📐 Phase 1 PDF loader |
| Image decompression bomb | `max_image_pixels` (기본 1.8억 px). 디코딩 전에 헤더 크기를 확인하고 Pillow `MAX_IMAGE_PIXELS`를 설정 | 📐 Phase 1 |
| Malicious PDF (파서 취약점) | pypdfium2를 격리 subprocess에서 실행하고 페이지 타임아웃을 적용. JavaScript·임베디드 파일은 실행·추출하지 않음 | 📐 Phase 1 |
| 메모리 폭주 | 워커 프로세스 메모리 상한 (Linux: rlimit / Windows: Job Object), 타임아웃 | 📐 |
| Pickle 역직렬화 | **`.safetensors`/ONNX 우선**. `torch.load`는 `weights_only=True` 강제. `.pkl`/`.pdparams` 등 pickle 계열은 허용 목록의 해시가 일치할 때만 로드 | 📐 정책 확정 |
| 가중치 공급망 | HF 리비전(commit hash)을 고정하고 SHA-256을 `configs/models.lock`에 기록. `trust_remote_code=True`는 기본 금지, 코드 리뷰 후 리비전 고정 시에만 허용 | 📐 |
| 문서 내 Prompt Injection | 문서 텍스트는 데이터로만 다룸. VLM 프롬프트에서 문서 내용과 지시를 구조적으로 분리. VLM 출력은 스키마 파싱과 grounding 검증을 통과해야 반영. 출력에 지시문이 있어도 실행하지 않음 (도구 호출 없음) | 📐 Verification |
| 개인정보 노출 | 로그에 문서 텍스트를 기록하지 않음 (ID·통계만). 임시 파일은 전용 임시 디렉터리에 두고 종료 시 삭제. UDR에 경로 저장 금지 (`filename` 경로 구분자 거부 ✅) | ✅ 일부 |
| 외부 전송 | 고객 문서를 외부 API로 보내지 않음. 클라우드 경쟁사 벤치마크는 공개 데이터셋에만 실행 | 정책 |
| 비밀정보 커밋 | `.gitignore`가 `.env`, 키, 가중치, PDF/TIFF, `data/`를 제외 | ✅ |

## 2. 로깅 규칙

- 구조화 로그(JSON)의 허용 필드: `run_id`, `doc_sha256`(앞 12자), `page_index`, `region_id`, `component`, `duration_ms`, `outcome`.
- 텍스트 내용, 파일 경로, 사용자명은 기록하지 않는다. 디버그 모드에서 내용 로깅이 필요하면 명시적 플래그와 로컬 전용 출력으로 제한한다.

## 3. 보고

보안 이슈는 내부 트래커로 비공개 보고한다.
