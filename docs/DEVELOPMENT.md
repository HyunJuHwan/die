# Development

## 1. 실제 개발 환경 (2026-11-27 실측)

| 항목 | 값 |
|---|---|
| OS | Windows 11 Pro 10.0.26200 |
| CPU | Intel Core i7-14700F |
| RAM | 32 GB (31.8 GB 사용 가능, 2026-11-30 정정) |
| GPU | NVIDIA GeForce RTX 3050 8GB (driver 610.88) |
| Python | 3.13.17 (python.org) |
| 패키지 관리 | uv 0.13.10 (`pip install --user uv`로 설치) |
| Git | 2.56.1 |

명세는 Apple Silicon M5 48GB를 가정하지만 **현재 환경은 다르다**. 이 차이에 대한 결정은 ADR-0002에 있다.

- Apple Silicon 지원은 Runtime Adapter(CoreML EP / MPS / MLX) 계층에서 따로 다룬다.
- CUDA나 TensorRT는 macOS에서 동작한다고 가정하지 않는다.
- 반대로 이 Windows 환경에서는 vLLM을 쓸 수 없다.

## 2. 설정

```powershell
python -m pip install --user uv
# PATH: %APPDATA%\Python\Python313\Scripts
uv sync                      # .venv 생성 + dev 그룹 설치 (uv.lock으로 버전 고정)
uv run pytest                # 단위 테스트
uv run ruff check .          # 린트
uv run mypy                  # strict 타입 검사
uv run python scripts/license_audit.py   # 설치된 배포판 라이선스 스캔
```

- Python 지원 범위는 `>=3.11`이고, 개발은 3.13에서 한다.
  - 무거운 Adapter 의존성(torch, onnxruntime, transformers)은 PyPI 기준으로 cp313 Windows 휠이 있다.
  - Paddle 런타임은 product 경로에서 쓰지 않는다 (ADR-0002).
- 무거운 의존성은 `[project.optional-dependencies]` extras로 분리한다. 기본 설치는 pydantic만 포함한다.
- 벤치마크 전용 서드파티 시스템(Docling E2E, MinerU, Marker 등)은 **별도 가상환경**에서 실행한다. product 환경과 의존성을 섞지 않는다.

## 3. 규칙 (요약)

전체 규칙은 CLAUDE.md에 있다.

- 모든 코드에 타입 힌트를 단다. mypy strict가 통과해야 한다.
- Core는 Adapter와 외부 ML 라이브러리를 import하지 않는다 (ARCHITECTURE.md §2).
- 외부 결과는 반드시 UDR로 변환한다.
- 의존성을 추가할 때 같은 PR에서 LICENSE_INVENTORY.md를 갱신한다.
- 대형 모델 다운로드, GPU 비용이 드는 작업, 외부 전송은 사전 승인을 받는다.
- 테스트를 실행하지 않은 상태로 "성공"이라고 보고하지 않는다. Mock 결과를 실제 성능으로 보고하지 않는다.
- 커밋하지 않는 것: 가중치, 문서 샘플, 데이터셋, `.env`.

## 4. 테스트 구성

| 위치 | 내용 |
|---|---|
| `tests/unit/` | 순수 로직. 모델이 필요 없고 빠르다 |
| `tests/integration/` (Phase 1) | 실제 Adapter. `@pytest.mark.slow`를 붙여 기본 실행에서 제외한다 |
| `tests/regression/` (Phase 1) | 고정 픽스처의 UDR 스냅샷 비교 |

## 5. 2026-11-30 갱신: 환경 2개 (ADR-0007)

```powershell
uv sync                                                       # .venv: Py 3.13, core + dev
$env:UV_PROJECT_ENVIRONMENT=".venv-ml"; uv sync --python 3.12 --extra ml
Remove-Item Env:UV_PROJECT_ENVIRONMENT
.venv-ml\Scripts\docintel doctor                              # 실제 CUDA smoke test
uv run python scripts/fetch_assets.py                         # 고정된 폰트(해시 검증)
uv run docintel dataset build-smoke ; uv run docintel dataset verify smoke
.venv-ml\Scripts\docintel benchmark run --systems native --split all
.venv-ml\Scripts\docintel benchmark report
.venv-ml\Scripts\docintel regression check --base <run_id> --head latest
uv run python scripts/check_wheel.py
```

- pytest marker: `gpu`, `model`, `network`, `slow`은 기본 실행에서 제외된다. 필요할 때 `-m gpu` 등으로 지정해 실행한다.
- Windows에서 이 셸은 cp949 콘솔이다. 한글이 깨져 보이면 `PYTHONIOENCODING=utf-8`을 설정한다. 파일 자체는 모두 UTF-8이다.

## 6. Git · 커밋 규칙

- **줄바꿈**: 텍스트 파일은 LF로 고정한다(`.gitattributes`). Windows 전용 스크립트(`.bat`, `.cmd`, `.ps1`)만 CRLF다. 편집기 설정은 `.editorconfig`에 있다(UTF-8, LF, 들여쓰기 4칸, Python 줄 길이 100).
- **stage는 내 파일만**: `git add -A`, `git add .`, `git commit -a` 대신 바꾼 파일을 골라 stage하고, 커밋 전에 `git diff --cached`로 내용을 확인한다. 특히 비밀값(`.env`, 키, 토큰), 가중치, 문서 샘플, 데이터셋이 섞이지 않았는지 본다.
- **커밋 전 확인**: `uv run pytest`, `uv run ruff check .`, `uv run mypy`가 통과한 상태에서 커밋한다.
- **커밋 메시지**: 한국어로 쓴다. 형식은 `<영역> · <영역>: <무엇을 — 왜 · 세부>`이다.
  - 영역: `core` · `schemas` · `ocr`(모델 독립 OCR 알고리즘, ADR-0012) · `adapters` · `runtime` · `pipeline` · `eval` · `cli` · `scripts` · `configs` · `tests` · `docs` · `repo`(`.gitignore`, `.gitattributes`, `.editorconfig`, `pyproject.toml` 같은 저장소 설정)
  - 예: `adapters · docs: PP-OCRv5 검출 후처리를 직접 구현한다 — R-OCR-1, DB 확률 맵 → 폴리곤 · unclip`
  - 큰 기존 파일을 바꾸면 이유를 메시지 본문에 적는다 (CLAUDE.md Conventions).
  - 커밋 메시지에 `Co-Authored-By:` 줄을 넣지 않는다(AI 에이전트가 만든 커밋도 마찬가지다).
- **작성자 신원**: 모든 커밋의 author와 committer는 `HyunJuHwan <120611756+HyunJuHwan@users.noreply.github.com>`(GitHub noreply)이다. 저장소 로컬 git 설정(`user.name`, `user.email`)에 지정되어 있다. 회사 메일 등 개인 메일은 쓰지 않는다(2026-12-01, 기존 히스토리도 이 신원으로 재작성함).
- **AI 에이전트**: 커밋과 push는 사람이 요청할 때만 한다.
