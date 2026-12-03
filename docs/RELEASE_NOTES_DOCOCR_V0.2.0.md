# DocOCR v0.2.0 릴리스 노트

- 날짜: 2026-12-03
- 태그: `v0.2.0`. 패키지 버전 `0.2.0`.
- 근거: 주인 승인(Item #16), RC 독립 리뷰(Codex) 결과 Critical/High 없음.
- **rc1과의 차이는 버전 메타데이터와 문서뿐이다.**
  - 엔진, 기본 설정, 모델은 고정 커밋 `02fd392` 그대로다.
  - `config_sha256`: CPU `c49a5fcf…`, CUDA `13274c7b…`로 변하지 않았다.
- 상세 내용(무엇이 달라졌나, 호환성, 실험 기능, 알려진 한계)은 `docs/RELEASE_NOTES_DOCOCR_V0.2.0-rc1.md`에 있다.
- 최종 보고서: `docs/DOCOCR_V02_FINAL_REPORT.md`

## rc1 → 0.2.0 변경점

| 항목 | 내용 |
|---|---|
| 문서 | RC 리뷰 지적 반영(`d688d7f`): dev·validation run의 dirty 표기 범위, 지연 근거를 legacy repeat 3 run으로 한정, 공식 GPU 수치는 별도 세션 참고값, KDoc presence 정의와 글자 손실 10줄, '한글 줄 3,318' 교정, NVIDIA 런타임 근거 연결 |
| 버전 | `pyproject.toml`, `__version__`, `uv.lock` 루트 항목: 0.2.0rc1 → 0.2.0 |
| 엔진·설정·모델 | 변경 없음 |

## 핵심 결과 (rc1과 같음, 고정 커밋 기준 실측)

| 항목 | 값 |
|---|---|
| Final Blind KDoc 엄격 presence (44그룹, 1회 개봉) | 0.431 → 0.586, **+15.56pt [+9.62, +24.00]** |
| 영어 | 출력 v0.1과 같음(영어 blind 1문서는 결론 불가) |
| 지연 (legacy_full repeat 3, 같은 페이지 짝 중앙값) | CUDA −0.0%, CPU +0.7% |
| 채택 | EXP-004 V2′(한글 줄 공백 bias β_ko +2.0), ADR-0014 |

## 배포 프로필

- benchmark다.
- product 프로필은 라이선스 결정 A1 전까지 막혀 있다(`docs/LICENSE_AUDIT_DOCOCR_V02_RC1.md`).
