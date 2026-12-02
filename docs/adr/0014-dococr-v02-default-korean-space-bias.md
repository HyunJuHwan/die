# ADR-0014: DocOCR v0.2-B 기본 디코딩 — 한국어 줄 공백 bias (EXP-004 V2′)

- 상태: 채택 (2026-12-02)
- 결정자: 주인(Item #16 — "리뷰 통과 시 채택, 지연 반복 측정 포함"), 독립 리뷰(Codex D8) 재확인 "V2′ 조건부 채택 가능"
- 관련: ADR-0012(DocOCR v0.1), ADR-0013(v0.2 평가 프로토콜), R-013 `docs/research/OCR_WHITESPACE_DECODING.md`, `experiments/registry.yaml` EXP-004

## 맥락

- Stage A 오류 분석(R-011)에서 KDoc 엄격 presence 실패의 가장 큰 원인은 공백 누락이었다(인식기 공백 정밀도 0.996, 재현율 0.876).
- EXP-004는 공백 클래스의 log 확률에 offset β를 더하고 프레임마다 다시 정규화하는 방법을 사전 등록해 측정했다.
  - β는 문자 체계별로 준다. 먼저 bias 없이 greedy로 읽고, 그 결과에 한글(음절·자모)이 있으면 β_ko를 쓴다.
  - β_ko는 smoke 합성 데이터에서만 골랐다. KDoc은 고르는 데 쓰지 않았다(주인 결정 2026-12-01).

## 결정

- `DocOCRConfig` 기본값을 `space_bias_ko = 2.0`, `space_bias_lat = 0.0`, `decoder = "greedy"`로 바꾼다.
- 한글이 있는 줄만 공백 bias를 받는다. 라틴 줄은 v0.1과 같은 plain greedy다. 영어 효과는 판정할 데이터가 부족하다(Inconclusive). 그래서 주인 결정(2026-12-02)에 따라 영어 줄은 보정하지 않는다.
- v0.1 동작은 `space_bias_ko = 0.0`(`experiments/EXP-004*/configs/v01_greedy.json`)으로 재현된다. 이때 v0.1 `config_sha256`도 그대로다.
- 바뀐 기본값의 `config_sha256`은 새 값이다. 그래서 예측 캐시가 v0.1 예측을 새 기본값에 내줄 수 없다.

## 근거 (사전 등록 기준, validation 43그룹)

| 항목 | 결과 |
|---|---|
| KDoc validation 엄격 presence | 0.393 → 0.518, **+12.46pt [+7.29, +18.15]**, MDE 7.81pt |
| 영어(DocLayNet legacy 11그룹) | 페이지 텍스트가 기본과 같다(보정 안 함) |
| 오수정(GT-crop legacy) | 0건 / 고친 줄 9건 |
| 디코딩 추가 비용(CUDA, KDoc) | +44.67 ms/page (한도 0.1 s/page) |
| 페이지 지연(프로필 전체 P50, 공통 회귀선 +7%) | validation +5.28%, legacy −1.81 ~ +3.19% |
| 줄 단위 확인 | 한글 줄은 V2와 같고, 라틴 줄은 기본과 같다(legacy 10,999줄, validation 51페이지 7,985줄) |

## 결과와 주의

- KDoc 페이지 부분집합에서는 페이지 P50이 +7%를 넘는 측정이 있었다(validation KDoc +7.56%, legacy 한 run +10.02%). 같은 페이지 짝 중앙값은 +2.9 ~ +6.5%다. 한국어 문서 위주로 쓸 때의 비용 주의사항이다.
- 이득은 거의 전부 띄어쓰기다(공백을 무시한 presence는 +0.3pt). "읽기 품질 전체"가 아니라 "원문 띄어쓰기 재현"의 개선이다.
- β_ko +2.0은 사전 등록 격자의 끝이다. 범위 확장은 향후 과제다(새 버전으로 사전 등록, KDoc 미사용).
- 정식 디코딩 정의(R-013 §10.1)는 정규화 전 가중치의 float64 argmax다. 첫 구현(float32 반올림 후 argmax)과는 반올림 경계의 동률 사례에서 다를 수 있다. 측정한 실데이터에서는 같았다.
- 이 결정 이후의 기준은 **v0.2-B Baseline**이다(R-015, `docs/research/OCR_BASELINE_V02B.md`). Frozen v0.1(R-010)은 이력으로 남긴다.
