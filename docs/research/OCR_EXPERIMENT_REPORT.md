# OCR_EXPERIMENT_REPORT: DocOCR v0.2 실험 보고 (EXP-001 ~ EXP-011)

- 상태: v0.2 RC 기준 최종. 요구서 §27 "OCR_EXPERIMENT_REPORT", §32 Optimization Summary의 근거 표
- 원본 기록: `experiments/registry.yaml`(실험별 14필드, 사전 등록, change_log, 열람 기록)
- 규칙:
  - 모든 실험은 결과를 보기 전에 가설·지표·채택 기준을 커밋했다.
  - 탐색은 Tuning, 판정은 Validation(목적 기록)으로 했다. Final Blind는 기본값 고정 뒤 1회만 열었다.
- 통계: 문서 그룹 paired bootstrap 10,000회, 95% CI, MDE. 그룹이 5개 미만이면 결론 불가로 둔다.
- 작성일: 2026-12-03

| 실험 | 가설 | 결과 (주 지표, 95% CI) | 개선량 | 실패 원인 / 한계 | 상태 | 문서 |
|---|---|---|---|---|---|---|
| **EXP-004** 디코딩·공백 (V2′) | 한국어 공백 누락을 공백 클래스 log-prob bias로 고친다(β는 합성·영어 GT-crop에서만 선택) | KDoc validation strict 0.393 → 0.518, **+12.46pt [+7.29, +18.15]**, MDE 7.81. legacy +12.77pt. DocLayNet 동일(영어 미보정) | 디코딩 +45 ms/page(KDoc, CUDA), 짝 중앙값 +2–6% | 이득은 대부분 띄어쓰기다(공백 무시 presence +0.3pt). β_ko는 격자 끝 값. 영어 Inconclusive | **Adopted**(ADR-0014) | R-013 |
| EXP-004 선택적 beam (V1/V3) | 불확실한 줄만 beam을 쓰면 이득의 80%를 비용 25%로 얻는다 | V1 +5.9pt [+2.5, +10.0], V3 +12.8pt | – | 비용 +0.64 ~ 0.83 s/page | Optional | R-013 |
| EXP-003 crop 경계·parity | 공식과의 불일치는 정수화 때문이다. 여백으로 불안정 −30% | 불일치 44/461 중 정수화 33+11. 최선 정책 −25%(CI 0 포함) | – | 여백 효과가 GT 박스 관례에 따라 반대. 정수화는 불안정을 키움 | Rejected(정책), parity는 산출물 | R-012 |
| EXP-009 적응형 해상도 | 저해상도 1차 + 재검출로 CPU −30%, 정확도 유지 | 최선 −28%. smoke CER +20.7pt(CI 0 제외) | – | 페이지 단위 규칙이 국소적인 작은 글자를 못 봄 | Rejected(영역 단위는 Deferred) | R-014 |
| EXP-002 검출 DB 격자 | 소규모 격자가 E2E를 올린다 | KDoc validation −0.3pt [−2.5, +2.2], legacy DocLayNet CER +1.05pt(악화) | – | dev 최고점이 잡음 수준. 1단계: DocLayNet 누락 대부분이 GT 관례 | Rejected | R-014 |
| EXP-007 A CUDA EP 옵션 | VRAM 과다는 workspace / 탐색 / arena 때문 | workspace·탐색은 원인 아님. arena는 초기 단계 −30 ~ −39%, 전체 peak는 그대로 | – | peak는 실제 최대 할당(가설) | Rejected | R-016 |
| EXP-007 B CPU 스레드 | 하이브리드 CPU에서 기본 스레드가 비효율 | 12스레드 P50 −18 ~ −22%(3 run), 출력 동일 | CPU −20% | 하드웨어 종속 | Optional(이 PC 권장값) | R-016 |
| EXP-007 C 인식 출력 축소 | D2H·디코딩 감소 | 출력 동일, 디코딩 −87%, 페이지 −2%, VRAM +12% | – | 정확한 float64 행 합 비용 | Rejected(opt-in 경로 유지) | R-016 |
| EXP-008 FP16 / INT8 | FP16 rec −30%, INT8 정확도 유지 | FP16 rec +5 ~ +13%(느림). INT8 KDoc −29 ~ −50pt | – | cuDNN 실행 계획 없음 / 양자화가 CTC 확률 마진을 잃음 | Rejected | R-016 |
| EXP-005+006 배치·폭 버킷 | 지연 −5% 또는 VRAM −20% | 기준 미달. bs16 VRAM +26 ~ +33% | – | 배치 구성이 줄의 1–2% 텍스트를 바꿈 | Rejected(효과 없음) | R-016 |
| EXP-010 confidence calibration | 원래 confidence는 과신이고 2-파라미터 보정으로 ECE가 절반 이하가 된다 | 실문서 ECE 0.25–0.39 → 0.04–0.10. 합성은 효과 없음. 검출은 악화 | ECE −75 ~ −85%(실문서) | 사전 등록 Adopted 조건(두 비KDoc 세트) 미충족. KDoc은 proxy 평가 | Optional(인식), Rejected(검출) | R-017 |
| EXP-011 selective retry | 낮은 confidence 줄만 다른 crop·디코딩으로 다시 읽으면 싸게 고친다 | 고친 test 0–1 / 망가진 1–7, 추가 시간 +7 ~ +138% | – | confidence가 변형 사이 비교 기준이 못 됨 | Rejected | R-017 |
| EXP-001 품질 적응 전처리 | 저품질 페이지만 전처리 | 실행 조건(저품질 사분위 실패율 2배 이상) 미충족 | – | – | Deferred | R-011 §6 |

## 채택 이력과 독립 리뷰

- **Stage A 리뷰 (Codex 1차)**: Critical 2, High 4, Medium 4. 모두 재현 테스트를 먼저 쓰고 고쳤다.
- **Stage B 리뷰 (Codex)**: 4건.
  - 빠른 경로 동치성, β_lat 코호트, 자모 판정·원시 텍스트, near-tie blank를 고쳤다.
  - 재확인 결과 "V2′ 조건부 채택 가능"이었다. 주인이 승인했다.
  - 단독 커밋 `5e11287`으로 기본값을 바꿨다.
- **Stage C·D**: 기본값 변경 후보가 없었다.
- **Final Blind**: 기본값 고정(`02fd392`) 뒤 1회 열었다. 결과는 `OCR_PERFORMANCE_COMPARISON.md`에 있다.
