# License Policy

이 문서는 법률 자문이 아니라 기술적 스크리닝 규칙이다. `CONDITIONAL`/`REVIEW` 항목은 상용 출시 전 법무 검토를 받는다.

## 1. 분류

| Status | 의미 | product | benchmark |
|---|---|---|---|
| `allowed` | 코드·가중치·Base Model·필수 데이터 모두 허용 라이선스 (MIT, Apache-2.0, BSD-2/3, ISC, CDLA-Permissive 등) | ✓ | ✓ |
| `conditional` | 허용되나 의무 존재 (CC BY 4.0 attribution, "Built with X" 고지, MAU 상한, 별도 귀속 표기 등) — 의무를 `LICENSE_INVENTORY`에 기록 | ✓ | ✓ |
| `benchmark_only` | 비교 평가 목적 실행만 허용, 제품 미포함 (예: 비상용 가중치의 경쟁 모델) | ✗ | ✓ |
| `review` | 불명확·충돌 (라이선스 표기 상충, 확인 불가) | ✗ | ✗ |
| `excluded` | AGPL/GPL/SSPL, CC BY-NC(-SA/-ND), Research-only, 지역 제외(예: 한국 제외), 경쟁 금지, 가중치 수정 금지 | ✗ | 법무 승인 시에만 benchmark_only |

코드상 강제: `core.interfaces.AdapterRegistry` (ADR-0003).

## 2. 독립 검증 항목 (각각 별도 판정)

1. 소스코드 2. 모델 가중치 3. Base Model 4. 파생 모델 5. 학습 데이터셋 6. 평가 데이터셋
7. 런타임·전이 의존성 8. Teacher Model(증류) 9. 배포·재배포 조건 10. 저작권·특허 고지

**가장 제한적인 항목이 전체 판정을 결정한다.**

## 3. 규칙

- ONNX/TensorRT 변환, 래핑, 양자화는 원본 라이선스를 바꾸지 않는다. 변환된 가중치는 원본의 라이선스와 고지 의무를 승계한다.
- 양자화 커뮤니티 리포(GGUF/AWQ)는 원본과 별도로 확인한다. 라이선스 태그가 없으면 `review`.
- 가중치 라이선스가 코드 라이선스와 다를 수 있다. 예: Surya/Marker는 코드 Apache-2.0이지만 가중치는 수정 OpenRAIL-M이다.
- Base Model 라이선스를 승계한다. 예: Qwen2.5-VL-3B는 Qwen Research License이므로 이를 기반으로 한 파생은 상업적 사용이 불가능하다.
- 지식 증류 시 Teacher 모델과 그 출력물 이용 약관을 확인한다. Gemma ToU, HyperCLOVA X SEED, Kanana 등은 증류 산출물도 파생물로 간주한다. 상용 LLM API 출력은 해당 서비스 ToS를 따른다.
- 데이터셋은 annotation 라이선스와 원본 이미지·문서 권리를 따로 본다. PubTabNet은 annotation이 CDLA-P이고 이미지는 PMC OA 조건을 따른다.
- 평가 전용 데이터셋이라도 "research only / non-commercial" 조건이면 영리 기업의 내부 평가 사용 가능 여부를 법무가 판단한다. 판단 전까지 해당 데이터셋은 `review` 상태로 두고 리포트에서 분리 표기한다.
- 라이선스가 불명확하면 제품에 넣지 않는다.
- 의존성을 추가하는 PR은 `LICENSE_INVENTORY.md` 행 추가를 필수로 한다. Review Agent가 이를 검사한다.
- `scripts/license_audit.py`로 설치된 Python 배포판의 License 메타데이터를 스캔해 GPL/AGPL/NC 문자열을 검출한다. 메타데이터는 보조 신호일 뿐이고, 최종 판정은 LICENSE 파일로 한다.

## 4. 재검증 주기

- 모델 버전·리비전을 변경할 때마다 재검증한다. 리비전 해시를 고정하고 LICENSE 파일 사본을 `licenses/`에 보관한다.
- 분기마다 전체 인벤토리를 재검증한다. 라이선스 변경 사례가 있다. MinerU는 AGPL에서 자체 라이선스로 바뀌었고, Surya/Marker는 코드가 GPL에서 Apache로 바뀌었다.

## 5. 배포 옵션 중립성 (2026-11-30, ADR-0011)

프로젝트 라이선스와 공개 범위는 미결정이다. 다음 선택지를 모두 유지하도록 정책을 운영한다.

- 전체 오픈소스 공개
- 일부 모듈 공개 / Open Core
- 상용 SDK
- 온프레미스
- 자체 가중치 판매
- 상위 프로젝트 기여

| 규칙 | 이유 |
|---|---|
| 런타임 의존성은 허용형만 사용한다 (기존 정책 유지) | 공개와 비공개 배포 모두 가능해야 함 |
| 저장소에 들어오는 외부 코드는 MIT / BSD / Apache-2.0만 허용하고, 출처와 고지를 기록한다 | Apache-2.0 공개와 상용 사용 양쪽에 호환되어야 함 |
| GPL / AGPL 구현은 읽고 이해하는 것만 허용한다. 복사와 줄 단위 번역은 금지한다 | clean-room 원칙 유지 |
| 학습 데이터와 Teacher 모델은 **결과 가중치의 재배포·판매 가능 여부**까지 확인한다 | 가중치 판매가 선택지에 포함됨 |
| 상위 오픈소스 기여 시 해당 프로젝트의 CLA / DCO와 라이선스를 따르고, 기여 범위가 이 저장소의 비공개 코드와 겹치지 않게 관리한다 | 기여와 사업화가 충돌하지 않게 하기 위함 |
