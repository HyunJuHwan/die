# UDR — Universal Document Representation

- 버전: `0.1.0` (`document_intelligence.schemas.SCHEMA_VERSION`)
- 구현: `src/document_intelligence/schemas/udr.py` (Pydantic v2, `extra="forbid"`)
- JSON Schema 생성: `uv run docintel schema --out udr.schema.json`

## 1. 설계 원칙

| 원칙 | 구현 |
|---|---|
| 좌표 단일화 | `BoundingBox`는 페이지 기준으로 정규화된 [0,1] 좌표다. 원점은 좌상단이고, x는 오른쪽, y는 아래쪽으로 증가한다. 회전·원근 텍스트는 `polygon`(4점, 시계 방향)으로 표현한다. 물리 크기는 `Page.width_pt/height_pt`(PDF point, 1/72 inch)에 한 번만 저장한다 (ADR-0004). |
| 원문/정규화 분리 | `TextContent.raw`는 원문, `normalized`는 정규화된 텍스트다. 번역하지 않는다. `language`는 BCP-47, `script`는 ISO 15924, `direction`은 ltr / rtl / ttb 중 하나다. |
| Confidence 의미 보존 | `Confidence(value, kind, producer, calibration_id)` 형태다. `kind`는 `model_raw` / `calibrated` / `heuristic` / `agreement` 중 하나다. `calibrated`는 `calibration_id`가 있어야 한다. **서로 다른 producer의 `model_raw` 값은 비교하지 않는다.** |
| Provenance | 모든 요소에 `Provenance(producer, producer_version, model_id, model_version, step_id, derived_from)`를 붙인다. |
| 불확실성 명시 | `ElementStatus`는 `ok` / `uncertain` / `failed` 중 하나다. 추측해서 채우지 않는다. |
| 수정 이력 보존 | `Correction(target_id, field, original, corrected, reason, validator, step_id)`로 원본을 항상 보존한다. |
| 추적성 | `ProcessingTrace(run_id, engine_version, config_hash, hardware, steps[TraceStep])` |
| 무결성 | 다음 조건을 검증한다. 페이지 인덱스가 연속인지, region의 `page_index`가 소속 페이지와 일치하는지, region ID가 중복되지 않는지, table·figure·formula가 참조하는 region이 존재하는지, 셀 span이 표 크기를 넘지 않는지. |
| 프라이버시 | `SourceInfo.filename`에는 경로 구분자를 허용하지 않는다. 문서 식별자는 SHA-256을 쓴다. |

## 2. 구조

```
Document
├─ schema_version, id, source: SourceInfo(sha256, media_type, size_bytes, page_count, pdf_kind, filename?)
├─ pages[]: Page(index, width_pt, height_pt, rotation, has_text_layer, image_quality{}, regions[])
│    └─ regions[]: Region(id, page_index, type, bbox, confidence, spans[], language,
│                         reading_order, heading_level, status, provenance)
│         └─ spans[]: TextSpan(id, text: TextContent, bbox?, confidence?, provenance)
├─ tables[]:    Table(id, region_id, page_index, n_rows, n_cols, cells[TableCell], status, provenance)
├─ figures[]:   Figure(id, region_id, kind, caption_region_id, description?, provenance)
├─ formulas[]:  Formula(id, region_id, latex, inline, confidence, provenance)
├─ fields[]:    SemanticField(id, key, value, value_type, normalized_value, source_ids[], status)
├─ relationships[]: Relationship(source_id, target_id, type, confidence, provenance)
├─ validations[]:   ValidationResult(validator, target_ids, status, message, details)
├─ corrections[]:   Correction(...)
└─ trace: ProcessingTrace
```

- **물리 구조**: Page → Region → TextSpan.
- **논리 구조**: `relationships` 그래프. 사용하는 관계 유형은 `reading_order_next`, `parent_of`, `caption_of`, `footnote_of`, `continues`, `key_value`, `refers_to`이다.
- 페이지 간 표는 `Table` 두 개를 `continues` 관계로 잇는다.

## 3. RegionType

`title`, `heading`, `paragraph`, `list`, `list_item`, `table`, `figure`, `chart`, `formula`, `caption`, `header`, `footer`, `footnote`, `signature`, `stamp`, `checkbox`, `page_number`, `key_value`, `unknown`

외부 모델의 클래스는 Adapter가 이 목록으로 매핑한다. 매핑할 수 없는 클래스는 `unknown`으로 두고, 원래 라벨은 Provenance나 details에 보존한다.

## 4. 버전 정책

| 버전 단계 | 해당하는 변경 | 영향 |
|---|---|---|
| MAJOR | 필드 삭제·이름 변경, 의미 변경 | 하위 호환성이 깨진다 |
| MINOR | optional 필드 추가, enum 값 추가 | 리더는 모르는 enum 값을 오류로 처리할 수 있으므로 Release note에 기록한다 |
| PATCH | 검증 규칙 완화, 문서 수정 | — |

- Regression Gate는 `model_json_schema()`의 diff로 스키마 호환성을 검사한다 (BENCHMARK.md §6).

## 5. 결정 보류 항목

- 좌표 정밀도 손실: 대형 도면에서 float 정규화가 충분한지 검증이 필요하다.
- `Region` 계층(중첩 region, 예: list → list_item)을 `parent_of` 관계로만 표현할지, `children` 필드를 둘지 결정해야 한다. 현재는 관계로만 표현한다.
- `SemanticField` 스키마를 도메인별(인보이스 등)로 템플릿화할지 결정해야 한다.
- 이미지 크롭 등 대용량 바이너리는 UDR에 넣지 않고 외부 artifact 참조로 둘지 정해야 한다. 기본안은 참조 방식이다.

## 6. v0.2.0 변경 (2026-11-30, MINOR / additive)

- 스냅샷: `src/document_intelligence/schemas/snapshots/udr-{0.1.0,0.2.0}.schema.json`
- 호환성 검사 결과: breaking 0건, additive 23건. `tests/unit/test_schema_compat.py`가 매 실행마다 검사한다.

| 추가 항목 | 목적 |
|---|---|
| `ScriptEvidence`, `LanguageEvidence` (Document / Page / Region의 `scripts[]`, `languages[]`), `Region.direction` | 다국어 지원. Script와 Language를 분리하고, 근거 출처(`source`)를 기록한다 (ADR-0009) |
| `TextSpan.origin` (native_layer / ocr / vlm) | 텍스트 출처를 추적하고 중복 추출을 방지한다. 검증 실패 범주를 분류하는 근거로도 쓴다 |
| `Page.text_source`, `Page.layout_complexity`, `Page.analysis` | Page Analyzer 결과. 텍스트 출처와 레이아웃 복잡도를 독립 축으로 표현한다 (ADR-0010) |
| `ValidationResult.category` (`FindingCategory`) | recognition_error / source_inconsistency / structural_error / unsupported_content / uncertain |
| `Correction.evidence_ids`, `Correction.accepted` | 근거가 없으면 수정 결과를 채택(accept)할 수 없다 (validator로 강제) |
| `Candidate`, `Document.candidates` | 개선이 입증되지 않은 재처리 결과를 보존한다 |
| `RuntimeInfo`, `TraceStep.runtime` | 실제로 선택된 Execution Provider와 fallback 여부를 기록한다 |
