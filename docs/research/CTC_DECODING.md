# R-004 CTC_DECODING: CTC 디코딩 — greedy, prefix beam search, forward 알고리즘, confidence

- 트랙: R-OCR
- 상태: 완료 (v0.1)
- 관련 코드: `src/document_intelligence/ocr/ctc.py`, `src/document_intelligence/ocr/charset.py`
- 관련 테스트: `tests/unit/test_ocr_ctc.py`
- 관련 run: `evaluation/reports/OCR_BASELINE_*` (beam vs greedy: `dococr-cuda-beam`), `ocr profile` E9
- 작성일: 2026-11-30

## 1. 문제 정의

인식기(PP-OCRv5 rec)는 텍스트 줄 이미지 하나에 대해 **프레임별 확률 분포** `y ∈ R^{T×C}`를 낸다. 실측 텐서는 `[N, T, C]`이다. `T = 입력 폭 / 8`(폭 320 → 40 프레임), `C = 11,947`(한국어 사전 11,945자 + blank + space)이다. 이 행렬을 문자열과 문자별·문자열 confidence로 바꾸는 단계가 디코딩이다. 엔진에서는 `PPOCRRecognizer.recognize()`가 배치 출력마다 `greedy_decode()` 또는 `beam_decode()`를 호출한다.

**CTC를 전제하지 않는다.** `adapters/ocr/ppocr_onnx.py::inspect_recognizer()`는 다음 세 조건을 모두 확인한 경우에만 CTC 디코더를 연결한다. 하나라도 어긋나면 `UnsupportedRecognizerError`를 낸다.

1. `inference.yml`의 `PostProcess.name == "CTCLabelDecode"`
2. 출력 rank가 3이고, 마지막 차원이 `len(dict) + 2`와 같다 (`Charset.check_classes`)
3. 프레임별 합이 1이다 (그래프 끝에 Softmax가 있음. `check_distribution`)

Attention/NRTR 계열 인식기는 디코딩 방식이 다르다(자기회귀, EOS 토큰). 따라서 같은 코드로 처리하지 않는다. PP-OCRv5의 GTC/NRTR 분기는 학습 때만 쓰이고 export된 그래프에는 없다. 실측 근거: 그래프 마지막 노드가 `MatMul → Add → Softmax(fetch_name_0)`이다.

## 2. 동작 원리

### 2.1 CTC 정의 (Graves et al., ICML 2006)

- 경로(path) `π ∈ {0..C-1}^T`의 확률은 `p(π|y) = ∏_t y[t, π_t]`이다.
- 축약 사상 `B`는 연속 반복을 먼저 합치고, 그다음 blank(`–`, 인덱스 0)를 지운다.
  - `B(a a – a b b) = "aab"`
  - `B(a – a) = "aa"`: blank가 같은 문자 두 개를 갈라 놓는다.
- 라벨 `l`의 확률은 `p(l|y) = Σ_{π: B(π)=l} p(π|y)`이다.

### 2.2 Greedy (best path)

`π*_t = argmax_c y[t,c]` 다음 `B(π*)`. O(T·C). **가장 확률이 높은 경로**를 고르지만, 그것이 **가장 확률이 높은 라벨**이라는 보장은 없다. 손으로 만든 반례(테스트 `test_beam_beats_greedy_on_classic_example`):

```
       t=0   t=1
 –    0.6   0.6      best path = (–,–) → ""      p = 0.36
 a    0.4   0.4      p("a") = (a,a)+(a,–)+(–,a) = 0.16+0.24+0.24 = 0.64
```

### 2.3 Forward 알고리즘 (정확한 `p(l|y)`)

blank를 끼운 라벨 `l' = (–, l1, –, l2, …, –)`를 만든다. 길이는 `S = 2|l|+1`이다.

```
α[0,0] = y[0,–],  α[0,1] = y[0,l1]
α[t,s] = (α[t-1,s] + α[t-1,s-1] + 1[l'_s ≠ – ∧ l'_s ≠ l'_{s-2}]·α[t-1,s-2]) · y[t,l'_s]
p(l|y) = α[T-1,S-1] + α[T-1,S-2]
```

세 번째 항이 같은 문자의 연속(`"aa"`)을 처리한다. 같은 문자 사이에는 blank를 건너뛸 수 없다. 구현(`sequence_log_prob`)은 log 공간에서 log-sum-exp로 계산한다. 테스트는 T=5, C=3 무작위 분포에서 **3^5 = 243개 경로를 전수 열거한 확률**과 상대오차 1e-6 이내로 일치하는지 확인한다(`test_forward_algorithm_matches_brute_force`).

### 2.4 Prefix beam search (Hannun et al., 2014)

prefix마다 질량을 두 가지로 나눠 들고 다닌다. `P_b`는 마지막이 blank로 끝난 경로들의 질량이고, `P_nb`는 마지막이 문자로 끝난 경로들의 질량이다. 둘을 나누는 이유는 같은 prefix로 축약되는 경로들을 합칠 때 다음 문자의 반복 처리가 달라지기 때문이다.

| 다음 기호 `c` | 새 prefix | 갱신 |
|---|---|---|
| blank | 그대로 | `P_b' += (P_b + P_nb)·y[t,–]` |
| `c ≠ last` | `prefix + c` | `P_nb' += (P_b + P_nb)·y[t,c]` |
| `c = last` | 그대로 (반복 축약) | `P_nb' += P_nb·y[t,c]` |
| `c = last` | `prefix + c` (blank 뒤 새 문자) | `P_nb' += P_b·y[t,c]` |

매 프레임 상위 `beam`개 prefix만 남긴다. 가지치기 규칙: `log y < log 1e-4`인 클래스는 확장하지 않는다. 그런 클래스가 많으면 프레임당 상위 20개로 제한한다. beam이 실제 질량을 하나도 버리지 않으면 최종 점수는 forward 알고리즘의 `log p(l|y)`와 같다. 테스트는 무작위 10건에서 beam 결과가 전수 탐색의 argmax 라벨과 같고 확률도 일치하는지 확인한다.

### 2.5 문자 위치와 confidence

`greedy_decode`는 run 경계(`seq[1:] != seq[:-1]`)로 문자마다 프레임 구간 `[s, e)`를 기록한다.

| 지표 | 정의 | 용도 |
|---|---|---|
| `char_probs` | 각 문자 run의 **첫 프레임** 확률 | PaddleOCR `CTCLabelDecode`와 같은 정의(parity 확인) |
| `char_max_probs` | run 안의 최대 확률 | 분석용 |
| `mean_conf` | `char_probs`의 산술 평균. 빈 문자열이면 0 | 기본 줄 confidence (PP-OCR 호환) |
| `min_conf` | 최솟값 | 한 글자 오류 탐지에 민감 |
| `geo_mean_conf` | 기하 평균 = exp(평균 log p) | 경로 확률의 길이 정규화 |
| `log_prob` | greedy는 경로 log 확률, beam은 라벨 log 확률 | 비교·보정용 |

beam 결과가 greedy와 다르면 `forced_alignment()`(Viterbi, `l'` 위의 최적 경로)로 문자별 프레임 구간을 다시 구한다.

**규칙 (CLAUDE.md 3):** 이 값들은 `Confidence(kind="model_raw")`로만 내보낸다. 다른 모델의 점수와 비교하지 않는다. 보정(calibration)은 Phase 2 과제다.

## 3. 기존 기술과 문제점

| 방법 | 출처 | 한계 |
|---|---|---|
| Greedy | PaddleOCR, RapidOCR 등 대부분의 OCR 런타임 | best path ≠ best label. 확률이 고르게 퍼진 저품질 입력에서 차이가 난다 |
| Prefix beam search | Hannun et al. 2014 | 비용이 O(T·beam·k)이고 Python 구현은 느리다. LM이 없으면 이득이 작다 |
| Beam + n-gram/word LM | DeepSpeech, pyctcdecode(MIT) | 한국어 문서 LM과 사전이 필요하다. 도메인 편향 위험이 있다 |
| WFST | Kaldi | 구현 비용이 크다 |

## 4. 검토한 대안과 선택 이유

| 대안 | 장점 | 단점 | 라이선스 | 결정 |
|---|---|---|---|---|
| 직접 구현 greedy + beam + forward | 동작을 완전히 이해하고 테스트할 수 있다. C++ 이식 기준 구현(oracle)이 된다 | Python beam이 느리다 | – | **채택** |
| pyctcdecode | LM 지원 | 의존성이 추가된다. 학습 목적에 맞지 않는다 | MIT | 보류 (LM 실험 시 비교용) |
| PaddleX `CTCLabelDecode` 호출 | 공식 동작 그대로 | PaddleX 의존. 정책상 런타임 경로에 쓸 수 없다 | Apache-2.0 | parity 검증 oracle로만 사용 (`.venv-ref`) |

## 5. 구현

- 사전(`charset.py`): `tokens = (<blank>, *dict, " ")`. 중복이나 빈 항목이 있으면 오류다. 모델 출력 클래스 수와 다르면 `CharsetMismatchError`를 낸다.
- 실측한 사전 구성(`docintel ocr inspect-models`, korean rec):
  - 클래스 11,947개
  - 한글 완성형 11,172자
  - **조합형 자모(U+1100–11FF) 238자**
  - 호환 자모 94자
  - 라틴 52자, 숫자 10자
  - NFC가 아닌 항목 2개
- 조합형 자모가 사전에 있으므로 모델이 `ᄒ ᅡ ᆫ`처럼 자모를 따로 낼 수 있다. 후처리 NFC 정규화(`postprocess.normalize_text`)가 이를 `한`으로 합친다. `Charset.covers()`도 NFD 분해 후 포함 여부를 판정한다.
- 수치 안정성: forward와 beam은 모두 log 공간에서 계산하고, `log(max(p, 1e-300))`을 쓴다.
- 외부 코드: 복사하지 않았다. PaddleX `CTCLabelDecode`(Apache-2.0)는 confidence 정의(첫 프레임 확률의 평균)를 확인하는 데만 읽었다.

## 6. 실험

### 6.1 공식 디코더와의 parity (`docintel ocr parity`)

- **환경**: 같은 rec 출력 텐서(48개 crop, ORT CPU)를 PaddleX 3.7.2 `CTCLabelDecode`와 `greedy_decode`에 넣었다.
- **결과 (실측)**:
  - 텍스트: 48/48 일치
  - confidence 최대 절대차: 2.0e-7 (float 누적 순서 차이)

### 6.2 Beam vs greedy (실측)

- **가설**: PP-OCRv5 출력이 peaky하므로 LM 없는 beam은 거의 차이가 없을 것이다.
- **환경**: RTX 3050, ORT CUDA(TF32 꺼짐). 같은 crop에서 디코더만 바꿨다. run `ocr-20261130T082805Z-e0fb9e` vs `ocr-20261130T050820Z-e157b0`.

| 지표 | greedy | beam (폭 8) |
|---|---|---|
| KDoc text_present (엄격) | 47.4% | **51.5%** (+4.1pt, +11 테스트) |
| KDoc 공백-only 실패 | 78건 | 68건 |
| smoke ko matched CER | 15.21% | 13.97% |
| DocLayNet E2E Hmean | 57.2 | 57.4 |
| 디코딩 비용 (E9, 줄당) | 0.34 ms | 10.5 ms (31배) |
| 페이지당 rec_decode (KDoc, 중앙값) | 22.9 ms | 778.6 ms |
| profile crop 120줄 중 결과가 같은 줄 | – | 119줄 |

- **판정**: 가설을 **부분 기각**한다.
  - 대부분의 줄은 같다.
  - 그러나 결과가 갈리는 줄은 주로 **공백 클래스와 글자가 확률을 나누는 프레임**이다. 거기서는 경로 확률을 합친 라벨 확률이 다른 답을 낸다.
  - 그래서 공백에 민감한 KDoc 엄격 지표가 오른다.
- 비용이 Python 구현이라 크다. v0.1의 기본값은 공식과 같은 greedy로 유지한다.

## 7. 실패 원인과 한계

- PP-OCRv5 rec의 출력은 대부분 peaky하다. 그래도 공백 경계에서는 beam이 KDoc 엄격 지표를 +4.1pt 올렸다(§6.2). 비용(Python 31배)이 문제다.
- 띄어쓰기 오류: 공백은 별도 클래스(마지막 인덱스)다. 모델이 쉼표 뒤나 숫자-한글 경계의 공백을 자주 빠뜨린다. 디코딩으로는 고칠 수 없고 LM이나 후처리 규칙이 필요하다. 측정은 OCR_BASELINE_REPORT §6.
- Python beam search는 줄당 평균 10.5 ms(E9)가 걸린다. 밀집 페이지에서는 페이지당 0.8 s가 추가된다. 실시간 경로의 기본값은 greedy로 둔다. 빠른 구현(C++/벡터화)이 있다면 beam을 기본값으로 바꾸는 것을 검토한다.

## 8. 개선 가능성과 다음 단계

1. 한국어 문서 n-gram LM과 띄어쓰기 LM을 넣은 shallow fusion. 공공누리 1유형 코퍼스로 학습하고 라이선스를 확인한다.
2. confidence 보정(temperature/isotonic)과 `min_conf` 기반 재인식(Selective Retry) 신호 평가.
3. C++(R-NAT-1)에서 같은 테스트 벡터로 parity를 확인한다.

## 9. 설명 체크리스트

- [x] 왜 필요한가: 프레임 분포 → 문자열. 정렬 정보 없이 학습한 모델의 출력 형식이다.
- [x] 핵심 아이디어: 같은 문자열로 축약되는 모든 경로의 확률 합. blank가 반복과 구분을 처리한다.
- [x] 하이퍼파라미터: beam 폭, 가지치기 임계(1e-4), 프레임당 후보 수(20).
- [x] 실패 입력: 공백 누락, 모양이 비슷한 글자(○/O/C). 디코딩이 아니라 모델 문제다.
- [x] 대안 대비: beam은 정확한 라벨 확률을 근사하지만 비용이 크고, LM이 없으면 이득이 작다.
