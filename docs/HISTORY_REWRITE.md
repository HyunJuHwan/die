# Git 히스토리 재작성 기록 (2026-12-03)

## 무엇을, 왜

공개 저장소(GitHub `HyunJuHwan/die`)의 과거 커밋 내용과 커밋 메시지에 남아 있던 로컬 사용자 경로를 지우려고 2026-12-03에 `main`의 전체 히스토리와 태그 `v0.2.0-rc1`, `v0.2.0`을 다시 썼다. 현재 파일의 경로는 재작성 전 커밋 `82c42f0`에서 이미 가렸다. 이번 재작성은 그 전 커밋들에 남은 경로를 같은 규칙으로 가렸다.

- 도구: `git filter-repo` (`--replace-text`, `--replace-message`, `--preserve-commit-hashes`). `--preserve-commit-hashes`를 써서 커밋 메시지 안의 옛 해시 표기는 그대로 두었다.
- 바뀐 것: 경로 문자열 바이트만. 그 밖의 파일 바이트(줄바꿈 포함, `docs/plans/`의 CRLF 원문 포함), 작성자·커미터·날짜, 커밋 수(87), 태그 메시지·태거·날짜는 그대로다.
- 경로가 들어 있던 곳: `docs/plans/DocOCR v0.2 실행 계획서.md`(73개 커밋), `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`(60), `_STAGE_B.md`(44), `_STAGE_C.md`(18), `_STAGE_D.md`(6), 커밋 메시지 6개. 태그 메시지에는 없었다.
- 엔진 코드(`src/document_intelligence/ocr`, `adapters`, `pipeline`)와 `configs/`는 모든 커밋에서 바이트가 같다. 그래서 고정 기록의 `config_sha256`도 같다: 재작성 후 다시 계산한 값이 CPU `c49a5fcf…de21a`, CUDA `13274c7b…f60d8`로 `evaluation/freeze/dococr_v0.2.0rc1.json`과 일치한다.
- 재작성 전 `82c42f0`과 재작성 후 대응 커밋 `03ccdc9`의 트리는 같다(`03dffed…`).

## 치환 규칙

| 원래 경로 | 바꾼 표기 |
|---|---|
| 저장소 경로 | `<저장소 루트>` |
| 저장소 밖 백업 폴더 경로 | `<저장소 밖 로컬 백업 경로>` |
| OneDrive 문서 폴더 경로 | `<주인 로컬 문서 폴더>` |
| 그 밖의 사용자 홈 경로 | `<사용자 홈>` |

파일 내용과 커밋 메시지에 같은 규칙을 적용했다.

## 기록 파일 안의 해시는 재작성 전 해시다

모든 커밋 해시가 바뀌었다. 하지만 측정 당시 기록인 고정 기록(`evaluation/freeze/dococr_v0.2.0rc1.json`), `experiments/registry.yaml`, `experiments/heldout_access.jsonl`, 체크포인트, 연구 노트, 최종 보고서, 릴리스 노트, CHANGELOG, 커밋 메시지, 태그 메시지는 고치지 않았다. **이 파일들에 적힌 커밋 해시는 재작성 전 해시다.** 아래 표에서 새 해시를 찾는다.

### 자주 인용되는 해시

| 옛 해시 | 새 해시 | 뜻 |
|---|---|---|
| `e337daa` | `e337daa` | v0.2 시작 기준(경로가 들어오기 전이라 해시 그대로) |
| `dd7ab7e` | `5eeba41` | Stage D 체크포인트(고정 기록의 `git_parent`) |
| `02fd392` | `baec3fd` | 기본값 고정 커밋(고정 기록·태그 메시지에 인용) |
| `217d0e8` | `ea04f07` | v0.2.0-rc1 태그 커밋 |
| `d688d7f` | `b8f90b7` | RC 리뷰 반영 |
| `0245795` | `10eeebb` | v0.2.0 태그 커밋(정식 릴리스) |
| `82c42f0` | `03ccdc9` | 현재 파일의 경로를 가린 커밋(재작성 전 main) |

태그 객체: `v0.2.0-rc1` `7da1916` → 새 태그 객체(대상 `ea04f07`), `v0.2.0` `a9402dc` → 새 태그 객체(대상 `10eeebb`).

### 전체 대응표 (오래된 커밋부터)

"인용된 곳"은 재작성 직후 저장소 파일·커밋 메시지·태그 메시지에서 그 해시의 앞자리(7자 이상)가 보인 곳이다. 해시가 같은 커밋 13개는 경로가 들어오기 전 커밋이라 바뀌지 않았다.

| # | 옛 해시 | 새 해시 | 커밋 날짜 | 인용된 곳 |
|---|---|---|---|---|
| 1 | `657ce7199f34b1bbf55dc1429909e93081a524cf` | `657ce7199f34b1bbf55dc1429909e93081a524cf` | 2026-11-30 11:00 |  |
| 2 | `73404c92eee78676f347caa87168588d99182781` | `73404c92eee78676f347caa87168588d99182781` | 2026-11-30 11:22 |  |
| 3 | `d229ec0d464889f1a2716d7c340c66410171fa43` | `d229ec0d464889f1a2716d7c340c66410171fa43` | 2026-11-30 11:34 |  |
| 4 | `84d9cedc3f5f566c43bd67d83c8a955f5dcab8e7` | `84d9cedc3f5f566c43bd67d83c8a955f5dcab8e7` | 2026-11-30 11:36 |  |
| 5 | `142077f9562eb6917884902833bddb5e90aac5f2` | `142077f9562eb6917884902833bddb5e90aac5f2` | 2026-11-30 12:09 |  |
| 6 | `f22b231657a38a3fd412dd6d3f20d2ec7c588b5c` | `f22b231657a38a3fd412dd6d3f20d2ec7c588b5c` | 2026-11-30 13:14 |  |
| 7 | `d11d8a451270f144301ed3a2332ef13d41e16782` | `d11d8a451270f144301ed3a2332ef13d41e16782` | 2026-11-30 13:14 |  |
| 8 | `29ce099a9ec5ceb428186c0e8ea79e5fdc5ab1f9` | `29ce099a9ec5ceb428186c0e8ea79e5fdc5ab1f9` | 2026-12-01 11:04 |  |
| 9 | `07e77b9bd3fea05d03b72c790f077ca01f74908d` | `07e77b9bd3fea05d03b72c790f077ca01f74908d` | 2026-12-01 11:04 | `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 10 | `2bc1bf295cdcb43e53033214e5fb7f36656636cd` | `2bc1bf295cdcb43e53033214e5fb7f36656636cd` | 2026-12-01 11:04 | `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 11 | `a59ffe72c1c99ed3e4639491f07b9a419f66ccaf` | `a59ffe72c1c99ed3e4639491f07b9a419f66ccaf` | 2026-12-01 11:04 | `docs/plans/DocOCR v0.2 실행 계획서.md`, `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 12 | `6b24317fdda0c1a6f4734debf8826277ae04185a` | `6b24317fdda0c1a6f4734debf8826277ae04185a` | 2026-12-01 11:04 |  |
| 13 | `e337daa33d160edf362065bdae2d26c59d38756c` | `e337daa33d160edf362065bdae2d26c59d38756c` | 2026-12-01 11:08 | 커밋 메시지, `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, `docs/plans/DocOCR v0.2 승인 및 보완사항.md`, 외 2곳 |
| 14 | `5ac47f8b46682af5213409d7bd7147a4a9ef7615` | `df3c7c43d62df4d70133876c21b49343bf08e113` | 2026-12-01 13:14 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 15 | `9cf9f72fc94dc3d80f44689321fb01eb5aa5b707` | `96ca78e43610a5c1e5e30d8b327fa3284e7ee249` | 2026-12-01 13:21 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, `evaluation/reports/raw_manifests/v02-stageA-raw-20261201.json` |
| 16 | `a7b5edda7ebf5a45802a09fa401f0bada5b4d1a6` | `9f01ab3019e763014c30f81b4642966ea65e8f82` | 2026-12-01 13:35 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 17 | `37e2fad01347d6cc3b8b775215141d0f214ce474` | `d184cf5c3b952c743e96084d9bad7c8cc35bfc6a` | 2026-12-01 13:35 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 18 | `0ef777a2bc094b92004ddfda6097e686d1fd94e3` | `013457238178916bf083a812ff021bfa7874ac44` | 2026-12-01 13:48 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 19 | `b2a6c1b039c268a45146263c020ba6382d770ab3` | `1865802e7d9b618f462b9f99ef59ebd8ce8a3729` | 2026-12-01 13:48 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 20 | `59ea2075ef2e46322ce5fe307670ea4fbb3f7a7f` | `b54399ac3269767a3eb194d13513463d969efebb` | 2026-12-01 14:29 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 21 | `2cd451ff7bc2749fbddac0c0217a972b25c33320` | `9a0132feaa300e49305afb99150c72bfa1e0e573` | 2026-12-01 14:29 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 22 | `ce3626b62197855a8770d8e714a6081eb9f95439` | `3bb209a1c8145ac32acecc04c361597d183d60ae` | 2026-12-01 14:29 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 23 | `6317aef920e18de7f7d4fb2a989047d0422aa24b` | `4220460b6af4f860ba79ba904e9237fdb8663c2b` | 2026-12-01 14:29 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 24 | `ea26be02146a279094aaf3eda2a326854b59d426` | `b2fb189e86bbcf0ed24b8501e86593a355c1300c` | 2026-12-01 14:29 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 25 | `86f55a1bbbf2b7c94e05426c16ee6264793e8534` | `f3440dba6d65f2880a0695c5e717397b3b626f18` | 2026-12-01 14:39 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 26 | `0915e9bec53e82a0b6a1b5471316bfa3d9fe31ec` | `09547b248e88cdc643ac4d01b5183e1f848b07ed` | 2026-12-01 15:09 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md`, `docs/research/OCR_FROZEN_BASELINE_V01.md` |
| 27 | `9fb41af55dce7c8227e70a4d1c61720de6175231` | `c5f44fd4f661adf1f8f4614c7b4afa18d9157302` | 2026-12-01 15:39 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 28 | `22238730e48de208a32fbe428dc5d38abe4a8a3c` | `6b87e9968dd4f0182dcc2da4c78dedadeb379e44` | 2026-12-01 17:19 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 29 | `a9b670b194c1111fb30359d5fceebb073f4fb92f` | `205bdc1ebed4521f3b7a22568606c9478979e8b5` | 2026-12-01 17:19 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 30 | `8efcec8e818da9f95e5919fc0d331bed731c7129` | `25f0dedcb48dd788cdebe1d83f02e2d48c66b625` | 2026-12-01 17:19 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 31 | `a925c980c8f69f8f1e4d2c953b73ec8b3a3c68d2` | `0ab3884a5c0de4e8a1319201ea332eefdff01f02` | 2026-12-01 17:19 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_A.md` |
| 32 | `fd51cb5d6b48f010461cce3164884faec8b27b8c` | `d159e65d259c276dca1315f126c341c6687eeebf` | 2026-12-01 17:21 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md` |
| 33 | `04d43af02d6d9a52003474b25b8b8c64df42c6df` | `f3c008cfa36e9082b3bce1046e057e989833069b` | 2026-12-01 17:25 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/research/OCR_CROP_SENSITIVITY.md`, `docs/research/OCR_DETECTION_TUNING.md`, 외 1곳 |
| 34 | `00dea04bd7a560697551a16f76dac9f1a1adfb91` | `94e57efc0aaf0824a7720b370735ad7bbf037e5f` | 2026-12-01 17:32 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `experiments/registry.yaml` |
| 35 | `7a2ca845ef66271f05cc0887cdc9319484ff9671` | `28d6e2687330f37ff4ee1977beb92c02e6e78f1c` | 2026-12-01 17:32 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md` |
| 36 | `4087a0b49830268d34c788e0c0426b97440ceb99` | `b500c4095e2a3caf51755ba2a90e066a6f8a8f4b` | 2026-12-01 18:32 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/research/OCR_WHITESPACE_DECODING.md`, `experiments/heldout_access.jsonl` |
| 37 | `7481c725119364c38cd69f3f7628ef9bbcda81ea` | `d08be0f38418f67e0f0624ae2f108f105173af04` | 2026-12-01 18:32 | 커밋 메시지, `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/research/OCR_CROP_SENSITIVITY.md`, 외 1곳 |
| 38 | `7a60f6d87fd3fe35ef2e1f2139f2a2d292e42b51` | `9e1c248fa84a70c86ce7aaab73fe7db6d122914a` | 2026-12-02 08:57 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/research/OCR_WHITESPACE_DECODING.md`, `experiments/heldout_access.jsonl`, 외 1곳 |
| 39 | `67c0d35f6bcbed064e32b2f2cb06706076feefe9` | `611580953d5937a42c598dbe7f661cb05dd0de45` | 2026-12-02 08:57 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md` |
| 40 | `292a526787621bfcf74aecf18a6c88540be814cd` | `98c478567337ee4ad2a98de8e5ef883c43a286b5` | 2026-12-02 09:38 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/research/OCR_DETECTION_TUNING.md` |
| 41 | `900c206656a59d2ef3a08ca04da6f7faecb233b0` | `45fa0aa2de7e4d0443ffa80eeb641833f3acd3a8` | 2026-12-02 09:48 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md` |
| 42 | `78123c70455fea2fce6c0c2d2c7e5bf6818b71f8` | `2b6b0e07cf35854a5d9bf75b3ac85d6f41db2f30` | 2026-12-02 09:51 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md` |
| 43 | `5b347e6a0bab391e06a86d65282087ec17c0caf0` | `3a97b9159de65c9a6162ec1ecfe528986dce4672` | 2026-12-02 09:54 |  |
| 44 | `af70d50273864f0f4d0a5689b5afa306368a824b` | `db0a66e792cdbf96cfa1f772ba86f968c443750a` | 2026-12-02 09:54 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md` |
| 45 | `613b2f5dbfaa8f6c80920a2570928af0d57cf2d7` | `8846c7aa18645f8d542202103172e128637f48b4` | 2026-12-02 13:05 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/research/OCR_WHITESPACE_DECODING.md`, `experiments/registry.yaml` |
| 46 | `33e6412dbd3296bd4113a81a9e74997cc6000a60` | `67a23da473b05ebbb864781354e5828622dbf77e` | 2026-12-02 13:32 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/research/OCR_WHITESPACE_DECODING.md`, `experiments/heldout_access.jsonl`, 외 1곳 |
| 47 | `0f9c97dfbf708edf361151cf2a8968dfaec0d14d` | `ef13774b38f110b28e03341e6e5b965928252bc6` | 2026-12-02 13:33 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/research/OCR_WHITESPACE_DECODING.md` |
| 48 | `69a923627a808d73aef324cfaefb708bd93ab97f` | `62d9bf79a6919f4631a0559651a9a4b37af35e7e` | 2026-12-02 14:08 |  |
| 49 | `803d0b6c02843c81272231a09a18ab86e11a3e82` | `f8759446fb7a104fc25924b96e00d5434237b43e` | 2026-12-02 14:08 |  |
| 50 | `3f6b3c7cf11f1115b3e8278bc94016fe582a743f` | `a292cc96e3ba58b5942af324c7693a3023523bbc` | 2026-12-02 14:12 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md` |
| 51 | `d6f3efc340aba87b94ff62b41a8ac1cdfb529ccd` | `5aaa01c651068868cd0b6cb47d3c246dc1845b6d` | 2026-12-02 14:12 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md` |
| 52 | `5e11287838fca26ecf8289f6f2847189ff46913a` | `a819f61bf30203528c2a96830f722828d4f56b22` | 2026-12-02 14:14 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_B.md`, `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `docs/ROADMAP.md`, 외 3곳 |
| 53 | `9e2af7340e04adefcf4a68d797f7af0eb52b771e` | `179fd1e7dc7a631b329f05d64348e2c2233960ba` | 2026-12-02 15:09 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md` |
| 54 | `d98c78c6e3738c28709b6a5e0c954ce8748b3e44` | `8e27e69c3b1f9ca039fce075b206eb9ed92660e3` | 2026-12-02 15:10 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md` |
| 55 | `0936399507ef03ef0ddc3698c066b2ab2b9877bb` | `f78137c258bc6def6f127e43817ed89baa16743e` | 2026-12-02 15:10 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `docs/research/OCR_RUNTIME_OPTIMIZATION_V02.md` |
| 56 | `cbbb9f676da72c7ea04dba0c8eb9dc8bcf44d005` | `e8767793d7372243181ec38705bc8b1fc11a97e1` | 2026-12-02 15:16 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 57 | `34bb9aac6f829ce6871daa25b7f7053fc32571c8` | `78d4771e2d2738d876cab25900e7d9a4bb7c5ea9` | 2026-12-02 16:28 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md` |
| 58 | `f2857e03cf9d47111bbcc1f886e446aa66a434ee` | `9ada654d1043e013fefcc3c475fd466f40972149` | 2026-12-02 16:31 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 59 | `41b780b83e6eaf7c8e87b2cd4c4eb379fac5fab6` | `b3711b61aad07506aade5467cabe681c62e825ef` | 2026-12-02 16:34 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 60 | `8493244440b1856d3ff948ccaa18e3ef4565a81f` | `38865cf0ba21ae47c11b570fe1792cc643adfd5b` | 2026-12-02 16:44 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 61 | `c86932b4974122d1829a596b57b2e40a6f1f1c53` | `e6e624d0ea425f4a2053312641efad1b4d7fd903` | 2026-12-02 16:48 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 62 | `0753984f7b83733efe1c99f31e0ab5be31601242` | `57e2ba015b33b656964bf9edeff9dc4381a010c3` | 2026-12-02 16:54 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 63 | `b9dbe93fcfee02e432d57055c3b9060ab42388a3` | `5c3ef62a400b446d22a2187f1ac6f6e133382dc5` | 2026-12-02 17:36 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `docs/research/OCR_RUNTIME_OPTIMIZATION_V02.md`, `experiments/EXP-008-quantization/configs/int8_qdq_minmax_fo.json`, 외 2곳 |
| 64 | `2fe3a01d778096626e25219bf8f0f6487665e65c` | `e1fa43caf35702a2720ef0e20c796476aa6044e7` | 2026-12-02 17:37 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 65 | `e697b6f60b584e748cd6a123f26c0e98f01a854b` | `83ef73cc1793e0a0d5bd124e85924a863982cecf` | 2026-12-02 17:37 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 66 | `21ba9ea51113caefa3429f55f27acb299d42f24e` | `24496a24e3a507c0d53899aa83100da8fb664dad` | 2026-12-02 17:59 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md` |
| 67 | `5407a7146b37898764ee2687b08dbafd299f8b63` | `6400855be682aa12feb45010ce9e5f5815c38227` | 2026-12-02 18:00 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md`, `experiments/registry.yaml` |
| 68 | `7f7f6eee319c6505cb2f493f71fc7024b56108fd` | `b6ddaca6529d21c929135ecf6daecd1ad57b8dc9` | 2026-12-02 18:31 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_C.md` |
| 69 | `f56c392e0ddf172002712863fbbc0f9c912e79cd` | `2f427b33fcc142f8738a853173fbbb98ad5dc2c2` | 2026-12-02 18:34 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md` |
| 70 | `b6f9cc370f105086f5e6b00b6e37bf3c6119d341` | `8c359ef84f688374c1d0d7a91976dcb24736ce5a` | 2026-12-02 18:36 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md` |
| 71 | `b1c39f4c5548543722982d77d9fc5f880d327cde` | `17c79827a05683f440e3369b50beacb0a41b66b7` | 2026-12-02 18:37 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md`, `docs/research/OCR_CONFIDENCE_RETRY.md`, `experiments/heldout_access.jsonl`, 외 1곳 |
| 72 | `2b031114fed6286579b3256f7b5fbc29f8481bfd` | `d0cd25066240676234720e107b81ce7539897a93` | 2026-12-02 18:40 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md` |
| 73 | `e12f79944829c24ac9bec589e13ae3dbb25feb92` | `09c079d575f2d199a25b8350a6be19fcca26e000` | 2026-12-02 18:40 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md` |
| 74 | `33e216c9aceaba4bb4ab4a2ef5f872dae79168b8` | `c17beac514f7e232191371761d286176326c0d00` | 2026-12-02 18:41 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md` |
| 75 | `6a2c78f07e29151fde8cdf9b54f1497a12d4799d` | `759e4987bf6894dc02c142996812fcc3efe2daab` | 2026-12-02 18:51 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md`, `docs/research/OCR_CONFIDENCE_RETRY.md`, `experiments/registry.yaml` |
| 76 | `de44018c10912c2bb66d691a6a876e29867dc3a6` | `a39bc530bd9e8d981a3568f4d8fb15171f542b94` | 2026-12-02 19:07 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md`, `experiments/registry.yaml` |
| 77 | `cbb740f1e0af9e6aee7cad8c040fa15e34e2a114` | `d21a6e45a8e31391f13e4e73069d37b4d55d8ac8` | 2026-12-02 19:08 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md`, `docs/research/OCR_CONFIDENCE_RETRY.md`, `experiments/EXP-011-adaptive-retry/configs/t50_d02_all4.json`, 외 18곳 |
| 78 | `86d5d275a55509e22b41e67fe13aab487b1e0d9b` | `9a1e7dd5e5714db1512d1f69224ded70620db156` | 2026-12-02 19:11 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md`, `docs/research/OCR_CONFIDENCE_RETRY.md`, `experiments/registry.yaml` |
| 79 | `9a609ef66e15c12a6e298e39029d6cf4ea0ededc` | `f3713bd4d693a72e329865d2efd82d85e17d0a67` | 2026-12-03 08:57 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md`, `experiments/registry.yaml` |
| 80 | `0025829777a727e20634aa279e8d57cfb6db4c20` | `3638ecf67fc0d3800bd4496e0108bf327ff50773` | 2026-12-03 09:20 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_D.md` |
| 81 | `dd7ab7e1bafbc4658d12616887832b54a91c6162` | `5eeba417828cd596b3021ff2577f22d2c78b29ee` | 2026-12-03 09:23 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_E.md`, `docs/DOCOCR_V02_FREEZE.md`, `evaluation/freeze/dococr_v0.2.0rc1.json` |
| 82 | `02fd39211208124e008cf3bcb983b90f9229d927` | `baec3fd20f88dbb0d98f41333e48f9e18502e822` | 2026-12-03 09:26 | 커밋 메시지, 태그 v0.2.0-rc1 메시지, 태그 v0.2.0 메시지, 외 11곳 |
| 83 | `d290544df34bf86976b2e22f58620a08db1d499c` | `b549b9657028f7c0fd22359c984959dd7084e32a` | 2026-12-03 09:39 | `docs/CHECKPOINT_DOCOCR_V02_STAGE_E.md`, `docs/research/OCR_PERFORMANCE_COMPARISON.md` |
| 84 | `217d0e8745d497851a75168c38bfcd7272575617` | `ea04f076677d627d23a343c3fd8eb3242862245e` | 2026-12-03 10:39 |  |
| 85 | `d688d7f97d75bd04d3fc19ffaf952ad6a1354055` | `b8f90b7c3c521419c9d7658e97ac37936d653ec2` | 2026-12-03 10:44 | `CHANGELOG.md`, `docs/RELEASE_NOTES_DOCOCR_V0.2.0.md` |
| 86 | `0245795d83af52bc698da8564b201038ce59e251` | `10eeebb5cd024045f74051ef52d09ec38fb32441` | 2026-12-03 10:59 |  |
| 87 | `82c42f06792b8a5e95f749985052a510dac3d52e` | `03ccdc946287e489ad8a9788dfd8e17bb568d73f` | 2026-12-03 11:09 |  |

## 남은 점

- GitHub는 강제 push 뒤에도 옛 커밋을 해시 URL로 한동안 보여 줄 수 있다(캐시, 포크 포함). 완전히 지우려면 GitHub Support에 요청해야 한다.
- 재작성 전 저장소 전체는 주인 컴퓨터의 저장소 밖 로컬 폴더에 git bundle로 남겼다(공개하지 않음).
