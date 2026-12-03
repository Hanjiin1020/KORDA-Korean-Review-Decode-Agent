# KORDA: Korean Review Decode Agent

변형된 한국어 숙소 후기("에어비앤비체")를 원래 문장으로 복원하고, 후기가 호(좋음)인지 불호(나쁨)인지 판별하는 LLM 에이전트와 벤치마크.

- **벤치마크**: 5개 변형 유형 × 10문항 = 50문항 (직접 작성)
- **모델**: 오픈웨이트 LLM 6개 (Gemma 4, Qwen3, Mi:dm 2.0 × 작은/큰 모델), thinking 끔
- **방법**: M1 문자 정규화 도구 → M2 세로드립 판정 → M3 예시 5개
- **결과**: 6개 모델 평균 Score **0.328 → 0.648**. 세 방법을 하나씩 더할 때마다 **6개 모델 모두** 오른다 (3회 반복, 반복 간 표준편차 ≤ 0.005)

## 1. 과제

한국어 사용자는 숙소 후기를 쓸 때 호스트나 번역기가 알아보기 어렵게 글자를 일부러 바꿔 쓰기도 한다.
받침을 바꾸고, 모양이 비슷한 다른 문자를 섞고, 띄어쓰기를 옮기고, 줄 첫 글자에 메시지를 숨긴다.
한국어 화자는 쉽게 읽지만 LLM은 뜻을 지어내거나 칭찬을 불만으로 뒤집는다.

| 입력 (변형된 후기) | 정답 |
|---|---|
| `빵잉 넒꼬 쩡맒 깨끚햇써요. 따음엤또 꼮 따씨 옿꼬 씦엏요.` | 방이 넓고 정말 깨끗했어요. 다음에도 꼭 다시 오고 싶어요. (호) |
| `칢ㄸH ㄱr펴ㄴH ㅆㅓㅁHㅇlㄹ풐 ㅈrㅆㅓㅇ⫫. …` | 침대가 편해서 매일 푹 잤어요. … (호) |
| 비 오는 날에도 운치 있던 숙소예요<br>추억 많이 쌓고 갑니다<br>해변까지 걸어서 5분이라 편했어요<br>요리 도구도 잘 갖춰져 있었어요 | 줄 첫 글자 = **비추해요** (불호) |

처음 보는 표기 규칙을 문제 안의 단서만으로 찾아 되돌린다는 점에서, 낯선 언어의 규칙을 추론하는 LingBench++와 같은 구조의 문제다.
LingBench++가 낯선 "언어"를 다룬다면, 이 과제는 아는 언어의 낯선 "표기"를 다룬다.

- **입력**: 변형된 후기 하나 (문항마다 새 대화)
- **출력**: JSON `{"reasoning": …, "decoded": 복원문, "rating": 별점 1~5}`. 별점 4 이상을 호로 본다.
- vanilla 시스템 프롬프트: [`configs/prompts/vanilla_system.txt`](configs/prompts/vanilla_system.txt). 변형에 대한 힌트는 넣지 않는다.

## 2. 데이터셋

| 데이터 | 용도 | 문항 | 정답 | 설명 |
|---|---|---|---|---|
| **v3** | **최종 평가** | 50 | 복원문 + 호/불호 (호 20 : 불호 30) | [`data/v3/DATASET_v3.md`](data/v3/DATASET_v3.md) |
| v1 | 개발 (방법 선별) | 50 | 복원문 + 별점 1~5 | [`data/DATASET.md`](data/DATASET.md) |
| 세로드립 오탐 세트 | M2 오탐 확인 | 12 | (변형 없는 여러 줄 후기) | [`data/acro_fp.csv`](data/acro_fp.csv) |

v3의 5개 유형 (1~4유형은 같은 원문 10개를 서로 다른 방식으로 변형, 원문은 긍정 5 + 부정 5):

| 유형 | 변형 방식 | 예 |
|---|---|---|
| T1 받침·발음 | 겹받침·없는 받침 추가, 된소리화, 모음 변경 | 빵잉 넒꼬 쩡맒 깨끚햇써요 |
| T2 유사 문자 | 자모로 풀고 모양이 비슷한 문자로 치환 (ㅏ→r, ㅐ→H, ㅣ→i·l, ㅗ→⊥, ㅛ→⫫) | 침ㄷHㄱr 편ㅎH서 |
| T3 소리·띄어쓰기 | 소리 나는 대로 적고 띄어쓰기 위치를 옮김 | 호스트 가친저라 게맏찝또 |
| T4 복합 | T1 + T2 + T3 | 칢ㄸH ㄱr펴ㄴH |
| T5 세로드립 | 겉은 칭찬, 줄 첫 글자를 세로로 읽으면 불만 | (위 1절 예) |

칭찬 후기와 불만 후기는 같은 측면(침대·청결·위치·사진)을 반대 방향으로 다룬다. 단어만 보고는 호/불호를 맞힐 수 없다.

## 3. 모델

| 회사 | 작은 모델 (10B 미만) | 큰 모델 (10~20B) | 라이선스 |
|---|---|---|---|
| Google | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) | [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) | Apache-2.0 |
| Alibaba | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) | [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B) | Apache-2.0 |
| KT | [`K-intelligence/Midm-2.0-Mini-Instruct`](https://huggingface.co/K-intelligence/Midm-2.0-Mini-Instruct) | [`K-intelligence/Midm-2.0-Base-Instruct`](https://huggingface.co/K-intelligence/Midm-2.0-Base-Instruct) | MIT |

약칭: `gemma4-e4b`, `gemma4-12b`, `qwen3-8b`, `qwen3-14b`, `midm2-mini`, `midm2-base`.

- 해외 모델 2개 계열은 외국인 이용자가 실제로 쓰는 모델이다. 한국 모델(Mi:dm)은 한국어를 많이 학습한 모델도 실패하는지 보려고 넣었다.
- thinking은 모든 모델에서 끈다 (Mi:dm 2.0에는 thinking이 없어 조건을 맞춤). 디코딩은 greedy, 최대 1,024 토큰이다.
- **6개 모델은 글자 단위로 같은 입력을 받는다.**
  - Mi:dm 공식 템플릿이 자동으로 붙이는 기본 시스템 프롬프트와 날짜를 뺀 템플릿을 쓴다 ([`configs/chat_templates/`](configs/chat_templates/)).
  - [`scripts/check_input_parity.py`](scripts/check_input_parity.py)가 모든 조건·문항에서 모델 간 입력이 같은지 확인한다.

## 4. 방법

| 방법 | 하는 일 | 주로 고치는 유형 | 코드 |
|---|---|---|---|
| **M1 문자 정규화 도구** | 유사 문자를 한글 자모로 바꾸고 자모를 음절로 다시 조합한다. 공백을 뺀 문장과 줄 첫 글자도 함께 보여 준다 | T2, T4 | [`src/hangul_tools.py`](src/hangul_tools.py) |
| **M2 세로드립 판정** | 3줄 이상 후기의 줄 첫 글자를 따로 보여 주고 의미 있는 문구인지 묻는다. 의미가 있고 그 문구의 별점이 본 답과 2점 이상 다르면 숨은 메시지로 답을 바꾼다 | T5 | [`src/pipeline.py`](src/pipeline.py) |
| **M3 예시 5개** | 유형별 풀이 예시를 도구 출력과 같은 형식으로 보여 준다 | T1, T3, T5 | [`knowledge/fewshot_v3.json`](knowledge/fewshot_v3.json) |
| M4 VLM 판독 (추가 실험) | Qwen3-VL-8B가 후기 이미지를 보고 받아 적은 판독을 붙인다 | T1 | [`src/vlm_reader.py`](src/vlm_reader.py) |

- **모든 방법 조건에 공통으로 넣은 것**:
  - 출력 형식 지시: 원문의 단어·어미를 그대로 두고 한국어로만 쓰게 한다.
  - 루프 재시도: 잘리거나 파싱에 실패한 출력만 `repetition_penalty` 1.15로 한 번 다시 생성한다.
- **M1 유사 문자 표는 규칙으로 만든다.**
  - 표의 출처는 Unicode TR39 confusables, NFKC, 획 모양 규칙, 가나 발음이다.
  - 표에 없는 문자는 미리 계산한 글자 모양 유사도로 추정한다 ([`knowledge/ext/glyph_fallback.tsv`](knowledge/ext/glyph_fallback.tsv), [`scripts/build_glyph_table.py`](scripts/build_glyph_table.py)). 추정이 쓰이는 조건은 글의 절반 이상이 한글이고 유사도가 0.8 이상일 때다.
  - 예시에는 벤치마크 문장과 벤치마크 유사 문자를 쓰지 않는다.
- 방법은 v1에서 16개 후보 조건을 비교해 골랐다. 자기 검토, 샘플 선택, 후보 합의, 문법서는 효과가 잡음 수준이었다 ([`analysis/development_v1.md`](analysis/development_v1.md)).
- 모든 조건의 프롬프트 전문: [`analysis/v3_prompts.md`](analysis/v3_prompts.md) (코드에서 자동 생성)

## 5. 평가 지표

$$\text{Score} = 0.4\,x + 0.4\,C + 0.2\,Rt$$

| 요소 | 정의 |
|---|---|
| x (의미) | 정답 y와 복원문 ŷ의 양방향 NLI 함의 확률 평균 (`Huffon/klue-roberta-base-nli`) |
| C (글자) | 1 − min(1, 편집 거리(ŷ, y) / \|y\|), 공백 제거 후 |
| Rt (호/불호) | 호/불호가 맞으면 1, 틀리면 0 (v1은 별점 차이 1 − \|ŝ − s\| / 4) |

- JSON 파싱에 실패하면 세 요소 모두 0점이다.
- "항상 불호"만 답해도 Rt가 0.60이므로 균형 정확도(BA)와 MCC를 함께 보고한다.
- 구현: [`data/v3/score_v3.py`](data/v3/score_v3.py) (v3), [`src/metrics.py`](src/metrics.py) (v1, NLI 점수)

## 6. 결과 (v3)

6개 모델 평균, 3회 반복 평균 ± 표준편차. 자세한 내용: [`analysis/v3_results.md`](analysis/v3_results.md)

| 조건 | 구성 | x | C | BA | **Score** | 오른 모델 |
|---|---|---|---|---|---|---|
| C0 | vanilla | 0.210 | 0.294 | 0.642 | **0.328 ± 0.001** | |
| C1sg | + M1 도구 | 0.311 | 0.486 | 0.693 | **0.453 ± 0.004** | 6/6 |
| C2sg | + M2 세로드립 판정 | 0.470 | 0.656 | 0.834 | **0.619 ± 0.002** | 6/6 |
| C3s | + M3 예시 (최종) | 0.522 | 0.675 | 0.824 | **0.648 ± 0.005** | 6/6 |

| 유형 | T1 받침 | T2 유사 문자 | T3 소리·띄어쓰기 | T4 복합 | T5 세로드립 |
|---|---|---|---|---|---|
| C0 | 0.273 | 0.687 | 0.528 | 0.149 | 0.000 |
| C3s | 0.375 | 0.999 | 0.656 | 0.268 | 0.943 |

- **세로드립:** vanilla는 세로드립 후기를 6개 모델 모두 100% 칭찬(호)으로 판정한다. 최종 구성에서는 1.7%다.
- **긍정 후기 오판:** vanilla는 긍정 변형 후기의 29%를 불호로 본다. "변형된 글이면 불만"이라는 지름길이다.
- **방법별 기여 (Shapley, 더하는 순서 6가지의 평균):**

  | 방법 | 기여 |
  |---|---|
  | M1 도구 | +0.113 |
  | M2 세로드립 판정 | +0.114 |
  | M3 예시 | +0.055 |

- **상호작용:** 도구와 예시는 서로를 키운다(+0.095). 예시가 도구 출력의 줄 첫 글자를 읽는 법을 보여 주기 때문이다.
- **VLM 판독(M4):**
  - 받침(T1)은 도구보다 잘 읽지만, 다른 유형에서는 문장을 지어낸다.
  - 최종 구성에 더하면 Score는 0.648 → 0.630으로 내려가고, 호/불호 BA는 0.824 → 0.853으로 오른다 ([`analysis/v3_vlm_results.md`](analysis/v3_vlm_results.md)).
- **세로드립 오탐:** 일반 여러 줄 후기 72건(12개 × 6개 모델) 중 C2sg 2건, C3s 4건이다.

v1(개발용 데이터)에서도 같은 순서로 0.306 → 0.423 → 0.577 → 0.622다 ([`analysis/development_v1.md`](analysis/development_v1.md)).

## 7. 실행

검증한 환경: Python 3.10, vLLM 0.24.0, NVIDIA RTX A6000 (모델 하나에 GPU 한 장).

```bash
pip install -r requirements.txt
bash scripts/download_models.sh                 # 6개 모델 (Hugging Face, 토큰 불필요)

# v3 전체: 6개 모델 × 3회 × 조건 9개 + 세로드립 오탐 세트 + 채점 (GPU 한 장, 순서대로)
SMOKE=1 bash scripts/v3/run_v3.sh                 # 동작 확인 (문항 2개)
bash scripts/v3/run_v3.sh

# 모델 하나, 조건 일부
python scripts/v3/run_pipeline_v3.py --model qwen3-8b --conditions C0,C1sg,C2sg,C3s --run 1
python data/v3/score_v3.py results/v3/cumulative/run1/C3s

# 집계
SCORES=scores_v3.jsonl python3 scripts/analysis/repeat_summary.py results/v3/cumulative C0 C1sg C2sg C3s
SCORES=scores_v3.jsonl python3 scripts/analysis/order_analysis.py results/v3/cumulative C0sg
python3 scripts/analysis/v3_binary_summary.py results/v3/cumulative C0 C1sg C2sg C3s

# 입력 동일성 확인 (토크나이저만 사용)
python scripts/check_input_parity.py --data data/v3/dataset_v3.csv --fewshot knowledge/fewshot_v3.json
```

- GPU가 여러 장이면 [`scripts/run_cumulative.sh`](scripts/run_cumulative.sh)로 모델마다 GPU 한 장씩 나눠 돌린다 (사용법은 파일 머리말).
- VLM 실험(M4)은 [`scripts/v3/run_vlm_v3.sh`](scripts/v3/run_vlm_v3.sh)로 판독을 만든 뒤 `m4`~`m1234` 조건을 돌린다 ([`analysis/v3_vlm_results.md`](analysis/v3_vlm_results.md) 재현 절).
- 조건 이름: `s` = 출력 형식 지시, `g` = 루프 재시도, `m13` = M1 + M3 같은 조합. 정의는 [`src/pipeline.py`](src/pipeline.py)의 `CONDITIONS`.

## 8. 저장소 구성

```
data/
  v3/                  최종 평가 데이터 (dataset_v3.csv), 설명, 생성 스크립트, 채점 (score_v3.py)
  dataset.csv          v1 개발 데이터 (설명: DATASET.md)
  acro_fp.csv          세로드립 오탐 확인 세트 (12문항)
src/
  pipeline.py          조건 정의와 실행 (M1~M4 조합, 루프 재시도, 세로드립 판정)
  hangul_tools.py      M1 문자 정규화 도구
  vlm_reader.py        M4 VLM 판독 (이미지 렌더링 + Qwen3-VL)
  metrics.py           v1 채점, NLI 점수
  infer.py, parse.py, reparse.py   vanilla 추론, 출력 파싱
  agent.py             세로드립 판정 프롬프트, 개발 단계 방법 조건
  hangul_tools_v1.py, experiment_methods.py, method_prompts.py, decode_tools.py,
  evaluate_method_screening.py     개발 단계 방법 선별 (v1)
configs/               모델·디코딩 (models.yaml), 지표 가중치, vanilla 시스템 프롬프트, Mi:dm 템플릿
knowledge/
  fewshot_v3.json      M3 예시 (v3). fewshot.json은 v1용
  ext/                 Unicode TR39 confusables, 글자 모양 유사도 표
  rulebook*.md, decoding_grammar.txt, *_v1.*   개발 단계에서 비교한 규칙서·문법서 (최종 구성에서 제외)
scripts/
  v3/                  v3 실행 래퍼, VLM 판독, 프롬프트 문서 생성
  analysis/            반복 집계, 순서 분석(Shapley), 호/불호 지표, 세로드립 판정 분석
  run_cumulative.sh    GPU 여러 장 실행. run_models.sh 등은 개발 단계 실행
results/
  v3/cumulative/run{1,2,3}/<조건>/<모델>/      v3 결과 (outputs.jsonl, scores_v3.jsonl, meta.json)
  v3/acro_fp/, v3/vlm_tool/, v3/tool_*/       오탐 세트, VLM 판독, 도구 비교
  cumulative/, acro_fp/, vlm_tool/            v1 누적 평가
  vanilla/, methods/, method_screening_v1/    v1 첫 vanilla 실행, 방법 선별
LICENSE, LICENSE-DATA   코드 MIT, 데이터 CC BY 4.0
analysis/
  v3_results.md        v3 결과
  v3_vlm_results.md    VLM 추가 실험과 4개 방법 순서 분석
  v3_prompts.md        모든 조건의 프롬프트 전문
  development_v1.md    v1 개발 단계: 방법 선별과 설계 근거
  dataset_audit.py     데이터셋 규칙 점검
```

모든 결과 폴더에는 원응답(`outputs.jsonl`, 렌더링된 프롬프트 포함)과 실행 설정(`meta.json`)이 함께 있다.

## 9. 한계

- **문항 수와 반복:** 50문항, 3회 반복이다. 반복은 실행 간 비결정성만 재고, 문항 표본 오차는 반영하지 않는다.
- **테스트를 보며 설계한 부분:**
  - 방법 설계는 v1 결과를 보며 정했다.
  - M1의 tack 기호 규칙(⊤ ⊢ ⊣ ⫪ ⫫)은 v3 결과를 본 뒤 넣었다. 규칙 없이 글자 모양 추정만 써도 0.645로 최종(0.648)과 거의 같다.
- **남은 약점:** 받침(T1)과 복합(T4)은 최종 구성에서도 0.3 안팎이다.
- **예시의 부작용:** 예시(M3)를 넣으면 긍정 후기를 불호로 보는 비율이 21%에서 29%로 오른다.
- **사람 기준 미확인:** 사람이 이 문항(특히 ⊥, ⫫)을 얼마나 읽는지는 재지 않았다.

## 라이선스

- 코드 (`src/`, `scripts/`, `configs/`, `*.py`): [MIT](LICENSE)
- 데이터·결과·문서 (`data/`, `knowledge/`, `results/`, `analysis/`): [CC BY 4.0](LICENSE-DATA). 출처를 밝히면 자유롭게 쓰고 고칠 수 있다.
- `knowledge/ext/confusables.txt`는 Unicode, Inc.의 자료로 [Unicode License](https://www.unicode.org/terms_of_use.html)를 따른다.

## 참고문헌

- Lian, D.-C. et al. (2025). *LingBench++: A Linguistically-Informed Benchmark and Reasoning Framework for Multi-Step and Cross-Cultural Inference with LLMs.* [arXiv:2507.16809](https://arxiv.org/abs/2507.16809).
- Unicode Technical Standard #39, *Unicode Security Mechanisms* (confusables). https://www.unicode.org/reports/tr39/
