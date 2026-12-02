# KORDA: Korean Review Decode Agent

> 변형된 한국어 숙소 후기("에어비앤비체")를 읽는 LLM 에이전트 · NLP 기말 과제
> 최종 갱신: 2026-12-02 · 현재 단계: **7단계 (최종 분석·발표 준비)**. 실험(2~6단계)은 끝났고, 데이터셋 점검(1단계)과 일반화 검사가 남았다 (0절).

> **최종 발표 결과는 v3 데이터셋 기준이다 → [`analysis/v3_results.md`](analysis/v3_results.md)** (6개 모델 평균 0.328 → 0.648, 단계마다 6/6 모델 상승). 아래 0절의 수치는 v1 데이터셋 결과다.

## 0. 처음 읽는 사람에게

### 지금까지의 결과

6개 모델 평균 Score (0.4x + 0.4C + 0.2Rt), 3회 반복 평균 ± 표준편차:

| 조건 | 구성 | Score |
|---|---|---|
| C0 | vanilla | 0.298 ± 0.001 |
| C1sg | + M1 문자 정규화 도구 | 0.425 ± 0.004 |
| C2sg | + M2 세로드립 판정 | 0.571 ± 0.002 |
| **C3s** | **+ M3 예시 5개 (최종 구성)** | **0.618 ± 0.003** |
| C3tvs | C3s + VLM 판독 (선택 확장) | 0.640 ± 0.004 |

- 최종 구성은 C3s다. vanilla보다 6개 모델 모두 올랐다.
- 방법을 더하는 순서와 상관없는 기여(Shapley)는 M1 +0.108, M2 +0.103, M3 +0.063이고, 출력 형식 지시 + 루프 재시도가 +0.046이다.
- 방법과 조건의 정의는 7절에 있다.

### 읽는 순서

1. 이 README의 0절과 7절
2. [`analysis/INSIGHTS.md`](analysis/INSIGHTS.md): 실험에서 얻은 통찰 11가지 (가장 먼저 읽을 문서)
3. [`analysis/final_repeated.md`](analysis/final_repeated.md): 최종 구성을 정한 과정과 3회 반복 결과
4. [`analysis/order_study.md`](analysis/order_study.md): 방법 순서 실험과 방법별 기여(Shapley)
5. 필요할 때 보는 문서:
   - [`method_selection.md`](analysis/method_selection.md): 방법 16개 조건 비교, 최종 3개를 고른 근거
   - [`stylefix_run1.md`](analysis/stylefix_run1.md): 출력 형식 결함 수정
   - [`vlm_tool.md`](analysis/vlm_tool.md): VLM 판독 실험
   - [`cumulative_run1.md`](analysis/cumulative_run1.md): 누적 평가 1회차와 세로드립 판정 규칙 비교

[`analysis/METHODS_BOARD.md`](analysis/METHODS_BOARD.md)는 실험 중에 두 작업 세션이 주고받은 작업 기록이다. 읽지 않아도 된다.

### 남은 일

**팀원 B (데이터·방법론)**

| # | 할 일 | 하는 방법 | 결과물 | 왜 필요한가 |
|---|---|---|---|---|
| 1 | 정답 별점 검토 | [`data/DATASET.md`](data/DATASET.md) 4절의 초안을 보지 않고 20개(원문 S01~S10, T5-01~T5-10)에 별점을 따로 매긴다. 초안과의 가중 κ를 내고, 다른 곳은 합의한다 | `analysis/dataset_audit.md`, 바꾸면 `data/dataset.csv` PR | 정답 별점은 한 사람이 매긴 초안이다. 별점이 바뀌면 A가 점수만 다시 계산한다(재생성 불필요) |
| 2 | 데이터셋 점검 | 각 문항이 자기 유형 규칙대로 변형됐는지 확인하고, 한국어 화자 몇 명에게 일부 문항을 풀게 해 "한국인은 읽는다"는 전제를 확인한다 (7절 1단계) | `analysis/dataset_audit.md` | 과제 배점 "평가데이터 직접 작성(5점)"의 근거 |
| 3 | 일반화 검사 문항 | M1 유사 문자 표에 **없는** 문자로 T2·T4 방식 문항을 10개 안팎 만든다. 원문은 50문항과 겹치지 않게 한다 | `data/generalization.csv` (`dataset.csv`와 같은 열) | 표와 예시를 만든 사람이 테스트를 이미 봤다(누설 위험). 표에 없는 글자에서도 효과가 있어야 일반화를 주장할 수 있다 |
| 4 | (선택) 세로드립 오탐 세트 늘리기 | 세로드립이 아닌 평범한 여러 줄 후기를 [`data/acro_fp.csv`](data/acro_fp.csv)에 더한다 | `data/acro_fp.csv` | 오탐률(현재 2/72)의 근거가 12문항뿐이다 |
| 5 | 발표 준비 | Related Work 논문 2~3편 찾기, 데이터 출처·제작 방식 설명, 맡을 슬라이드 정하기 | 슬라이드 | 슬라이드 초안에 빈칸으로 남아 있다 |

3번에서 어떤 문자가 표에 있는지는 이렇게 확인한다 (데이터셋에 쓴 7자 r, H, i, l, º, ㉦, ょ는 모두 표에 있다):

```bash
python3 -c "import sys; sys.path.insert(0, 'src'); import hangul_tools as h; print(h.TABLE.get('ʀ'))"   # None이면 표에 없음
```

**팀원 A (평가)**

- B의 일반화 문항이 오면 C0·C3s를 3회 실행하고 채점한다.
- 정답 별점이 바뀌면 모든 조건을 다시 채점한다 (`python src/metrics.py <결과 폴더>`).
- 슬라이드 결과 부분과 README 결과 정리

## 1. 주제

한국인은 숙소 후기를 쓸 때 호스트나 번역기가 못 알아보게 글자를 일부러 바꿔 쓰기도 한다(이른바 "에어비앤비체"). 받침을 바꾸고, 다른 문자를 섞고, 띄어쓰기를 옮기고, 줄 첫 글자에 메시지를 숨긴다. 한국인은 쉽게 읽지만, 외국인은 이 글을 이해하지 못한다. LLM에 넣어도 마찬가지다. 오픈웨이트 LLM에 이런 문장을 넣으면 뜻을 지어내거나(환각) 엉뚱하게 풀이한다.

이 상황은 **LingBench++**에서 일반 LLM이 처음 보는 문자나 규칙을 어려워하는 상황과 같은 구조다. 문제 안의 단서만으로 숨은 변형 규칙을 찾아 되돌려야 한다.

이 프로젝트에서 하는 일:

1. **벤치마크 데이터셋 구축**: 변형 방식을 5개 유형으로 나눈 한국어 후기 50문항을 직접 작성했다.
2. **LLM 에이전트화**: 그냥 물어보는 vanilla LLM이 풀지 못하는 문장을 풀 수 있도록, 해독 지식·도구를 붙인 에이전트를 만들고 성능 향상을 측정한다.

## 2. 과제 요구사항 (기말과제 발표, 10%)

| 항목 | 배점 | 대응하는 단계 (7절) |
|---|---|---|
| GitHub 공개 | 필수 | 이 저장소 |
| 슬라이드 10장 | 필수 | 7단계 |
| 평가데이터 50개 직접 작성 | 5 | 작성 완료 + 1단계 (데이터셋 점검) |
| 결과 분석 | 2 | 3단계 (vanilla 평가), 4단계 (실패 분석) |
| 분석에서 Action Item 도출, 실행하여 개선 | 3 | 4단계 (Action Item 도출) → 5단계 (방법론 구현) → 6단계 (단계별 평가) |

## 3. 데이터셋

5개 유형 × 10문항 = 50문항. 자세한 내용은 [`data/DATASET.md`](data/DATASET.md).

| 유형 | 변형 방식 | 예 (정답: 아주 불편했어서 다시는 가고 싶지가 않았어요) |
|---|---|---|
| 1 | 받침·발음 변형 | 앆쥬 붉펺햇써 닦씨눈 갉꼬 씹찌갉 않앗써요 |
| 2 | 한글·다른 문자 혼합 | ㅇr쥬 불펺ㅎH서 ㄷr㉦ㅣ는 ㄱrㄱº 싶ㅈiㄱr 않앗어ょ |
| 3 | 음절 경계 바꾸기 | 아쥽울펴내서 다씨능가 고십찌가 아나써요 |
| 4 | 1 + 2 + 3 결합 | ㅇr쥽울펺ㅎHㅅㅓ ㄷr㉦ㅣ능ㄱr ㄱº씹ㅉㅣㄱr ㅇrㄴrㅆㅓょ |
| 5 | 세로드립 | 칭찬 후기의 각 줄 첫 글자 → "비추해요" |

- 입력: [`data/dataset.csv`](data/dataset.csv)의 `obfuscated_text` 열 (문항마다 새 컨텍스트)
- 정답: 같은 CSV의 `gold_answer`(복호화 정답), `gold_rating`(별점 1~5, 초안)

## 4. 평가 대상 모델

3개 라인(해외 2 + 한국 1) × 2개 크기 = 6개 모델. 모두 Hugging Face에 공개돼 있고 별도 승인 없이 내려받을 수 있다.

| 회사 | 라인 | Small pool (10B 미만) | Big pool (10B~20B) | 라이선스 |
|---|---|---|---|---|
| Google | Gemma 4 (2026) | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (총 8.0B, 유효 4B) | [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) (12.0B) | Apache-2.0 |
| Alibaba | Qwen3 (2025) | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) (8.2B) | [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B) (14.8B) | Apache-2.0 |
| KT | Mi:dm 2.0 (2025) | [`K-intelligence/Midm-2.0-Mini-Instruct`](https://huggingface.co/K-intelligence/Midm-2.0-Mini-Instruct) (2.3B) | [`K-intelligence/Midm-2.0-Base-Instruct`](https://huggingface.co/K-intelligence/Midm-2.0-Base-Instruct) (11.5B) | MIT |

약칭 (코드·결과 폴더에서 사용): `gemma4-e4b`, `gemma4-12b`, `qwen3-8b`, `qwen3-14b`, `midm2-mini`, `midm2-base`

이렇게 고른 이유:

- **해외 모델 2개 라인**: 외국인이 실제로 쓰는 모델이 해외 모델이므로 "외국인이 LLM에 넣어도 못 읽는다"는 문제 상황에 맞다. 세 라인 모두 tool calling을 지원한다.
- **한국 모델 1개 라인**: 한국어를 많이 학습한 모델도 실패하는지 본다. 한국 모델도 실패하면, 문제는 한국어 지식 부족이 아니라 숨은 규칙을 찾는 추론 능력에 있다는 뜻이다. LingBench++에서 언어 자원량(지식)과 추론을 나눠 본 것과 같은 구조다.
- 한국 회사 중에서는 Mi:dm 2.0만 한 라인 안에 두 크기 조건을 깔끔하게 맞췄다. thinking을 지원하는 한국 모델(LG EXAONE 4.0, HyperCLOVA X SEED Think 등)은 한 라인에 10B 미만과 10~20B를 함께 갖추지 못했다.
- Qwen 최신 라인(Qwen3.5)에는 10~20B 모델이 없어서 Qwen3를 쓴다.

정한 사항:

- **thinking 모드는 모든 모델에서 끈다.** Mi:dm 2.0에는 thinking이 없어서 조건을 맞추기 위해서다. 에이전트에 thinking은 필수가 아니다. 추론 과정은 출력의 `reasoning`으로 받고, 에이전트 구조(도구 호출, 후보 종합)는 thinking 없이도 만들 수 있다.
- **크기 비교는 라인 안에서만 한다.** Small pool 안에서도 Mi:dm Mini(2.3B)는 다른 두 모델보다 훨씬 작다.

## 5. 입출력 형식

| 구분 | 내용 |
|---|---|
| System prompt | 후기를 해석해 달라는 영어 지시문 (모든 문항·모델에 같음) |
| Input (user) | 변형된 한국어 후기 (`obfuscated_text`). 다른 내용은 붙이지 않는다 |
| Output | `reasoning`(해석 과정), `decoded`(복호화한 한국어 문장 ŷ), `rating`(별점 ŝ, 정수 1~5)을 담은 JSON |

System prompt 초안 (vanilla):

```text
You will be given a Korean review of an accommodation, written by a guest.
Interpret the review and answer with a JSON object with exactly these keys:
{
  "reasoning": "how you interpreted the review, step by step",
  "decoded": "what the reviewer means, written as plain, standard Korean",
  "rating": the star rating the reviewer would give, an integer from 1 to 5
}
Output only the JSON object.
```

- `reasoning`을 맨 앞에 둔다. thinking 모드를 끄기 때문에, 해석 과정을 먼저 쓰고 답을 내게 하려는 것이다.
- vanilla 지시문에는 "글자가 변형돼 있다", "세로로 읽어라" 같은 힌트를 넣지 않는다. 이런 힌트는 에이전트 조건에서 더하는 개입으로 따로 기록한다.
- 방법 조건(C1 이후)에서는 system prompt 끝에 출력 형식 지시 한 줄을 덧붙인다: 원문의 단어·어순·어미·높임 수준을 그대로 두고, `decoded`는 한국어로만 쓴다 (`src/pipeline.py`의 `STYLE_NOTE`). 이 지시가 없으면 모델이 "~습니다"체로 바꿔 쓰거나 영어 번역을 붙여 글자 점수 C가 깎였다.

## 6. 평가 지표

중간 발표에서 정한 식.

$$\text{Score} = \alpha\,x + \beta\,C + \gamma\,Rt$$

| 요소 | 식 | 측정 대상 |
|---|---|---|
| x (의미 유사도) | [P_entail(y → ŷ) + P_entail(ŷ → y)] / 2 | 양방향 NLI 함의 확률 평균. 뜻이 같은가 |
| C (글자 일치도) | 1 − min(1, ED(ŷ, y) / \|y\|), 공백 제거 | 복원문이 원문과 글자로 얼마나 같은가 |
| Rt (별점 일치도) | 1 − \|ŝ − s\| / 4, 별점은 정수 1~5 | 감성(별점)을 맞혔는가 |

y: 정답(`gold_answer`), ŷ: 출력의 `decoded`, s: 정답 별점(`gold_rating`), ŝ: 출력의 `rating`

정답 별점이 1~3점에 몰려 있어서 "항상 1점"이라고만 답해도 Rt 평균이 0.795가 나온다. γ는 작게 두는 편이 낫다.

- 가중치: α, β, γ = 0.4, 0.4, 0.2 ([`configs/metrics.yaml`](configs/metrics.yaml))
- x의 NLI 모델: `Huffon/klue-roberta-base-nli` (KLUE NLI로 학습한 한국어 RoBERTa)
- JSON 파싱에 실패한 출력은 x, C, Rt 모두 0점이다. 반복 출력이 NLI에서 높은 점수를 받는 문제를 막기 위해서다.
- 구현: [`src/metrics.py`](src/metrics.py). `python src/metrics.py <결과 폴더>`로 `scores.jsonl`, `summary.csv`, `summary_by_type.csv`를 만든다 (NLI 모델 때문에 GPU에서 실행).


## 7. 진행 단계와 역할 분담

팀원 A는 **평가** (추론 코드, 지표, 실행, 결과 정리), 팀원 B는 **데이터·방법론** (데이터셋 점검, 방법론 조사·구현)을 맡는다. 분석과 발표는 함께 한다.

| 단계 | 할 일 | 담당 | 산출물 | 상태 |
|---|---|---|---|---|
| 0 | 준비: 데이터 정리, 저장소, 모델·입출력·지표 결정 | 공동 | 이 README, `data/` | 완료 |
| 1 | 데이터셋 적정성 점검 | B | `analysis/dataset_audit.md` | **진행 전** (0절 남은 일 1·2) |
| 2 | 평가 도구: 추론 코드, 출력 파싱, 지표 | A | `src/infer.py`, `src/parse.py`, `src/metrics.py` | 완료 |
| 3 | Vanilla 평가: 6개 모델 × 50문항 | A | `results/vanilla/`, `results/cumulative/run*/C0/` | 완료 |
| 4 | 실패 분석 → Action Item 도출 | 공동 | `analysis/method_selection.md`, `analysis/INSIGHTS.md` | 완료 |
| 5 | 방법론: 16개 조건 비교 → 최종 3개 | A (B 검토) | `src/hangul_tools.py`, `src/pipeline.py`, `knowledge/` | 완료 |
| 6 | 방법론 단계별 평가: 3회 반복, 순서 실험 | A | `results/cumulative/`, `analysis/final_repeated.md`, `analysis/order_study.md` | 완료 |
| 7 | 최종 분석, 슬라이드, 저장소 정리 | 공동 | 슬라이드, 이 README | 진행 중 |

### 최종 방법 (5단계 결과)

| 방법 | 내용 | 코드·자료 | 주로 고치는 유형 |
|---|---|---|---|
| M1 문자 정규화 도구 | 유사 문자를 한글 자모로 바꾸고(표 476자: Unicode TR39 · NFKC · 모양 규칙 · 가나 발음), 자모를 음절로 다시 조합한다. 공백을 뺀 문장과 줄 첫 글자도 함께 보여 준다 | `src/hangul_tools.py`, `knowledge/ext/confusables.txt` | T2 유사 문자, T4 |
| M2 세로드립 판정 | 3줄 이상인 후기는 줄 첫 글자를 따로 보여 주고 "의미 있는 문구인가"를 묻는다. 그 문구만 보고 별점을 매긴 뒤, 의미가 있고 본 답과 별점이 2점 이상 다르면 숨은 메시지로 답을 바꾼다 | `src/pipeline.py` | T5 |
| M3 예시 5개 | 유형별 풀이 예시를 도구 출력과 같은 형식으로 보여 준다. 벤치마크 문장과 벤치마크에 쓴 유사 문자는 쓰지 않았다 | `knowledge/fewshot.json` | T1, T3, T5 |

- **모든 방법 조건에 공통으로 넣은 것**:
  - 출력 형식 지시: 원문의 단어·어미를 그대로 두고 한국어로만 쓰게 한다
  - 루프 재시도: 잘리거나 파싱에 실패한 출력만 `repetition_penalty` 1.15로 다시 생성한다
- **선택 확장**: VLM(Qwen3-VL-8B)이 후기 이미지를 읽고, 그 판독문을 도구 출력에 더한다 (`src/vlm_reader.py`).
- **효과가 없어 뺀 방법**: 규칙서(문법서), 자기 검토(verify·refine), 샘플 여러 개 중 고르기(sc3·multi3), 별점 다시 매기기. 근거는 `analysis/method_selection.md`.
- **처음 계획(M1 지식, M2 도구, M3 후보 종합)과 달라진 이유**:
  - 규칙서와 후보 종합은 효과가 잡음 수준이었다.
  - 세로드립은 따로 판정하는 단계가 있어야 풀렸다.

### 평가 조건 (6단계)

| 조건 | 구성 |
|---|---|
| C0 | vanilla (5절의 지시문 그대로) |
| C1sg | + M1 |
| C2sg | + M1 + M2 |
| C3s | + M1 + M2 + M3 (최종) |
| C3tvs | C3s + VLM 판독 |

- 조건 이름 끝 글자: `s` = 출력 형식 지시, `g` = 루프 재시도(예시가 있는 C3에는 원래 들어 있다), `tv` = 표 + VLM.
- 모든 조건의 정의는 `src/pipeline.py`의 `CONDITIONS`에 있다. 순서 실험에 쓴 조합(`C0sg`, `m2`, `m3`, `m13`, `m23`)은 `analysis/order_study.md`.
- 결과: `results/cumulative/run{1,2,3}/<조건>/<모델>/` (`outputs.jsonl` 원응답, `scores.jsonl` 문항별 점수, `meta.json` 실행 설정)

### 다시 실행하는 방법

GPU 노드에서, `requirements.txt`의 환경으로 실행한다.

```bash
# 모델 하나당 GPU 하나. RUN은 반복 번호. 세로드립 오탐 세트(data/acro_fp.csv)도 함께 돈다
GPUS="0 1" MODELS="qwen3-14b gemma4-12b" RUN=1 \
  CONDITIONS=C0,C1sg,C2sg,C3s FP_CONDITIONS=C2sg,C3s bash scripts/run_cumulative.sh

# 채점 (NLI 모델이 GPU를 쓴다)
python src/metrics.py results/cumulative/run1/C3s

# 3회 평균 ± 표준편차, 순서 실험, 세로드립 판정 규칙 비교
python3 scripts/analysis/repeat_summary.py results/cumulative C0 C1sg C2sg C3s C3tvs
python3 scripts/analysis/order_analysis.py results/cumulative C0sg
python3 scripts/analysis/analyze_acro.py results/cumulative/run1 results/acro_fp/cumulative/run1 C2sg C3s
```

VLM 판독 결과는 `results/vlm_tool/`에 저장돼 있다. 새 문항을 판독하려면 `src/vlm_reader.py`를 쓴다. 이미지 그리기(`--render-only`)는 한글 폰트가 있는 로그인 노드에서 하고, 판독은 GPU 노드에서 한다.

### 1단계. 데이터셋 적정성 점검 (B, 남은 일)

"50문항이 평가 데이터로 쓸 만한가"를 점검한다.

- **정답 별점 검토**: 초안(`data/DATASET.md` 4절)과 별개로 20개(원문 10 + 5유형 10)에 별점을 따로 매기고, 초안과의 일치도(가중 κ)를 낸다. 다른 곳은 합의해 확정한다.
- **변형 규칙 일관성**: 각 문항이 자기 유형의 규칙대로 변형됐는지, 다른 유형 규칙이 섞이지 않았는지 확인한다.
- **사람이 읽을 수 있는지**: 한국어 화자 몇 명에게 일부 문항을 풀게 해 정답률을 본다.
- **지표가 데이터에 맞는지**: Rt는 "항상 1점"만으로도 0.795가 나온다. 이런 한계를 정리한다.
- **문항 분석**: 결과가 이미 있다. 모든 모델이 맞히거나 모두 틀리는 문항, 유형별 난이도가 의도대로인지(T4가 가장 어려움: 최종 구성에서도 0.29) 보면 된다.

## 8. 협업 방법

### 저장소 받기

공개 저장소라 누구나 받을 수 있다. 수정한 내용을 올리려면(push) collaborator 초대를 수락해야 한다.

1. GitHub 계정에 SSH 키를 등록한다 (처음 한 번).

   ```bash
   ssh-keygen -t ed25519 -C "github"   # 키가 없을 때만
   cat ~/.ssh/id_ed25519.pub            # GitHub → Settings → SSH and GPG keys → New SSH key에 붙여넣기
   ```

   이미 다른 GitHub 계정에 등록된 키는 다시 등록할 수 없다 ("Key is already in use"). 그럴 때는 새 키를 만든다.

2. 저장소를 받는다.

   ```bash
   git clone git@github.com:Hanjiin1020/KORDA-Korean-Review-Decode-Agent.git
   ```

   **학교 클러스터에서 받을 때**: 22번 포트가 막혀 있고, 클러스터 기본 SSH 설정이 `cluster` 키만 쓴다. 443 포트와 GitHub에 등록한 키를 직접 지정한다.

   ```bash
   git clone -c core.sshCommand="ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes" \
     ssh://git@ssh.github.com:443/Hanjiin1020/KORDA-Korean-Review-Decode-Agent.git
   ```

### 작업 흐름

```bash
git pull                          # 작업 전에 항상 최신으로
git switch -c feat/<작업이름>      # 작업별 브랜치
# ... 수정 ...
git add <파일들>
git commit -m "Add C and Rt metrics"
git push -u origin feat/<작업이름> # GitHub에서 Pull Request를 만들어 main에 합친다
```

- `main`에 바로 올릴 때는 push 전에 `git pull --rebase`를 한다.
- 커밋 메시지는 영어로, 무엇을 바꿨는지 한 줄로 쓴다.

### 규칙

- **맡은 폴더 위주로 작업한다.** A: `src/`, `configs/`, `scripts/`, `results/` · B: `knowledge/`, `data/` (새 문항), `analysis/dataset_audit.md` · 공동: `analysis/`, `README.md`
- **`data/dataset.csv`는 Pull Request로만 바꾼다.** 정답이나 별점을 바꾸면 이전 결과와 비교할 수 없게 되므로, 바꾼 이유를 PR과 변경 기록(11절)에 남긴다.
- **올리지 않는 것**: 모델 가중치, Hugging Face 캐시, `.env`·토큰, 작업 로그. `.gitignore`에 들어 있다.
- **로컬 전용 자료**: 과제 공지 사진과 참고 논문 PDF(`docs/`)는 저장소에 없다. 필요하면 따로 주고받는다.
- 결정한 사항은 이 README에 반영하고, 변경 기록에 한 줄 남긴다.

## 9. 저장소 구성

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── dataset.csv                # 50문항 (입력 + 정답 + 메타데이터)
│   ├── DATASET.md                 # 데이터셋 설명
│   └── acro_fp.csv                # 세로드립이 아닌 일반 여러 줄 후기 12개 (세로드립 판정 오탐 확인용)
├── src/
│   ├── pipeline.py                # [최종] 누적 평가 C0~C3, 모든 조건 정의 (CONDITIONS)
│   ├── hangul_tools.py            # [최종] M1 문자 정규화 도구 (누설 통제 v2)
│   ├── vlm_reader.py              # [최종] VLM 판독 (선택 확장)
│   ├── metrics.py                 # [최종] 채점 Score = 0.4x + 0.4C + 0.2Rt
│   ├── infer.py, parse.py, reparse.py   # [최종] vanilla 추론, 출력 파싱
│   ├── agent.py                   # [실험용] 1·2라운드 방법 단독 조건 (results/methods/)
│   ├── hangul_tools_v1.py         # [실험용] 누설 통제 전 도구
│   └── experiment_methods.py, method_prompts.py, decode_tools.py, evaluate_method_screening.py
│                                  # [실험용] 방법 비교 2차 실험 (results/method_screening_v1/)
├── configs/                       # models.yaml (모델·디코딩), metrics.yaml, prompts/ (vanilla 지시문)
├── knowledge/
│   ├── fewshot.json               # [최종] M3 예시 5개 (v2)
│   ├── ext/confusables.txt        # [최종] Unicode TR39 원본 (M1 표 생성에 사용)
│   ├── rulebook.md                # 규칙서 (효과가 없어 최종 구성에서 제외)
│   └── *_v1.*, decoding_grammar.txt   # [실험용] 누설 통제 전 버전, 2차 실험용 문법서
├── scripts/
│   ├── run_cumulative.sh          # [최종] 누적 평가 실행
│   ├── run_models.sh, download_models.sh   # vanilla 실행, 모델 다운로드
│   ├── analysis/                  # 집계 스크립트 (3회 평균, 순서 실험, 세로드립 규칙 비교, 방법 비교)
│   └── run_methods.sh, run_method_screening.sh, ...   # [실험용]
├── results/
│   ├── cumulative/run{1,2,3}/<조건>/<모델>/   # [최종] 누적 평가
│   ├── acro_fp/                   # 세로드립 오탐 세트 결과
│   ├── vlm_tool/                  # VLM 판독 결과 (본 문항, 예시, 오탐 세트)
│   ├── vanilla/                   # 첫 vanilla 실행
│   ├── methods/                   # [실험용] 1·2라운드 방법 단독 조건
│   └── method_screening_v1/       # [실험용] 방법 비교 2차 실험
└── analysis/                      # 결과 해석 문서 (읽는 순서는 0절)
```

`logs/`(작업 로그)와 `docs/`(과제 공지, 참고 논문 PDF)는 저장소에 올리지 않는다. 결과를 다시 만드는 데 필요한 파일은 모두 위 폴더에 있다.

## 10. 진행 상황

| 날짜 | 단계 | 내용 |
|---|---|---|
| 2026-12-01 | 0 | 준비 완료: 데이터 정리, 저장소 공개, 모델 6개 확정, 입출력 형식·지표 식 결정, collaborator 추가 |
| 2026-12-01 | 2·3 | 평가 도구 완성, vanilla 6개 모델 평가 (Score 0.301) |
| 2026-12-01 | 4·5 | 방법 16개 조건 비교 → 최종 3개 선정 (M1 도구, M2 세로드립 판정, M3 예시) |
| 2026-12-02 | 5·6 | 누설 통제 버전으로 다시 만든 뒤 누적 평가. 출력 형식 결함과 반복 루프 수정, VLM 판독 실험 |
| 2026-12-02 | 6 | 최종 구성 3회 반복 (C3s 0.618 ± 0.003), 순서 실험(조합 8개 × 3회, Shapley) |

## 11. 변경 기록

| 날짜 | 내용 |
|---|---|
| 2026-12-01 | 데이터셋 통합 CSV(`data/dataset.csv`)와 설명 문서 작성 |
| 2026-12-01 | 저장소 구성 정리. 중간 과제 원본 파일(문항별 프롬프트, 정답표, 지표 초안 등) 삭제 (내용은 `dataset.csv`에 통합됨) |
| 2026-12-01 | 평가 지표를 중간 발표 식(αx + βC + γRt)으로 확정, 별점 1~5. 사용하지 않는 `meaning_units` 열 삭제 |
| 2026-12-01 | 정답 별점 초안 입력 (기준: `data/DATASET.md` 4절) |
| 2026-12-01 | 저장소 이름 KORDA로 결정, GitHub 공개. 모델 확정 (Gemma 4, Qwen3, Mi:dm 2.0 × small / big pool). 입출력 형식 결정 → CSV에서 `question`, `input_prompt` 열 삭제 (지시문은 system prompt로 이동) |
| 2026-12-01 | thinking 모드는 모든 모델에서 끄기로 확정. 진행 단계(0~7)와 역할 분담(A: 평가, B: 데이터·방법론), 협업 방법 추가 |
| 2026-12-01 | 지표 가중치 α, β, γ = 0.4, 0.4, 0.2, NLI 모델 `Huffon/klue-roberta-base-nli`로 확정. JSON 파싱 실패는 0점 |
| 2026-12-02 | 누설 통제: 유사 문자 표를 규칙으로 다시 만들고(TR39·NFKC·모양·가나), 예시에서 벤치마크 문장·문자를 뺌 (v1은 `*_v1`로 보관) |
| 2026-12-02 | 방법 조건에 출력 형식 지시와 루프 재시도 추가. vanilla 지시문은 그대로 |
| 2026-12-02 | `logs/`에만 있던 재현 필수 파일을 저장소로 옮김: `knowledge/ext/confusables.txt`, `data/acro_fp.csv`, `results/acro_fp/`, `scripts/analysis/`. README를 현재 상태로 갱신 |

## 참고문헌

- Lian, D.-C. et al. (2025). *LingBench++: A Linguistically-Informed Benchmark and Reasoning Framework for Multi-Step and Cross-Cultural Inference with LLMs.* [arXiv:2507.16809](https://arxiv.org/abs/2507.16809).
