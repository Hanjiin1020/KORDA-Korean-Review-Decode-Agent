# KORDA: Korean Review Decode Agent

> 변형된 한국어 숙소 후기("에어비앤비체")를 읽는 LLM 에이전트 · NLP 기말 과제
> 최종 갱신: 2026-12-01 · 상태: **데이터 정리 완료 · 모델과 입출력 형식 확정 · 방법론 미정**

## 1. 주제

한국인은 숙소 후기를 쓸 때 호스트나 번역기가 못 알아보게 글자를 일부러 바꿔 쓰기도 한다(이른바 "에어비앤비체"). 받침을 바꾸고, 다른 문자를 섞고, 띄어쓰기를 옮기고, 줄 첫 글자에 메시지를 숨긴다. 한국인은 쉽게 읽지만, 외국인은 이 글을 이해하지 못한다. LLM에 넣어도 마찬가지다. 오픈웨이트 LLM에 이런 문장을 넣으면 뜻을 지어내거나(환각) 엉뚱하게 풀이한다.

이 상황은 **LingBench++**에서 일반 LLM이 처음 보는 문자나 규칙을 어려워하는 상황과 같은 구조다. 문제 안의 단서만으로 숨은 변형 규칙을 찾아 되돌려야 한다.

이 프로젝트에서 하는 일:

1. **벤치마크 데이터셋 구축**: 변형 방식을 5개 유형으로 나눈 한국어 후기 50문항을 직접 작성했다.
2. **LLM 에이전트화**: 그냥 물어보는 vanilla LLM이 풀지 못하는 문장을 풀 수 있도록, 해독 지식·도구를 붙인 에이전트를 만들고 성능 향상을 측정한다.

## 2. 과제 요구사항 (기말과제 발표, 10%)

| 항목 | 배점 | 우리 계획 |
|---|---|---|
| GitHub 공개 | 필수 | 이 저장소 |
| 슬라이드 10장 | 필수 | |
| 평가데이터 50개 직접 작성 | 5 | 작성 완료 → [`data/DATASET.md`](data/DATASET.md) |
| 결과 분석 | 2 | 유형별·길이별·모델 크기별·회사별(해외 vs 한국) 분석 |
| 분석에서 Action Item 도출, 실행하여 개선 | 3 | vanilla 실패 원인 분석 → 원인별 지식·도구 추가 → 재평가 |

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

이렇게 고른 이유:

- **해외 모델 2개 라인**: 외국인이 실제로 쓰는 모델이 해외 모델이므로 "외국인이 LLM에 넣어도 못 읽는다"는 문제 상황에 맞다. 세 라인 모두 tool calling을 지원한다.
- **한국 모델 1개 라인**: 한국어를 많이 학습한 모델도 실패하는지 본다. 한국 모델도 실패하면, 문제는 한국어 지식 부족이 아니라 숨은 규칙을 찾는 추론 능력에 있다는 뜻이다. LingBench++에서 언어 자원량(지식)과 추론을 나눠 본 것과 같은 구조다.
- 한국 회사 중에서는 Mi:dm 2.0만 한 라인 안에 두 크기 조건을 깔끔하게 맞췄다. Kanana 1.5는 큰 모델이 MoE(활성 3B)이고, HyperCLOVA X SEED는 작은 모델이 실제 10.7B다. SKT A.X와 LG EXAONE은 10~20B 모델이 없다.
- Qwen 최신 라인(Qwen3.5)에는 10~20B 모델이 없어서 Qwen3를 쓴다.

주의할 점:

- **크기 비교는 라인 안에서만 한다.** Small pool 안에서도 Mi:dm Mini(2.3B)는 다른 두 모델보다 훨씬 작다.
- **thinking 모드는 모두 끈다.** Gemma 4와 Qwen3는 thinking 모드가 있고 Mi:dm 2.0은 없다. 조건을 맞추기 위해 끄고, 추론 과정은 출력의 `reasoning`으로 받는다.

## 5. 방법론 (미정)

비교할 조건 (안):

| 조건 | 내용 |
|---|---|
| Vanilla | 공통 system prompt + 변형문만 넣고 한 번에 답 |
| + 우리 방법 | 아래 후보 중 선택·조합 |

방법 후보:

- **문법서·스킬 제공** (LingBench++ Grammar Agent 방식): 한국어 표준 발음법(연음·경음화·비음화), 받침 규칙, 치환 문자표, 에어비앤비체 변형 규칙을 참고 자료로 제공 → `knowledge/`
- **규칙 도구 (tool calling)**: 자모 분해·조합, 비슷한 모양 문자 되돌리기(r→ㅏ, H→ㅐ, ㉦→ㅅ 등), 띄어쓰기 다시 나누기, 줄 첫 글자 추출
- **여러 후보 + 종합 (Mixture-of-Agents)**: 복원 후보를 여러 개 만들고 Aggregator가 종합

## 6. 입출력 형식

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

## 7. 평가 지표

중간 발표에서 정한 식. 가중치 α, β, γ는 아직 정하지 않았다.

$$\text{Score} = \alpha\,x + \beta\,C + \gamma\,Rt$$

| 요소 | 식 | 측정 대상 |
|---|---|---|
| x (의미 유사도) | [P_entail(y → ŷ) + P_entail(ŷ → y)] / 2 | 양방향 NLI 함의 확률 평균. 뜻이 같은가 |
| C (글자 일치도) | 1 − min(1, ED(ŷ, y) / \|y\|), 공백 제거 | 복원문이 원문과 글자로 얼마나 같은가 |
| Rt (별점 일치도) | 1 − \|ŝ − s\| / 4, 별점은 정수 1~5 | 감성(별점)을 맞혔는가 |

y: 정답(`gold_answer`), ŷ: 출력의 `decoded`, s: 정답 별점(`gold_rating`), ŝ: 출력의 `rating`

정답 별점이 1~3점에 몰려 있어서 "항상 1점"이라고만 답해도 Rt 평균이 0.795가 나온다. γ는 작게 두는 편이 낫다.

## 8. 저장소 구성

```
.
├── README.md                  # 프로젝트 개요 (이 문서, 계속 갱신)
├── data/
│   ├── dataset.csv            # 50문항 통합 데이터 (입력 + 정답 + 메타데이터)
│   └── DATASET.md             # 데이터셋 설명
├── src/                       # 코드: 모델 로딩, 추론, 에이전트, 도구, 지표
├── configs/                   # 모델·실험 설정, 프롬프트
├── scripts/                   # 실행 스크립트 (GPU 작업 제출 등)
├── knowledge/                 # 에이전트에 줄 참고 자료 (문법 규칙, 치환표, 스킬)
├── results/                   # 모델 응답 원문과 점수 (모델 × 조건별)
└── analysis/                  # 결과 분석 노트북, 그림, 표
```

빈 폴더는 git이 추적하도록 `.gitkeep`을 넣어 두었다. 과제 공지 사진, 참고 논문 PDF(`docs/`), 모델 가중치, Hugging Face 캐시는 `.gitignore`로 제외한다.

## 9. 진행 상황

- [x] 평가데이터 50문항 작성
- [x] 데이터 정리: `data/dataset.csv`, `data/DATASET.md`
- [x] 저장소 폴더 구성, git 저장소 생성
- [x] 정답 별점 `gold_rating` 초안 (1~5)
- [x] 평가 대상 모델 확정 (3개 라인 × small / big pool)
- [x] 입출력 형식 결정
- [ ] 정답 별점 팀 검토
- [ ] 6개 모델 로드·출력 형식 점검
- [ ] 지표 구현 (x, C, Rt), 가중치 α·β·γ 결정
- [ ] Vanilla 평가 실행
- [ ] 결과 분석 → Action Item 도출
- [ ] 에이전트 방법 구현, 재평가
- [ ] 발표 슬라이드 10장

## 10. 변경 기록

| 날짜 | 내용 |
|---|---|
| 2026-12-01 | 데이터셋 통합 CSV(`data/dataset.csv`)와 설명 문서 작성 |
| 2026-12-01 | 저장소 구성 정리: 작업 폴더를 `NLP_CLASS/`로 옮기고 작업 폴더 생성. 중간 과제 원본 파일(문항별 프롬프트, 정답표, 지표 초안 등) 삭제 (내용은 `dataset.csv`에 통합됨) |
| 2026-12-01 | 평가 지표를 중간 발표 식(αx + βC + γRt)으로 확정, 별점 1~5. 사용하지 않는 `meaning_units` 열 삭제 |
| 2026-12-01 | 정답 별점 초안 입력 (기준: `data/DATASET.md` 4절). git 저장소 생성 |
| 2026-12-01 | 저장소 이름 KORDA로 결정. 모델 확정 (Gemma 4, Qwen3, Mi:dm 2.0 × small / big pool). 입출력 형식 결정 → CSV에서 `question`, `input_prompt` 열 삭제 (지시문은 system prompt로 이동). 과제 공지 사진은 git에서 제외 |

## 참고문헌

- Lian, D.-C. et al. (2025). *LingBench++: A Linguistically-Informed Benchmark and Reasoning Framework for Multi-Step and Cross-Cultural Inference with LLMs.* [arXiv:2507.16809](https://arxiv.org/abs/2507.16809).
