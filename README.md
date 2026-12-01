# KORDA: Korean Review Decode Agent

> 변형된 한국어 숙소 후기("에어비앤비체")를 읽는 LLM 에이전트 · NLP 기말 과제
> 최종 갱신: 2026-12-01 · 현재 단계: **1단계 (데이터셋 점검) · 2단계 (평가 도구 준비)**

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

## 6. 평가 지표

중간 발표에서 정한 식. 가중치 α, β, γ는 아직 정하지 않았다.

$$\text{Score} = \alpha\,x + \beta\,C + \gamma\,Rt$$

| 요소 | 식 | 측정 대상 |
|---|---|---|
| x (의미 유사도) | [P_entail(y → ŷ) + P_entail(ŷ → y)] / 2 | 양방향 NLI 함의 확률 평균. 뜻이 같은가 |
| C (글자 일치도) | 1 − min(1, ED(ŷ, y) / \|y\|), 공백 제거 | 복원문이 원문과 글자로 얼마나 같은가 |
| Rt (별점 일치도) | 1 − \|ŝ − s\| / 4, 별점은 정수 1~5 | 감성(별점)을 맞혔는가 |

y: 정답(`gold_answer`), ŷ: 출력의 `decoded`, s: 정답 별점(`gold_rating`), ŝ: 출력의 `rating`

정답 별점이 1~3점에 몰려 있어서 "항상 1점"이라고만 답해도 Rt 평균이 0.795가 나온다. γ는 작게 두는 편이 낫다.

## 7. 진행 단계와 역할 분담

팀원 A는 **평가** (추론 코드, 지표, 실행, 결과 정리), 팀원 B는 **데이터·방법론** (데이터셋 점검, 방법론 조사·구현)을 맡는다. 맡는 폴더가 겹치지 않게 나눠서 충돌을 줄인다. 분석과 발표는 함께 한다.

| 단계 | 할 일 | 담당 | 산출물 | 상태 |
|---|---|---|---|---|
| 0 | 준비: 데이터 정리, 저장소, 모델·입출력·지표 결정 | 공동 | 이 README, `data/` | 완료 |
| 1 | 데이터셋 적정성 점검 (정적 점검) | B | `analysis/dataset_audit.md` | 진행 전 |
| 2 | 평가 도구: 추론 코드, 출력 파싱, 지표 | A | `src/`, `configs/`, `scripts/` | 진행 전 |
| 3 | Vanilla 평가: 6개 모델 × 50문항 | A | `results/vanilla/` | 진행 전 |
| 4 | 실패 분석 → Action Item 도출 + 데이터셋 문항 분석 | 공동 (분석 A, 해석 B) | `analysis/` | 진행 전 |
| 5 | 방법론 3가지 조사·구현 | B (도구 구현은 A 지원) | `knowledge/`, `src/` | 진행 전 |
| 6 | 방법론 단계별 평가 | A | `results/` | 진행 전 |
| 7 | 최종 분석, 슬라이드 10장, 저장소 정리 | 공동 | 슬라이드, 이 README | 진행 전 |

1단계와 2단계는 서로 기다릴 필요가 없으므로 동시에 시작한다.

### 1단계. 데이터셋 적정성 점검 (B)

"50문항이 평가 데이터로 쓸 만한가"를 실험 전에 점검한다.

- **정답 별점 검토**: 초안(`data/DATASET.md` 4절)과 별개로 B가 20개(원문 10 + 5유형 10)에 별점을 따로 매기고, 초안과의 일치도(가중 κ)를 낸다. 다른 곳은 합의해 확정한다.
- **변형 규칙 일관성**: 각 문항이 자기 유형의 규칙대로 변형됐는지, 다른 유형 규칙이 섞이지 않았는지 확인한다.
- **사람이 읽을 수 있는지**: "한국인은 쉽게 읽는다"는 전제를 확인한다. 한국어 화자 몇 명에게 일부 문항을 풀게 해 정답률을 본다.
- **지표가 데이터에 맞는지**: 5유형은 정답(숨긴 메시지)이 짧아서 모델이 풀어 쓰면 C가 낮게 나온다. Rt는 "항상 1점"만으로도 0.795가 나온다. 이런 한계를 정리해 가중치를 정할 근거로 쓴다.
- **개발용 예시 분리**: 방법론(5단계)을 만들 때 50문항을 보면서 다듬으면 평가가 부풀려진다. 규칙서나 few-shot 예시에 쓸 문장은 50문항과 겹치지 않는 문장으로 따로 만든다.

3단계 결과가 나오면 4단계에서 **문항 분석**을 더한다. 모든 모델이 맞히거나 모두 틀리는 문항, 유형별 난이도가 의도대로(4유형이 가장 어려움 등) 나오는지 본다.

### 2단계. 평가 도구 준비 (A)

- **추론 코드**: 6개 모델 공통. chat template에 system prompt를 넣고, thinking을 끄고, 문항마다 새 컨텍스트로 실행한다. GPU 노드에서 vLLM 또는 transformers로 돌린다.
- **모델 점검**: 6개 모델을 로드해 2~3문항으로 확인한다. system prompt가 적용되는지(Mi:dm은 기본 system prompt가 있을 수 있음), thinking이 꺼지는지, JSON을 지키는지 본다.
- **출력 파싱 규칙**: JSON을 못 지킨 출력을 어떻게 처리할지 미리 정한다 (예: 0점 처리, 형식 실패율은 따로 보고).
- **지표 구현**: C와 Rt는 바로 구현한다. x는 한국어를 지원하는 다국어 NLI 모델을 골라야 한다. α·β·γ를 정하고, 가중치를 바꿔도 결론이 같은지 확인한다.
- **디코딩 설정**: temperature와 최대 토큰을 정한다. 실행마다 결과가 흔들릴 수 있으므로(LingBench++에서도 개념상 같은 두 설정의 점수가 0.381 vs 0.353으로 달랐다) 같은 조건을 여러 번(예: 3회) 돌린다.

### 3단계. Vanilla 평가 (A)

- 6개 모델 × 50문항 × 반복 횟수. 응답 원문과 점수를 `results/vanilla/{모델 약칭}/`에 저장한다.
- 유형별·길이별·크기(small vs big)별·라인별(해외 vs 한국) 점수표를 만든다.

### 4단계. 실패 분석 → Action Item 도출 (공동)

- vanilla 응답을 보고 오류를 유형으로 나눈다. 예: 뜻을 지어냄(환각), 글자를 그대로 옮김, 5유형을 겉뜻(칭찬)대로 해석함, 형식 실패.
- 오류 유형마다 원인을 추정하고, 이를 고칠 방법(= Action Item)을 정한다. 5단계의 방법론 3가지는 여기서 나온 Action Item과 연결돼야 한다.

### 5단계. 방법론 3가지 (B)

4단계 결과에 따라 바뀔 수 있다. 현재 후보:

| 방법 | 내용 | 겨냥하는 실패 |
|---|---|---|
| M1. 지식 제공 | 에어비앤비체 규칙서(받침·된소리 변형, 치환 문자표, 표준 발음법의 연음·경음화·비음화, 세로드립)를 system prompt나 검색으로 제공. LingBench++의 Grammar Agent에 해당 | 변형 규칙을 모름 |
| M2. 규칙 도구 (tool calling) | 자모 분해·조합, 비슷한 모양 문자 되돌리기(r→ㅏ, H→ㅐ, ㉦→ㅅ 등), 띄어쓰기 다시 나누기, 줄 첫 글자 추출 | 글자 단위 조작을 틀림 (토큰 단위로 보기 때문) |
| M3. 여러 후보 + 종합 | 복원 후보를 여러 개 만들고 Aggregator가 종합 (LingBench++의 Mixture-of-Agents) | 한 번에 낸 답이 불안정함 |

### 6단계. 방법론 단계별 평가 (A)

방법을 하나씩 **누적**해서 붙이고, 단계마다 6개 모델을 다시 평가한다. 단계별 점수 상승이 "Action Item을 실행해 개선했다"는 근거가 된다.

| 조건 | 구성 |
|---|---|
| C0 | Vanilla |
| C1 | + M1 |
| C2 | + M1 + M2 |
| C3 | + M1 + M2 + M3 |

시간이 되면 방법을 하나만 붙인 조건(+M2만, +M3만)도 돌려 각 방법의 단독 효과를 본다.

### 7단계. 마무리 (공동)

- 최종 결과표·그림, 유형별 개선 폭, 남은 실패 사례
- 슬라이드 10장
- README 결과 정리, 저장소 정리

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

- **맡은 폴더 위주로 작업한다.** A: `src/`, `configs/`, `scripts/`, `results/` · B: `knowledge/`, `analysis/dataset_audit.md` · 공동: `analysis/`, `README.md`
- **`data/dataset.csv`는 Pull Request로만 바꾼다.** 정답이나 별점을 바꾸면 이전 결과와 비교할 수 없게 되므로, 바꾼 이유를 PR과 변경 기록(11절)에 남긴다.
- **올리지 않는 것**: 모델 가중치, Hugging Face 캐시, `.env`·토큰, 작업 로그. `.gitignore`에 들어 있다.
- **로컬 전용 자료**: 과제 공지 사진과 참고 논문 PDF(`docs/`)는 저장소에 없다. 필요하면 따로 주고받는다.
- 결정한 사항은 이 README에 반영하고, 변경 기록에 한 줄 남긴다.

## 9. 저장소 구성

```
.
├── README.md                  # 프로젝트 개요 (이 문서, 계속 갱신)
├── data/
│   ├── dataset.csv            # 50문항 통합 데이터 (입력 + 정답 + 메타데이터)
│   └── DATASET.md             # 데이터셋 설명
├── src/                       # 코드: 모델 로딩, 추론, 에이전트, 도구, 지표       (A)
├── configs/                   # 모델·실험 설정, 프롬프트                           (A)
├── scripts/                   # 실행 스크립트 (GPU 작업 제출 등)                   (A)
├── knowledge/                 # 에이전트에 줄 참고 자료 (규칙서, 치환표, 예시)      (B)
├── results/                   # 모델 응답 원문과 점수 (조건 × 모델별)              (A)
└── analysis/                  # 데이터셋 점검, 결과 분석, 그림·표                  (공동)
```

빈 폴더는 git이 추적하도록 `.gitkeep`을 넣어 두었다.

## 10. 진행 상황

| 날짜 | 단계 | 내용 |
|---|---|---|
| 2026-12-01 | 0 | 준비 완료: 데이터 정리, 저장소 공개, 모델 6개 확정, 입출력 형식·지표 식 결정, collaborator 추가 |

## 11. 변경 기록

| 날짜 | 내용 |
|---|---|
| 2026-12-01 | 데이터셋 통합 CSV(`data/dataset.csv`)와 설명 문서 작성 |
| 2026-12-01 | 저장소 구성 정리. 중간 과제 원본 파일(문항별 프롬프트, 정답표, 지표 초안 등) 삭제 (내용은 `dataset.csv`에 통합됨) |
| 2026-12-01 | 평가 지표를 중간 발표 식(αx + βC + γRt)으로 확정, 별점 1~5. 사용하지 않는 `meaning_units` 열 삭제 |
| 2026-12-01 | 정답 별점 초안 입력 (기준: `data/DATASET.md` 4절) |
| 2026-12-01 | 저장소 이름 KORDA로 결정, GitHub 공개. 모델 확정 (Gemma 4, Qwen3, Mi:dm 2.0 × small / big pool). 입출력 형식 결정 → CSV에서 `question`, `input_prompt` 열 삭제 (지시문은 system prompt로 이동) |
| 2026-12-01 | thinking 모드는 모든 모델에서 끄기로 확정. 진행 단계(0~7)와 역할 분담(A: 평가, B: 데이터·방법론), 협업 방법 추가 |

## 참고문헌

- Lian, D.-C. et al. (2025). *LingBench++: A Linguistically-Informed Benchmark and Reasoning Framework for Multi-Step and Cross-Cultural Inference with LLMs.* [arXiv:2507.16809](https://arxiv.org/abs/2507.16809).
