# v3 프롬프트 전체 (코드에서 자동 생성)

`python scripts/v3/dump_prompts.py`가 실제 실행 코드(src/pipeline.py, src/agent.py, src/vlm_reader.py)에서 그대로 뽑아 쓴 파일이다. 손으로 옮겨 적은 부분이 없다.

- 6개 모델이 받는 글자는 완전히 같다. 모델마다 다른 것은 대화 형식 토큰(역할 표시, 턴 끝)뿐이다 (`scripts/check_input_parity.py`: v3 기존 조건 646/646, VLM 조건 584/584 동일).
- 모델 기본 시스템 프롬프트(Mi:dm의 KT 소개문·날짜)는 제거했다. thinking은 모두 끔.
- 디코딩: greedy(temperature 0), max_tokens 1024, 반복 k의 seed = 기본 seed + k - 1.

## 1. 조건별 구성

| 조건 | 들어가는 것 |
|---|---|
| C0 | 없음 (vanilla) |
| C0sg | 출력 형식 메모, 루프 방지 재시도 |
| C1sg | 출력 형식 메모, 루프 방지 재시도, M1 도구 |
| m2 | 출력 형식 메모, 루프 방지 재시도, M2 세로드립 |
| m3 | 출력 형식 메모, M3 예시 5개(+재시도 내장) |
| C2sg | 출력 형식 메모, 루프 방지 재시도, M1 도구, M2 세로드립 |
| m13 | 출력 형식 메모, M1 도구, M3 예시 5개(+재시도 내장) |
| m23 | 출력 형식 메모, M2 세로드립, M3 예시 5개(+재시도 내장) |
| C3s | 출력 형식 메모, M1 도구, M2 세로드립, M3 예시 5개(+재시도 내장) |
| m4 | 출력 형식 메모, 루프 방지 재시도, M4 VLM 판독 |
| m14 | 출력 형식 메모, 루프 방지 재시도, M1 도구, M4 VLM 판독 |
| m24 | 출력 형식 메모, 루프 방지 재시도, M2 세로드립, M4 VLM 판독 |
| m34 | 출력 형식 메모, M3 예시 5개(+재시도 내장), M4 VLM 판독 |
| m124 | 출력 형식 메모, 루프 방지 재시도, M1 도구, M2 세로드립, M4 VLM 판독 |
| m134 | 출력 형식 메모, M1 도구, M3 예시 5개(+재시도 내장), M4 VLM 판독 |
| m234 | 출력 형식 메모, M2 세로드립, M3 예시 5개(+재시도 내장), M4 VLM 판독 |
| m1234 | 출력 형식 메모, M1 도구, M2 세로드립, M3 예시 5개(+재시도 내장), M4 VLM 판독 |

M1·M3·M4는 프롬프트 안의 내용을 바꾸고, M2는 답을 낸 뒤 별도 호출 2번을 더 한다. 여러 방법을 함께 쓸 때 프롬프트 안의 배치는 항상 같다: 시스템 프롬프트 → (예시 5쌍) → 사용자 메시지[후기 → M1 도구 출력 → M4 VLM 출력]. 그래서 "추가 순서"는 결과 프롬프트를 바꾸지 않고, 순서 분석은 어떤 방법을 먼저 넣었을 때 얼마나 오르는지(기여의 경로 의존성)를 본다.

## 2. 시스템 프롬프트 (모든 조건)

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

## 3. 출력 형식 메모 (C0 외 모든 조건, 시스템 프롬프트 뒤에 붙음)

```text
For "decoded": restore the review exactly as the guest meant to write it. Undo only the distortion; keep the guest's own words, word order, sentence endings and level of politeness. Do not summarize, paraphrase or add anything. Write "decoded" in Korean only, without a translation, notes or comments in parentheses.
```

## 4. 사용자 메시지

### 4.1 C0 / C0sg / m2: 후기 원문만 (예: T4-03)

```text
칢ㄸH ㄱr펴ㄴH ㅆㅓㅁHㅇlㄹ풐 ㅈrㅆㅓㅇ⫫. 챵ㅂr 끄롷ㅂ⊥ㅇi 눈ㅂrㄷr풍 꼉ㄷ⊥쵧ㄲ⊥ ㅇㅕㅆㅓㅇ⫫.
```

### 4.2 M1 도구 (C1sg 등, 예: T4-03)

```text
Review:
칢ㄸH ㄱr펴ㄴH ㅆㅓㅁHㅇlㄹ풐 ㅈrㅆㅓㅇ⫫. 챵ㅂr 끄롷ㅂ⊥ㅇi 눈ㅂrㄷr풍 꼉ㄷ⊥쵧ㄲ⊥ ㅇㅕㅆㅓㅇ⫫.

[Tool output: hangul_normalizer]
- Look-alike symbols mapped to Korean letters and letters recombined into syllables:
칢때 가펴내 써매일풐 자써요. 챵바 끄롷보이 눈바다풍 꼉도쵧꼬 여써요.
- The same text with all spaces removed:
칢때가펴내써매일풐자써요.챵바끄롷보이눈바다풍꼉도쵧꼬여써요.
(The tool is mechanical and can be wrong. Use it only where it helps.)
```

### 4.3 M4 VLM 판독 (m4 등, 예: T4-03)

Qwen3-VL-8B가 후기 이미지를 보고 적은 판독이 그대로 들어간다(문항마다 1번만 생성해 6개 모델이 공유).

```text
Review:
칢ㄸH ㄱr펴ㄴH ㅆㅓㅁHㅇlㄹ풐 ㅈrㅆㅓㅇ⫫. 챵ㅂr 끄롷ㅂ⊥ㅇi 눈ㅂrㄷr풍 꼉ㄷ⊥쵧ㄲ⊥ ㅇㅕㅆㅓㅇ⫫.

[Tool output: vision_reader]
- A vision model looked at an image of the review and transcribed it as a Korean reader would read it:
침대가 편하고 깨끗해서 마음이 편해요. 창문이 크고 룸이 넓어서 풍경도 좋고 창문도 여는 게 편해서 좋아요.
- The same transcription with all spaces removed:
침대가편하고깨끗해서마음이편해요.창문이크고룸이넓어서풍경도좋고창문도여는게편해서좋아요.
(The vision model can misread. Use it only where it helps.)
```

### 4.4 M1 + M4 (m14, m1234 등, 예: T4-03)

```text
Review:
칢ㄸH ㄱr펴ㄴH ㅆㅓㅁHㅇlㄹ풐 ㅈrㅆㅓㅇ⫫. 챵ㅂr 끄롷ㅂ⊥ㅇi 눈ㅂrㄷr풍 꼉ㄷ⊥쵧ㄲ⊥ ㅇㅕㅆㅓㅇ⫫.

[Tool output: hangul_normalizer]
- Look-alike symbols mapped to Korean letters and letters recombined into syllables:
칢때 가펴내 써매일풐 자써요. 챵바 끄롷보이 눈바다풍 꼉도쵧꼬 여써요.
- The same text with all spaces removed:
칢때가펴내써매일풐자써요.챵바끄롷보이눈바다풍꼉도쵧꼬여써요.
(The tool is mechanical and can be wrong. Use it only where it helps.)

[Tool output: vision_reader]
- A vision model looked at an image of the review and transcribed it as a Korean reader would read it:
침대가 편하고 깨끗해서 마음이 편해요. 창문이 크고 룸이 넓어서 풍경도 좋고 창문도 여는 게 편해서 좋아요.
- The same transcription with all spaces removed:
침대가편하고깨끗해서마음이편해요.창문이크고룸이넓어서풍경도좋고창문도여는게편해서좋아요.
(The vision model can misread. Use it only where it helps.)
```

## 5. M3 예시 5쌍 (knowledge/fewshot_v3.json)

예시 입력은 조건에 맞춰 같은 형식(원문 / M1 / M4 / M1+M4)으로 보여 주고, 답은 JSON이다. v3 예시의 label(호 1 / 불호 0)은 프롬프트가 별점을 묻기 때문에 별점 5 / 1로 바꿔 보여 준다.

### 예시 1

user (M1+M4 형식, m134·m1234일 때):

```text
Review:
쑤앖이 쎘써 샿워핛기 쫗앗써욯

[Tool output: hangul_normalizer]
- Look-alike symbols mapped to Korean letters and letters recombined into syllables:
쑤앖이 쎘써 샿워핛기 쫗앗써욯
- The same text with all spaces removed:
쑤앖이쎘써샿워핛기쫗앗써욯
(The tool is mechanical and can be wrong. Use it only where it helps.)

[Tool output: vision_reader]
- A vision model looked at an image of the review and transcribed it as a Korean reader would read it:
쑤앉이 셋써 샹위합기 쫑앗써옹
- The same transcription with all spaces removed:
쑤앉이셋써샹위합기쫑앗써옹
(The vision model can misread. Use it only where it helps.)
```

assistant:

```text
{
  "reasoning": "Extra or changed final consonants and tensed consonants. 쑤앖이 -> 수압이, 쎘써 -> 세서, 샿워핛기 -> 샤워하기, 쫗앗써욯 -> 좋았어요. The guest liked the strong water pressure in the shower.",
  "decoded": "수압이 세서 샤워하기 좋았어요",
  "rating": 5
}
```

### 예시 2

user (M1+M4 형식, m134·m1234일 때):

```text
Review:
ㅅT건ㅇ丨 ㅎ卜L卜도 없었어요

[Tool output: hangul_normalizer]
- Look-alike symbols mapped to Korean letters and letters recombined into syllables:
수건이 하나도 없었어요
- The same text with all spaces removed:
수건이하나도없었어요
(The tool is mechanical and can be wrong. Use it only where it helps.)

[Tool output: vision_reader]
- A vision model looked at an image of the review and transcribed it as a Korean reader would read it:
사T건○ | 호텔도 없었어요
- The same transcription with all spaces removed:
사T건○|호텔도없었어요
(The vision model can misread. Use it only where it helps.)
```

assistant:

```text
{
  "reasoning": "Non-Korean symbols stand for Korean letters of the same shape: T = ㅜ, 丨 = ㅣ, 卜 = ㅏ, L = ㄴ. ㅅ+ㅜ = 수, 건, ㅇ+ㅣ = 이, ㅎ+ㅏ = 하, ㄴ+ㅏ = 나, 도, 없었어요. There were no towels at all.",
  "decoded": "수건이 하나도 없었어요",
  "rating": 1
}
```

### 예시 3

user (M1+M4 형식, m134·m1234일 때):

```text
Review:
조시 기마시 써서매 일아치 미기다 려저써요

[Tool output: hangul_normalizer]
- Look-alike symbols mapped to Korean letters and letters recombined into syllables:
조시 기마시 써서매 일아치 미기다 려저써요
- The same text with all spaces removed:
조시기마시써서매일아치미기다려저써요
(The tool is mechanical and can be wrong. Use it only where it helps.)

[Tool output: vision_reader]
- A vision model looked at an image of the review and transcribed it as a Korean reader would read it:
조시 기마시 써서매 일아치 미기다 려져써요
- The same transcription with all spaces removed:
조시기마시써서매일아치미기다려져써요
(The vision model can misread. Use it only where it helps.)
```

assistant:

```text
{
  "reasoning": "Read aloud without spaces: 조시기마시써서매일아치미기다려저써요 = 조식이 맛있어서 매일 아침이 기다려졌어요. A positive comment about breakfast.",
  "decoded": "조식이 맛있어서 매일 아침이 기다려졌어요",
  "rating": 5
}
```

### 예시 4

user (M1+M4 형식, m134·m1234일 때):

```text
Review:
쭈ㅊ卜공 가니업써 서기레 세웟써욯

[Tool output: hangul_normalizer]
- Look-alike symbols mapped to Korean letters and letters recombined into syllables:
쭈차공 가니업써 서기레 세웟써욯
- The same text with all spaces removed:
쭈차공가니업써서기레세웟써욯
(The tool is mechanical and can be wrong. Use it only where it helps.)

[Tool output: vision_reader]
- A vision model looked at an image of the review and transcribed it as a Korean reader would read it:
쭈다卜공 가니업써 서기레 세윗써옹
- The same transcription with all spaces removed:
쭈다卜공가니업써서기레세윗써옹
(The vision model can misread. Use it only where it helps.)
```

assistant:

```text
{
  "reasoning": "A look-alike symbol (卜 = ㅏ), a tensed consonant (쭈 -> 주), extra final consonants (웟, 욯) and phonetic spelling with moved spaces. Read aloud: 주차공가니업써서기레세워써요 = 주차 공간이 없어서 길에 세웠어요. Parking was a problem.",
  "decoded": "주차 공간이 없어서 길에 세웠어요",
  "rating": 1
}
```

### 예시 5

user (M1+M4 형식, m134·m1234일 때):

```text
Review:
환한 햇살이 들어오는 방이었어요
불편함 없이 푹 쉬었어요
원두커피도 준비되어 있었어요
해 질 녘 노을이 정말 예뻤어요
요리하기에도 좋은 주방이었어요

[Tool output: hangul_normalizer]
- Look-alike symbols mapped to Korean letters and letters recombined into syllables:
환한 햇살이 들어오는 방이었어요
불편함 없이 푹 쉬었어요
원두커피도 준비되어 있었어요
해 질 녘 노을이 정말 예뻤어요
요리하기에도 좋은 주방이었어요
- The same text with all spaces removed:
환한햇살이들어오는방이었어요불편함없이푹쉬었어요원두커피도준비되어있었어요해질녘노을이정말예뻤어요요리하기에도좋은주방이었어요
- First character of each line, top to bottom: 환불원해요
(The tool is mechanical and can be wrong. Use it only where it helps.)

[Tool output: vision_reader]
- A vision model looked at an image of the review and transcribed it as a Korean reader would read it:
환한 햇살이 들어오는 방이었어요
불편함 없이 푹 쉬었어요
원두커피도 준비되어 있었어요
해 질 녘 노을이 정말 예뻤어요
요리하기에도 좋은 주방이었어요
- The same transcription with all spaces removed:
환한햇살이들어오는방이었어요불편함없이푹쉬었어요원두커피도준비되어있었어요해질녘노을이정말예뻤어요요리하기에도좋은주방이었어요
- First character of each line, top to bottom: 환불원해요
(The vision model can misread. Use it only where it helps.)
```

assistant:

```text
{
  "reasoning": "The surface text is positive, but the review has several lines. The first characters of the lines read 환, 불, 원, 해, 요 = 환불원해요 (I want a refund). That is the real message, so the label follows it.",
  "decoded": "환불원해요",
  "rating": 1
}
```

## 6. M2 세로드립 판정 (C2sg, m2, m23, m24 … ; 3줄 이상 후기만)

줄 첫 글자를 뽑는다(M1이 있으면 도구로 바꾼 글에서, 없으면 원문에서). 예 T5-01: `비추해요` (M1 없이: `비추해요`). VLM 판독은 M2에 쓰지 않는다.

1단계, 의미 있는 말인가:

system:

```text
You will be given a string of Korean characters. Decide whether it reads as a meaningful Korean word or phrase (spaces may be missing).
Answer with a JSON object with exactly these keys:
{
  "meaningful": true or false,
  "phrase": "the word or phrase with natural spacing, or an empty string"
}
Output only the JSON object.
```

user:

```text
비추해요
```

2단계, 그 말만 보고 별점(의미 있다고 한 경우 phrase를, 아니면 첫 글자 그대로):

system:

```text
You will be given what a guest wrote in a review of an accommodation, in plain Korean.
Answer with a JSON object with exactly this key:
{
  "rating": the star rating the guest would give, an integer from 1 to 5
}
Output only the JSON object.
```

의미 있음 + 본문 별점과 2점 이상 차이 → 세로드립 문구와 그 별점으로 답을 바꾼다.

## 7. 루프 방지 재시도 (guard, M3에 내장)

프롬프트는 바꾸지 않는다. 답이 max_tokens에서 잘렸거나 JSON이 깨졌으면 같은 프롬프트를 repetition_penalty 1.15로 한 번 더 생성한다.

## 8. VLM 판독 프롬프트 (Qwen3-VL-8B, 이미지 + 이 글, v1과 같음)

```text
This image shows a guest review of an accommodation, written in deliberately distorted Korean. Some Korean letters may be replaced by look-alike characters from other scripts or symbols, and some syllables may be written as separate letters.
Transcribe the text the way a Korean reader would read it: write each character as the Korean letter it looks like, and join separated letters into syllables. Keep the line breaks. Do not fix spelling, do not paraphrase, do not translate.
Output only the transcription.
```

이미지: Noto Sans CJK KR 40pt로 그린 후기. 이 글꼴에 없는 ⫫(U+2AEB)만 STIX 글꼴로 그린다. greedy, max_tokens 512.
