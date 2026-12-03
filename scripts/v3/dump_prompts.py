"""Write analysis/v3_prompts.md: every prompt the six models get in v3, taken from the code itself
(src/pipeline.py, src/agent.py, src/vlm_reader.py, configs/prompts/vanilla_system.txt).
No GPU, no tokenizer. The text is the same for all six models (scripts/check_input_parity.py);
only each model family's chat-format tokens differ.

  python scripts/v3/dump_prompts.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402
import hangul_tools  # noqa: E402
from agent import ACRO_SYSTEM, GUARD_PENALTY, RATE_SYSTEM  # noqa: E402
from hangul_tools import line_initials, normalize  # noqa: E402
from infer import load_items  # noqa: E402
from vlm_reader import PROMPT as VLM_PROMPT  # noqa: E402

OUT = ROOT / "analysis/v3_prompts.md"
VDIR = ROOT / "results/v3/vlm_tool/qwen3vl-8b"
EX_ID, ACRO_ID = "T4-03", "T5-01"
ORDER = ["C0", "C0sg", "C1sg", "m2", "m3", "C2sg", "m13", "m23", "C3s",
         "m4", "m14", "m24", "m34", "m124", "m134", "m234", "m1234"]
PART = {"style": "출력 형식 메모", "guard": "루프 방지 재시도", "tool": "M1 도구",
        "acro": "M2 세로드립", "fewshot": "M3 예시 5개(+재시도 내장)", "vlm": "M4 VLM 판독"}


def block(t):
    return "```text\n" + t + "\n```"


def main():
    hangul_tools.set_variant("final")
    for d in ("items", "fewshot", "acro_fp"):
        for line in open(VDIR / d / "transcriptions.jsonl", encoding="utf-8"):
            r = json.loads(line)
            P.VLM[r["id"]] = r["transcription"]
    system = (ROOT / "configs/prompts/vanilla_system.txt").read_text(encoding="utf-8").strip()
    fewshot = P.load_fewshot(ROOT / "knowledge/fewshot_v3.json")
    items = {r["id"]: r for r in load_items(str(ROOT / "data/v3/dataset_v3.csv"))}
    ex, ac = items[EX_ID]["obfuscated_text"], items[ACRO_ID]["obfuscated_text"]

    o = ["# v3 프롬프트 전체 (코드에서 자동 생성)", "",
         "`python scripts/v3/dump_prompts.py`가 실제 실행 코드(src/pipeline.py, src/agent.py, "
         "src/vlm_reader.py)에서 그대로 뽑아 쓴 파일이다. 손으로 옮겨 적은 부분이 없다.", "",
         "- 6개 모델이 받는 글자는 완전히 같다. 모델마다 다른 것은 대화 형식 토큰(역할 표시, 턴 끝)뿐이다 "
         "(`scripts/check_input_parity.py`: v3 기존 조건 646/646, VLM 조건 584/584 동일).",
         "- 모델 기본 시스템 프롬프트(Mi:dm의 KT 소개문·날짜)는 제거했다. thinking은 모두 끔.",
         "- 디코딩: greedy(temperature 0), max_tokens 1024, 반복 k의 seed = 기본 seed + k - 1.", "",
         "## 1. 조건별 구성", "",
         "| 조건 | 들어가는 것 |", "|---|---|"]
    for c in ORDER:
        parts = P.CONDITIONS[c]
        o.append(f"| {c} | " + (", ".join(PART[p] for p in PART if p in parts) or "없음 (vanilla)") + " |")
    o += ["", "M1·M3·M4는 프롬프트 안의 내용을 바꾸고, M2는 답을 낸 뒤 별도 호출 2번을 더 한다. "
          "여러 방법을 함께 쓸 때 프롬프트 안의 배치는 항상 같다: 시스템 프롬프트 → (예시 5쌍) → "
          "사용자 메시지[후기 → M1 도구 출력 → M4 VLM 출력]. 그래서 \"추가 순서\"는 결과 프롬프트를 바꾸지 않고, "
          "순서 분석은 어떤 방법을 먼저 넣었을 때 얼마나 오르는지(기여의 경로 의존성)를 본다.", "",
          "## 2. 시스템 프롬프트 (모든 조건)", "", block(system), "",
          "## 3. 출력 형식 메모 (C0 외 모든 조건, 시스템 프롬프트 뒤에 붙음)", "",
          block(P.STYLE_NOTE.strip("\n")), "",
          "## 4. 사용자 메시지", "",
          f"### 4.1 C0 / C0sg / m2: 후기 원문만 (예: {EX_ID})", "", block(ex), "",
          f"### 4.2 M1 도구 (C1sg 등, 예: {EX_ID})", "",
          block(P.tool_block(ex, {"tool"})), "",
          f"### 4.3 M4 VLM 판독 (m4 등, 예: {EX_ID})", "",
          "Qwen3-VL-8B가 후기 이미지를 보고 적은 판독이 그대로 들어간다(문항마다 1번만 생성해 6개 모델이 공유).", "",
          block(P.tool_block(ex, {"vlm"}, P.VLM.get(EX_ID))), "",
          f"### 4.4 M1 + M4 (m14, m1234 등, 예: {EX_ID})", "",
          block(P.tool_block(ex, {"tool", "vlm"}, P.VLM.get(EX_ID))), "",
          "## 5. M3 예시 5쌍 (knowledge/fewshot_v3.json)", "",
          "예시 입력은 조건에 맞춰 같은 형식(원문 / M1 / M4 / M1+M4)으로 보여 주고, 답은 JSON이다. "
          "v3 예시의 label(호 1 / 불호 0)은 프롬프트가 별점을 묻기 때문에 별점 5 / 1로 바꿔 보여 준다.", ""]
    for k, e in enumerate(fewshot):
        o += [f"### 예시 {k + 1}", "", "user (M1+M4 형식, m134·m1234일 때):", "",
              block(P.tool_block(e["input"], {"tool", "vlm"}, P.VLM.get(f"FS-{k + 1}"))), "",
              "assistant:", "", block(json.dumps(e["output"], ensure_ascii=False, indent=2)), ""]
    ini_t, ini_r = line_initials(normalize(ac)), line_initials(ac)
    o += ["## 6. M2 세로드립 판정 (C2sg, m2, m23, m24 … ; 3줄 이상 후기만)", "",
          f"줄 첫 글자를 뽑는다(M1이 있으면 도구로 바꾼 글에서, 없으면 원문에서). 예 {ACRO_ID}: "
          f"`{ini_t}` (M1 없이: `{ini_r}`). VLM 판독은 M2에 쓰지 않는다.", "",
          "1단계, 의미 있는 말인가:", "", "system:", "", block(ACRO_SYSTEM), "", "user:", "", block(ini_t), "",
          "2단계, 그 말만 보고 별점(의미 있다고 한 경우 phrase를, 아니면 첫 글자 그대로):", "",
          "system:", "", block(RATE_SYSTEM), "",
          f"의미 있음 + 본문 별점과 {P.ACRO_GAP}점 이상 차이 → 세로드립 문구와 그 별점으로 답을 바꾼다.", "",
          "## 7. 루프 방지 재시도 (guard, M3에 내장)", "",
          f"프롬프트는 바꾸지 않는다. 답이 max_tokens에서 잘렸거나 JSON이 깨졌으면 같은 프롬프트를 "
          f"repetition_penalty {GUARD_PENALTY}로 한 번 더 생성한다.", "",
          "## 8. VLM 판독 프롬프트 (Qwen3-VL-8B, 이미지 + 이 글, v1과 같음)", "",
          block(VLM_PROMPT), "",
          "이미지: Noto Sans CJK KR 40pt로 그린 후기. 이 글꼴에 없는 ⫫(U+2AEB)만 STIX 글꼴로 그린다. "
          "greedy, max_tokens 512.", ""]
    OUT.write_text("\n".join(o), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
