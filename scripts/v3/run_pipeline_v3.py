"""v3 데이터셋으로 파이프라인(src/pipeline.py)을 실행한다 (data/v3/DATASET_v3.md 6절).

v1과 다른 점은 모두 pipeline 옵션의 기본값으로 넘긴다 (코드 패치 없음).
  1. --data    기본값 data/v3/dataset_v3.csv,   --out 기본값 results/v3/cumulative
  2. --fewshot 기본값 knowledge/fewshot_v3.json
     프롬프트는 별점(1~5)을 묻고 M2(세로드립 판정)도 별점 차이를 쓴다. 그래서 pipeline이
     예시의 label을 별점으로 바꿔 보여 준다: 호(1) → 5, 불호(0) → 1.
     호/불호 환산은 채점(data/v3/score_v3.py)에서 한다: 별점 4 이상 = 호.
  3. --vlm-files 기본값 = v3 판독(results/v3/vlm_tool/qwen3vl-8b/{items,fewshot,acro_fp}).
     v3 문항 ID(T1-01 …)가 v1과 같아서 v1 판독을 쓰면 안 된다. 판독은 scripts/v3/run_vlm_v3.sh로
     만든다(⫫는 STIX 글꼴로 대체 렌더링).
프롬프트, 도구(M1), 세로드립 판정(M2), 루프 재시도, 디코딩 설정은 v1과 같다.

  python scripts/v3/run_pipeline_v3.py --model qwen3-8b --conditions C0,C1sg,C2sg,C3s --run 1
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import pipeline  # noqa: E402

DEFAULTS = {"--data": ROOT / "data/v3/dataset_v3.csv",
            "--out": ROOT / "results/v3/cumulative",
            "--fewshot": ROOT / "knowledge/fewshot_v3.json",
            "--vlm-files": ",".join(str(ROOT / f"results/v3/vlm_tool/qwen3vl-8b/{d}/transcriptions.jsonl")
                                    for d in ("items", "fewshot", "acro_fp"))}

if __name__ == "__main__":
    argv = sys.argv[1:]
    for opt, val in DEFAULTS.items():
        if not any(a == opt or a.startswith(opt + "=") for a in argv):
            argv += [opt, str(val)]
    sys.argv = [sys.argv[0]] + argv
    pipeline.main()
