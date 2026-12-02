"""v3 데이터셋으로 파이프라인(src/pipeline.py)을 실행한다 (data/v3/DATASET_v3.md 6절).

v1과 다른 점은 모두 pipeline 옵션의 기본값으로 넘긴다 (코드 패치 없음).
  1. --data    기본값 data/v3/dataset_v3.csv,   --out 기본값 results/v3/cumulative
  2. --fewshot 기본값 knowledge/fewshot_v3.json
     프롬프트는 별점(1~5)을 묻고 M2(세로드립 판정)도 별점 차이를 쓴다. 그래서 pipeline이
     예시의 label을 별점으로 바꿔 보여 준다: 호(1) → 5, 불호(0) → 1.
     호/불호 환산은 채점(data/v3/score_v3.py)에서 한다: 별점 4 이상 = 호.
  3. VLM 조건(C1v, C1tv, C3tvs 등)은 막는다. v3 문항과 fewshot_v3 1번 예시의 VLM 판독이 아직 없고,
     렌더링 글꼴(Noto Sans CJK)에 ⫫(U+2AEB)가 없다.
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
            "--fewshot": ROOT / "knowledge/fewshot_v3.json"}

if __name__ == "__main__":
    argv = sys.argv[1:]
    conds = next((argv[i + 1] for i, a in enumerate(argv) if a == "--conditions"), "")
    conds = conds or next((a.split("=", 1)[1] for a in argv if a.startswith("--conditions=")), "")
    vlm = [c for c in conds.split(",") if c and "vlm" in pipeline.CONDITIONS.get(c, set())]
    if vlm:
        sys.exit(f"v3에서는 VLM 조건을 아직 돌릴 수 없습니다: {vlm}")
    for opt, val in DEFAULTS.items():
        if not any(a == opt or a.startswith(opt + "=") for a in argv):
            argv += [opt, str(val)]
    sys.argv = [sys.argv[0]] + argv
    pipeline.main()
