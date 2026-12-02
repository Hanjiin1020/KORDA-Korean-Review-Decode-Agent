"""v3: like/dislike metrics over repeated runs, from the summary_v3.csv files of data/v3/score_v3.py.

python3 scripts/analysis/v3_binary_summary.py results/v3/cumulative C0 C1sg C2sg C3s
Prints, per condition, the 6-model mean of Rt (accuracy), BA, MCC, pos_miss and t5_fooled
(mean ± SD over runs), then per-model BA and pos_miss.
"""
import csv
import statistics as st
import sys

M = ["gemma4-e4b", "gemma4-12b", "qwen3-8b", "qwen3-14b", "midm2-mini", "midm2-base"]
RUNS = [1, 2, 3]
KEYS = ["Rt", "BA", "MCC", "pos_miss", "t5_fooled"]
B, conds = sys.argv[1], sys.argv[2:]
avg = lambda xs: sum(xs) / len(xs)
ms = lambda xs: f"{avg(xs):.3f}±{st.stdev(xs):.3f}"


def rows(r, c):
    with open(f"{B}/run{r}/{c}/summary_v3.csv", encoding="utf-8") as f:
        return {x["model"]: {k: float(x[k]) for k in KEYS} for x in csv.DictReader(f)}


data = {(r, c): rows(r, c) for r in RUNS for c in conds}
print("== 6-model mean, mean±SD over runs   (constant answer: Rt 0.60 / 0.40, BA 0.50, MCC 0)")
for c in conds:
    print(f"{c:6s} " + "  ".join(f"{k} {ms([avg([data[(r, c)][m][k] for m in M]) for r in RUNS])}"
                                  for k in KEYS))
for k in ("BA", "pos_miss", "t5_fooled"):
    print(f"\n== per model {k} (mean over runs)")
    print("cond   " + " ".join(f"{m:>11s}" for m in M))
    for c in conds:
        print(f"{c:6s} " + " ".join(f"{avg([data[(r, c)][m][k] for r in RUNS]):>11.3f}" for m in M))
