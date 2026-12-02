"""Mean ± SD over repeated runs (local helper).
python3 scripts/analysis/repeat_summary.py results/cumulative C0 C1sg C2sg C3s C3tvs
"""
import os, json, statistics as st, sys
SCORES = os.environ.get("SCORES", "scores.jsonl")   # v3: SCORES=scores_v3.jsonl
M = ["gemma4-e4b", "gemma4-12b", "qwen3-8b", "qwen3-14b", "midm2-mini", "midm2-base"]
RUNS = [1, 2, 3]
B, conds = sys.argv[1], sys.argv[2:]
avg = lambda xs: sum(xs) / len(xs)
def sc(r, c, m): return [json.loads(l) for l in open(f"{B}/run{r}/{c}/{m}/{SCORES}", encoding="utf-8")]
ms = lambda xs: f"{avg(xs):.3f}±{st.stdev(xs):.3f}"
data = {(r, c, m): sc(r, c, m) for r in RUNS for c in conds for m in M}
print("== 6-model mean per run, mean±SD over runs (SD = run-to-run)")
for c in conds:
    per = {k: [avg([avg([x[k] for x in data[(r, c, m)]]) for m in M]) for r in RUNS] for k in ("x", "C", "Rt", "score")}
    print(f"{c:6s} " + "  ".join(f"{k} {ms(v)}" for k, v in per.items()) + "   runs " + " ".join(f"{v:.3f}" for v in per["score"]))
print("\n== per model Score mean±SD")
print("cond   " + " ".join(f"{m:>13s}" for m in M))
for c in conds:
    print(f"{c:6s} " + " ".join(f"{ms([avg([x['score'] for x in data[(r, c, m)]]) for r in RUNS]):>13s}" for m in M))
print("\n== per type Score mean±SD")
for c in conds:
    row = []
    for t in "12345":
        row.append(ms([avg([x["score"] for m in M for x in data[(r, c, m)] if x["type"] == t]) for r in RUNS]))
    print(f"{c:6s} " + " ".join(f"T{t} {v}" for t, v in zip("12345", row)))
print("\n== step gains (paired by run): mean±SD, models improved (mean over runs)")
for a, b in zip(conds, conds[1:]):
    d = [avg([avg([x["score"] for x in data[(r, b, m)]]) - avg([x["score"] for x in data[(r, a, m)]]) for m in M]) for r in RUNS]
    dm = [avg([avg([x["score"] for x in data[(r, b, m)]]) - avg([x["score"] for x in data[(r, a, m)]]) for r in RUNS]) for m in M]
    print(f"{a:6s} -> {b:6s}: {ms(d)}  per-run " + " ".join(f"{v:+.3f}" for v in d) + f"  | {sum(v > 0 for v in dm)}/6 models up")
