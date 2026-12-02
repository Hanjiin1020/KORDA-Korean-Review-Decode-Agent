"""Compare cumulative conditions (local helper).
python3 scripts/analysis/compare_cum.py results/cumulative/run1 C1s C1sg C1sbg ...
"""
import json, re, sys
M = ["gemma4-e4b", "gemma4-12b", "qwen3-8b", "qwen3-14b", "midm2-mini", "midm2-base"]
B = sys.argv[1]
avg = lambda xs: sum(xs) / len(xs)
def ld(c, m, f): return [json.loads(l) for l in open(f"{B}/{c}/{m}/{f}.jsonl", encoding="utf-8")]
print("cond     x     C     Rt    Score | " + " ".join(f"{m[:10]:>10s}" for m in M) + " | fail length | T1    T2    T3    T4    T5")
for c in sys.argv[2:]:
    s = {m: ld(c, m, "scores") for m in M}
    o = [r for m in M for r in ld(c, m, "outputs")]
    a = [r for m in M for r in s[m]]
    pm = [avg([r["score"] for r in s[m]]) for m in M]
    ty = [avg([r["score"] for r in a if r["type"] == t]) for t in "12345"]
    print(f"{c:7s} {avg([r['x'] for r in a]):.3f} {avg([r['C'] for r in a]):.3f} {avg([r['Rt'] for r in a]):.3f} {avg(pm):.3f} | "
          + " ".join(f"{v:10.3f}" for v in pm)
          + f" | {sum(not r['parse_ok'] for r in o):4d} {sum(r['finish_reason']=='length' for r in o):6d} | "
          + " ".join(f"{v:.3f}" for v in ty))
