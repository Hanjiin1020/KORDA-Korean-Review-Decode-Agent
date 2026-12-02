"""Order study: all 6 orders of M1 (tool), M2 (acrostic), M3 (few-shot) from the 8 subsets.
python3 scripts/analysis/order_analysis.py results/cumulative C0sg
"""
import itertools, json, os, statistics as st, sys
SCORES = os.environ.get("SCORES", "scores.jsonl")   # v3: SCORES=scores_v3.jsonl
B = sys.argv[1]
M = ["gemma4-e4b", "gemma4-12b", "qwen3-8b", "qwen3-14b", "midm2-mini", "midm2-base"]
RUNS = [1, 2, 3]
SUB = {"": sys.argv[2] if len(sys.argv) > 2 else "C0", "1": "C1sg", "2": "m2", "3": "m3", "12": "C2sg", "13": "m13", "23": "m23", "123": "C3s"}
NAME = {"1": "M1 도구", "2": "M2 세로드립", "3": "M3 예시"}
avg = lambda xs: sum(xs) / len(xs)
ms = lambda xs: f"{avg(xs):+.3f}±{st.stdev(xs):.3f}"
key = lambda s: "".join(sorted(s))
cache = {}
def sc(r, c, m):
    if (r, c, m) not in cache:
        cache[(r, c, m)] = [json.loads(l) for l in open(f"{B}/run{r}/{c}/{m}/{SCORES}", encoding="utf-8")]
    return cache[(r, c, m)]
def val(sub, r, models=M, typ=None, k="score"):
    return avg([avg([x[k] for x in sc(r, SUB[key(sub)], m) if typ is None or x["type"] == typ]) for m in models])

print("== subsets: 6-model Score mean±SD over runs")
for s, c in SUB.items():
    v = [val(s, r) for r in RUNS]
    print(f"  {{{','.join('M'+x for x in s) or '-'}}} ({c:5s}) {avg(v):.3f}±{st.stdev(v):.3f}")

print("\n== 6 orders: gain of each step (mean±SD over runs)")
for order in itertools.permutations("123"):
    cur, parts = "", []
    for x in order:
        d = [val(cur + x, r) - val(cur, r) for r in RUNS]
        parts.append(f"M{x} {ms(d)}")
        cur += x
    print("  " + " -> ".join("M" + x for x in order) + " :  " + "   ".join(parts))

def shapley(x, r, **kw):
    others = [y for y in "123" if y != x]
    tot = 0
    for order in itertools.permutations("123"):
        before = "".join(order[:order.index(x)])
        tot += val(before + x, r, **kw) - val(before, r, **kw)
    return tot / 6
print("\n== order-free contribution (Shapley value = mean gain over the 6 orders)")
for x in "123":
    v = [shapley(x, r) for r in RUNS]
    first = [val(x, r) - val("", r) for r in RUNS]
    last = [val("123", r) - val("123".replace(x, ""), r) for r in RUNS]
    print(f"  {NAME[x]:10s} Shapley {ms(v)}   added first {ms(first)}   added last {ms(last)}")
print("\n== Shapley by type")
for x in "123":
    print(f"  {NAME[x]:10s} " + " ".join(f"T{t} {avg([shapley(x, r, typ=t) for r in RUNS]):+.3f}" for t in "12345"))
print("\n== Shapley by model")
for x in "123":
    print(f"  {NAME[x]:10s} " + " ".join(f"{m[:10]} {avg([shapley(x, r, models=[m]) for r in RUNS]):+.3f}" for m in M))
print("\n== pairwise interaction (gain of A with B present - without B)")
for a, b in [("1", "2"), ("1", "3"), ("2", "3"), ("2", "1"), ("3", "1"), ("3", "2")]:
    d = [(val(a + b, r) - val(b, r)) - (val(a, r) - val("", r)) for r in RUNS]
    print(f"  M{a} gain: with M{b} minus without  {ms(d)}")
