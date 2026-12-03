"""Order study with the vision tool: M1 (tool), M2 (acrostic), M3 (few-shot), M4 (vision tool).
All 16 subsets of {M1..M4}, 3 runs, 6 models; baseline = C0sg (format note + loop guard, no method).

  SCORES=scores_v3.jsonl python3 scripts/analysis/order_analysis4.py results/v3/cumulative
Prints: subset scores, the gain of adding M4 to each subset of {M1,M2,M3}, chains, all 24 orders,
Shapley values (order-free contribution) and pairwise interactions with M4.
"""
import itertools, json, os, statistics as st, sys
SCORES = os.environ.get("SCORES", "scores_v3.jsonl")
B = sys.argv[1]
M = ["gemma4-e4b", "gemma4-12b", "qwen3-8b", "qwen3-14b", "midm2-mini", "midm2-base"]
RUNS = [1, 2, 3]
SUB = {"": "C0sg", "1": "C1sg", "2": "m2", "3": "m3", "12": "C2sg", "13": "m13", "23": "m23",
       "123": "C3s", "4": "m4", "14": "m14", "24": "m24", "34": "m34", "124": "m124",
       "134": "m134", "234": "m234", "1234": "m1234"}
NAME = {"1": "M1 도구", "2": "M2 세로드립", "3": "M3 예시", "4": "M4 VLM"}
avg = lambda xs: sum(xs) / len(xs)
ms = lambda xs: f"{avg(xs):+.3f}±{st.stdev(xs):.3f}"
key = lambda s: "".join(sorted(s))
lab = lambda s: "{" + ",".join("M" + x for x in key(s)) + "}" if s else "{-}"
cache = {}


def sc(r, c, m):
    if (r, c, m) not in cache:
        cache[(r, c, m)] = [json.loads(l) for l in open(f"{B}/run{r}/{c}/{m}/{SCORES}", encoding="utf-8")]
    return cache[(r, c, m)]


def val(sub, r, models=M, typ=None, k="score"):
    return avg([avg([x[k] for x in sc(r, SUB[key(sub)], m) if typ is None or x["type"] == typ])
                for m in models])


def up(a, b):
    """models whose run-mean score is higher in subset b than in a"""
    return sum(avg([val(b, r, [m]) for r in RUNS]) > avg([val(a, r, [m]) for r in RUNS]) for m in M)


print("== 16 subsets: 6-model Score mean±SD over runs; types T1..T5 (run mean)")
for s in sorted(SUB, key=lambda s: (len(s), s)):
    v = [val(s, r) for r in RUNS]
    print(f"  {lab(s):18s} ({SUB[s]:5s}) {avg(v):.3f}±{st.stdev(v):.3f}   "
          + " ".join(f"T{t} {avg([val(s, r, typ=t) for r in RUNS]):.3f}" for t in "12345"))

print("\n== adding M4 (vision tool) to each subset of {M1,M2,M3}: gain, models up, gain by type")
for s in ["", "1", "2", "3", "12", "13", "23", "123"]:
    d = [val(s + "4", r) - val(s, r) for r in RUNS]
    print(f"  {lab(s):14s} + M4: {ms(d)}  up {up(s, s + '4')}/6   "
          + " ".join(f"T{t} {avg([val(s + '4', r, typ=t) - val(s, r, typ=t) for r in RUNS]):+.3f}"
                     for t in "12345"))

print("\n== chains (score after each step, models up vs previous step)")
for chain in ["123", "4123", "1234", "1423", "1243"]:
    cur, out = "", [f"{lab('')} {avg([val('', r) for r in RUNS]):.3f}"]
    for x in chain:
        nxt = cur + x
        out.append(f"+M{x} {avg([val(nxt, r) for r in RUNS]):.3f} ({up(cur, nxt)}/6)")
        cur = nxt
    print("  " + " -> ".join(out))


def shapley(x, r, **kw):
    tot = 0
    for order in itertools.permutations("1234"):
        before = "".join(order[:order.index(x)])
        tot += val(before + x, r, **kw) - val(before, r, **kw)
    return tot / 24


print("\n== gain of each method by position over the 24 orders (mean over runs): min / mean / max")
for x in "1234":
    gains = []
    for order in itertools.permutations("1234"):
        before = "".join(order[:order.index(x)])
        gains.append(avg([val(before + x, r) - val(before, r) for r in RUNS]))
    print(f"  {NAME[x]:10s} min {min(gains):+.3f}  mean {avg(gains):+.3f}  max {max(gains):+.3f}"
          f"   (negative in {sum(g < 0 for g in gains)}/24 orders)")

print("\n== order-free contribution (Shapley over 24 orders)")
for x in "1234":
    v = [shapley(x, r) for r in RUNS]
    first = [val(x, r) - val("", r) for r in RUNS]
    last = [val("1234", r) - val("1234".replace(x, ""), r) for r in RUNS]
    print(f"  {NAME[x]:10s} Shapley {ms(v)}   added first {ms(first)}   added last {ms(last)}")
print("\n== Shapley by type")
for x in "1234":
    print(f"  {NAME[x]:10s} " + " ".join(f"T{t} {avg([shapley(x, r, typ=t) for r in RUNS]):+.3f}" for t in "12345"))
print("\n== Shapley by model")
for x in "1234":
    print(f"  {NAME[x]:10s} " + " ".join(f"{m[:10]} {avg([shapley(x, r, models=[m]) for r in RUNS]):+.3f}" for m in M))
print("\n== pairwise interaction (gain of A with B present - without B, nothing else)")
for a, b in itertools.combinations("1234", 2):
    d = [(val(a + b, r) - val(b, r)) - (val(a, r) - val("", r)) for r in RUNS]
    print(f"  M{a} x M{b}  {ms(d)}")
print("\n== x / C components, 6-model mean (run mean)")
for s in ["", "4", "1", "14", "123", "1234"]:
    print(f"  {lab(s):18s} x {avg([val(s, r, k='x') for r in RUNS]):.3f}  C {avg([val(s, r, k='C') for r in RUNS]):.3f}"
          f"  Rt {avg([val(s, r, k='Rt') for r in RUNS]):.3f}")
