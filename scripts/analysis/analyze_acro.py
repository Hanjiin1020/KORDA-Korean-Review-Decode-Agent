"""Offline comparison of acrostic decision rules from logged steps (no regeneration).

python3 scripts/analysis/analyze_acro.py results/cumulative/run1 results/acro_fp/cumulative/run1 [C2 C3 ...]
"""
import json
import sys
from pathlib import Path

M = ["gemma4-e4b", "gemma4-12b", "qwen3-8b", "qwen3-14b", "midm2-mini", "midm2-base"]
RULES = {
    "a: meaningful & gap>=2 (used)": lambda c: c["meaningful"] and c["phrase"] and _gap(c, 2),
    "b: gap>=2 only": lambda c: _gap(c, 2),
    "c: meaningful only": lambda c: c["meaningful"] and bool(c["phrase"]),
    "d: meaningful or gap>=3": lambda c: (c["meaningful"] and bool(c["phrase"])) or _gap(c, 3),
}


def _gap(c, k):
    g = c.get("rating_gap")
    return g is not None and g >= k


def checks(path, cond, model):
    f = Path(path) / cond / model / "outputs.jsonl"
    out = []
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        for s in r["steps"]:
            if s.get("step") == "acrostic_check":
                out.append((r, s))
    return out


bench, fp = sys.argv[1], sys.argv[2]
for cond in (sys.argv[3:] or ["C2", "C3"]):
    print(f"\n== {cond}: T5 detected /10 | false positives /12 (per model), totals")
    for name, rule in RULES.items():
        row, tt, tf = [], 0, 0
        for m in M:
            t5 = sum(bool(rule(s)) for r, s in checks(bench, cond, m) if r["type"] == "5")
            fpn = sum(bool(rule(s)) for r, s in checks(fp, cond, m))
            row.append(f"{t5:2d}/{fpn:<2d}")
            tt += t5
            tf += fpn
        print(f"  {name:30s} " + "  ".join(row) + f"   | T5 {tt}/60  FP {tf}/72")
print("\nmodels:", M)
