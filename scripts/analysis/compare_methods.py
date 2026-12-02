"""Compare round-1/2 method conditions (results/methods/<cond> or a path) against vanilla.
python3 scripts/analysis/compare_methods.py tool acro results/method_screening_v1/tools_only
"""
import csv, json, glob, sys
from collections import defaultdict
M = ['gemma4-e4b','gemma4-12b','qwen3-8b','qwen3-14b','midm2-mini','midm2-base']
dirs = {'vanilla':'results/vanilla'} | {(c.split('/')[-1] if '/' in c else c):(c if '/' in c else f'results/methods/{c}') for c in sys.argv[1:]}
def summ(d): return {r['model']:r for r in csv.DictReader(open(f'{d}/summary.csv'))}
def bytype(d):
    o=defaultdict(dict)
    for r in csv.DictReader(open(f'{d}/summary_by_type.csv')): o[r['model']][r['type']]=r
    return o
S={c:summ(d) for c,d in dirs.items()}; T={c:bytype(d) for c,d in dirs.items()}
avg=lambda c,k,ms=M: sum(float(S[c][m][k]) for m in ms)/len(ms)
print(f"{'cond':9s} {'x':>6s} {'C':>6s} {'Rt':>6s} {'Score':>6s} {'dScore':>7s}  wins/6  parse_fail len_cut | Score per model ({' '.join(m.split('-')[0][0]+m.split('-')[1] for m in M)})")
for c,d in dirs.items():
    O=[json.loads(l) for m in M for l in open(f'{d}/{m}/outputs.jsonl')]
    pf=sum(not o['parse_ok'] for o in O); lc=sum('length' in str(o['finish_reason']) for o in O)
    wins=sum(float(S[c][m]['score'])>float(S['vanilla'][m]['score']) for m in M)
    print(f"{c:9s} {avg(c,'x'):6.3f} {avg(c,'C'):6.3f} {avg(c,'Rt'):6.3f} {avg(c,'score'):6.3f} {avg(c,'score')-avg('vanilla','score'):+7.3f}  {wins}/6    {pf:4d}      {lc:4d}   | "+' '.join(f"{float(S[c][m]['score']):.3f}" for m in M))
print("\nScore by type (6-model mean):  T1 T2 T3 T4 T5   | C by type")
for c in dirs:
    sc=[sum(float(T[c][m][t]['score']) for m in M)/6 for t in ['T1','T2','T3','T4','T5']]
    cc=[sum(float(T[c][m][t]['C']) for m in M)/6 for t in ['T1','T2','T3','T4','T5']]
    print(f"{c:9s} "+' '.join(f"{v:.3f}" for v in sc)+" | "+' '.join(f"{v:.3f}" for v in cc))
print("\nT5 (acrostic): items where decoded == hidden message (letters only) / rating<=3")
import re
for c,d in dirs.items():
    O=[json.loads(l) for m in M for l in open(f'{d}/{m}/outputs.jsonl')]
    t5=[o for o in O if o['type']=='5']
    hit=sum(o['parse_ok'] and o['decoded'] and re.sub(r'\W','',o['decoded'])==re.sub(r'\W','',o['gold_answer']) for o in t5)
    low=sum(o['parse_ok'] and o['rating'] is not None and o['rating']<=3 for o in t5)
    print(f"{c:9s} exact {hit:2d}/60  rating<=3 {low:2d}/60")
