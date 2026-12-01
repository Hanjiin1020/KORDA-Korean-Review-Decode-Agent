"""Re-apply src/parse.py to saved outputs (no re-generation).

Use after changing the parser:
  python src/reparse.py results/vanilla/*/outputs.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse import parse_response  # noqa: E402

for path in sys.argv[1:]:
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    changed = 0
    for r in recs:
        new = parse_response(r["raw_output"])
        changed += any(r.get(k) != v for k, v in new.items())
        r.update(new)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(recs)} records, {changed} changed")
