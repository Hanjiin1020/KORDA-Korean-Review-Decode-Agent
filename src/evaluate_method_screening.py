"""Aggregate ONLY scores produced by shared src/metrics.py; no separate scoring.

Run scripts/score_method_screening.sh first, then this script on the login node.
Does not modify the shared board: agent 2 pastes reviewed results into its section.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("x", "C", "Rt", "score")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def average(rows, field):
    return sum(r[field] for r in rows) / len(rows)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results/method_screening_v1"))
    args = ap.parse_args()
    out = Path(args.root)
    conditions = json.loads((ROOT / "configs/method_screening.json").read_text())["conditions"]
    baseline = ROOT / "results/vanilla"
    expected_models = {p.parent.name for p in baseline.glob("*/outputs.jsonl")}
    all_scores, all_raw, inputs = {}, {}, []
    for condition in ["vanilla"] + conditions:
        folder = baseline if condition == "vanilla" else out / condition
        meta = json.loads((folder / "metrics_meta.json").read_text())
        assert meta["weights"] == {"alpha": .4, "beta": .4, "gamma": .2}
        assert meta["nli"]["hf_id"] == "Huffon/klue-roberta-base-nli"
        assert meta["nli_revision"] == "3778d23ecb30a63babb17f5efb37b1493b08d975"
        paths = sorted(folder.glob("*/scores.jsonl"))
        assert {p.parent.name for p in paths} == expected_models
        scored, raw = [], []
        for p in paths:
            s = read_rows(p)
            r = read_rows(p.with_name("outputs.jsonl"))
            assert len(s) == len(r) == 50
            assert [x["id"] for x in s] == [x["id"] for x in r]
            scored.extend(s)
            raw.extend(r)
            inputs.append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        all_scores[condition], all_raw[condition] = scored, raw
    base = all_scores["vanilla"]
    summary, per_model, per_type, quality = [], [], [], []
    for condition in ["vanilla"] + conditions:
        scored, raw = all_scores[condition], all_raw[condition]
        summary.append({"condition": condition, "n": len(scored),
                        **{k: average(scored, k) for k in FIELDS},
                        "delta_score_vs_vanilla": average(scored, "score") - average(base, "score")})
        for model in sorted(expected_models):
            ss = [r for r in scored if r["model"] == model]
            bs = [r for r in base if r["model"] == model]
            per_model.append({"condition": condition, "model": model, "n": len(ss),
                              **{k: average(ss, k) for k in FIELDS},
                              "delta_score_vs_vanilla": average(ss, "score") - average(bs, "score")})
        for t in ["1", "2", "3", "4", "5", "1-4"]:
            ss = [r for r in scored if r["type"] == t or (t == "1-4" and r["type"] != "5")]
            bs = [r for r in base if r["type"] == t or (t == "1-4" and r["type"] != "5")]
            per_type.append({"condition": condition, "type": t, "n": len(ss),
                             **{k: average(ss, k) for k in FIELDS},
                             "delta_score_vs_vanilla": average(ss, "score") - average(bs, "score")})
        prompts = sum(r.get("cost_prompt_tokens", r["n_prompt_tokens"]) for r in raw)
        outputs = sum(r.get("cost_output_tokens", r["n_output_tokens"]) for r in raw)
        quality.append({"condition": condition, "n": len(raw),
                        "json_parsed": sum(bool(r["parse_ok"]) for r in raw),
                        "missing_decoded": sum(not r.get("decoded") for r in raw),
                        "missing_rating": sum(r.get("rating") is None for r in raw),
                        "final_output_hit_token_limit": sum(r["finish_reason"] == "length" for r in raw),
                        "mean_llm_calls": sum(r.get("llm_calls", 1) for r in raw) / len(raw),
                        "mean_prompt_tokens": prompts / len(raw),
                        "mean_output_tokens": outputs / len(raw),
                        "mean_total_tokens": (prompts + outputs) / len(raw)})
    write_csv(out / "comparison.csv", summary)
    write_csv(out / "comparison_by_model.csv", per_model)
    write_csv(out / "comparison_by_type.csv", per_type)
    write_csv(out / "quality_cost.csv", quality)
    meta = {"created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
            "scoring": "src/metrics.py (parse_ok=False makes x, C and Rt zero; remaining missing fields score zero individually)",
            "weights_x_C_Rt": [.4, .4, .2], "n_per_condition": 300,
            "evaluator_sha256": hashlib.sha256((ROOT / "src/metrics.py").read_bytes()).hexdigest(),
            "metrics_config_sha256": hashlib.sha256((ROOT / "configs/metrics.yaml").read_bytes()).hexdigest(),
            "source_scores": inputs,
            "warning": "Exploratory fixed-benchmark comparison. No final method selection by agent 2. Cost includes all standalone calls; shared calls reused operationally."}
    (out / "comparison_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("| 조건 | x | C | Rt | Score | Δ vanilla |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in summary:
        print(f"| {r['condition']} | {r['x']:.4f} | {r['C']:.4f} | {r['Rt']:.4f} | {r['score']:.4f} | {r['delta_score_vs_vanilla']:+.4f} |")


if __name__ == "__main__":
    main()
