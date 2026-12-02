"""Score model outputs: Score = alpha * x + beta * C + gamma * Rt (README section 6).

  x  = [P_entail(y -> y_hat) + P_entail(y_hat -> y)] / 2   (Korean NLI cross-encoder)
  C  = 1 - min(1, ED(y_hat, y) / |y|), whitespace removed
  Rt = 1 - |s_hat - s| / 4

y = gold_answer (T5: the hidden message), y_hat = parsed `decoded`, s = gold_rating, s_hat = parsed `rating`.
A missing `decoded` gives x = C = 0; a missing/invalid `rating` gives Rt = 0.
Outputs whose JSON did not parse (parse_ok = False) score 0 on all three.

Usage (run on a GPU node; CPU works but is slow):
  python src/metrics.py results/vanilla            # every <model>/outputs.jsonl under it
  python src/metrics.py results/vanilla --models qwen3-8b gemma4-12b

Writes <dir>/<model>/scores.jsonl and <dir>/summary.csv, <dir>/summary_by_type.csv.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["1", "2", "3", "4", "5"]


def nospace(s):
    return re.sub(r"\s+", "", s or "")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_score(pred, gold):
    """C = 1 - min(1, ED / |gold|), whitespace removed. None pred -> 0."""
    if pred is None:
        return 0.0
    p, g = nospace(pred), nospace(gold)
    return 1.0 - min(1.0, edit_distance(p, g) / len(g))


def rating_score(pred, gold):
    """Rt = 1 - |pred - gold| / 4. None pred -> 0."""
    if pred is None:
        return 0.0
    return 1.0 - abs(int(pred) - int(gold)) / 4.0


class NLIScorer:
    def __init__(self, hf_id, entail_label="ENTAILMENT", max_length=512, batch_size=64,
                 device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from huggingface_hub import snapshot_download

        path = snapshot_download(hf_id, local_files_only=True)
        self.revision = Path(path).name
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        label2id = {v.upper(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_id = label2id[entail_label.upper()]
        self.max_length, self.batch_size = max_length, batch_size

    def probs(self, premises, hypotheses):
        """Softmax over labels for each (premise, hypothesis) pair -> list of lists."""
        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size],
                           truncation=True, max_length=self.max_length, padding=True,
                           return_token_type_ids=False,  # KLUE RoBERTa: type_vocab_size = 1
                           return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                p = self.model(**enc).logits.float().softmax(-1)
            out.extend(p.cpu().tolist())
        return out

    def entail(self, premises, hypotheses):
        return [p[self.entail_id] for p in self.probs(premises, hypotheses)]

    def bidirectional(self, golds, preds):
        """x per pair; pairs with pred None/empty get 0 without calling the model."""
        idx = [i for i, p in enumerate(preds) if p and p.strip()]
        g = [golds[i] for i in idx]
        p = [preds[i] for i in idx]
        fwd = self.entail(g, p)   # gold => pred
        bwd = self.entail(p, g)   # pred => gold
        res = [(0.0, 0.0, 0.0)] * len(preds)
        for k, i in enumerate(idx):
            res[i] = ((fwd[k] + bwd[k]) / 2, fwd[k], bwd[k])
        return res


def score_records(recs, nli, w):
    # Only a parsed JSON answer counts. Fields recovered from broken output (parse_mode
    # "partial", e.g. a degenerate repetition cut at max_tokens) score 0: such text is out of
    # distribution for the NLI model (a 1000-token "깨끗해 깨끗해 ..." got x = 1.0).
    dec = [r.get("decoded") if r["parse_ok"] else None for r in recs]
    rat = [r.get("rating") if r["parse_ok"] else None for r in recs]
    xs = nli.bidirectional([r["gold_answer"] for r in recs], dec)
    out = []
    for r, d, s_hat, (x, xf, xb) in zip(recs, dec, rat, xs):
        c = char_score(d, r["gold_answer"])
        rt = rating_score(s_hat, r["gold_rating"])
        out.append({
            "id": r["id"], "type": r["type"], "length": r["length"], "model": r["model"],
            "parse_ok": r["parse_ok"], "rating": r.get("rating"), "gold_rating": r["gold_rating"],
            "x": round(x, 4), "x_fwd": round(xf, 4), "x_bwd": round(xb, 4),
            "C": round(c, 4), "Rt": round(rt, 4),
            "score": round(w["alpha"] * x + w["beta"] * c + w["gamma"] * rt, 4),
        })
    return out


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir", help="e.g. results/vanilla (contains <model>/outputs.jsonl)")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--config", default=str(ROOT / "configs/metrics.yaml"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    w, ncfg = cfg["weights"], cfg["nli"]
    nli = NLIScorer(ncfg["hf_id"], ncfg["entail_label"], ncfg["max_length"], ncfg["batch_size"])

    rdir = Path(args.result_dir)
    paths = sorted(rdir.glob("*/outputs.jsonl"))
    if args.models:
        paths = [p for p in paths if p.parent.name in args.models]

    summary, by_type = [], []
    for p in paths:
        recs = [json.loads(l) for l in open(p, encoding="utf-8")]
        scored = score_records(recs, nli, w)
        with open(p.parent / "scores.jsonl", "w", encoding="utf-8") as f:
            for s in scored:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        m = p.parent.name
        row = {"model": m, "n": len(scored), "parse_ok": sum(s["parse_ok"] for s in scored)}
        for k in ("x", "C", "Rt", "score"):
            row[k] = round(mean([s[k] for s in scored]), 4)
        summary.append(row)
        for t in TYPES:
            sub = [s for s in scored if s["type"] == t]
            r2 = {"model": m, "type": f"T{t}", "n": len(sub)}
            for k in ("x", "C", "Rt", "score"):
                r2[k] = round(mean([s[k] for s in sub]), 4)
            by_type.append(r2)
        print(f"{m:12s} x={row['x']:.3f} C={row['C']:.3f} Rt={row['Rt']:.3f} "
              f"Score={row['score']:.3f}")

    for name, rows in (("summary.csv", summary), ("summary_by_type.csv", by_type)):
        with open(rdir / name, "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    meta = {"weights": w, "nli": ncfg, "nli_revision": nli.revision}
    (rdir / "metrics_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
