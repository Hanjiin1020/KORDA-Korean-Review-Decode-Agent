"""v3 채점: Score = 0.4 x + 0.4 C + 0.2 Rt_bin

x, C는 v1(src/metrics.py)과 같다. Rt만 호/불호 이진 판별로 바꾼다.

문항별
  예측 라벨 p̂ (1 = 호, 0 = 불호):
    - 출력에 `label`(0/1, 또는 "호"/"불호")이 있으면 그것을 쓴다 (fewshot_v3 형식)
    - 없으면 v1 형식의 별점 ŝ에서 환산한다: ŝ >= 4 → 1(호), ŝ <= 3 → 0(불호)
      (--neutral-as-like 를 주면 ŝ = 3 도 호로 본다. 임계값에 따른 차이를 보는 용도)
  Rt_bin = 1 if p̂ == p else 0.   파싱 실패는 v1처럼 x, C, Rt 모두 0

모델·조건 요약 (summary_v3.csv)
  Rt     = 문항 평균 = 정확도. 클래스가 호 20 : 불호 30이라 "항상 불호"만 답해도 0.60이다
  BA     = 균형 정확도 = (호 재현율 + 불호 재현율) / 2.   상수 답 기준선 0.50
  MCC    = Matthews 상관계수. 상수 답이면 0, 완벽하면 1
  pos_miss = 긍정 문항(P01~P05, 20개) 중 불호로 답한 비율: "변형된 글이면 불만"이라는 지름길 검출
  t5_fooled = 5유형(10개) 중 호로 답한 비율: 겉뜻(칭찬)에 속은 비율

  python data/v3/score_v3.py results/v3/cumulative/run1/C0
  python data/v3/score_v3.py results/v3/cumulative
쓰는 파일: <조건 폴더>/<model>/scores_v3.jsonl, <조건 폴더>/summary_v3.csv, summary_v3_by_type.csv
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/v3/dataset_v3.csv"
TYPES = ["1", "2", "3", "4", "5"]


def pred_label(rec, neutral_as_like=False):
    """출력 한 건에서 p̂(0/1)을 얻는다. 없으면 None."""
    if not rec.get("parse_ok"):
        return None
    lab = rec.get("label")
    if lab is not None:
        if isinstance(lab, str):
            lab = lab.strip()
            if lab in ("호", "like", "positive"):
                return 1
            if lab in ("불호", "dislike", "negative"):
                return 0
            if lab in ("0", "1"):
                return int(lab)
            return None
        return int(lab) if lab in (0, 1) else None
    s = rec.get("rating")
    if s is None:
        return None
    s = int(s)
    return 1 if s >= (3 if neutral_as_like else 4) else 0


def rt_bin(p_hat, p):
    return 0.0 if p_hat is None else float(p_hat == p)


def binary_stats(pairs):
    """pairs: [(p_hat 또는 None, p)]. None은 틀린 답으로 센다 (정답의 반대로 둔다)."""
    pp = [(1 - p if h is None else h, p) for h, p in pairs]
    tp = sum(h == 1 and p == 1 for h, p in pp)
    tn = sum(h == 0 and p == 0 for h, p in pp)
    fp = sum(h == 1 and p == 0 for h, p in pp)
    fn = sum(h == 0 and p == 1 for h, p in pp)
    rec1 = tp / (tp + fn) if tp + fn else float("nan")
    rec0 = tn / (tn + fp) if tn + fp else float("nan")
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"BA": (rec1 + rec0) / 2, "MCC": (tp * tn - fp * fn) / den if den else 0.0,
            "recall_like": rec1, "recall_dislike": rec0}


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def score_dir(cond_dir, nli, w, gold, neutral_as_like):
    from metrics import char_score
    paths = sorted(Path(cond_dir).glob("*/outputs.jsonl"))
    summary, by_type = [], []
    for p in paths:
        recs = [json.loads(l) for l in open(p, encoding="utf-8")]
        dec = [r.get("decoded") if r["parse_ok"] else None for r in recs]
        xs = nli.bidirectional([r["gold_answer"] for r in recs], dec)
        scored = []
        for r, d, (x, xf, xb) in zip(recs, dec, xs):
            g = gold[r["id"]]
            ph = pred_label(r, neutral_as_like)
            c = char_score(d, r["gold_answer"])
            rt = rt_bin(ph, g["label"])
            scored.append({
                "id": r["id"], "type": r["type"], "source_id": g["source_id"], "model": r["model"],
                "parse_ok": r["parse_ok"], "rating": r.get("rating"), "label": r.get("label"),
                "pred_label": ph, "gold_label": g["label"],
                "x": round(x, 4), "x_fwd": round(xf, 4), "x_bwd": round(xb, 4), "C": round(c, 4),
                "Rt": rt, "score": round(w["alpha"] * x + w["beta"] * c + w["gamma"] * rt, 4),
            })
        with open(p.parent / "scores_v3.jsonl", "w", encoding="utf-8") as f:
            for s in scored:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        m = p.parent.name
        row = {"model": m, "n": len(scored), "parse_ok": sum(s["parse_ok"] for s in scored)}
        for k in ("x", "C", "Rt", "score"):
            row[k] = round(mean(s[k] for s in scored), 4)
        st = binary_stats([(s["pred_label"], s["gold_label"]) for s in scored])
        row.update({k: round(v, 4) for k, v in st.items()})
        pos = [s for s in scored if s["source_id"].startswith("P")]
        t5 = [s for s in scored if s["type"] == "5"]
        row["pos_miss"] = round(mean(s["pred_label"] != 1 for s in pos), 4)
        row["t5_fooled"] = round(mean(s["pred_label"] == 1 for s in t5), 4)
        summary.append(row)
        for t in TYPES:
            sub = [s for s in scored if s["type"] == t]
            r2 = {"model": m, "type": f"T{t}", "n": len(sub)}
            for k in ("x", "C", "Rt", "score"):
                r2[k] = round(mean(s[k] for s in sub), 4)
            by_type.append(r2)
        print(f"{cond_dir}  {m:12s} x={row['x']:.3f} C={row['C']:.3f} Rt={row['Rt']:.3f} "
              f"BA={row['BA']:.3f} MCC={row['MCC']:.3f} Score={row['score']:.3f}", flush=True)
    if summary:
        for name, rows in (("summary_v3.csv", summary), ("summary_v3_by_type.csv", by_type)):
            with open(Path(cond_dir) / name, "w", encoding="utf-8", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)


def load_gold():
    with open(DATA, encoding="utf-8", newline="") as f:
        return {r["id"]: {"label": int(r["gold_label"]), "source_id": r["source_id"]}
                for r in csv.DictReader(f)}


def baselines():
    """모델 없이 상수 답을 낼 때의 값 (python data/v3/score_v3.py --baselines)."""
    gold = load_gold()
    for c, name in ((0, "항상 불호"), (1, "항상 호")):
        pairs = [(c, g["label"]) for g in gold.values()]
        st = binary_stats(pairs)
        acc = mean(h == p for h, p in pairs)
        print(f"{name}: Rt(정확도) {acc:.2f}  BA {st['BA']:.2f}  MCC {st['MCC']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir", nargs="?")
    ap.add_argument("--config", default=str(ROOT / "configs/metrics.yaml"))
    ap.add_argument("--neutral-as-like", action="store_true",
                    help="별점 3도 호로 본다 (기본: 4 이상만 호)")
    ap.add_argument("--baselines", action="store_true")
    args = ap.parse_args()
    if args.baselines:
        baselines()
        return
    import yaml
    sys.path.insert(0, str(ROOT / "src"))
    from metrics import NLIScorer
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    w, ncfg = cfg["weights"], cfg["nli"]
    nli = NLIScorer(ncfg["hf_id"], ncfg["entail_label"], ncfg["max_length"], ncfg["batch_size"])
    root = Path(args.result_dir)
    for d in sorted({p.parent.parent for p in root.rglob("outputs.jsonl")}):
        score_dir(d, nli, w, load_gold(), args.neutral_as_like)


if __name__ == "__main__":
    main()
