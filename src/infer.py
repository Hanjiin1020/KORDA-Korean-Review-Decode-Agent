"""Run one model over the dataset with vLLM and save raw + parsed outputs.

Each item is an independent single-turn chat (fresh context):
  system = configs/prompts/<prompt>.txt, user = obfuscated_text (unchanged, no NFKC).

Outputs (in <out>/<short>/):
  outputs.jsonl  one line per item: rendered prompt, raw response, parsed fields, gold
  meta.json      model, revision, decoding, versions, timing, prompt check results

Example:
  python src/infer.py --model qwen3-8b --out results/vanilla
  python src/infer.py --model qwen3-8b --out logs/smoke --ids T1-06,T2-03,T5-01
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse import parse_response  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLD_COLS = ["id", "type", "length", "source_id", "gold_answer", "gold_rating"]


def load_items(path, ids=None, limit=None):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if ids:
        want = set(ids)
        rows = [r for r in rows if r["id"] in want]
        missing = want - {r["id"] for r in rows}
        if missing:
            sys.exit(f"unknown ids: {sorted(missing)}")
    if limit:
        rows = rows[:limit]
    return rows


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return None


def check_prompt(rendered, system_prompt, user_text, short):
    """Sanity checks on the rendered chat prompt (system applied, thinking off)."""
    checks = {
        "system_in_prompt": system_prompt.strip().splitlines()[0] in rendered,
        "user_in_prompt": user_text in rendered,
        "gemma_think_token": "<|think|>" in rendered,
    }
    if short.startswith("qwen3"):
        # Qwen3 with enable_thinking=False pre-fills an empty think block.
        checks["qwen_empty_think_prefill"] = rendered.rstrip().endswith("<think>\n\n</think>")
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="short name in configs/models.yaml")
    ap.add_argument("--config", default=str(ROOT / "configs/models.yaml"))
    ap.add_argument("--prompt", default="vanilla_system", help="name in configs/prompts/")
    ap.add_argument("--data", default=str(ROOT / "data/dataset.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/vanilla"))
    ap.add_argument("--ids", default=None, help="comma-separated item ids")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    mcfg = cfg["models"][args.model]
    dec, eng = cfg["decoding"], cfg["engine"]
    system_prompt = (ROOT / "configs/prompts" / f"{args.prompt}.txt").read_text(encoding="utf-8")
    items = load_items(args.data, args.ids.split(",") if args.ids else None, args.limit)

    from transformers import AutoTokenizer
    import vllm
    from vllm import LLM, SamplingParams
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(mcfg["hf_id"], local_files_only=True)
    revision = Path(model_path).name
    tok = AutoTokenizer.from_pretrained(model_path)

    # Render prompts ourselves and pass token ids, so vLLM does not add a second BOS.
    rendered, token_ids, checks = [], [], []
    for r in items:
        msgs = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": r["obfuscated_text"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       **mcfg.get("chat_template_kwargs", {}))
        rendered.append(text)
        token_ids.append(tok(text, add_special_tokens=False)["input_ids"])
        checks.append(check_prompt(text, system_prompt, r["obfuscated_text"], args.model))

    t0 = time.time()
    llm = LLM(model=model_path, tokenizer=model_path, dtype=eng["dtype"],
              max_model_len=eng["max_model_len"],
              gpu_memory_utilization=eng["gpu_memory_utilization"],
              enforce_eager=eng["enforce_eager"], seed=dec["seed"],
              **mcfg.get("engine_kwargs", {}))
    t_load = time.time() - t0
    sp = SamplingParams(temperature=dec["temperature"], top_p=dec["top_p"],
                        max_tokens=dec["max_tokens"], seed=dec["seed"])
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": ids} for ids in token_ids], sp)
    t_gen = time.time() - t0

    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for r, text, ids, chk, o in zip(items, rendered, token_ids, checks, outs):
            c = o.outputs[0]
            rec = {k: r[k] for k in GOLD_COLS}
            rec["gold_rating"] = int(r["gold_rating"])
            rec.update({
                "model": args.model,
                "input": r["obfuscated_text"],
                "prompt_rendered": text,
                "prompt_checks": chk,
                "n_prompt_tokens": len(ids),
                "raw_output": c.text,
                "n_output_tokens": len(c.token_ids),
                "finish_reason": c.finish_reason,
            })
            rec.update(parse_response(c.text))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "model": args.model, "hf_id": mcfg["hf_id"], "revision": revision,
        "line": mcfg.get("line"), "pool": mcfg.get("pool"),
        "prompt": args.prompt, "system_prompt": system_prompt,
        "chat_template_kwargs": mcfg.get("chat_template_kwargs", {}),
        "decoding": dec, "engine": eng, "engine_kwargs": mcfg.get("engine_kwargs", {}),
        "n_items": len(items), "item_ids": [r["id"] for r in items],
        "vllm": vllm.__version__, "transformers": __import__("transformers").__version__,
        "git_commit": git_commit(), "host": os.uname().nodename,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "time_load_s": round(t_load, 1), "time_generate_s": round(t_gen, 1),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"[{args.model}] {len(items)} items -> {out_dir} "
          f"(load {t_load:.0f}s, gen {t_gen:.0f}s)")


if __name__ == "__main__":
    main()
