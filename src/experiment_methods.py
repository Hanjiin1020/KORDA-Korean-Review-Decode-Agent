"""Method screening (development stage, results/method_screening_v1). All item-specific prompts use only input text."""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from decode_tools import inspect_text
from infer import GOLD_COLS, check_prompt, git_commit, load_items
from method_prompts import medoid, messages, public_answer
from parse import parse_response

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(ROOT / "results/method_screening_v1"))
    ap.add_argument("--data", default=str(ROOT / "data/dataset.csv"))
    ap.add_argument("--ids")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    mcfg, eng, dec = cfg["models"][args.model], cfg["engine"], cfg["decoding"]
    items = load_items(args.data, args.ids.split(",") if args.ids else None)
    fingerprints = {str(p.relative_to(ROOT)): digest(p) for p in [
        ROOT / "src/decode_tools.py", ROOT / "src/method_prompts.py",
        ROOT / "src/experiment_methods.py", ROOT / "src/parse.py", ROOT / "src/infer.py",
        ROOT / "knowledge/decoding_grammar.txt", ROOT / "configs/method_screening.json",
        ROOT / "configs/models.yaml", ROOT / "configs/prompts/vanilla_system.txt"]}
    data_hash = digest(args.data)
    evidence = [inspect_text(r["obfuscated_text"]) for r in items]
    outroot = Path(args.out)
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    import transformers
    import vllm
    from vllm import LLM, SamplingParams
    model_path = snapshot_download(mcfg["hf_id"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    started = time.time()
    llm = LLM(model=model_path, tokenizer=model_path, dtype=eng["dtype"],
              max_model_len=eng["max_model_len"],
              gpu_memory_utilization=eng["gpu_memory_utilization"],
              enforce_eager=eng["enforce_eager"], seed=dec["seed"],
              **mcfg.get("engine_kwargs", {}))
    load_s = time.time() - started
    sp = SamplingParams(temperature=dec["temperature"], top_p=dec["top_p"],
                        max_tokens=dec["max_tokens"], seed=dec["seed"])
    saved = {}

    def save(condition, records, elapsed, dependencies):
        folder = outroot / condition / args.model
        folder.mkdir(parents=True, exist_ok=True)
        if args.resume and (folder / "meta.json").exists():
            existing = [json.loads(l) for l in (folder / "outputs.jsonl").read_text().splitlines()]
            assert existing == records, f"Refusing changed output overwrite: {folder}"
            saved[condition] = existing
            return existing
        tmp = folder / "outputs.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        tmp.replace(folder / "outputs.jsonl")
        meta = {"condition": condition, "model": args.model, "hf_id": mcfg["hf_id"],
                "revision": Path(model_path).name, "decoding": dec, "engine": eng,
                "engine_kwargs": mcfg.get("engine_kwargs", {}),
                "chat_template_kwargs": mcfg.get("chat_template_kwargs", {}),
                "n_items": len(items), "item_ids": [r["id"] for r in items],
                "data_sha256": data_hash, "source_sha256": fingerprints,
                "vllm": vllm.__version__, "transformers": transformers.__version__,
                "git_commit": git_commit(), "host": os.uname().nodename,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
                "time_load_s_shared": load_s, "time_stage_s": elapsed,
                "dependencies": dependencies,
                "finished_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")}
        tmp = folder / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(folder / "meta.json")
        saved[condition] = records
        print(f"DONE {args.model} {condition}: {len(records)} items, {elapsed:.1f}s", flush=True)
        return records

    def generate(condition, prompt_condition, with_tools=False, strategy=None,
                 previous=None, candidate_names=None, dependencies=None):
        dependencies = dependencies or []
        folder = outroot / condition / args.model
        cached = None
        if (folder / "meta.json").exists():
            old = json.loads((folder / "meta.json").read_text())
            if not args.resume:
                raise RuntimeError(f"Refusing overwrite: {folder}; use --resume")
            assert old["data_sha256"] == data_hash
            assert old["item_ids"] == [r["id"] for r in items]
            assert old["revision"] == Path(model_path).name
            assert old["decoding"] == dec and old["engine"] == eng
            assert old["chat_template_kwargs"] == mcfg.get("chat_template_kwargs", {})
            cached = [json.loads(l) for l in (folder / "outputs.jsonl").read_text().splitlines()]
        rendered, all_ids, all_checks = [], [], []
        for i, r in enumerate(items):
            msgs = messages(r["obfuscated_text"], prompt_condition,
                            evidence=evidence[i] if with_tools else None, strategy=strategy,
                            previous=public_answer(saved[previous][i]) if previous else None,
                            candidates=[public_answer(saved[n][i]) for n in candidate_names] if candidate_names else None)
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                          **mcfg.get("chat_template_kwargs", {}))
            ids = tok(txt, add_special_tokens=False)["input_ids"]
            if len(ids) + dec["max_tokens"] > eng["max_model_len"]:
                raise RuntimeError(f"Prompt too long: {condition} {r['id']} {len(ids)}")
            rendered.append(txt)
            all_ids.append(ids)
            all_checks.append(check_prompt(txt, msgs[0]["content"], r["obfuscated_text"], args.model))
        if cached is not None:
            # A fix to another stage must not silently change a reused condition.
            assert [r["prompt_rendered"] for r in cached] == rendered, f"Changed prompts: {condition}"
            assert [r["tool_trace"] for r in cached] == (evidence if with_tools else [None] * len(items))
            saved[condition] = cached
            print(f"REUSE {args.model} {condition}: exact prompts and tools verified", flush=True)
            return cached
        start = time.time()
        outs = llm.generate([{"prompt_token_ids": ids} for ids in all_ids], sp)
        elapsed = time.time() - start
        records = []
        for i, (r, txt, ids, chk, output) in enumerate(zip(items, rendered, all_ids, all_checks, outs)):
            c = output.outputs[0]
            # Attach gold/group metadata AFTER generation, never pass to inference.
            rec = {k: r[k] for k in GOLD_COLS}
            rec["gold_rating"] = int(rec["gold_rating"])
            rec.update({"condition": condition, "model": args.model, "input": r["obfuscated_text"],
                        "prompt_rendered": txt, "prompt_checks": chk,
                        "n_prompt_tokens": len(ids), "n_output_tokens": len(c.token_ids),
                        "raw_output": c.text, "finish_reason": c.finish_reason,
                        "tool_trace": evidence[i] if with_tools else None,
                        "dependencies": dependencies,
                        "cost_prompt_tokens": len(ids) + sum(saved[n][i]["n_prompt_tokens"] for n in dependencies),
                        "cost_output_tokens": len(c.token_ids) + sum(saved[n][i]["n_output_tokens"] for n in dependencies),
                        "llm_calls": len(dependencies) + 1})
            rec.update(parse_response(c.text))
            records.append(rec)
        return save(condition, records, elapsed, dependencies)

    generate("hint", "hint")
    generate("grammar", "grammar")
    generate("tools_only", "tools_only", with_tools=True)
    generate("grammar_tools", "grammar_tools", with_tools=True)
    generate("_refine2", "refine3", with_tools=True, previous="grammar_tools", dependencies=["grammar_tools"])
    generate("refine3", "refine3", with_tools=True, previous="_refine2", dependencies=["grammar_tools", "_refine2"])
    generate("_candidate1", "candidate", with_tools=True, strategy=0)
    generate("_candidate2", "candidate", with_tools=True, strategy=1)
    names = ["grammar_tools", "_candidate1", "_candidate2"]
    records = []
    start = time.time()
    for i in range(len(items)):
        candidates = [saved[n][i] for n in names]
        index = medoid(candidates)
        rec = dict(candidates[index])
        rec.update({"condition": "multi3_medoid", "selected_candidate": index,
                    "candidate_answers": [public_answer(c) for c in candidates],
                    "dependencies": names, "llm_calls": 3,
                    "cost_prompt_tokens": sum(c["n_prompt_tokens"] for c in candidates),
                    "cost_output_tokens": sum(c["n_output_tokens"] for c in candidates)})
        records.append(rec)
    save("multi3_medoid", records, time.time() - start, names)
    generate("multi3_judge", "multi3_judge", with_tools=True, candidate_names=names, dependencies=names)


if __name__ == "__main__":
    main()
