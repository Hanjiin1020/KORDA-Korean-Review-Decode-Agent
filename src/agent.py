"""Run method conditions (single methods on top of vanilla) for one model with vLLM.

Conditions (each = vanilla + one method):
  rulebook  general decoding guide (knowledge/rulebook.md) appended to the system prompt
  tool      deterministic tool output (src/hangul_tools.py) appended to the user message:
            look-alike symbols mapped + letters recombined, and line initials for multi-line input
  fewshot   5 worked examples (knowledge/fewshot.json, none from the test set) as prior turns
  verify    two passes: vanilla answer, then the model checks and revises its own answer
  sc3       3 sampled answers (T=0.7), aggregated: medoid `decoded` (char edit distance),
            median `rating`
  rate2     decompose: vanilla answer, then the rating is re-estimated from `decoded` alone
  acro      decompose: vanilla answer; for multi-line input the tool extracts line initials and
            the model judges whether they form a phrase; if so the phrase becomes `decoded`
            and is rated on its own
  rulebook_guard / fewshot_guard
            base method; outputs that hit max_tokens or do not parse are retried once with
            repetition_penalty 1.15 (greedy)

The model is loaded once and every requested condition is run. Output per condition:
  <out>/<condition>/<model>/outputs.jsonl, meta.json   (same schema as src/infer.py + `steps`)

Example:
  python src/agent.py --model qwen3-8b --conditions rulebook,tool,fewshot,verify,sc3
"""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hangul_tools import line_initials, normalize  # noqa: E402
from infer import GOLD_COLS, check_prompt, git_commit, load_items  # noqa: E402
from metrics import edit_distance, nospace  # noqa: E402
from parse import (_FENCE, _first_object, _loads, normalize_rating,  # noqa: E402
                   parse_response, strip_thinking)

ROOT = Path(__file__).resolve().parents[1]

VERIFY_PROMPT = (
    "Check your answer. Compare your decoded sentence with the original review piece by piece: "
    "does every part of it correspond to characters that are actually written (by sound or by "
    "shape)? Did you guess anything the text does not support, or skip part of the original? "
    "Is the decoded sentence natural Korean, and does the rating match its meaning? "
    "Fix anything that is wrong, then output only the final JSON object with the same keys."
)


RATE_SYSTEM = (
    "You will be given what a guest wrote in a review of an accommodation, in plain Korean.\n"
    "Answer with a JSON object with exactly this key:\n"
    '{\n  "rating": the star rating the guest would give, an integer from 1 to 5\n}\n'
    "Output only the JSON object."
)
ACRO_SYSTEM = (
    "You will be given a string of Korean characters. Decide whether it reads as a meaningful "
    "Korean word or phrase (spaces may be missing).\n"
    "Answer with a JSON object with exactly these keys:\n"
    '{\n  "meaningful": true or false,\n'
    '  "phrase": "the word or phrase with natural spacing, or an empty string"\n}\n'
    "Output only the JSON object."
)
GUARD_PENALTY = 1.15   # repetition_penalty for the retry of looping / unparseable outputs


def parse_json(raw):
    """Generic JSON object extraction (same order as parse.py), or None."""
    text, _ = strip_thinking(raw or "")
    obj = _loads(text)
    if obj is None:
        m = _FENCE.search(text)
        obj = _loads(m.group(1).strip()) if m else None
    return obj if obj is not None else _first_object(text)


def is_multiline(text):
    return len([l for l in text.splitlines() if l.strip()]) >= 2


def tool_block(text):
    lines = [l for l in text.splitlines() if l.strip()]
    norm = normalize(text)
    out = ["Review:", text, "", "[Tool output: hangul_normalizer]",
           "- Look-alike symbols mapped to Korean letters and letters recombined into syllables:",
           norm]
    if len(lines) >= 2:
        out += ["- First character of each line, top to bottom: " + line_initials(norm)]
    out += ["(The tool is mechanical and can be wrong. Use it only where it helps.)"]
    return "\n".join(out)


def build_messages(cond, system, text, fewshot):
    cond = cond.removesuffix("_guard")
    if cond == "rulebook":
        rb = (ROOT / "knowledge/rulebook.md").read_text(encoding="utf-8")
        return [{"role": "system", "content": system.rstrip() + "\n\n" + rb},
                {"role": "user", "content": text}]
    if cond == "tool":
        return [{"role": "system", "content": system},
                {"role": "user", "content": tool_block(text)}]
    if cond == "fewshot":
        msgs = [{"role": "system", "content": system}]
        for ex in fewshot:
            msgs.append({"role": "user", "content": ex["input"]})
            msgs.append({"role": "assistant",
                         "content": json.dumps(ex["output"], ensure_ascii=False, indent=2)})
        msgs.append({"role": "user", "content": text})
        return msgs
    # vanilla, verify (pass 1), sc3
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]


def medoid(cands):
    """Index of the candidate with the smallest total CER distance to the others."""
    def dist(a, b):
        a, b = nospace(a), nospace(b)
        return edit_distance(a, b) / max(1, len(a), len(b))
    best = min(range(len(cands)),
               key=lambda i: sum(dist(cands[i], cands[j]) for j in range(len(cands)) if j != i))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conditions", default="rulebook,tool,fewshot,verify,sc3")
    ap.add_argument("--config", default=str(ROOT / "configs/models.yaml"))
    ap.add_argument("--data", default=str(ROOT / "data/dataset.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/methods"))
    ap.add_argument("--ids", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    mcfg, dec, eng = cfg["models"][args.model], cfg["decoding"], cfg["engine"]
    system = (ROOT / "configs/prompts/vanilla_system.txt").read_text(encoding="utf-8")
    fewshot = json.load(open(ROOT / "knowledge/fewshot.json", encoding="utf-8"))
    items = load_items(args.data, args.ids.split(",") if args.ids else None)
    conds = args.conditions.split(",")

    from transformers import AutoTokenizer
    import vllm
    from vllm import LLM, SamplingParams
    from huggingface_hub import snapshot_download

    path = snapshot_download(mcfg["hf_id"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ctk = mcfg.get("chat_template_kwargs", {})

    def render(msgs):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **ctk)
        return text, tok(text, add_special_tokens=False)["input_ids"]

    t0 = time.time()
    llm = LLM(model=path, tokenizer=path, dtype=eng["dtype"], max_model_len=eng["max_model_len"],
              gpu_memory_utilization=eng["gpu_memory_utilization"],
              enforce_eager=eng["enforce_eager"], seed=dec["seed"], **mcfg.get("engine_kwargs", {}))
    t_load = time.time() - t0
    greedy = SamplingParams(temperature=dec["temperature"], top_p=dec["top_p"],
                            max_tokens=dec["max_tokens"], seed=dec["seed"])
    sampled = SamplingParams(n=3, temperature=0.7, top_p=0.95, max_tokens=dec["max_tokens"],
                             seed=dec["seed"])

    def generate(prompts, sp):
        return llm.generate([{"prompt_token_ids": ids} for _, ids in prompts], sp)

    for cond in conds:
        t0 = time.time()
        msgs = [build_messages(cond, system, r["obfuscated_text"], fewshot) for r in items]
        prompts = [render(m) for m in msgs]
        finals, steps = [], [[] for _ in items]

        if cond in ("rulebook", "tool", "fewshot"):
            outs = generate(prompts, greedy)
            for k, o in enumerate(outs):
                c = o.outputs[0]
                finals.append((prompts[k][0], len(prompts[k][1]), c.text, len(c.token_ids),
                               c.finish_reason, parse_response(c.text)))

        elif cond in ("rulebook_guard", "fewshot_guard"):
            # base method; items that loop (hit max_tokens) or do not parse are retried once
            # with a repetition penalty (still greedy)
            outs = generate(prompts, greedy)
            first = [(o.outputs[0], parse_response(o.outputs[0].text)) for o in outs]
            redo = [k for k, (c, p) in enumerate(first)
                    if c.finish_reason == "length" or not p["parse_ok"]]
            retry_sp = SamplingParams(temperature=0.0, max_tokens=dec["max_tokens"],
                                      seed=dec["seed"], repetition_penalty=GUARD_PENALTY)
            again = dict(zip(redo, generate([prompts[k] for k in redo], retry_sp))) if redo else {}
            for k, (c, p) in enumerate(first):
                if k in again:
                    steps[k].append({"step": "first_try", "raw_output": c.text,
                                     "finish_reason": c.finish_reason, **p})
                    c = again[k].outputs[0]
                    p = parse_response(c.text)
                    p["guard_retry"] = True
                finals.append((prompts[k][0], len(prompts[k][1]), c.text, len(c.token_ids),
                               c.finish_reason, p))

        elif cond in ("rate2", "acro"):
            # step 1: vanilla answer
            outs = generate(prompts, greedy)
            draft = [(o.outputs[0], parse_response(o.outputs[0].text)) for o in outs]
            for k, (c, p) in enumerate(draft):
                steps[k].append({"step": "decode", "raw_output": c.text,
                                 "finish_reason": c.finish_reason, **p})
            final_parsed = [dict(p) for _, p in draft]

            if cond == "acro":
                # step 2 (multi-line only): tool extracts line initials, model judges them
                multi = [k for k, r in enumerate(items) if is_multiline(r["obfuscated_text"])]
                inits = {k: line_initials(normalize(items[k]["obfuscated_text"])) for k in multi}
                aprompts = [render([{"role": "system", "content": ACRO_SYSTEM},
                                    {"role": "user", "content": inits[k]}]) for k in multi]
                aouts = dict(zip(multi, generate(aprompts, greedy))) if multi else {}
                rate_for = {}
                for k, o in aouts.items():
                    obj = parse_json(o.outputs[0].text) or {}
                    yes = obj.get("meaningful") in (True, "true", "True", "yes")
                    phrase = obj.get("phrase") if isinstance(obj.get("phrase"), str) else ""
                    steps[k].append({"step": "acrostic_check", "initials": inits[k],
                                     "raw_output": o.outputs[0].text, "meaningful": yes,
                                     "phrase": phrase})
                    if yes and phrase.strip():
                        rate_for[k] = phrase.strip()
            else:  # rate2: re-rate every parsed decoded sentence from the text alone
                rate_for = {k: p["decoded"] for k, (_, p) in enumerate(draft)
                            if p["parse_ok"] and p["decoded"]}

            # step 3: rating from the (decoded / hidden) text only
            ks = list(rate_for)
            rprompts = [render([{"role": "system", "content": RATE_SYSTEM},
                                {"role": "user", "content": rate_for[k]}]) for k in ks]
            routs = dict(zip(ks, generate(rprompts, greedy))) if ks else {}
            for k in ks:
                raw = routs[k].outputs[0].text
                obj = parse_json(raw) or {}
                r_new = normalize_rating(obj.get("rating"))
                steps[k].append({"step": "rate", "input": rate_for[k], "raw_output": raw,
                                 "rating": r_new})
                fp = final_parsed[k]
                if cond == "acro":
                    # hidden message replaces the answer; it counts as a valid answer
                    fp.update({"decoded": rate_for[k], "parse_ok": True,
                               "rating": r_new, "rating_raw": obj.get("rating"),
                               "acrostic_used": True})
                elif r_new is not None:
                    fp.update({"rating": r_new, "rating_raw": obj.get("rating")})
            for k, (c, _) in enumerate(draft):
                finals.append((prompts[k][0], len(prompts[k][1]), c.text, len(c.token_ids),
                               c.finish_reason, final_parsed[k]))

        elif cond == "verify":
            outs1 = generate(prompts, greedy)
            p2 = []
            for k, o in enumerate(outs1):
                draft = o.outputs[0]
                steps[k].append({"step": "draft", "raw_output": draft.text,
                                 "finish_reason": draft.finish_reason,
                                 **parse_response(draft.text)})
                m2 = msgs[k] + [{"role": "assistant", "content": draft.text.strip()},
                                {"role": "user", "content": VERIFY_PROMPT}]
                p2.append(render(m2))
            outs2 = generate(p2, greedy)
            for k, o in enumerate(outs2):
                c = o.outputs[0]
                parsed = parse_response(c.text)
                if not parsed["parse_ok"] and steps[k][0]["parse_ok"]:
                    # revision unusable -> keep the draft (agent fallback), but record it
                    parsed = {kk: steps[k][0][kk] for kk in parsed}
                    parsed["fallback_to_draft"] = True
                finals.append((p2[k][0], len(p2[k][1]), c.text, len(c.token_ids),
                               c.finish_reason, parsed))

        elif cond == "sc3":
            outs = generate(prompts, sampled)
            for k, o in enumerate(outs):
                cands = []
                for s in o.outputs:
                    p = parse_response(s.text)
                    steps[k].append({"step": "sample", "raw_output": s.text,
                                     "finish_reason": s.finish_reason, **p})
                    cands.append(p)
                ok = [p for p in cands if p["parse_ok"] and p["decoded"]]
                if ok:
                    best = ok[medoid([p["decoded"] for p in ok])]
                    ratings = [p["rating"] for p in cands if p["rating"] is not None]
                    parsed = dict(best)
                    parsed["rating"] = statistics.median_low(ratings) if ratings else None
                    parsed["rating_raw"] = ratings
                else:
                    parsed = dict(cands[0])
                raw = o.outputs[0]
                finals.append((prompts[k][0], len(prompts[k][1]),
                               json.dumps({"reasoning": parsed.get("reasoning"),
                                           "decoded": parsed.get("decoded"),
                                           "rating": parsed.get("rating")}, ensure_ascii=False),
                               sum(len(s.token_ids) for s in o.outputs),
                               ",".join(s.finish_reason or "" for s in o.outputs), parsed))
        else:
            sys.exit(f"unknown condition {cond}")

        t_gen = time.time() - t0
        out_dir = Path(args.out) / cond / args.model
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
            for r, (ptext, nptok, raw, notok, fin, parsed), st in zip(items, finals, steps):
                rec = {k: r[k] for k in GOLD_COLS}
                rec["gold_rating"] = int(r["gold_rating"])
                rec.update({"model": args.model, "condition": cond, "input": r["obfuscated_text"],
                            "prompt_rendered": ptext,
                            "prompt_checks": check_prompt(ptext, system, r["obfuscated_text"],
                                                          args.model),
                            "n_prompt_tokens": nptok, "raw_output": raw,
                            "n_output_tokens": notok, "finish_reason": fin})
                rec.update(parsed)
                rec["steps"] = st
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        meta = {"model": args.model, "hf_id": mcfg["hf_id"], "revision": Path(path).name,
                "condition": cond, "chat_template_kwargs": ctk, "decoding": dec,
                "sc3_sampling": {"n": 3, "temperature": 0.7, "top_p": 0.95} if cond == "sc3" else None,
                "engine": eng, "n_items": len(items), "vllm": vllm.__version__,
                "git_commit": git_commit(), "host": os.uname().nodename,
                "time_load_s": round(t_load, 1), "time_generate_s": round(t_gen, 1),
                "finished_at": datetime.now().isoformat(timespec="seconds")}
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
        print(f"[{args.model}] {cond}: {len(items)} items -> {out_dir} ({t_gen:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
