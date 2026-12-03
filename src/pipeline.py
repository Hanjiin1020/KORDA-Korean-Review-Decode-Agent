"""Cumulative evaluation C0 -> C3 with the selected methods (README section 4), leakage-controlled.

  C0  vanilla
  C1  + M1 tool        hangul_tools (rule-generated look-alike table + glyph-shape fallback +
                       IME recombination; --tool-variant);
                       the tool output (normalized text, same text without spaces, line initials
                       for multi-line input) is attached to the user message
  C2  + M2 acrostic    for input with >= 3 non-empty lines: tool extracts line initials, the model
                       judges whether they form a phrase and rates the phrase on its own; the phrase
                       replaces the answer only if it is meaningful AND its rating differs from the
                       whole-text rating by >= 2 stars (ACRO_GAP)
  C3  + M3 few-shot    5 worked examples (--fewshot; v3: knowledge/fewshot_v3.json; no benchmark sentences or
                       benchmark look-alike characters), shown in the same tool format, plus a guard:
                       outputs that hit max_tokens or do not parse are retried once with
                       repetition_penalty 1.15

  C1v / C1tv  vision tool (src/vlm_reader.py: Qwen3-VL-8B reads a rendered image of the review)
              instead of / in addition to the M1 table tool

  Suffixes (see CONDITIONS): s = output-format note (STYLE_NOTE), g = loop guard without few-shot,
  b = short-reasoning note (BRIEF_NOTE), tv = table tool + vision tool.
  Final chain (repeated runs 1-3): C0 -> C1sg -> C2sg -> C3s.
  Order study: C0sg (no method) and the subsets m2, m3, m13, m23; with the vision tool (M4) m4 ... m1234.

One model load runs all requested conditions. Output:
  <out>/run<k>/<condition>/<model>/outputs.jsonl, meta.json
Example:
  python src/pipeline.py --model qwen3-8b --conditions C0,C1,C2,C3 --run 1
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import ACRO_SYSTEM, GUARD_PENALTY, RATE_SYSTEM, parse_json  # noqa: E402
import hangul_tools  # noqa: E402
from hangul_tools import line_initials, normalize  # noqa: E402
from infer import GOLD_COLS, check_prompt, git_commit, load_items  # noqa: E402
from parse import normalize_rating, parse_response  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {"C0": set(), "C1": {"tool"}, "C2": {"tool", "acro"},
              "C3": {"tool", "acro", "fewshot"},
              # vision tool variants (src/vlm_reader.py transcriptions): replace / add to M1
              "C1v": {"vlm"}, "C1tv": {"tool", "vlm"}}
# Output-format fix (prompt check 2026-12-02): same conditions + STYLE_NOTE appended to the system
# prompt. The vanilla prompt (README section 1) is unchanged, so C0 has no "s" variant.
CONDITIONS.update({c + "s": CONDITIONS[c] | {"style"} for c in ("C1", "C2", "C3", "C1v", "C1tv")})
STYLE_NOTE = (
    "\n\nFor \"decoded\": restore the review exactly as the guest meant to write it. Undo only the "
    "distortion; keep the guest's own words, word order, sentence endings and level of politeness. "
    "Do not summarize, paraphrase or add anything. Write \"decoded\" in Korean only, without a "
    "translation, notes or comments in parentheses."
)
# Loop fix (2026-12-02): "g" = loop guard (retry of truncated / unparseable outputs with
# repetition_penalty, as in M3) for conditions without few-shot; "b" = short-reasoning note.
BRIEF_NOTE = (
    "\nKeep \"reasoning\" short (at most three sentences). Do not list or repeat alternative "
    "readings; choose the most plausible one and move on."
)
CONDITIONS.update({
    "C1sg": CONDITIONS["C1s"] | {"guard"}, "C2sg": CONDITIONS["C2s"] | {"guard"},
    "C1sbg": CONDITIONS["C1s"] | {"guard", "brief"}, "C2sbg": CONDITIONS["C2s"] | {"guard", "brief"},
    "C3sb": CONDITIONS["C3s"] | {"brief"},
    # final combination with the vision tool (few-shot examples also carry their VLM transcription)
    "C3tvs": CONDITIONS["C3s"] | {"vlm"}, "C3tvsb": CONDITIONS["C3s"] | {"vlm", "brief"},
})
# Order study (2026-12-02): the remaining subsets of {M1 tool, M2 acro, M3 few-shot}, with the same
# format note and loop guard. Existing: {} = C0, {M1} = C1sg, {M1,M2} = C2sg, {M1,M2,M3} = C3s.
CONDITIONS.update({
    "m2": {"acro", "style", "guard"}, "m3": {"fewshot", "style"},
    "m13": {"tool", "fewshot", "style"}, "m23": {"acro", "fewshot", "style"},
    # empty method set with the same format note and loop guard (baseline for the order study)
    "C0sg": {"style", "guard"},
})
# Order study with the vision tool (2026-12-03, v3): M4 = vision tool. All subsets of {M1, M2, M3, M4}
# that contain M4; names list the method numbers (m4 = vision tool alone, m1234 = all four, same
# parts as C3tvs). Same format note; loop guard where there is no few-shot (few-shot has it built in).
# M2 never reads the vision transcription: its line initials come from M1 if present, else raw text.
CONDITIONS.update({
    "m4": {"vlm", "style", "guard"}, "m14": {"tool", "vlm", "style", "guard"},
    "m24": {"acro", "vlm", "style", "guard"}, "m34": {"fewshot", "vlm", "style"},
    "m124": {"tool", "acro", "vlm", "style", "guard"}, "m134": {"tool", "fewshot", "vlm", "style"},
    "m234": {"acro", "fewshot", "vlm", "style"}, "m1234": {"tool", "acro", "fewshot", "vlm", "style"},
})
# vision-tool transcriptions: benchmark items, few-shot examples (FS-k), false-positive set (FP-k).
# Default = v1 files; v3 passes its own (--vlm-files) because v3 reuses the v1 item ids (T1-01 ...).
VLM_FILES = [ROOT / "results/vlm_tool/qwen3vl-8b/transcriptions.jsonl",
             ROOT / "results/vlm_tool/qwen3vl-8b_fewshot/transcriptions.jsonl",
             ROOT / "results/vlm_tool/qwen3vl-8b_acro_fp/transcriptions.jsonl"]
VLM = {}
ACRO_MIN_LINES = 3
ACRO_GAP = 2


def lines_of(text):
    return [l for l in text.splitlines() if l.strip()]


def tool_block(text, parts=("tool",), vlm_text=None):
    out = ["Review:", text]
    if "tool" in parts:
        guesses = []
        norm = normalize(text, guesses)
        out += ["", "[Tool output: hangul_normalizer]",
                "- Look-alike symbols mapped to Korean letters and letters recombined into syllables:",
                norm,
                "- The same text with all spaces removed:",
                "".join(norm.split())]
        if guesses:   # glyph fallback (hangul_tools "glyph"): shown apart from the rule-based mapping
            out.append("- Symbols not covered by the tool's rules, guessed from their glyph shape "
                       "(may be wrong): " + ", ".join(f"{c} -> {j}" for c, j in dict.fromkeys(guesses)))
        if len(lines_of(text)) >= 2:
            out.append("- First character of each line, top to bottom: " + line_initials(norm))
        out.append("(The tool is mechanical and can be wrong. Use it only where it helps.)")
    if "vlm" in parts and vlm_text is not None:
        out += ["", "[Tool output: vision_reader]",
                "- A vision model looked at an image of the review and transcribed it as a Korean "
                "reader would read it:",
                vlm_text,
                "- The same transcription with all spaces removed:",
                "".join(vlm_text.split())]
        if len(lines_of(vlm_text)) >= 2:
            out.append("- First character of each line, top to bottom: "
                       + line_initials(vlm_text))
        out.append("(The vision model can misread. Use it only where it helps.)")
    return "\n".join(out)


def build_messages(parts, system, text, fewshot, item_id=None):
    msgs = [{"role": "system", "content": system}]
    tooled = bool({"tool", "vlm"} & parts)
    if "fewshot" in parts:
        for k, ex in enumerate(fewshot):
            u = (tool_block(ex["input"], parts, VLM.get(f"FS-{k + 1}")) if tooled
                 else ex["input"])
            msgs += [{"role": "user", "content": u},
                     {"role": "assistant",
                      "content": json.dumps(ex["output"], ensure_ascii=False, indent=2)}]
    user = tool_block(text, parts, VLM.get(item_id)) if tooled else text
    msgs.append({"role": "user", "content": user})
    return msgs


LABEL_TO_RATING = {1: 5, 0: 1}   # v3 few-shot labels -> the rating the prompt asks for


def load_fewshot(path):
    """Few-shot examples; v3 files carry `label` (1 = like, 0 = dislike) instead of `rating`."""
    exs = json.load(open(path, encoding="utf-8"))
    for ex in exs:
        out = ex["output"]
        if "rating" not in out and "label" in out:
            ex["output"] = {"reasoning": out["reasoning"], "decoded": out["decoded"],
                            "rating": LABEL_TO_RATING[int(out["label"])]}
    return exs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conditions", default="C0,C1,C2,C3")
    ap.add_argument("--run", type=int, default=1, help="repeat index (results/.../run<k>/)")
    ap.add_argument("--seed", type=int, default=None, help="default: decoding.seed + run - 1")
    ap.add_argument("--config", default=str(ROOT / "configs/models.yaml"))
    ap.add_argument("--data", default=str(ROOT / "data/dataset.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/cumulative"))
    ap.add_argument("--ids", default=None)
    ap.add_argument("--tool-variant", default="final", choices=["final", "fallback_only", "v2"],
                    help="M1 tool variant (src/hangul_tools.py set_variant); v2 = tool before 2026-12-02")
    ap.add_argument("--system-raw", action="store_true",
                    help="system prompt file as is, with its trailing newline (the text every model got in\n                         results/cumulative, v1); default strips it")
    ap.add_argument("--fewshot", default=str(ROOT / "knowledge/fewshot.json"),
                    help="M3 examples; a binary `label` (v3: 1 = like, 0 = dislike) is shown as rating 5 / 1")
    ap.add_argument("--vlm-files", default=",".join(str(f) for f in VLM_FILES),
                    help="comma-separated transcriptions.jsonl files of the vision tool")
    args = ap.parse_args()
    vlm_files = [Path(f) for f in args.vlm_files.split(",") if f]

    hangul_tools.set_variant(args.tool_variant)
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    mcfg, dec, eng = cfg["models"][args.model], cfg["decoding"], cfg["engine"]
    seed = args.seed if args.seed is not None else dec["seed"] + args.run - 1
    # strip(): templates differ in trimming the trailing newline; strip it so every model gets the same text
    system = (ROOT / "configs/prompts/vanilla_system.txt").read_text(encoding="utf-8")
    if not args.system_raw:
        system = system.strip()
    fewshot = load_fewshot(args.fewshot)
    items = load_items(args.data, args.ids.split(",") if args.ids else None)

    from transformers import AutoTokenizer
    import vllm
    from vllm import LLM, SamplingParams
    from huggingface_hub import snapshot_download

    path = snapshot_download(mcfg["hf_id"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ctk = dict(mcfg.get("chat_template_kwargs", {}))
    if mcfg.get("chat_template_file"):   # same text for every model (configs/models.yaml)
        ctk["chat_template"] = (ROOT / mcfg["chat_template_file"]).read_text(encoding="utf-8")

    def render(msgs):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **ctk)
        return text, tok(text, add_special_tokens=False)["input_ids"]

    t0 = time.time()
    llm = LLM(model=path, tokenizer=path, dtype=eng["dtype"], max_model_len=eng["max_model_len"],
              gpu_memory_utilization=eng["gpu_memory_utilization"],
              enforce_eager=eng["enforce_eager"], seed=seed, **mcfg.get("engine_kwargs", {}))
    t_load = time.time() - t0
    greedy = SamplingParams(temperature=dec["temperature"], top_p=dec["top_p"],
                            max_tokens=dec["max_tokens"], seed=seed)
    retry_sp = SamplingParams(temperature=0.0, max_tokens=dec["max_tokens"], seed=seed,
                              repetition_penalty=GUARD_PENALTY)

    def generate(prompts, sp):
        if not prompts:
            return []
        return llm.generate([{"prompt_token_ids": ids} for _, ids in prompts], sp)

    for cond in args.conditions.split(","):
        parts = CONDITIONS[cond]
        sys_prompt = (system + (STYLE_NOTE if "style" in parts else "")
                      + (BRIEF_NOTE if "brief" in parts else ""))
        t0 = time.time()
        if "vlm" in parts and not VLM:
            for vf in vlm_files:
                if vf.exists():
                    for line in open(vf, encoding="utf-8"):
                        rec = json.loads(line)
                        VLM[rec["id"]] = rec["transcription"]
            missing = [r["id"] for r in items if r["id"] not in VLM]
            if "fewshot" in parts:
                missing += [f"FS-{k + 1}" for k in range(len(fewshot)) if f"FS-{k + 1}" not in VLM]
            if missing:
                sys.exit(f"no VLM transcription for {missing}")
        prompts = [render(build_messages(parts, sys_prompt, r["obfuscated_text"], fewshot, r["id"]))
                   for r in items]
        outs = [o.outputs[0] for o in generate(prompts, greedy)]
        parsed = [parse_response(c.text) for c in outs]
        steps = [[] for _ in items]

        if "fewshot" in parts or "guard" in parts:   # M3 guard
            redo = [k for k, (c, p) in enumerate(zip(outs, parsed))
                    if c.finish_reason == "length" or not p["parse_ok"]]
            for k, o in zip(redo, generate([prompts[k] for k in redo], retry_sp)):
                steps[k].append({"step": "first_try", "raw_output": outs[k].text,
                                 "finish_reason": outs[k].finish_reason, **parsed[k]})
                outs[k] = o.outputs[0]
                parsed[k] = parse_response(outs[k].text)
                parsed[k]["guard_retry"] = True

        if "acro" in parts:      # M2
            multi = [k for k, r in enumerate(items)
                     if len(lines_of(r["obfuscated_text"])) >= ACRO_MIN_LINES]
            # without M1 the acrostic step reads the raw line initials (no look-alike mapping)
            prep = normalize if "tool" in parts else (lambda t: t)
            inits = {k: line_initials(prep(items[k]["obfuscated_text"])) for k in multi}
            judge = generate([render([{"role": "system", "content": ACRO_SYSTEM},
                                      {"role": "user", "content": inits[k]}]) for k in multi],
                             greedy)
            cand = {}
            for k, o in zip(multi, judge):
                obj = parse_json(o.outputs[0].text) or {}
                yes = obj.get("meaningful") in (True, "true", "True", "yes")
                phrase = obj.get("phrase") if isinstance(obj.get("phrase"), str) else ""
                cand[k] = {"step": "acrostic_check", "initials": inits[k], "meaningful": yes,
                           "phrase": phrase.strip(), "raw_output": o.outputs[0].text}
            # rate the phrase (or the bare initials) on its own, for every multi-line item
            ks = list(cand)
            rates = generate([render([{"role": "system", "content": RATE_SYSTEM},
                                      {"role": "user", "content": cand[k]["phrase"] or inits[k]}])
                              for k in ks], greedy)
            for k, o in zip(ks, rates):
                obj = parse_json(o.outputs[0].text) or {}
                c = cand[k]
                c["hidden_rating"] = normalize_rating(obj.get("rating"))
                c["surface_rating"] = parsed[k]["rating"]
                c["rate_raw_output"] = o.outputs[0].text
                gap = (abs(c["hidden_rating"] - c["surface_rating"])
                       if c["hidden_rating"] is not None and c["surface_rating"] is not None
                       else None)
                c["rating_gap"] = gap
                use = (c["meaningful"] and bool(c["phrase"]) and c["hidden_rating"] is not None
                       and (gap is None or gap >= ACRO_GAP))
                c["acrostic_used"] = use
                steps[k].append(c)
                if use:
                    parsed[k].update({"decoded": c["phrase"], "parse_ok": True,
                                      "rating": c["hidden_rating"],
                                      "rating_raw": c["hidden_rating"], "acrostic_used": True})

        out_dir = Path(args.out) / f"run{args.run}" / cond / args.model
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
            for r, (ptext, pids), c, p, st in zip(items, prompts, outs, parsed, steps):
                rec = {k: r[k] for k in GOLD_COLS}
                rec["gold_rating"] = int(r["gold_rating"])
                rec.update({"model": args.model, "condition": cond, "run": args.run,
                            "input": r["obfuscated_text"], "prompt_rendered": ptext,
                            "prompt_checks": check_prompt(ptext, sys_prompt, r["obfuscated_text"],
                                                          args.model),
                            "n_prompt_tokens": len(pids), "raw_output": c.text,
                            "n_output_tokens": len(c.token_ids), "finish_reason": c.finish_reason})
                rec.update(p)
                rec["steps"] = st
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        meta = {"model": args.model, "hf_id": mcfg["hf_id"], "revision": Path(path).name,
                "condition": cond, "parts": sorted(parts),
                "style_note": STYLE_NOTE if "style" in parts else None,
                "brief_note": BRIEF_NOTE if "brief" in parts else None, "run": args.run, "seed": seed,
                "acro": {"min_lines": ACRO_MIN_LINES, "gap": ACRO_GAP},
                "guard_repetition_penalty": GUARD_PENALTY,
                "chat_template_kwargs": {k: v for k, v in ctk.items() if k != "chat_template"},
                "chat_template_file": mcfg.get("chat_template_file"),
                "decoding": dec, "engine": eng, "n_items": len(items), "data": args.data, "fewshot": args.fewshot, "system_raw": args.system_raw,
                "tool_variant": args.tool_variant,
                "vlm_files": [str(f) for f in vlm_files] if "vlm" in parts else None, "tool_table_size": len(hangul_tools.TABLE),
                "vllm": vllm.__version__, "git_commit": git_commit(), "host": os.uname().nodename,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "time_load_s": round(t_load, 1), "time_generate_s": round(time.time() - t0, 1),
                "finished_at": datetime.now().isoformat(timespec="seconds")}
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
        print(f"[{args.model}] run{args.run} {cond}: {len(items)} items -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
