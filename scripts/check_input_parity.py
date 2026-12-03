"""Check that all six models receive exactly the same text (tokenizers only, no GPU).

For every condition x item (and the M2 acrostic / rating prompts), the messages are built with the
same code as src/pipeline.py and rendered with each model's chat template settings
(configs/models.yaml). A rendered prompt passes when, after removing the message contents in order,
only that model family's formatting tokens remain (role headers, turn ends, the empty "thinking
off" block). Anything else, e.g. a built-in default system prompt or a date, is reported.

  python3 scripts/check_input_parity.py                               # v1 data + few-shot
  python3 scripts/check_input_parity.py --data data/v3/dataset_v3.csv --fewshot knowledge/fewshot_v3.json
  (v3 with the vision tool: add --vlm-files results/v3/vlm_tool/qwen3vl-8b/{items,fewshot,acro_fp}.jsonl
   and --conds m4,m14,...)
"""
import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402
from agent import ACRO_SYSTEM, RATE_SYSTEM  # noqa: E402
from hangul_tools import line_initials, normalize  # noqa: E402
from infer import load_items  # noqa: E402

# formatting tokens per model family; everything else in a rendered prompt must be message content
FORMAT = {
    "gemma": r"<bos>|<\|turn>(?:system|user|model)\n|<turn\|>\n?|<\|channel>thought\n<channel\|>",
    "qwen": r"<\|im_start\|>(?:system|user|assistant)\n|<\|im_end\|>\n?|<think>\n\n</think>\n\n",
    "midm": r"<\|begin_of_text\|>|<\|start_header_id\|>(?:system|user|assistant)<\|end_header_id\|>\n\n"
            r"|<\|eot_id\|>",
}
CONDS = ["C0", "C0sg", "C1sg", "C2sg", "C3s", "m2", "m3", "m13", "m23"]


def family(name):
    return next(f for f in FORMAT if name.startswith(f))


def leftover(text, msgs):
    """Text left after removing each message content (in order) and the formatting tokens."""
    rest, pos = [], 0
    for m in msgs:
        k = text.find(m["content"], pos)
        if k < 0:
            return f"<content not found verbatim: {m['content'][:40]!r}>"
        rest.append(text[pos:k])
        pos = k + len(m["content"])
    rest.append(text[pos:])
    return "".join(rest)


def load_vlm(files):
    if not P.VLM:
        for vf in files:
            if vf.exists():
                for line in open(vf, encoding="utf-8"):
                    rec = json.loads(line)
                    P.VLM[rec["id"]] = rec["transcription"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/dataset.csv"))
    ap.add_argument("--fewshot", default=str(ROOT / "knowledge/fewshot.json"))
    ap.add_argument("--system-raw", action="store_true", help="as src/pipeline.py --system-raw")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--models", default=None, help="comma list; default all in models.yaml")
    ap.add_argument("--vlm-files", default=",".join(str(f) for f in P.VLM_FILES),
                    help="as src/pipeline.py --vlm-files")
    args = ap.parse_args()
    vlm_files = [Path(f) for f in args.vlm_files.split(",") if f]
    cfg = yaml.safe_load(open(ROOT / "configs/models.yaml", encoding="utf-8"))
    system = (ROOT / "configs/prompts/vanilla_system.txt").read_text(encoding="utf-8")
    system = system if args.system_raw else system.strip()
    fewshot = P.load_fewshot(args.fewshot)
    items = load_items(args.data) + load_items(str(ROOT / "data/acro_fp.csv"))

    msg_sets, no_vlm = [], []
    for c in args.conds.split(","):
        parts = P.CONDITIONS[c]
        sp = (system + (P.STYLE_NOTE if "style" in parts else "")
              + (P.BRIEF_NOTE if "brief" in parts else ""))
        for r in items:
            if "vlm" in parts:
                load_vlm(vlm_files)
                need = [r["id"]] + ([f"FS-{k + 1}" for k in range(len(fewshot))]
                                    if "fewshot" in parts else [])
                if any(i not in P.VLM for i in need):
                    no_vlm.append((c, r["id"]))
                    continue
            msg_sets.append((c, r["id"], P.build_messages(parts, sp, r["obfuscated_text"], fewshot, r["id"])))
    for r in items:
        if len(P.lines_of(r["obfuscated_text"])) >= P.ACRO_MIN_LINES:
            for prep in (normalize, lambda t: t):
                ini = line_initials(prep(r["obfuscated_text"]))
                msg_sets.append(("acro", r["id"], [{"role": "system", "content": ACRO_SYSTEM},
                                                   {"role": "user", "content": ini}]))
                msg_sets.append(("rate", r["id"], [{"role": "system", "content": RATE_SYSTEM},
                                                   {"role": "user", "content": ini}]))
    # the system prompt may keep its trailing newline under --system-raw; any other padding is reported
    bad_ws = [(c, i) for c, i, ms in msg_sets for m in ms[1:] if m["content"] != m["content"].strip()]
    print(f"message sets: {len(msg_sets)}; contents with leading/trailing whitespace: {len(bad_ws)}")
    if no_vlm:
        print(f"skipped (no vision transcription): {len(no_vlm)}, e.g. {no_vlm[:3]}")

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    ok_all = True
    streams = {}   # model -> text with only formatting tokens removed (must match exactly)
    models = args.models.split(",") if args.models else list(cfg["models"])
    for name in models:
        mcfg = cfg["models"][name]
        tok = AutoTokenizer.from_pretrained(snapshot_download(mcfg["hf_id"], local_files_only=True))
        ctk = dict(mcfg.get("chat_template_kwargs", {}))
        if mcfg.get("chat_template_file"):
            ctk["chat_template"] = (ROOT / mcfg["chat_template_file"]).read_text(encoding="utf-8")
        fmt = re.compile(FORMAT[family(name)])
        fails = []
        for c, iid, msgs in msg_sets:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **ctk)
            streams.setdefault(name, []).append(fmt.sub("", text))
            extra = fmt.sub("", leftover(text, msgs))
            if extra.strip("\n"):
                fails.append((c, iid, extra))
        ok_all &= not fails
        print(f"{name:12s} {'OK' if not fails else 'EXTRA TEXT'}  ({len(msg_sets) - len(fails)}/{len(msg_sets)} clean)")
        for c, iid, extra in fails[:2]:
            print(f"    {c} {iid}: {extra[:300]!r}")
    ref = models[0]
    for name in models[1:]:
        diff = [k for k, (a, b) in enumerate(zip(streams[ref], streams[name])) if a != b]
        ok_all &= not diff
        print(f"exact text {ref} vs {name}: {len(msg_sets) - len(diff)}/{len(msg_sets)} identical")
        for k in diff[:2]:
            a, b = streams[ref][k], streams[name][k]
            j = next(i for i in range(min(len(a), len(b)) + 1) if i == min(len(a), len(b)) or a[i] != b[i])
            print(f"    {msg_sets[k][0]} {msg_sets[k][1]} at char {j}: {a[j-20:j+20]!r} vs {b[j-20:j+20]!r}")
    print("ALL MODELS RECEIVE THE SAME TEXT" if ok_all and not bad_ws else "MISMATCH")
    sys.exit(0 if ok_all and not bad_ws else 1)


if __name__ == "__main__":
    main()
