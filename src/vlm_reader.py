"""Vision tool: render each review as an image and let a VLM transcribe it "as a Korean reader
would read it". The transcription is later attached to the user message as tool output
(src/pipeline.py, part "vlm"). The VLM sees only the image, never the text string.

  python src/vlm_reader.py --render-only   # render the images (needs the fonts below)
  python src/vlm_reader.py                 # transcribe on a GPU (reads the saved PNGs)
v3 (scripts/v3/run_vlm_v3.sh): --data data/v3/dataset_v3.csv, --fewshot --fewshot-file
knowledge/fewshot_v3.json, --data data/acro_fp.csv, each into its own --out.
Writes <out>/images/<id>.png, <out>/transcriptions.jsonl, <out>/meta.json.
"""
import argparse
import base64
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import load_items  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"
# fallback fonts, per character, for glyphs the main font lacks (v3: ⫫ U+2AEB is only in STIX).
# Lines without such characters are drawn exactly as before (v1 images unchanged).
FALLBACK_FONTS = ["/usr/share/fonts/stix/STIX-Regular.otf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"]
FONT_SIZE = 40
VLM_ID = "Qwen/Qwen3-VL-8B-Instruct"
PROMPT = (
    "This image shows a guest review of an accommodation, written in deliberately distorted "
    "Korean. Some Korean letters may be replaced by look-alike characters from other scripts or "
    "symbols, and some syllables may be written as separate letters.\n"
    "Transcribe the text the way a Korean reader would read it: write each character as the "
    "Korean letter it looks like, and join separated letters into syllables. Keep the line "
    "breaks. Do not fix spelling, do not paraphrase, do not translate.\n"
    "Output only the transcription."
)
# v2: prompt check (2026-12-02). Adds (1) an output-alphabet constraint, (2) states that converting
# a look-alike is required and is not a spelling fix, (3) the generic stroke principle of the
# rulebook (no glyph from the benchmark is named), and a mild repetition penalty against loops.
PROMPT_V2 = (
    "This image shows a guest review of an accommodation, written in deliberately distorted "
    "Korean. Every character that is not Korean (Latin or Greek letters, digits, kana, CJK "
    "characters, circled or other symbols) stands for a Korean letter drawn with similar strokes. "
    "Some syllables are written as separate Korean letters.\n"
    "Transcribe the text the way a Korean reader would read it:\n"
    "1. Replace every non-Korean character by the Korean letter with the same strokes (for example, "
    "a vertical line is ㅣ, a vertical line with a short stroke to the right is ㅏ, a round shape is "
    "ㅇ). This replacement is required; it is not a spelling correction.\n"
    "2. Join separated letters into syllables (consonant + vowel + optional final consonant).\n"
    "3. Keep everything else as written: do not correct the spelling of Korean syllables, do not "
    "paraphrase, do not translate. Keep the line breaks.\n"
    "Your output must contain only Korean, spaces, line breaks and punctuation (. , ! ?). "
    "Output only the transcription."
)
PROMPTS = {"v1": PROMPT, "v2": PROMPT_V2}
REP_PENALTY = {"v1": 1.0, "v2": 1.05}


def korean_font(size=FONT_SIZE):
    for i in range(10):
        try:
            f = ImageFont.truetype(FONT_PATH, size, index=i)
        except OSError:
            break
        if "KR" in " ".join(f.getname()):
            return f
    return ImageFont.truetype(FONT_PATH, size)


def missing_glyphs(text, font):
    """Characters the font draws exactly like a private-use (missing) glyph."""
    def bitmap(c):
        img = Image.new("L", (2 * FONT_SIZE, 2 * FONT_SIZE), 0)
        ImageDraw.Draw(img).text((0, 0), c, font=font, fill=255)
        return img.tobytes()
    ref = bitmap("")
    return sorted({c for c in text if not c.isspace() and bitmap(c) == ref})


_FALLBACK = {}


def fallback_font(c, size=FONT_SIZE):
    """First fallback font that has a glyph for c (None if none)."""
    from fontTools.ttLib import TTFont
    for f in FALLBACK_FONTS:
        if f not in _FALLBACK:
            try:
                _FALLBACK[f] = (set(TTFont(f).getBestCmap()), ImageFont.truetype(f, size))
            except Exception:
                _FALLBACK[f] = (set(), None)
        cmap, font = _FALLBACK[f]
        if ord(c) in cmap:
            return font
    return None


def runs(line, font, missing):
    """Split a line into (text, font) runs: missing characters get a fallback font."""
    out = []
    for c in line:
        f = (fallback_font(c) or font) if c in missing else font
        if out and out[-1][1] is f:
            out[-1][0] += c
        else:
            out.append([c, f])
    return out


def render(text, font, pad=30, spacing=18):
    lines = text.split("\n")
    missing = set(missing_glyphs(text, font))
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    widths = [dummy.textbbox((0, 0), l or " ", font=font)[2] if not (missing & set(l))
              else round(sum(f.getlength(t) for t, f in runs(l, font, missing))) + 4
              for l in lines]
    asc, desc = font.getmetrics()
    lh = asc + desc
    img = Image.new("RGB", (max(widths) + 2 * pad, len(lines) * (lh + spacing) - spacing + 2 * pad),
                    "white")
    d = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        y = pad + i * (lh + spacing)
        if not (missing & set(l)):
            d.text((pad, y), l, font=font, fill="black")
            continue
        x = pad            # mixed fonts: draw run by run on the main font's baseline
        for t, f in runs(l, font, missing):
            d.text((x, y + asc), t, font=f, fill="black", anchor="ls")
            x += f.getlength(t)
    return img


def data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/dataset.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/vlm_tool/qwen3vl-8b"))
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--fewshot", action="store_true",
                    help="read the --fewshot-file inputs (ids FS-1..FS-k) instead of --data")
    ap.add_argument("--fewshot-file", default=str(ROOT / "knowledge/fewshot.json"))
    ap.add_argument("--prompt", default="v1", choices=sorted(PROMPTS))
    ap.add_argument("--images", default=None, help="image dir (default: <out>/images)")
    args = ap.parse_args()

    if args.fewshot:   # few-shot examples, so that they can show the same vision tool output
        fs = json.load(open(args.fewshot_file, encoding="utf-8"))
        items = [{"id": f"FS-{k + 1}", "obfuscated_text": e["input"]} for k, e in enumerate(fs)]
    else:
        items = load_items(args.data)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    imgs, missing = {}, {}
    if args.render_only:
        # Rendering needs the fonts; it can run on a different machine from the transcription.
        font = korean_font()
        fallback = {}
        for r in items:
            render(r["obfuscated_text"], font).save(out / "images" / f"{r['id']}.png")
            miss = missing_glyphs(r["obfuscated_text"], font)
            if miss:
                missing[r["id"]] = miss
                for c in miss:
                    ff = fallback_font(c)
                    fallback[c] = ff.path if ff else None
        (out / "render_meta.json").write_text(json.dumps(
            {"font": FONT_PATH, "font_size": FONT_SIZE, "missing_glyphs": missing,
             "fallback_font": fallback},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print("missing glyphs:", missing or "none")
        return
    img_dir = Path(args.images) if args.images else out / "images"
    for r in items:
        imgs[r["id"]] = Image.open(img_dir / f"{r['id']}.png").convert("RGB")
    missing = json.loads((img_dir.parent / "render_meta.json").read_text(encoding="utf-8"))[
        "missing_glyphs"]

    import vllm
    from vllm import LLM, SamplingParams
    from huggingface_hub import snapshot_download

    path = snapshot_download(VLM_ID, local_files_only=True)
    t0 = time.time()
    llm = LLM(model=path, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85,
              enforce_eager=True, seed=0, limit_mm_per_prompt={"image": 1, "video": 0})
    sp = SamplingParams(temperature=0.0, max_tokens=512, seed=0,
                        repetition_penalty=REP_PENALTY[args.prompt])
    convs = [[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_url(imgs[r["id"]])}},
        {"type": "text", "text": PROMPTS[args.prompt]}]}] for r in items]
    outs = llm.chat(convs, sp)
    with open(out / "transcriptions.jsonl", "w", encoding="utf-8") as f:
        for r, o in zip(items, outs):
            f.write(json.dumps({"id": r["id"], "transcription": o.outputs[0].text.strip(),
                                "finish_reason": o.outputs[0].finish_reason},
                               ensure_ascii=False) + "\n")
    meta = {"vlm": VLM_ID, "revision": Path(path).name, "prompt_version": args.prompt, "prompt": PROMPTS[args.prompt],
            "repetition_penalty": REP_PENALTY[args.prompt], "images": str(img_dir), "font": FONT_PATH,
            "font_size": FONT_SIZE, "missing_glyphs": missing,
            "data": args.fewshot_file if args.fewshot else args.data,
            "vllm": vllm.__version__, "time_s": round(time.time() - t0, 1),
            "host": os.uname().nodename,
            "finished_at": datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(items)} transcriptions -> {out}")


if __name__ == "__main__":
    main()
