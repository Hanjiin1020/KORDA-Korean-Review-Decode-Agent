"""Parse a model response into {reasoning, decoded, rating}.

The parser tries progressively looser readings and records which one worked
(`parse_mode`), so strict format compliance and recoverable content can be
reported separately:

  strict     the whole response is a JSON object
  fenced     a JSON object inside a ``` code fence
  extracted  the first JSON object found somewhere in the text
  partial    no valid JSON; fields recovered with regexes (parse_ok = False)
  fail       nothing recovered

Any thinking block (<think>...</think>, Gemma thought channel) is removed first
and flagged in `had_thinking`, which should stay False with thinking off.
"""
import json
import re

KEYS = ("reasoning", "decoded", "rating")

_THINK_PATTERNS = [
    re.compile(r"<think>.*?</think>", re.S),
    re.compile(r"<\|channel>thought.*?<channel\|>", re.S),
]
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def strip_thinking(text):
    had = False
    for pat in _THINK_PATTERNS:
        text, n = pat.subn("", text)
        had = had or n > 0
    # A stray closing tag (seen with Qwen3-8B, thinking off): keep what follows the last one.
    if "</think>" in text:
        text, had = text.rsplit("</think>", 1)[1], True
    return text.strip(), had


def normalize_rating(value):
    """Return an int in 1..5, or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if float(value).is_integer() and 1 <= int(value) <= 5:
            return int(value)
        return None
    if isinstance(value, str):
        m = re.fullmatch(r"\s*([1-5])(?:\.0+)?\s*(?:/\s*5)?\s*(?:점|stars?)?\s*", value)
        return int(m.group(1)) if m else None
    return None


def _loads(s):
    try:
        obj = json.loads(s, strict=False)  # strict=False: allow raw newlines inside strings
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _first_object(text):
    dec = json.JSONDecoder(strict=False)
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def _regex_fields(text):
    out = {}
    m = re.search(r'"decoded"\s*:\s*"((?:[^"\\]|\\.)*)', text, re.S)
    if m:
        out["decoded"] = m.group(1)
    m = re.search(r'"rating"\s*:\s*"?([1-5])\b', text)
    if m:
        out["rating"] = int(m.group(1))
    m = re.search(r'"reasoning"\s*:\s*"((?:[^"\\]|\\.)*)', text, re.S)
    if m:
        out["reasoning"] = m.group(1)
    return out


def parse_response(raw):
    text, had_thinking = strip_thinking(raw or "")
    obj, mode = _loads(text), "strict"
    if obj is None:
        m = _FENCE.search(text)
        obj, mode = (_loads(m.group(1).strip()) if m else None), "fenced"
    if obj is None:
        obj, mode = _first_object(text), "extracted"
    parse_ok = obj is not None
    if obj is None:
        obj = _regex_fields(text)
        mode = "partial" if obj else "fail"

    rating_raw = obj.get("rating")
    decoded = obj.get("decoded")
    reasoning = obj.get("reasoning")
    return {
        "parse_mode": mode,
        "parse_ok": parse_ok,
        "had_thinking": had_thinking,
        "keys_exact": parse_ok and set(obj.keys()) == set(KEYS),
        "reasoning": reasoning if isinstance(reasoning, str) else None,
        "decoded": decoded if isinstance(decoded, str) else None,
        "rating_raw": rating_raw,
        "rating": normalize_rating(rating_raw),
    }
