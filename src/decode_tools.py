"""Input-only, deterministic Korean character/layout tools. No answer dictionary."""
import re
import unicodedata

ONSETS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWELS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
CODAS = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
GLYPHS = {"r": "ㅏ", "H": "ㅐ", "i": "ㅣ", "l": "ㅣ", "I": "ㅣ",
          "|": "ㅣ", "º": "ㅗ", "°": "ㅗ", "㉦": "ㅅ", "ょ": "요",
          "0": "ㅇ", "O": "ㅇ"}


def is_korean(ch):
    return ("가" <= ch <= "힣" or "ㄱ" <= ch <= "ㅣ" or
            "\u1100" <= ch <= "\u11ff")


def decompose(text):
    out = []
    for ch in text:
        if "가" <= ch <= "힣":
            n = ord(ch) - 0xAC00
            out.extend([ONSETS[n // 588], VOWELS[n % 588 // 28]])
            if n % 28:
                out.append(CODAS[n % 28])
        elif "\u1100" <= ch <= "\u1112":
            out.append(ONSETS[ord(ch) - 0x1100])
        elif "\u1161" <= ch <= "\u1175":
            out.append(VOWELS[ord(ch) - 0x1161])
        elif "\u11a8" <= ch <= "\u11c2":
            out.append(CODAS[ord(ch) - 0x11A7])
        else:
            out.append(ch)
    return "".join(out)


def compose(jamo):
    """Greedy onset-vowel-coda composition; preserve unknowns and whitespace."""
    out, i = [], 0
    while i < len(jamo):
        if i + 1 < len(jamo) and jamo[i] in ONSETS and jamo[i + 1] in VOWELS:
            l, v = ONSETS.index(jamo[i]), VOWELS.index(jamo[i + 1])
            i += 2
            t = 0
            if i < len(jamo) and jamo[i] in CODAS[1:]:
                next_onset = (jamo[i] in ONSETS and i + 1 < len(jamo)
                              and jamo[i + 1] in VOWELS)
                if not next_onset:
                    t = CODAS.index(jamo[i])
                    i += 1
            out.append(chr(0xAC00 + (l * 21 + v) * 28 + t))
        else:
            out.append(jamo[i])
            i += 1
    return "".join(out)


def normalize_glyphs(text):
    """Only transform mixed Korean tokens; keep the original alongside this view."""
    replacements = []
    def convert(match):
        token = match.group(0)
        if not any(is_korean(ch) or ch == "㉦" for ch in token):
            return token
        out = []
        for ch in token:
            if ch in GLYPHS:
                out.append(GLYPHS[ch])
                replacements.append({"glyph": ch, "candidate": GLYPHS[ch]})
            else:
                out.append(ch)
        return "".join(out)
    replaced = re.sub(r"\S+", convert, text)
    return compose(decompose(replaced)), list({x["glyph"]: x for x in replacements}.values())


def inspect_text(text):
    """All dispatch decisions depend on the text, never on item ID/type/gold."""
    normalized, substitutions = normalize_glyphs(text)
    result = {"warning": "Candidate views only; verify against the original. Do not assume negative sentiment."}
    calls = []
    if substitutions:
        calls.append({"name": "normalize_glyphs_and_compose", "arguments": {"text": text}})
        result["substitutions"] = substitutions
        result["composed_view"] = normalized
    compact = re.sub(r"[^\S\n]+", "", normalized)
    if compact != normalized:
        calls.append({"name": "remove_horizontal_spaces", "arguments": {"text": normalized}})
        result["no_space_view"] = compact
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        heads, tails = [], []
        for line in lines:
            letters = [c for c in line if c.isalnum()]
            if letters:
                heads.append(letters[0])
                tails.append(letters[-1])
        calls.append({"name": "extract_line_edges", "arguments": {"text": text}})
        result["line_first_characters"] = "".join(heads)
        result["line_last_characters"] = "".join(tails)
        result["layout_instruction"] = "Test whether either sequence forms a coherent message; if so preserve its exact content."
    return {"calls": calls, "result": result}


def letters_only(text):
    return "".join(ch for ch in unicodedata.normalize("NFC", text) if ch.isalnum())


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nr = [i]
        for j, y in enumerate(b, 1):
            nr.append(min(nr[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nr
    return row[-1]
