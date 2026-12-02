"""Deterministic helpers for obfuscated Korean (used as an agent tool).

normalize(text): replace non-Hangul look-alike symbols with the jamo they resemble
                 (only inside tokens that already contain Hangul), then recombine all
                 jamo into syllables with a standard 2-beolsik IME automaton.
line_initials(text): first Hangul character of each non-empty line (acrostic check).

The look-alike table is generic (Latin, kana, CJK, circled/parenthesized/halfwidth
jamo); it is not limited to the characters that appear in data/dataset.csv.
"""
import re
import unicodedata

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ",
        "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
V_COMB = {("ㅗ", "ㅏ"): "ㅘ", ("ㅗ", "ㅐ"): "ㅙ", ("ㅗ", "ㅣ"): "ㅚ", ("ㅜ", "ㅓ"): "ㅝ",
          ("ㅜ", "ㅔ"): "ㅞ", ("ㅜ", "ㅣ"): "ㅟ", ("ㅡ", "ㅣ"): "ㅢ"}
T_COMB = {("ㄱ", "ㅅ"): "ㄳ", ("ㄴ", "ㅈ"): "ㄵ", ("ㄴ", "ㅎ"): "ㄶ", ("ㄹ", "ㄱ"): "ㄺ",
          ("ㄹ", "ㅁ"): "ㄻ", ("ㄹ", "ㅂ"): "ㄼ", ("ㄹ", "ㅅ"): "ㄽ", ("ㄹ", "ㅌ"): "ㄾ",
          ("ㄹ", "ㅍ"): "ㄿ", ("ㄹ", "ㅎ"): "ㅀ", ("ㅂ", "ㅅ"): "ㅄ"}
T_SPLIT = {v: k for k, v in T_COMB.items()}

# Non-Hangul symbols that resemble a jamo (or a whole syllable). Digits are left out on
# purpose: they are common in reviews ("5분", "1박") and would be over-replaced.
LOOKALIKE = {
    # vowels
    "r": "ㅏ", "ト": "ㅏ", "卜": "ㅏ", "H": "ㅐ", "i": "ㅣ", "l": "ㅣ", "I": "ㅣ", "|": "ㅣ",
    "T": "ㅜ", "⊥": "ㅗ", "π": "ㅠ", "‡": "ㅑ",
    # consonants
    "L": "ㄴ",
    "人": "ㅅ", "口": "ㅁ", "ロ": "ㅁ", "□": "ㅁ", "己": "ㄹ", "ス": "ㅈ", "ヲ": "ㅋ",
    # kana that look like a full syllable
    "よ": "요", "ょ": "요", "ヨ": "ㅌ",
}
# Round symbols look like both ㅇ and ㅗ: read as the vowel right after a bare consonant
# (a consonant needs a vowel next), otherwise as ㅇ.
AMBIGUOUS = {c: ("ㅇ", "ㅗ") for c in ("o", "O", "º", "°", "○")}


def _enclosed_map():
    m = {}
    cons = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ"
    sylls = "가나다라마바사아자차카타파하"
    for i, c in enumerate(cons):
        m[chr(0x3260 + i)] = c      # circled jamo ㉠..㉭
        m[chr(0x3200 + i)] = c      # parenthesized jamo ㈀..㈍
    for i, s in enumerate(sylls):
        m[chr(0x326E + i)] = s      # circled syllables ㉮..㉻
        m[chr(0x320E + i)] = s      # parenthesized syllables ㈎..㈛
    for cp in range(0xFFA0, 0xFFDD):  # halfwidth jamo -> compatibility jamo
        n = unicodedata.normalize("NFKC", chr(cp))
        if len(n) == 1 and 0x3131 <= ord(n) <= 0x318E:
            m[chr(cp)] = n
    return m


ENCLOSED = _enclosed_map()


def is_syllable(ch):
    return 0xAC00 <= ord(ch) <= 0xD7A3


def is_jamo(ch):
    return 0x3131 <= ord(ch) <= 0x3163


def is_hangul(ch):
    return is_syllable(ch) or is_jamo(ch)


def decompose(ch):
    code = ord(ch) - 0xAC00
    cho, rest = divmod(code, 21 * 28)
    jung, jong = divmod(rest, 28)
    return [CHO[cho], JUNG[jung]] + ([JONG[jong]] if jong else [])


def compose(cho, jung, jong=""):
    return chr(0xAC00 + (CHO.index(cho) * 21 + JUNG.index(jung)) * 28 + JONG.index(jong))


def ime_compose(seq):
    """2-beolsik IME over a list of jamo / other characters."""
    out = []
    cho = jung = jong = ""

    def flush():
        nonlocal cho, jung, jong
        if cho and jung:
            out.append(compose(cho, jung, jong))
        else:
            out.append(cho + jung)
        cho = jung = jong = ""

    for ch in seq:
        if ch in JUNG:
            if jong:
                if jong in T_SPLIT:
                    keep, move = T_SPLIT[jong]
                else:
                    keep, move = "", jong
                jong = keep
                flush()
                cho, jung = move, ch
            elif jung:
                if cho and (jung, ch) in V_COMB:
                    jung = V_COMB[(jung, ch)]
                else:
                    flush()
                    jung = ch
            elif cho:
                jung = ch
            else:
                jung = ch
        elif ch in CHO or ch in JONG:
            if cho and jung and not jong and ch in JONG:
                jong = ch
            elif cho and jung and jong and (jong, ch) in T_COMB:
                jong = T_COMB[(jong, ch)]
            else:
                if cho or jung:
                    flush()
                if ch in CHO:
                    cho = ch
                else:
                    out.append(ch)   # compound final with nothing to attach to
        else:
            if cho or jung:
                flush()
            out.append(ch)
    if cho or jung:
        flush()
    return "".join(out)


def replace_lookalikes(text):
    """Map enclosed/halfwidth jamo everywhere, look-alike symbols only in Hangul tokens."""
    text = "".join(ENCLOSED.get(c, c) for c in text)
    parts = re.split(r"(\s+)", text)
    out = []
    for tok in parts:
        if any(is_hangul(c) for c in tok):
            new = []
            for c in tok:
                if c in AMBIGUOUS:
                    cons, vowel = AMBIGUOUS[c]
                    c = vowel if new and new[-1] in CHO else cons
                else:
                    c = LOOKALIKE.get(c, c)
                new.append(c)
            tok = "".join(new)
        out.append(tok)
    return "".join(out)


def normalize(text):
    text = replace_lookalikes(text)
    seq = []
    for c in text:
        seq.extend(decompose(c) if is_syllable(c) else [c])
    return ime_compose(seq)


def line_initials(text):
    inits = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for c in line:
            if is_hangul(c):
                inits.append(c)
                break
    return "".join(inits)


if __name__ == "__main__":
    import sys
    for s in sys.argv[1:]:
        print(repr(normalize(s)), "| initials:", line_initials(s))
