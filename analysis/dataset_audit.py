"""1단계 데이터셋 정적 점검 스크립트 (표준 라이브러리만 사용).

실행:  python analysis/dataset_audit.py            # 점검 + 지표 기준선
       python analysis/dataset_audit.py --kappa    # rating_review_sheet.csv 를 채운 뒤 일치도 계산

결과 해석은 analysis/dataset_audit.md 참고.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dataset.csv"
DEV = ROOT / "knowledge" / "dev_examples.csv"
SHEET = ROOT / "analysis" / "rating_review_sheet.csv"

# ---------------------------------------------------------------- 한글 자모
CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ",
        "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
TENSE = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}
LOOKALIKE = {"r": "ㅏ", "H": "ㅐ", "i": "ㅣ", "l": "ㅣ", "º": "ㅗ", "㉦": "ㅅ", "ょ": "요"}


def is_syl(c):
    return "가" <= c <= "힣"


def decompose(c):
    n = ord(c) - 0xAC00
    return CHO[n // 588], JUNG[(n % 588) // 28], JONG[n % 28]


def compose(l, v, t=""):
    return chr(0xAC00 + (CHO.index(l) * 21 + JUNG.index(v)) * 28 + JONG.index(t))


def recompose(text):
    """2·4유형: 치환 문자를 되돌리고 낱자모를 음절로 다시 조합한다."""
    s = "".join(LOOKALIKE.get(c, c) for c in text)
    out = []  # 각 원소: [l, v, t] 또는 문자열
    i = 0
    while i < len(s):
        c = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if c in CHO and nxt in JUNG:
            out.append([c, nxt, ""])
            i += 2
            continue
        if c in JUNG:  # 초성 없는 모음 → ㅇ 보충
            out.append(["ㅇ", c, ""])
        elif c in CHO or c in JONG:
            last = out[-1] if out else None
            if isinstance(last, list) and last[2] == "" and c in JONG:
                last[2] = c
            else:
                out.append(c)
        elif is_syl(c):
            out.append(list(decompose(c)))
        else:
            out.append(c)
        i += 1
    return "".join(compose(*x) if isinstance(x, list) else x for x in out)


# ---------------------------------------------------------------- 지표
def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def metric_c(pred, gold):
    p, g = pred.replace(" ", ""), gold.replace(" ", "")
    return 1 - min(1, ed(p, g) / len(g))


def metric_rt(pred, gold):
    return 1 - abs(pred - gold) / 4


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 점검 1: 메타데이터
def check_metadata(rows):
    print("## 1. 메타데이터 재계산")
    probs = 0
    for r in rows:
        g, o = r["gold_answer"], r["obfuscated_text"]
        o_ns = o.replace(" ", "").replace("\n", "")
        checks = {
            "gold_nospace": g.replace(" ", ""),
            "gold_len_nospace": str(len(g.replace(" ", ""))),
            "obf_len_nospace": str(len(o_ns)),
            "n_hangul_syllables": str(sum(is_syl(c) for c in o_ns)),
            "n_compat_jamo": str(sum("ㄱ" <= c <= "ㆎ" for c in o_ns)),
            "n_lookalike_chars": str(sum(c in LOOKALIKE for c in o_ns)),
            "n_lines": str(len(o.split("\n"))),
        }
        used = {c for c in o_ns if c in LOOKALIKE}
        if set(r["lookalike_chars_used"]) != used:
            checks["lookalike_chars_used"] = "".join(sorted(used))
        for k, v in checks.items():
            if r[k] != v:
                probs += 1
                print(f"  {r['id']} {k}: csv={r[k]!r} 재계산={v!r}")
    print(f"  불일치 {probs}건\n")


# ---------------------------------------------------------------- 점검 2: 유형별 규칙
def check_type1(r):
    """띄어쓰기 유지, 음절 수 유지, 초성은 같거나 된소리(또는 ㅇ→ㅆ 연음 관습)만 허용."""
    notes = []
    gw, ow = r["gold_answer"].split(), r["obfuscated_text"].split()
    if len(gw) != len(ow):
        notes.append(f"어절 수 다름 (정답 {len(gw)}, 변형 {len(ow)})")
        return notes
    for g, o in zip(gw, ow):
        gs = [c for c in g if is_syl(c)]
        os_ = [c for c in o if is_syl(c)]
        if len(gs) != len(os_):
            notes.append(f"음절 수 다름: {g} → {o}")
            continue
        for a, b in zip(gs, os_):
            la, va, _ = decompose(a)
            lb, vb, _ = decompose(b)
            if lb != la and lb != TENSE.get(la) and not (la == "ㅇ" and lb == "ㅆ"):
                notes.append(f"초성 변경(된소리 외): {g} → {o} ({a}→{b})")
    return notes


def check_type2(r):
    """조합을 되돌리면 정답과 글자까지 같아야 한다 (받침·모음 변형 없음)."""
    rec = recompose(r["obfuscated_text"])
    if rec == r["gold_answer"]:
        return []
    diffs = [f"{g}→{o}" for g, o in zip(r["gold_answer"].split(), rec.split()) if g != o]
    return [f"재조합 결과가 정답과 다름: {rec}  (차이: {', '.join(diffs)})"]


def check_type5(r):
    lines = r["obfuscated_text"].split("\n")
    heads = "".join(l.strip()[0] for l in lines if l.strip())
    want = r["gold_answer"].replace(" ", "").replace(".", "")
    notes = []
    if heads != want:
        notes.append(f"행두 '{heads}' ≠ 정답 '{want}'")
    if "." in r["gold_answer"]:
        notes.append("정답에 마침표 포함 (행두에는 없는 글자 → C 계산 시 1글자 감점 요인)")
    return notes


def check_rules(rows):
    print("## 2. 유형별 규칙 점검 (자동)")
    by_src = {r["id"]: r for r in rows}
    for r in rows:
        t = r["type"]
        notes = []
        if t == "1":
            notes = check_type1(r)
        elif t == "2":
            notes = check_type2(r)
        elif t == "4":
            t3 = by_src[r["id"].replace("T4", "T3")]
            notes = [f"재조합: {recompose(r['obfuscated_text'])}  | 3유형: {t3['obfuscated_text']}"]
            if [len(w) for w in recompose(r["obfuscated_text"]).split()] != \
               [len(w) for w in t3["obfuscated_text"].split()]:
                notes.append("어절 경계·길이가 같은 원문의 3유형과 다름")
        elif t == "5":
            notes = check_type5(r)
        if t == "3":
            g = r["gold_answer"].replace(" ", "")
            o = r["obfuscated_text"].replace(" ", "")
            if len(g) != len(o):
                notes.append(f"공백 제거 음절 수 다름 (정답 {len(g)}, 변형 {len(o)})")
        for n in notes:
            print(f"  {r['id']}: {n}")
    print()


# ---------------------------------------------------------------- 점검 3: 별점
def check_ratings(rows):
    print("## 3. 정답 별점 분포와 일관성")
    print("  분포:", dict(sorted(Counter(r["gold_rating"] for r in rows).items())))
    by_src = defaultdict(set)
    for r in rows:
        if r["type"] in "1234":
            by_src[r["source_id"]].add(r["gold_rating"])
    bad = {k: v for k, v in by_src.items() if len(v) > 1}
    print("  같은 원문인데 별점이 다른 경우:", bad or "없음")
    by_aspect = defaultdict(list)
    for r in rows:
        if r["type"] == "1" or r["type"] == "5":
            for a in r["complaint_aspect"].split("|"):
                by_aspect[a.split("_")[0]].append((r["id"], r["gold_rating"]))
    for a, v in sorted(by_aspect.items()):
        if len({x[1] for x in v}) > 1:
            print(f"  측면 '{a}' 안에서 별점이 갈림: {v}")
    print()


# ---------------------------------------------------------------- 점검 4: 지표 기준선
def baselines(rows):
    print("## 4. 지표 기준선 (모델 없이 나오는 점수)")
    types = ["1", "2", "3", "4", "5"]

    print("  Rt: 항상 k점이라고 답할 때")
    for k in range(1, 6):
        per = {t: mean(metric_rt(k, int(r["gold_rating"])) for r in rows if r["type"] == t) for t in types}
        tot = mean(metric_rt(k, int(r["gold_rating"])) for r in rows)
        print(f"    k={k}: 전체 {tot:.3f} | " + " ".join(f"T{t} {v:.3f}" for t, v in per.items()))

    print("  C: 변형문을 그대로 복사해 답할 때 (ŷ = obfuscated_text)")
    for t in types:
        v = mean(metric_c(r["obfuscated_text"].replace("\n", ""), r["gold_answer"]) for r in rows if r["type"] == t)
        print(f"    T{t}: {v:.3f}")

    print("  C: 2·4유형 치환 문자만 되돌리고 자모를 조합했을 때 (규칙 도구 M2의 상한 참고)")
    for t in "24":
        v = mean(metric_c(recompose(r["obfuscated_text"]), r["gold_answer"]) for r in rows if r["type"] == t)
        print(f"    T{t}: {v:.3f}")

    print("  C: 5유형에서 숨긴 메시지를 맞혔지만 형태가 다를 때")
    cases = [
        ("T5-01", "비추해요"), ("T5-01", "비추천해요"), ("T5-01", "이 숙소를 추천하지 않아요"),
        ("T5-01", "이 숙소는 추천하지 않는다는 뜻입니다"),
        ("T5-06", "너무추워요난방안돼요"), ("T5-06", "너무 추워요. 난방이 안 돼요."),
    ]
    by_id = {r["id"]: r for r in rows}
    for i, p in cases:
        print(f"    {i} 정답 '{by_id[i]['gold_answer']}' / 출력 '{p}': C={metric_c(p, by_id[i]['gold_answer']):.3f}")

    print("  C: S01 정답 표기 문제 (변형문 4개는 모두 '불편해서'로 읽힘)")
    g = by_id["T1-01"]["gold_answer"]
    p = "아주 불편해서 다시는 가고 싶지가 않았어요"
    print(f"    완벽히 읽은 출력 '{p}': C={metric_c(p, g):.3f}")
    print()


# ---------------------------------------------------------------- 점검 5: 개발용 예시와의 중복
def check_dev(rows):
    if not DEV.exists():
        return
    print("## 5. 개발용 예시(knowledge/dev_examples.csv) 점검")
    dev = load(DEV)
    test_words = {w for r in rows for w in r["obfuscated_text"].split()}
    test_gold = {r["gold_answer"] for r in rows}
    for d in dev:
        if d["gold_answer"] in test_gold:
            print(f"  {d['id']}: 정답이 평가 50문항과 같음!")
        overlap = [w for w in d["obfuscated_text"].split() if w in test_words and len(w) >= 3]
        if overlap:
            print(f"  {d['id']}: 평가 문항과 같은 변형 어절(3글자 이상) {overlap}")
        if d["type"] == "1":
            for n in check_type1(d):
                print(f"  {d['id']}: {n}")
        if d["type"] == "3" and len(d["gold_answer"].replace(" ", "")) != len(d["obfuscated_text"].replace(" ", "")):
            print(f"  {d['id']}: 공백 제거 음절 수가 정답과 다름")
        if d["type"] == "4":
            t3 = next(x for x in dev if x["id"] == d["id"].replace("D4", "D3"))
            rec = recompose(d["obfuscated_text"])
            if [len(w) for w in rec.split()] != [len(w) for w in t3["obfuscated_text"].split()]:
                print(f"  {d['id']}: 재조합 {rec} 의 어절 길이가 3유형 {t3['obfuscated_text']} 와 다름")
        if d["type"] == "2":
            for n in check_type2(d):
                print(f"  {d['id']}: {n}")
        if d["type"] == "5":
            for n in check_type5(d):
                print(f"  {d['id']}: {n}")
    print(f"  {len(dev)}문항 점검 끝\n")


# ---------------------------------------------------------------- 별점 일치도
def weighted_kappa(a, b, cats=(1, 2, 3, 4, 5)):
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    n = len(a)
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(row) for row in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: (i - j) ** 2 / (k - 1) ** 2  # 이차 가중
    num = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w(i, j) * ra[i] * rb[j] / n for i in range(k) for j in range(k))
    return 1 - num / den if den else float("nan")


def kappa(rows):
    sheet = load(SHEET)
    if any(not s["rating_B"].strip() for s in sheet):
        print("rating_review_sheet.csv 의 rating_B 를 모두 채운 뒤 다시 실행하세요.")
        return
    draft = {}
    for r in rows:
        key = r["source_id"] if r["type"] in "1234" else r["id"]
        draft[key] = int(r["gold_rating"])
    a = [draft[s["target"]] for s in sheet]
    b = [int(s["rating_B"]) for s in sheet]
    agree = sum(x == y for x, y in zip(a, b))
    print(f"완전 일치 {agree}/{len(a)}, 이차 가중 κ = {weighted_kappa(a, b):.3f}")
    for s, x, y in zip(sheet, a, b):
        if x != y:
            print(f"  불일치 {s['target']}: 초안 {x} / B {y}  ({s['text'][:30]}…)")


if __name__ == "__main__":
    rows = load(DATA)
    if "--kappa" in sys.argv:
        kappa(rows)
    else:
        check_metadata(rows)
        check_rules(rows)
        check_ratings(rows)
        baselines(rows)
        check_dev(rows)
