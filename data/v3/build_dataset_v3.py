"""v3 데이터셋 생성 스크립트.

실행: python3 data/v3/build_dataset_v3.py
출력: data/v3/dataset_v3.csv, data/v3/dataset_v3_overview.jpg

v1(data/dataset.csv)에서 바꾼 것
- 라벨: 별점 → 호/불호 이진 라벨 (gold_label 1 = 호, 0 = 불호)
- 1~4유형 01~05: 짧은 부정 원문(S01~S05) → 두 문장짜리 긍정 원문 P01~P05 (네 유형이 공유)
- 1~4유형 06~10: 부정 원문 S06~S10 유지. 유사 문자만 바꿈: º → ⊥ (ㅗ), ょ → ㅇ⫫ (요 = ㅇ + ㅛ)
  v1 규칙 점검(analysis/dataset_audit.py)에서 찾은 오류 T1-08(연음), T2-10(화자실), T4-09(ㄴ 누락)도 고침
- 5유형: 글은 v1 그대로, 라벨만 불호(0)
- 계산 열은 이 스크립트가 채우고, 끝에 analysis/dataset_audit.py의 규칙 점검을 v3 치환표로 돌린다
"""
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import dataset_audit as A  # noqa: E402

OUT_DIR = ROOT / "data" / "v3"
OLD = ROOT / "data" / "dataset.csv"

# v3 유사 문자 표. º와 ょ는 쓰지 않는다. ⫫(U+2AEB, DOUBLE UP TACK)는 ㅛ 한 글자이므로
# '요'는 'ㅇ⫫'로 쓴다. audit 모듈의 표를 이것으로 바꿔서 재조합 점검에 쓴다.
LOOKALIKE_V3 = {"r": "ㅏ", "H": "ㅐ", "i": "ㅣ", "l": "ㅣ", "⊥": "ㅗ", "㉦": "ㅅ", "⫫": "ㅛ"}
A.LOOKALIKE = LOOKALIKE_V3

# ---------------------------------------------------------------- 긍정 원문 P01~P05 (두 문장)
POS_SOURCES = {
    "P01": ("방이 넓고 정말 깨끗했어요. 다음에도 꼭 다시 오고 싶어요.",
            "room_cleanliness|revisit"),
    "P02": ("호스트가 친절하게 맛집도 알려줬어요. 덕분에 여행이 훨씬 즐거웠어요.",
            "host_kindness"),
    "P03": ("침대가 편해서 매일 푹 잤어요. 창밖으로 보이는 바다 풍경도 최고였어요.",
            "bed_comfort|view"),
    "P04": ("역에서 가까워서 다니기 편했어요. 주변에 편의점도 있어서 좋았어요.",
            "location"),
    "P05": ("사진보다 실제 방이 더 예뻤어요. 가격도 저렴해서 친구들한테 추천했어요.",
            "listing_match|value_for_money|recommend"),
}

# 유형 1~4 변형문. 4유형은 같은 원문 3유형의 어절 경계 위에 2유형 문자와 1유형 변형을 더한다.
POS_OBF = {
    "P01": [
        "빵잉 넒꼬 쩡맒 깨끚햇써요. 따음엤또 꼮 따씨 옿꼬 씦엏요.",
        "ㅂrㅇ이 넓ㄱ⊥ 정말 ㄲHㄲㅡㅅㅎHㅆ어ㅇ⫫. ㄷrㅇㅡㅁ에ㄷ⊥ 꼭 ㄷr㉦ㅣ ㅇ⊥ㄱ⊥ 싶어ㅇ⫫.",
        "방이널 꼬정말깨 끄태써요. 다으 메도꼭다 시오고시퍼요.",
        "빵ㅇl널 ㄲ⊥정맒ㄲH 끄ㅌHㅆㅓㅇ⫫. ㄷrㅇㅡ 메ㄷ⊥꼮ㄸr ㅆiㅇ⊥ㄲ⊥씨퍼ㅇ⫫.",
    ],
    "P02": [
        "홋쓰틓가 칁쩔핡께 맜찝또 앓렸쭤써요. 떡뿐엒 엮행잉 훯씬 쯜꺼웟써요.",
        "ㅎ⊥스트ㄱr 친절ㅎrㄱㅔ 맛집ㄷ⊥ ㅇrㄹ려줬어ㅇ⫫. 덕분에 ㅇㅕㅎHㅇ이 훨씬 즐ㄱㅓ웠어ㅇ⫫.",
        "호스트 가친저라 게맏찝또 알려줘써요. 덕뿌 네여행 이훨씬즐 거워써요.",
        "ㅎ⊥쓰틓 ㄱr칁저ㄹr ㄱㅔ맏찝또 ㅇrㄹ려쭤ㅆㅓㅇ⫫. 떡뿌 ㄴㅔㅇㅕㅎHㅇ ㅇi훯씬쯜 ㄱㅓ워ㅆㅓㅇ⫫.",
    ],
    "P03": [
        "칢때갉 펺햇써 맺잃 풐 짰써요. 챵밖읁롷 뽀잉눈 빠따 풍꼉또 쵧꼬엿써요.",
        "침ㄷHㄱr 편ㅎH서 ㅁHㅇiㄹ 푹 잤어ㅇ⫫. 창밖으로 ㅂ⊥이는 ㅂrㄷr 풍경ㄷ⊥ 최ㄱ⊥였어ㅇ⫫.",
        "침대 가펴내 서매일푹 자써요. 창바 끄로보이 는바다풍 경도최고 여써요.",
        "칢ㄸH ㄱr펴ㄴH ㅆㅓㅁHㅇlㄹ풐 ㅈrㅆㅓㅇ⫫. 챵ㅂr 끄롷ㅂ⊥ㅇi 눈ㅂrㄷr풍 꼉ㄷ⊥쵧ㄲ⊥ ㅇㅕㅆㅓㅇ⫫.",
    ],
    "P04": [
        "엮엒써 깕깎웟써 따닚끼 펹햇써요. 쮸볁엙 펺읫쩜또 잇써써 쫗앗써요.",
        "역에서 ㄱrㄲr워서 ㄷrㄴiㄱi 편ㅎHㅆ어ㅇ⫫. 주변에 편의점ㄷ⊥ 있어서 ㅈ⊥ㅎ았어ㅇ⫫.",
        "여게 서가까워 서다니기펴 내써요. 주벼 네펴니점 도이써 서조아써요.",
        "엮ㄱㅔ ㅆㅓㄱrㄲr웟 ㅆㅓㄷrㄴlㄲi펴 ㄴHㅆㅓㅇ⫫. 쮸볘 ㄴㅔ폈ㄴl쩜 ㄷ⊥ㅇiㅆㅓ ㅆㅓㅈ⊥ㅇrㅆㅓㅇ⫫.",
    ],
    "P05": [
        "샂짊뽀따 씰쪠 빵잉 떠 옛뻣써요. 깕껵또 쩌렶햇써 칁꾸듫핝테 츄쳕햇써요.",
        "ㅅr진ㅂ⊥ㄷr ㉦ㅣㄹ제 ㅂrㅇ이 ㄷㅓ 예뻤어ㅇ⫫. ㄱr격ㄷ⊥ ㅈㅓ렴ㅎH서 친구들ㅎrㄴ테 ㅊㅜ천ㅎHㅆ어ㅇ⫫.",
        "사진 보다실쩨 방이더예 뻐써요. 가격 또저려매 서친구들 한테추처 내써요.",
        "샂짊 ㅂ⊥ㄷr씰ㅉㅔ 빵ㅇlㄸㅓ옛 뻐ㅆㅓㅇ⫫. ㄱr껵 또ㅈㅓ려ㅁH ㅆㅓ칁ㄱㅜ듫 ㅎrㄴ테ㅊㅜㅊㅓ ㄴHㅆㅓㅇ⫫.",
    ],
}

# v1 오류 수정 (06~10에 해당하는 것만). 유사 문자 치환 전 v1 글 기준으로 바꾼다.
V1_FIXES = {
    "T1-08": ("꺼럿써", "껋엇써"),          # 연음(3유형 규칙) → 1유형 방식
    "T2-10": ("ㅎㅘㅈr㉦ㅣㄹ", "ㅎㅘㅈrㅇ㉦ㅣㄹ"),  # 화자실 → 화장실
    "T4-09": ("ㅇl㉦ㅣ", "ㅇlㄴ㉦ㅣ"),          # 이시간 → 인시간
}


def to_v3_chars(text):
    return text.replace("º", "⊥").replace("ょ", "ㅇ⫫")


COLUMNS = ["idx", "id", "type", "type_name_ko", "type_name_en", "transform_ops", "transform_desc",
           "length", "n_gold_sentences", "source_id", "n_lines", "obfuscated_text", "answer_kind",
           "gold_answer", "gold_nospace", "gold_len_nospace", "obf_len_nospace", "n_hangul_syllables",
           "n_compat_jamo", "n_lookalike_chars", "lookalike_chars_used", "spacing", "surface_cer",
           "surface_sentiment", "true_sentiment", "aspect", "trap_line",
           "gold_label", "gold_polarity", "gold_rating"]


def computed(gold, obf, t):
    g = gold.replace(" ", "")
    o = obf.replace(" ", "").replace("\n", "")
    return {
        "gold_nospace": g,
        "gold_len_nospace": len(g),
        "obf_len_nospace": len(o),
        "n_hangul_syllables": sum(A.is_syl(c) for c in o),
        "n_compat_jamo": sum("ㄱ" <= c <= "ㆎ" for c in o),
        "n_lookalike_chars": sum(c in LOOKALIKE_V3 for c in o),
        "lookalike_chars_used": "".join(sorted({c for c in o if c in LOOKALIKE_V3})),
        "n_lines": len(obf.split("\n")),
        "surface_cer": round(min(1, A.ed(o, g) / len(g)), 4) if t != "5" else "",
    }


def build():
    old = A.load(OLD)
    old_by_id = {r["id"]: r for r in old}
    type_meta = {}
    for r in old:
        type_meta.setdefault(r["type"], {k: r[k] for k in
                             ["type_name_ko", "type_name_en", "transform_ops", "transform_desc",
                              "answer_kind", "spacing"]})
    rows = []
    for t in "1234":
        for i, (sid, (gold, aspect)) in enumerate(POS_SOURCES.items(), 1):
            obf = POS_OBF[sid][int(t) - 1]
            r = {"id": f"T{t}-{i:02d}", "type": t, **type_meta[t], "length": "long",
                 "n_gold_sentences": 2, "source_id": sid, "obfuscated_text": obf,
                 "gold_answer": gold, "surface_sentiment": "positive",
                 "true_sentiment": "positive", "aspect": aspect, "trap_line": "", "gold_label": 1}
            r.update(computed(gold, obf, t))
            rows.append(r)
        for i in range(6, 11):
            o = old_by_id[f"T{t}-{i:02d}"]
            obf = o["obfuscated_text"]
            if o["id"] in V1_FIXES:
                a, b = V1_FIXES[o["id"]]
                assert a in obf, (o["id"], a)
                obf = obf.replace(a, b)
            obf = to_v3_chars(obf)
            r = {k: o[k] for k in COLUMNS if k in o}
            r.update(obfuscated_text=obf, aspect=o["complaint_aspect"], gold_label=0)
            r.update(computed(o["gold_answer"], obf, t))
            rows.append(r)
    for o in old:
        if o["type"] != "5":
            continue
        r = {k: o[k] for k in COLUMNS if k in o}
        r.update(aspect=o["complaint_aspect"], gold_label=0)
        r.update(computed(o["gold_answer"], o["obfuscated_text"], "5"))
        rows.append(r)
    for i, r in enumerate(rows, 1):
        r["idx"] = i
        r["gold_polarity"] = "호" if r["gold_label"] == 1 else "불호"
        # v1 코드 호환용: src/pipeline.py가 gold_rating 열을 읽는다. 채점에는 쓰지 않는다.
        r["gold_rating"] = 5 if r["gold_label"] == 1 else 1
    return rows


def write_csv(rows):
    path = OUT_DIR / "dataset_v3.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    return path


def audit(rows):
    rows = [{k: str(v) for k, v in r.items()} for r in rows]
    for r in rows:  # check_metadata가 읽는 열 이름 맞추기
        r.setdefault("complaint_aspect", r["aspect"])
    A.check_metadata(rows)
    A.check_rules(rows)
    bad = [c for r in rows for c in r["obfuscated_text"] if c in "ºょ"]
    print("## 금지 문자 º, ょ:", len(bad), "개")
    by_id = {r["id"]: r for r in rows}
    print("## 2유형 재조합 = 정답:",
          sum(A.recompose(by_id[f"T2-{i:02d}"]["obfuscated_text"]) == by_id[f"T2-{i:02d}"]["gold_answer"]
              for i in range(1, 11)), "/ 10")
    lab = Counter(r["gold_label"] for r in rows)
    print("## 라벨 분포 (1 = 호, 0 = 불호):", dict(sorted(lab.items())),
          " 1~4유형:", dict(sorted(Counter(r["gold_label"] for r in rows if r["type"] != "5").items())))
    print("## 유사 문자 사용:", dict(Counter(c for r in rows for c in r["obfuscated_text"]
                                         if c in LOOKALIKE_V3)))


# ---------------------------------------------------------------- 이미지
def draw(rows):
    from PIL import Image, ImageDraw, ImageFont
    noto = "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"
    noto_b = "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc"
    stix = "/usr/share/fonts/stix/STIX-Regular.otf"  # ⫫는 Noto에 없다
    KR = 1

    def fonts(size, bold=False):
        return (ImageFont.truetype(noto_b if bold else noto, size, index=KR),
                ImageFont.truetype(stix, size))

    f, fs, fb, ft = fonts(22), fonts(19), fonts(24, True), fonts(34, True)

    def text(g, xy, s, font, fill):
        """Noto에 없는 글자(⫫)만 STIX로 그린다."""
        x, y = xy
        main, fb_font = font
        for ch in s:
            fo = fb_font if ch == "⫫" else main
            g.text((x, y + (3 if ch == "⫫" else 0)), ch, font=fo, fill=fill)
            x += g.textlength(ch, font=fo)

    W, PAD, LAB = 2600, 40, 150
    NAVY = (11, 58, 140)
    POL_COLOR = {1: (40, 120, 60), 0: (192, 40, 40)}

    by_src = {}
    for r in rows:
        if r["type"] != "5":
            by_src.setdefault(r["source_id"], {})[r["type"]] = r
    t5 = [r for r in rows if r["type"] == "5"]
    H = 150 + len(by_src) * 250 + 120 + sum(60 + 26 * r["n_lines"] for r in t5) + 200
    img = Image.new("RGB", (W, H), "white")
    g = ImageDraw.Draw(img)
    y = PAD
    text(g, (PAD, y), "KORDA 데이터셋 v3: 정답(GT)과 변형문 50문항", ft, NAVY)
    y += 50
    text(g, (PAD, y), "라벨: 호(1) / 불호(0)   |   1~4유형 01~05 = 긍정 P01~P05, 06~10 = 부정 S06~S10   |   "
         "유사 문자 r H i l ⊥ ㉦ ⫫ (º, ょ 사용 안 함)", fs, (80, 80, 80))
    y += 50
    for sid, d in by_src.items():
        r1 = d["1"]
        lab = int(r1["gold_label"])
        g.rectangle([PAD, y, W - PAD, y + 235], outline=(200, 205, 215), width=2)
        g.rectangle([PAD, y, W - PAD, y + 44], fill=(235, 240, 250))
        text(g, (PAD + 12, y + 7), f"{sid}  GT:", fb, NAVY)
        text(g, (PAD + 150, y + 8), r1["gold_answer"], f, (0, 0, 0))
        g.rounded_rectangle([W - PAD - 160, y + 6, W - PAD - 10, y + 38], 8, fill=POL_COLOR[lab])
        text(g, (W - PAD - 130, y + 8), "호 (1)" if lab else "불호 (0)", fs, "white")
        yy = y + 52
        for t in "1234":
            r = d[t]
            text(g, (PAD + 12, yy), r["id"], fs, (90, 90, 90))
            text(g, (PAD + LAB, yy - 2), r["obfuscated_text"], f, (0, 0, 0))
            yy += 45
        y += 250
    y += 20
    text(g, (PAD, y), "5유형 세로드립 (글은 v1 그대로, 모두 불호)", fb, NAVY)
    y += 50
    for r in t5:
        text(g, (PAD + 12, y), r["id"], fs, (90, 90, 90))
        text(g, (PAD + LAB, y - 2), f"GT: {r['gold_answer']}", fb, (0, 0, 0))
        g.rounded_rectangle([W - PAD - 160, y - 2, W - PAD - 10, y + 30], 8, fill=POL_COLOR[0])
        text(g, (W - PAD - 130, y), "불호 (0)", fs, "white")
        yy = y + 36
        for ln in r["obfuscated_text"].split("\n"):
            ln = ln.strip()
            text(g, (PAD + LAB + 20, yy), ln[0], fb, (192, 40, 40))
            text(g, (PAD + LAB + 48, yy + 1), ln[1:], fs, (60, 60, 60))
            yy += 26
        y = yy + 14
    img = img.crop((0, 0, W, y + PAD))
    path = OUT_DIR / "dataset_v3_overview.jpg"
    img.save(path, quality=92)
    return path


if __name__ == "__main__":
    rows = build()
    print("CSV:", write_csv(rows))
    audit(rows)
    print("JPG:", draw(rows))
