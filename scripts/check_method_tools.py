"""Non-benchmark checks for composition, input-only routing and candidate selection."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decode_tools import compose, decompose, inspect_text, normalize_glyphs
from method_prompts import medoid, messages

for code in range(0xAC00, 0xD7A4):
    ch = chr(code)
    assert compose(decompose(ch)) == ch
assert compose(decompose("꽃이 아름답고 국물이 따뜻하다.")) == "꽃이 아름답고 국물이 따뜻하다."
assert normalize_glyphs("ㄴr무 ㅈH미")[0] == "나무 재미"
assert normalize_glyphs("WiFi HOTEL 101")[0] == "WiFi HOTEL 101"
assert normalize_glyphs("ㅂrㅇ이")[0] == "방이"
assert normalize_glyphs("와ㄴ성")[0] == "완성"
assert inspect_text("가벼운 인사\n나른한 오후")["result"]["line_first_characters"] == "가나"
assert "line_first_characters" not in inspect_text("오늘은 맑다")["result"]
cs = [{"decoded": s, "rating": 4, "parse_ok": True} for s in ["나무가 예뻐요", "나무가 예뻐요.", "버스가 늦어요"]]
assert medoid(cs) == 0
msg = messages("새 문장", "multi3_judge", candidates=[{"decoded": "가" * 1000, "rating": 3, "reasoning": "LONG_REASON" * 1000}])
assert "LONG_REASON" not in msg[1]["content"]
assert '"decoded_truncated": true' in msg[1]["content"]
print("PASS: 11,172 Hangul round trips and non-benchmark tool/selector/context checks")
