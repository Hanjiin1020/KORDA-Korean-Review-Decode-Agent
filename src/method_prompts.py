"""Fixed interventions. The only item-level input is the original review string."""
import json
from pathlib import Path
from decode_tools import edit_distance, letters_only

ROOT = Path(__file__).resolve().parents[1]
VANILLA = (ROOT / "configs/prompts/vanilla_system.txt").read_text(encoding="utf-8")
GRAMMAR = (ROOT / "knowledge/decoding_grammar.txt").read_text(encoding="utf-8")
HINT = """
The text may deliberately disguise Korean. Recover the intended wording faithfully.
Do not invent details or summarize away clauses. Keep decoded concise and in Korean.
Return the same JSON schema; reasoning is a brief summary of visible evidence.
"""
TOOL_INSTRUCTION = """
The user message includes results of deterministic text tools. These are hypotheses,
not answers. Compare them with the original review and use only supported readings.
If line-edge characters form a coherent hidden message, decoded should contain that
message itself with minimal spacing/punctuation, without expanding it into a review.
"""
STRATEGIES = [
    "Prioritize local character evidence: recover one word at a time and preserve every supported clause.",
    "Prioritize pronunciation and grammar: ignore misleading spaces, reconstruct stems and endings, then check every word against the glyphs."
]


def messages(text, condition, evidence=None, strategy=None, previous=None, candidates=None):
    system = VANILLA + HINT
    if condition in {"grammar", "grammar_tools", "refine3", "candidate", "multi3_judge"}:
        system += "\n" + GRAMMAR
    user = text
    if evidence is not None:
        system += TOOL_INSTRUCTION
        user = "ORIGINAL REVIEW:\n" + text + "\n\nTEXT TOOL OBSERVATIONS:\n" + json.dumps(evidence["result"], ensure_ascii=False)
    if strategy is not None:
        system += "\nINDEPENDENT DECODING STRATEGY: " + STRATEGIES[strategy]
    if previous is not None:
        system += """
Review the previous reconstruction critically against the ORIGINAL REVIEW. Correct
unsupported words, missed negation, quantities and missing clauses. Keep a correct
reading unchanged. Do not add events or expand a short hidden message. Return one
revised answer in the original JSON schema. This is a fresh review of the evidence.
"""
        user += "\n\nPREVIOUS RECONSTRUCTION:\n" + json.dumps(previous, ensure_ascii=False)
    if candidates is not None:
        system += """
Compare the three independent reconstructions against the ORIGINAL REVIEW and tool
observations. Agreement alone is not proof. Choose the reading whose words and
clauses are best supported, resolve conflicts using visible characters and grammar,
and remove unsupported additions. Return the final answer in the original schema.
"""
        summaries = []
        for c in candidates:
            decoded = c.get("decoded")
            truncated = isinstance(decoded, str) and len(decoded) > 256
            summaries.append({"decoded": decoded[:256] if truncated else decoded,
                              "rating": c.get("rating"), "decoded_truncated": truncated})
        user += "\n\nCANDIDATE RECONSTRUCTIONS (answer fields only; truncated=true means an incomplete hypothesis):\n" + json.dumps(summaries, ensure_ascii=False)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def public_answer(rec):
    return {k: rec.get(k) for k in ("reasoning", "decoded", "rating")}


def medoid(candidates):
    """Text-consensus selection, no gold/rating priors or additional model calls."""
    valid = [i for i, r in enumerate(candidates) if r.get("parse_ok") and r.get("decoded") and r.get("rating")]
    if not valid:
        return 0
    texts = {i: letters_only(candidates[i]["decoded"]) for i in valid}
    def distance(i):
        return sum(edit_distance(texts[i], texts[j]) / max(len(texts[i]), len(texts[j]), 1) for j in valid)
    return min(valid, key=lambda i: (distance(i), i))
