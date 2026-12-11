"""Prompt text, answer parsing and grading shared by item generation, training data and the scorer.

Grading rule for our items: the answer is correct when it lies within half a unit of the requested precision (plus
0.01 unit, so both neighbours count when the gold sits on a rounding boundary), and an unanswerable item is correct
only with 'Answer: none'. FinQA items keep FinQA's own rule: relative tolerance, with 0.123 and 12.3 both accepted.
"""

from __future__ import annotations

import math
import re

ABSTAIN = "none"
INSTRUCTION = (
    "Work it out, then end your reply with one final line in the form 'Answer: <number>'. "
    "Write the number only, with no units, currency signs or thousands separators. "
    "Give a percentage as a percent number (12.5 means 12.5%) and a basis-point change in basis points. "
    "Round to {decimals} decimal places."
)
ABSTAIN_INSTRUCTION = " If the document does not contain what the question needs, end with the line 'Answer: none'."
CHOICE_INSTRUCTION = "Work it out, then end your reply with one final line in the form 'Answer: <letter>'."
LETTERS = "ABCDEFGHIJKLMNOP"


def user_prompt(item: dict) -> str:
    """The user turn for one item: the document or table with its context, the question and the instruction.
    A multiple-choice item (the general check) lists its options and asks for a letter."""
    if "choices" in item:
        options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
        return f"Question: {item['question'].strip()}\n\n{options}\n\n{CHOICE_INSTRUCTION}"
    parts = []
    if item.get("context"):
        parts.append(item["context"].strip())
    if item.get("document") or item.get("table"):
        parts.append((item.get("document") or item["table"]).strip())
    if item.get("post_context"):
        parts.append(item["post_context"].strip())
    parts.append("Question: " + item["question"].strip())
    instruction = INSTRUCTION.format(decimals=item.get("decimals", 2))
    parts.append(instruction + (ABSTAIN_INSTRUCTION if item.get("allow_abstain") else ""))
    return "\n\n".join(parts)


_NUM = re.compile(r"[-+]?\(?\$?\s*\d[\d,]*(?:\.\d+)?\)?%?|[-+]?\(?\$?\s*\.\d+\)?%?")


def parse_number(text: str) -> float | None:
    """Read a number written the way filings write it: commas, $, %, unicode minus, (123) for negative."""
    if text is None:
        return None
    t = text.strip().replace("−", "-").replace("–", "-").replace(" ", " ")
    m = _NUM.search(t)
    if not m:
        return None
    s = m.group(0)
    neg = s.startswith("-") or (s.startswith("(") and s.endswith(")")) or s.startswith("(-")
    digits = re.sub(r"[^\d.]", "", s)
    if not digits or digits == ".":
        return None
    try:
        v = float(digits)
    except ValueError:
        return None
    return -v if neg else v


_ANSWER = re.compile(r"answer\s*[:=]\s*\**\s*([^\n]*)", re.I)
_NONE = re.compile(r"^\W*(none|n/?a)\b", re.I)


_LETTER = re.compile(r"^\W*\(?([A-P])\b")


def extract_answer(reply: str, item: dict | None = None) -> float | str | None:
    """The last 'Answer:' line of the reply: a number, ABSTAIN for 'none', a letter for a multiple-choice item, or
    None when there is no answer."""
    hits = _ANSWER.findall(reply or "")
    if not hits:
        return None
    if item is not None and "choices" in item:
        m = _LETTER.match(hits[-1])
        return m.group(1) if m else None
    if _NONE.match(hits[-1]):
        return ABSTAIN
    return parse_number(hits[-1])


def is_correct(pred: float | str | None, item: dict) -> bool:
    if "choices" in item:
        return pred == item["answer"]
    if item.get("answerable") is False:
        return pred == ABSTAIN
    if not isinstance(pred, float) or not math.isfinite(pred):
        return False
    gold = float(item["answer"])
    unit = 10.0 ** (-int(item.get("decimals", 2)))
    if "rel_tol" in item:  # FinQA's rule
        candidates = [pred, pred / 100.0, pred * 100.0] if item.get("scale_lenient") else [pred]
        return any(abs(c - gold) <= max(0.5 * unit, float(item["rel_tol"]) * abs(gold)) for c in candidates)
    return abs(pred - gold) <= 0.51 * unit + 1e-9
