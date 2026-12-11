"""Prompt text, answer parsing and grading shared by item generation, training data and the scorer."""

from __future__ import annotations

import math
import re

INSTRUCTION = (
    "Work it out, then end your reply with one final line in the form 'Answer: <number>'. "
    "Write the number only, with no units, currency signs or thousands separators. "
    "Give a percentage as a percent number (12.5 means 12.5%) and a basis-point change in basis points. "
    "Round to {decimals} decimal places."
)


def user_prompt(item: dict) -> str:
    """The user turn for one item: context, table, question and the answer instruction."""
    parts = []
    if item.get("context"):
        parts.append(item["context"].strip())
    parts.append(item["table"].strip())
    if item.get("post_context"):
        parts.append(item["post_context"].strip())
    parts.append("Question: " + item["question"].strip())
    parts.append(INSTRUCTION.format(decimals=item.get("decimals", 2)))
    return "\n\n".join(parts)


_NUM = re.compile(r"[-+]?\(?\$?\s*\d[\d,]*(?:\.\d+)?\)?%?|[-+]?\(?\$?\s*\.\d+\)?%?")


def parse_number(text: str) -> float | None:
    """Read a number written the way filings write it: commas, $, %, unicode minus, (123) for negative."""
    if text is None:
        return None
    t = text.strip().replace("−", "-").replace("–", "-").replace(" ", " ")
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


def extract_answer(reply: str) -> float | None:
    """The number on the last 'Answer:' line of the reply."""
    hits = _ANSWER.findall(reply or "")
    if not hits:
        return None
    return parse_number(hits[-1])


def is_correct(pred: float | None, item: dict) -> bool:
    """Within half a unit of the requested rounding, or within the item's relative tolerance."""
    if pred is None or not math.isfinite(pred):
        return False
    gold = float(item["answer"])
    decimals = int(item.get("decimals", 2))
    abs_tol = 0.5 * 10 ** (-decimals) + 1e-9
    rel_tol = float(item.get("rel_tol", 0.005))
    candidates = [pred]
    if item.get("scale_lenient"):  # FinQA mixes 0.123 and 12.3 for percentages
        candidates += [pred / 100.0, pred * 100.0]
    return any(abs(c - gold) <= max(abs_tol, rel_tol * abs(gold)) for c in candidates)
