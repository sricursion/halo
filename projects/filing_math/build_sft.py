"""Turn verified teacher solutions into Halo SFT rows, keeping held-out companies and question types out of training.

    python projects/filing_math/build_sft.py --items a.jsonl b.jsonl --traces t1.jsonl t2.jsonl \
        --exclude_groups eval_groups.txt --exclude_types bps_change --per_item 2 --out sft.jsonl

Each row is {"messages": [user, assistant], "reasoning_effort": <level>}: the teacher's worked steps go in the
assistant's reasoning_content (Glimmer's to=self channel), and the answer line, written from the program gold, in its
content. Only traces that quote the source's numbers and write the calculation are kept.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from grading import ABSTAIN, is_correct, user_prompt

# the closing "Answer: ..." phrase only; reasoning written before it on the same line stays
_ANSWER_LINE = re.compile(r"[\s*_]*(?:final\s+)?answer[\s*_]*[:=][^\n]*\s*$", re.I)


def read_jsonl(paths: list[str]) -> list[dict]:
    return [json.loads(line) for p in paths for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]


def format_answer(item: dict) -> str:
    """The answer line from the program gold at the requested precision, or the abstain line."""
    if item.get("answerable") is False:
        return f"Answer: {ABSTAIN}"
    text = f"{float(item['answer']):.{int(item.get('decimals', 2))}f}"
    return "Answer: " + ("0" if re.fullmatch(r"-?0\.?0*", text) else text)


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def shows_work(item: dict, steps: str) -> bool:
    """True when the steps quote the source: a lookup names the printed value; a calculation quotes at least two
    printed numbers and writes the arithmetic."""
    if item.get("answerable") is False:
        return bool(steps.strip())
    source = _numbers(item.get("document") or item.get("table") or "")
    if item.get("family") == "lookup":
        return bool(_numbers(steps) & source)
    return len(_numbers(steps) & source) >= 2 and bool(re.search(r"[=×*/÷−+-]", steps))


def to_row(item: dict, trace: dict, effort: str) -> dict:
    steps = _ANSWER_LINE.sub("", trace["text"].strip()).strip()
    return {"id": item["id"], "group": item.get("group", item.get("source", "")), "type": item.get("type"),
            "teacher": trace["teacher"], "reasoning_effort": effort,
            "messages": [{"role": "user", "content": user_prompt(item)},
                         {"role": "assistant", "reasoning_content": steps, "content": format_answer(item)}]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--exclude_groups", default=None, help="file with one held-out company group per line")
    p.add_argument("--exclude_types", nargs="*", default=[])
    p.add_argument("--per_item", type=int, default=1, help="distinct verified solutions kept per item")
    p.add_argument("--reasoning_effort", default="low,medium,high", help="levels drawn per row, comma-separated")
    p.add_argument("--max_unanswerable_share", type=float, default=1.0, help="cap on abstain rows as a share of all rows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    items = {it["id"]: it for it in read_jsonl(args.items)}
    held = set(Path(args.exclude_groups).read_text(encoding="utf-8").split()) if args.exclude_groups else set()
    verified = defaultdict(list)
    for tr in read_jsonl(args.traces):
        # graded again against the item's current gold, so a label fixed after the teachers ran is respected
        if tr.get("ok") and tr.get("finish") != "length" and tr["id"] in items and is_correct(tr.get("pred"), items[tr["id"]]):
            verified[tr["id"]].append(tr)
    rng = random.Random(args.seed)
    efforts = args.reasoning_effort.split(",")
    rows, skipped = [], defaultdict(int)
    for iid, traces in verified.items():
        item = items[iid]
        if item.get("group") in held:
            skipped["held-out group"] += 1
            continue
        if item.get("type") in args.exclude_types:
            skipped["held-out type"] += 1
            continue
        unique = [t for t in {_ANSWER_LINE.sub("", t["text"].strip()): t for t in traces}.values()
                  if shows_work(item, _ANSWER_LINE.sub("", t["text"].strip()))]
        if not unique:
            skipped["no worked trace"] += 1
            continue
        unique.sort(key=lambda t: len(t["text"]))
        rows += [to_row(item, t, rng.choice(efforts)) for t in unique[:args.per_item]]
    abstain = [r for r in rows if r["messages"][1]["content"] == f"Answer: {ABSTAIN}"]
    keep = int(args.max_unanswerable_share * (len(rows) - len(abstain)) / max(1e-9, 1 - args.max_unanswerable_share)) \
        if args.max_unanswerable_share < 1 else len(abstain)
    if len(abstain) > keep:
        dropped = set(id(r) for r in rng.sample(abstain, len(abstain) - keep))
        rows = [r for r in rows if id(r) not in dropped]
        skipped["abstain rows over the cap"] += len(dropped)
    rng.shuffle(rows)
    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows from {len(verified)} verified items; skipped {dict(skipped)}")


if __name__ == "__main__":
    main()
