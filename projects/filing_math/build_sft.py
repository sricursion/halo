"""Turn verified teacher solutions into Halo SFT rows, keeping held-out companies and question types out of training.

    python projects/filing_math/build_sft.py --items a.jsonl b.jsonl --traces t1.jsonl t2.jsonl \
        --exclude_groups eval_groups.txt --exclude_types bps_change --per_item 2 --out sft.jsonl

Each row is {"messages": [user, assistant], "reasoning_effort": "low"}: the teacher's worked steps go in the
assistant's reasoning_content (Glimmer's to=self channel) and the answer line in its content.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from grading import user_prompt

_ANSWER_LINE = re.compile(r"\n?[^\n]*answer\s*[:=][^\n]*\s*$", re.I)


def read_jsonl(paths: list[str]) -> list[dict]:
    return [json.loads(line) for p in paths for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]


def format_answer(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}"
    return "0" if re.fullmatch(r"-?0\.?0*", text) else text


def to_row(item: dict, trace: dict, effort: str) -> dict:
    steps = _ANSWER_LINE.sub("", trace["text"].strip()).strip()
    return {"id": item["id"], "group": item.get("group", item.get("source", "")), "type": item.get("type"),
            "teacher": trace["teacher"], "reasoning_effort": effort,
            "messages": [{"role": "user", "content": user_prompt(item)},
                         {"role": "assistant", "reasoning_content": steps,
                          "content": "Answer: " + format_answer(trace["pred"], int(item.get("decimals", 2)))}]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--exclude_groups", default=None, help="file with one held-out company group per line")
    p.add_argument("--exclude_types", nargs="*", default=[])
    p.add_argument("--per_item", type=int, default=1, help="distinct verified solutions kept per item")
    p.add_argument("--reasoning_effort", default="low")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    items = {it["id"]: it for it in read_jsonl(args.items)}
    held = set(Path(args.exclude_groups).read_text(encoding="utf-8").split()) if args.exclude_groups else set()
    verified = defaultdict(list)
    for tr in read_jsonl(args.traces):
        if tr.get("ok") and tr.get("correct") and tr.get("finish") != "length" and tr["id"] in items:
            verified[tr["id"]].append(tr)
    rng = random.Random(args.seed)
    rows, skipped = [], defaultdict(int)
    for iid, traces in verified.items():
        item = items[iid]
        if item.get("group") in held:
            skipped["held-out group"] += 1
            continue
        if item.get("type") in args.exclude_types:
            skipped["held-out type"] += 1
            continue
        unique = list({_ANSWER_LINE.sub("", t["text"].strip()): t for t in traces}.values())
        unique.sort(key=lambda t: len(t["text"]))
        rows += [to_row(item, t, args.reasoning_effort) for t in unique[:args.per_item]]
    rng.shuffle(rows)
    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows from {len(verified)} verified items; skipped {dict(skipped)}")


if __name__ == "__main__":
    main()
