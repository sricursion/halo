"""Training rows from the base model's own verified generations, each labelled with the effort it was generated at.

    python projects/filing_math/build_self_sft.py --items pool.jsonl --predictions low=dir_low medium=dir_med \
        high=dir_high --per_item low=2,medium=1,high=1 --exclude_groups excluded.txt --seed 0 --out rows.jsonl

A generation is kept when its answer is correct, it was not cut at the token cap, and it is one reasoning message
followed by one answer to the user, so the row renders back to exactly the text the model wrote.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from grading import is_correct, extract_answer, user_prompt

_GEN = re.compile(r"\s*to=self<\|message\|>(?P<reasoning>.*?)<\|eom\|><\|start\|>assistant to=user<\|message\|>"
                  r"(?P<answer>.*?)(?:<\|eot\|>)?\s*", re.S)


def parse(text: str) -> tuple[str, str] | None:
    """(reasoning, answer) of a generation with one reasoning message and one answer; None otherwise."""
    m = _GEN.fullmatch(text)
    if not m or "<|start|>" in m["reasoning"] or "<|start|>" in m["answer"]:
        return None
    return m["reasoning"], m["answer"].strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--predictions", nargs="+", required=True, help="effort=directory of predictions_seed*.jsonl with text")
    p.add_argument("--per_item", default="low=2,medium=1,high=1", help="most generations kept per item and effort")
    p.add_argument("--exclude_groups", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in Path(args.items).read_text(encoding="utf-8").splitlines() if l.strip()}
    held = set(Path(args.exclude_groups).read_text(encoding="utf-8").split()) if args.exclude_groups else set()
    caps = {k: int(v) for k, v in (kv.split("=") for kv in args.per_item.split(","))}
    rng = random.Random(args.seed)
    kept, skipped = defaultdict(list), Counter()
    for spec in args.predictions:
        effort, directory = spec.split("=", 1)
        for f in sorted(Path(directory).glob("predictions_seed*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                g = json.loads(line)
                item = items.get(g["id"])
                if item is None or item["group"] in held:
                    skipped["not in pool or held out"] += 1
                    continue
                parsed = parse(g.get("text", ""))
                if g.get("truncated") or parsed is None:
                    skipped["truncated or not one reasoning plus one answer"] += 1
                    continue
                if not is_correct(extract_answer(parsed[1], item), item):
                    skipped["wrong"] += 1
                    continue
                kept[(item["id"], effort)].append((parsed, g.get("gen_tokens")))
    rows = []
    for (iid, effort), gens in kept.items():
        rng.shuffle(gens)
        item = items[iid]
        for (reasoning, answer), _ in gens[:caps.get(effort, 0)]:
            rows.append({"id": iid, "group": item["group"], "type": item.get("type"), "teacher": f"self:{effort}",
                         "reasoning_effort": effort,
                         "messages": [{"role": "user", "content": user_prompt(item)},
                                      {"role": "assistant", "reasoning_content": reasoning, "content": answer}]})
    rng.shuffle(rows)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "by_effort": Counter(r["reasoning_effort"] for r in rows),
                      "items": len({r["id"] for r in rows}), "skipped": skipped}))


if __name__ == "__main__":
    main()
