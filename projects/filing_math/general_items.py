"""The general check for regressions: a fixed seeded sample of GSM8K test and MMLU-Pro test, in eval.py's item format.

    python projects/filing_math/general_items.py --gsm8k 200 --mmlu_pro 300 --out general.jsonl

MMLU-Pro is sampled evenly across its categories. Scored by eval.py like any other item file.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset


def gsm8k(n: int, rng: random.Random) -> list[dict]:
    rows = list(load_dataset("openai/gsm8k", "main", split="test"))
    out = []
    for i in sorted(rng.sample(range(len(rows)), n)):
        gold = float(re.sub(r"[^\d.\-]", "", rows[i]["answer"].split("####")[-1]))
        out.append({"id": f"gsm8k-{i}", "type": "gsm8k", "group": "gsm8k", "question": rows[i]["question"],
                    "answer": gold, "decimals": 0})
    return out


def mmlu_pro(n: int, rng: random.Random) -> list[dict]:
    by_cat = defaultdict(list)
    for row in load_dataset("TIGER-Lab/MMLU-Pro", split="test"):
        by_cat[row["category"]].append(row)
    cats = sorted(by_cat)
    out = []
    for k, cat in enumerate(cats):
        take = n // len(cats) + (k < n % len(cats))
        for row in rng.sample(by_cat[cat], take):
            out.append({"id": f"mmlupro-{row['question_id']}", "type": f"mmlu_pro/{cat}", "group": "mmlu_pro",
                        "question": row["question"], "choices": row["options"], "answer": row["answer"]})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gsm8k", type=int, default=200)
    p.add_argument("--mmlu_pro", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = random.Random(args.seed)
    items = gsm8k(args.gsm8k, rng) + mmlu_pro(args.mmlu_pro, rng)
    Path(args.out).write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    print(f"{len(items)} items")


if __name__ == "__main__":
    main()
