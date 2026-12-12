"""General questions whose base-model answers, reasoning included, are replayed in training so the decision task does
not teach the model to stop reasoning everywhere. Train splits only, none overlapping the general check.

    python projects/cve_triage/replay_items.py --gsm8k 3000 --arc 2000 --out replay_items.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gsm8k", type=int, default=3000)
    p.add_argument("--arc", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = random.Random(args.seed)
    items = []
    gsm = list(load_dataset("openai/gsm8k", "main", split="train"))
    for i in sorted(rng.sample(range(len(gsm)), min(args.gsm8k, len(gsm)))):
        gold = float(re.sub(r"[^\d.\-]", "", gsm[i]["answer"].split("####")[-1]))
        items.append({"id": f"gsm8k-train-{i}", "type": "gsm8k", "group": "replay", "question": gsm[i]["question"],
                      "answer": gold, "decimals": 0})
    arc = [r for cfg in ("ARC-Challenge", "ARC-Easy") for r in load_dataset("allenai/ai2_arc", cfg, split="train")]
    for r in rng.sample(arc, min(args.arc, len(arc))):
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        items.append({"id": f"arc-train-{r['id']}", "type": "arc", "group": "replay", "question": r["question"],
                      "choices": texts, "answer": "ABCDEFGHIJ"[labels.index(r["answerKey"])]})
    Path(args.out).write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")
    print(json.dumps({"items": len(items)}))


if __name__ == "__main__":
    main()
