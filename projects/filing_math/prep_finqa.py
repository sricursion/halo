"""Convert FinQA (MIT licence, github.com/czyssrs/FinQA) to filing-math items: one JSONL row per numeric question.

    python projects/filing_math/prep_finqa.py --split test --out /tmp/finqa_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/{split}.json"


def markdown_table(rows: list[list[str]]) -> str:
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(c.strip() for c in rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(c.strip() for c in r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def convert(example: dict) -> dict | None:
    answer = example["qa"].get("exe_ans")
    if isinstance(answer, str):
        try:
            answer = float(answer)
        except ValueError:
            return None  # yes/no questions
    return {
        "id": "finqa-" + example["id"],
        "type": "finqa",
        "source": "FinQA",
        "context": " ".join(example.get("pre_text", [])),
        "table": markdown_table(example["table"]),
        "post_context": " ".join(example.get("post_text", [])),
        "question": example["qa"]["question"],
        "answer": float(answer),
        "decimals": 2,
        "rel_tol": 0.01,
        "scale_lenient": True,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with urllib.request.urlopen(SOURCE.format(split=args.split), timeout=120) as r:
        data = json.loads(r.read())
    items = [it for it in (convert(ex) for ex in data) if it is not None]
    random.Random(0).shuffle(items)  # FinQA files are grouped by company; a --limit sample should not be
    Path(args.out).write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    print(f"{len(items)} of {len(data)} {args.split} questions kept (numeric answers)")


if __name__ == "__main__":
    main()
