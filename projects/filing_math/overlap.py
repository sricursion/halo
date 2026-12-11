"""Train/eval overlap audit: shared companies, exact text matches, and the closest 5-gram Jaccard match per eval item.

    python projects/filing_math/overlap.py --train sft_items.jsonl --eval eval_items.jsonl --out overlap.json

Text is the table (or whole document) the model reads plus the question, lowercased with whitespace collapsed.
Shingles found in more than --common of the train items are dropped from the index as boilerplate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path


def text_of(item: dict) -> str:
    body = item.get("document") or item.get("table") or ""
    return re.sub(r"\s+", " ", f"{body} {item.get('question', '')}".lower()).strip()


def shingles(text: str, n: int = 5) -> set[int]:
    words = text.split()
    return {zlib.crc32(" ".join(words[i:i + n]).encode()) for i in range(max(len(words) - n + 1, 1))}


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--eval", nargs="+", required=True)
    p.add_argument("--common", type=float, default=0.05)
    p.add_argument("--threshold", type=float, default=0.5, help="Jaccard at or above which an eval item is flagged")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    train = [it for path in args.train for it in read(path)]
    evals = [it for path in args.eval for it in read(path)]
    train_sh = [shingles(text_of(it)) for it in train]
    df = Counter(h for s in train_sh for h in s)
    limit = max(1, int(args.common * len(train)))
    index = defaultdict(list)
    for i, s in enumerate(train_sh):
        for h in s:
            if df[h] <= limit:
                index[h].append(i)
    exact = {hashlib.sha256(text_of(it).encode()).hexdigest() for it in train}
    sources = {it.get("source") for it in train}
    groups = {it.get("group") for it in train}
    rows = []
    for it in evals:
        s = shingles(text_of(it))
        hits = Counter(i for h in s if df[h] <= limit for i in index.get(h, ()))
        best, best_j = None, 0.0
        for i, _ in hits.most_common(20):
            j = len(s & train_sh[i]) / len(s | train_sh[i])
            if j > best_j:
                best, best_j = i, j
        rows.append({"id": it["id"], "group": it.get("group"), "max_jaccard": round(best_j, 4),
                     "closest_train_id": train[best]["id"] if best is not None else None,
                     "exact": hashlib.sha256(text_of(it).encode()).hexdigest() in exact,
                     "same_source": it.get("source") in sources, "same_company": it.get("group") in groups})
    report = {"train_items": len(train), "eval_items": len(evals),
              "exact_matches": sum(r["exact"] for r in rows), "same_source": sum(r["same_source"] for r in rows),
              "same_company": sum(r["same_company"] for r in rows),
              "flagged_at_threshold": sum(r["max_jaccard"] >= args.threshold for r in rows),
              "threshold": args.threshold, "max_jaccard": max((r["max_jaccard"] for r in rows), default=0.0),
              "items": rows}
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "items"}))


if __name__ == "__main__":
    main()
