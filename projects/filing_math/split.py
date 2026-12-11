"""Split fetched release pages by company into train and held-out eval, keeping at most a few releases per company.

    python projects/filing_math/split.py --pages corpus/pages --eval_companies 45 --exclude_eval pilot.txt --out split/

Companies are keyed by ticker where the release prints one (families.company_key). Only ticker-keyed companies are
held out, and a training page whose title names a held-out issuer is dropped, so no company falls on both sides. Writes holdout.txt (company
keys), train_pages.txt and eval_pages.txt (page file names) and split.json (counts).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from email.utils import parsedate_to_datetime
from pathlib import Path

from families import company_key, has_ticker
from sources import issuer_name


def _published(page: dict) -> float:
    try:
        return parsedate_to_datetime(page["published"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pages", required=True)
    p.add_argument("--per_company", type=int, default=3)
    p.add_argument("--eval_companies", type=int, default=45)
    p.add_argument("--exclude_eval", default=None, help="file of company keys that may only train (the pilot pages)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    by_company = defaultdict(list)
    for f in sorted(Path(args.pages).glob("*.json")):
        page = json.loads(f.read_text(encoding="utf-8"))
        if page.get("ok"):
            by_company[company_key(page)].append((f.name, page))
    for key in by_company:
        by_company[key] = sorted(by_company[key], key=lambda fp: -_published(fp[1]))[:args.per_company]
    train_only = set(Path(args.exclude_eval).read_text(encoding="utf-8").split()) if args.exclude_eval else set()
    eligible = sorted(k for k, fps in by_company.items()
                      if k not in train_only and all(has_ticker(pg) for _, pg in fps))
    held = set(random.Random(args.seed).sample(eligible, min(args.eval_companies, len(eligible))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "holdout.txt").write_text("\n".join(sorted(held)) + "\n", encoding="utf-8")
    held_names = {issuer_name(pg.get("title") or "") for k in held for _, pg in by_company[k]} - {""}
    train, dropped = [], []
    for k, fps in by_company.items():
        if k in held:
            continue
        for n, pg in fps:  # a held-out company's release keyed by name, not ticker, would leak into training
            (dropped if issuer_name(pg.get("title") or "") in held_names else train).append(n)
    evals = [n for k, fps in by_company.items() if k in held for n, _ in fps]
    (out / "train_pages.txt").write_text("\n".join(sorted(train)) + "\n", encoding="utf-8")
    (out / "eval_pages.txt").write_text("\n".join(sorted(evals)) + "\n", encoding="utf-8")
    stats = {"companies": len(by_company), "ticker_keyed": sum(1 for k, fps in by_company.items()
                                                              if all(has_ticker(pg) for _, pg in fps)),
             "eval_companies": len(held), "train_companies": len(by_company) - len(held),
             "train_pages": len(train), "eval_pages": len(evals), "train_pages_dropped_as_held_names": len(dropped)}
    (out / "split.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
