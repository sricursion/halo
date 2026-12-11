"""Paired comparison of two scored runs on the same items, with a 95% interval from resampling companies.

    python projects/filing_math/compare.py --items eval.jsonl --base base/predictions_seed{0,1,2}.jsonl \
        --tuned tuned/predictions_seed{0,1,2}.jsonl --out compare.json

With several prediction files per side (one per seed), an item's score is its mean correctness over them.

Items are grouped by company (the item's group). Each bootstrap draw resamples companies with replacement and keeps
all of a drawn company's items, so releases of one company do not count as independent evidence.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def seed_mean(paths: list[str]) -> dict[str, tuple[float, float]]:
    """Per item: (mean correctness, mean generated tokens) over the runs; every run must cover the same items."""
    runs = [{r["id"]: r for r in read(p)} for p in paths]
    ids = set(runs[0])
    if any(set(run) != ids for run in runs):
        raise SystemExit("the runs on one side do not cover the same items")
    return {i: (sum(float(run[i]["correct"]) for run in runs) / len(runs),
                sum(run[i].get("gen_tokens") or 0 for run in runs) / len(runs)) for i in ids}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--base", nargs="+", required=True)
    p.add_argument("--tuned", nargs="+", required=True)
    p.add_argument("--draws", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    group = {it["id"]: it.get("group", it["id"]) for it in read(args.items)}
    base, tuned = seed_mean(args.base), seed_mean(args.tuned)
    ids = sorted(set(base) & set(tuned) & set(group))
    if len(ids) != len(group):
        raise SystemExit(f"{len(group) - len(ids)} items are missing from a run; compare the same items")
    by_company = defaultdict(list)
    for i in ids:
        by_company[group[i]].append((base[i][0], tuned[i][0], base[i][1], tuned[i][1]))
    companies = sorted(by_company)

    def stats(draw: list[str]) -> tuple[float, float, float]:
        rows = [x for c in draw for x in by_company[c]]
        n = len(rows)
        return sum(r[0] for r in rows) / n, sum(r[1] for r in rows) / n, n

    b, t, n = stats(companies)
    rng = random.Random(args.seed)
    diffs = sorted(stats(d)[1] - stats(d)[0] for d in
                   ([rng.choice(companies) for _ in companies] for _ in range(args.draws)))
    lo, hi = diffs[int(0.025 * args.draws)], diffs[int(0.975 * args.draws) - 1]
    rows = [x for c in companies for x in by_company[c]]
    report = {"items": n, "companies": len(companies), "base": b, "tuned": t, "gain": t - b,
              "gain_ci95": [lo, hi], "draws": args.draws,
              "base_mean_tokens": sum(r[2] for r in rows) / n, "tuned_mean_tokens": sum(r[3] for r in rows) / n,
              "runs_per_side": [len(args.base), len(args.tuned)],
              "both_right": sum(r[0] >= 0.5 and r[1] >= 0.5 for r in rows),
              "only_base": sum(r[0] >= 0.5 > r[1] for r in rows), "only_tuned": sum(r[1] >= 0.5 > r[0] for r in rows)}
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
