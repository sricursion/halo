"""Build the held-out eval candidates, then freeze the eval set from the teachers' answers on them.

candidates: every answerable item of the headline families, plus a guard set of unanswerable items drawn round-robin
            across companies.
dev:        a model-selection split from training companies: their items leave training and score adapters, so
            the frozen eval set is never used to choose between them.
freeze:     keep an item when at least --min_agree teachers reproduce its program-computed gold (or abstain on an
            unanswerable one), cap each company's headline items, and report what each step removed per family.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from grading import is_correct

HEADLINE = ("lookup/document", "derived/table", "derived/document", "implied/document", "per_share/document")


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def family(item: dict) -> str:
    return f"{item['family']}/{item['form']}"


def round_robin(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    by_company = defaultdict(list)
    for it in items:
        by_company[it["group"]].append(it)
    companies = sorted(by_company)
    rng.shuffle(companies)
    out = []
    while len(out) < n and any(by_company.values()):
        for c in companies:
            if by_company[c] and len(out) < n:
                out.append(by_company[c].pop(rng.randrange(len(by_company[c]))))
    return out


def cmd_candidates(args) -> None:
    seen, items = set(), []
    for it in read_jsonl(args.items):
        if it["id"] not in seen:
            seen.add(it["id"])
            items.append(it)
    head = [it for it in items if it["answerable"] and family(it) in HEADLINE]
    guard = round_robin([it for it in items if not it["answerable"] and it["form"] == "document"], args.guard,
                        random.Random(args.seed))
    Path(args.out).write_text("".join(json.dumps(it) + "\n" for it in head + guard), encoding="utf-8")
    print(f"{len(head)} headline candidates from {len({it['group'] for it in head})} companies, {len(guard)} guard")


def cmd_dev(args) -> None:
    items = [it for it in read_jsonl(args.items) if it["answerable"] and family(it) in HEADLINE]
    rng = random.Random(args.seed)
    companies = sorted({it["group"] for it in items if it["group"].isupper()})  # ticker-keyed, as the held-out split
    rng.shuffle(companies)
    picked, dev = [], []
    for c in companies:
        if len(dev) >= args.n:
            break
        group = [it for it in items if it["group"] == c]
        rng.shuffle(group)
        picked.append(c)
        dev += group[:args.cap]
    Path(args.out).write_text("".join(json.dumps(it) + "\n" for it in dev[:args.n]), encoding="utf-8")
    Path(args.groups_out).write_text("\n".join(picked) + "\n", encoding="utf-8")
    print(f"{min(len(dev), args.n)} dev items from {len(picked)} training companies")


def cmd_freeze(args) -> None:
    items = read_jsonl(args.candidates)
    votes = defaultdict(dict)  # id -> teacher -> reproduced the gold
    by_id = {it["id"]: it for it in items}
    for path in args.teachers:
        for r in read_jsonl(path):
            if r["ok"] and r["id"] in by_id:
                votes[r["id"]][r["teacher"]] = is_correct(r["pred"], by_id[r["id"]])
    report = defaultdict(Counter)
    agreed = []
    for it in items:
        key = family(it) if it["answerable"] else "unanswerable/guard"
        report[key]["candidates"] += 1
        if sum(votes[it["id"]].values()) >= args.min_agree:
            agreed.append(it)
        else:
            report[key]["removed_by_teachers"] += 1
    rng = random.Random(args.seed)
    by_company = defaultdict(list)
    for it in agreed:
        if it["answerable"]:
            by_company[it["group"]].append(it)
    kept = []
    for company in sorted(by_company):
        group = by_company[company]
        rng.shuffle(group)
        for it in group[args.cap:]:
            report[family(it)]["removed_by_company_cap"] += 1
        kept += group[:args.cap]
    kept += [it for it in agreed if not it["answerable"]]
    for it in kept:
        report[family(it) if it["answerable"] else "unanswerable/guard"]["kept"] += 1
    kept.sort(key=lambda it: it["id"])
    Path(args.out).write_text("".join(json.dumps(it) + "\n" for it in kept), encoding="utf-8")
    head = [it for it in kept if it["answerable"]]
    summary = {"headline_items": len(head), "headline_companies": len({it["group"] for it in head}),
               "guard_items": len(kept) - len(head), "min_agree": args.min_agree, "cap_per_company": args.cap,
               "teachers": sorted({t for v in votes.values() for t in v}),
               "per_family": {k: dict(v) for k, v in sorted(report.items())}}
    Path(args.report).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("candidates")
    s.add_argument("--items", required=True)
    s.add_argument("--guard", type=int, default=60)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", required=True)
    s = sub.add_parser("dev")
    s.add_argument("--items", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--cap", type=int, default=12)
    s.add_argument("--seed", type=int, default=11)
    s.add_argument("--out", required=True)
    s.add_argument("--groups_out", required=True)
    s = sub.add_parser("freeze")
    s.add_argument("--candidates", required=True)
    s.add_argument("--teachers", nargs="+", required=True)
    s.add_argument("--min_agree", type=int, default=2)
    s.add_argument("--cap", type=int, default=12)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", required=True)
    s.add_argument("--report", required=True)
    args = p.parse_args()
    {"candidates": cmd_candidates, "dev": cmd_dev, "freeze": cmd_freeze}[args.cmd](args)


if __name__ == "__main__":
    main()
