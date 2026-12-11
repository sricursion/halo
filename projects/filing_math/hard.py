"""Hard items: chains of dependent calculations across a release's tables, each definition and sign convention stated.

    python projects/filing_math/hard.py --pages <dir> --page_list split/eval_pages.txt --per_page 12 --out hard.jsonl

Every value is read at page level (all tables that print the row for the period agree) and every row label is unique
on the page, so the whole release is the context and each question has one answer. Gold is computed here.
"""

from __future__ import annotations

import argparse
import calendar
import json
import random
import re
from datetime import date
from collections import defaultdict
from pathlib import Path

from families import (CAPEX, GROSS, NET_INCOME, OPERATING, OPERATING_CASH, REVENUE, PageIndex, _find, _implied_period,
                      _item, _months_before, _page_value, _printed, _SCALE, _SHARES_EXCEPT, _SHARES_IN, _span, at, label_key,
                      plain_period)
from make_items import column_pairs, pct_change

PRETAX = re.compile(r"(income|earnings|\(loss\) income|income \(loss\)) before (provision for )?(income )?tax(es)?", re.I)
TAX = re.compile(r"(provision for|\(provision for\)|benefit from|\(benefit from\) provision for) income taxes|"
                 r"income tax(es)? (expense|provision)|income tax expense \(benefit\)", re.I)
DERIVE = ("A period the release does not print may still follow from it: a longer printed period minus a "
          "shorter printed one ending on the same date.")
_RANGE = re.compile(r"\d\s*(?:-|–|—|to)\s*\$?\s*\(?\d")  # "$925 - $945": an outlook range, not a reported value
_SEQUENTIAL = re.compile(r"sequential|prior quarter|previous quarter|linked quarter|preceding quarter", re.I)
FCF = ("free cash flow, defined as {cash} minus the cash spent on {capex} (the absolute value of that line, so "
       "spending lowers free cash flow)")


def _reported(t) -> bool:
    """False for an outlook table, whose cells print ranges."""
    return not any(_RANGE.search(c) for r in t.rows for c in (r.cells or []) if c)


def _rows(ix: PageIndex) -> dict:
    """One row per concept on the page, from the first table that prints it once."""
    out = {}
    for name, pattern in (("revenue", REVENUE), ("gross", GROSS), ("operating", OPERATING), ("net", NET_INCOME),
                          ("cash", OPERATING_CASH),
                          ("capex", CAPEX), ("pretax", PRETAX), ("tax", TAX)):
        for t in filter(_reported, ix.tables):
            r = _find(t, pattern)
            if r is not None and not (name == "revenue" and r is _find(t, OPERATING)):
                out[name] = r
                break
    return out


def _values(ix: PageIndex, rows: dict, period: str) -> dict:
    vals = {}
    for name, r in rows.items():
        v = _page_value(ix, r, period)
        if v is not None:
            vals[name] = v
    if "cash" in vals and "capex" in vals:
        vals["fcf"] = vals["cash"] - abs(vals["capex"])
    return vals


def _periods(ix: PageIndex) -> list[tuple[str, str]]:
    """(later, earlier) period pairs a year apart over the same span, from any table of the page."""
    pairs = []
    for t in filter(_reported, ix.tables):
        names = [plain_period(c) for c in t.columns]
        pairs += [(names[a], names[b]) for a, b in column_pairs(t.columns) if names[a] and names[b]]
    return list(dict.fromkeys(pairs))


def chains(ix: PageIndex) -> list[dict]:
    rows = _rows(ix)
    lbl = {k: r.label.lower() for k, r in rows.items()}
    out = []

    def add(kind, decimals, answer, question):
        out.append({"type": kind, "decimals": decimals, "answer": answer, "question": question})

    fcf = FCF.format(cash=lbl.get("cash"), capex=lbl.get("capex"))
    singles = {p for pair in _periods(ix) for p in pair}
    for p in sorted(singles):
        v = _values(ix, rows, p)
        if "fcf" in v and v.get("revenue", 0) > 0:
            add("fcf_margin", 1, v["fcf"] / v["revenue"] * 100,
                f"What was the free cash flow margin {at(p)}, that is {fcf}, as a percentage of {lbl['revenue']}?")
        if "fcf" in v and v.get("net", 0) > 0 and abs(v["fcf"] / v["net"]) <= 10:
            add("fcf_conversion", 1, v["fcf"] / v["net"] * 100,
                f"What was free cash flow conversion {at(p)}, that is {fcf}, as a percentage of {lbl['net']}?")
    for pa, pb in _periods(ix):
        a, b = _values(ix, rows, pa), _values(ix, rows, pb)
        ra, rb = a.get("revenue"), b.get("revenue")
        if ra and rb and ra > 0 and rb > 0 and abs(ra / rb - 1) >= 0.02:
            if "operating" in a and "operating" in b:
                inc = (a["operating"] - b["operating"]) / (ra - rb) * 100
                if abs(inc) <= 500:
                    add("incremental_margin", 1, inc,
                        f"What was the incremental operating margin from {pb} to {pa}, that is the change in "
                        f"{lbl['operating']} divided by the change in {lbl['revenue']}, as a percentage?")
                if a["operating"] > 0 and b["operating"] > 0:
                    dol = pct_change(a["operating"], b["operating"]) / pct_change(ra, rb)
                    if abs(dol) <= 50:
                        add("operating_leverage", 2, dol,
                            f"What was the degree of operating leverage from {pb} to {pa}, that is the percentage "
                            f"change in {lbl['operating']} divided by the percentage change in {lbl['revenue']}?")
            if "gross" in a and "gross" in b:
                add("incremental_gross_margin", 1, (a["gross"] - b["gross"]) / (ra - rb) * 100,
                    f"What was the incremental gross margin from {pb} to {pa}, that is the change in {lbl['gross']} "
                    f"divided by the change in {lbl['revenue']}, as a percentage?")
                if "operating" in a and "operating" in b:
                    add("opex_ratio_bps", 0, ((a["gross"] - a["operating"]) / ra - (b["gross"] - b["operating"]) / rb) * 1e4,
                        f"Taking operating expenses as {lbl['gross']} minus {lbl['operating']}, by how many basis points "
                        f"did operating expenses as a percentage of {lbl['revenue']} change from {pb} to {pa}?")
            if a.get("net", 0) > 0 and b.get("net", 0) > 0:
                add("earnings_growth_spread", 1, pct_change(a["net"], b["net"]) - pct_change(ra, rb),
                    f"By how many percentage points did the percentage change in {lbl['net']} exceed the percentage "
                    f"change in {lbl['revenue']} from {pb} to {pa}? (Negative if it fell short.)")
            if a.get("fcf", 0) > 0 and b.get("fcf", 0) > 0 and abs(pct_change(a["fcf"], b["fcf"])) <= 300:
                add("fcf_growth", 1, pct_change(a["fcf"], b["fcf"]),
                    f"By what percentage did {fcf} change from {pb} to {pa}?")
            if "fcf" in a and "fcf" in b:
                add("fcf_margin_bps", 0, (a["fcf"] / ra - b["fcf"] / rb) * 1e4,
                    f"By how many basis points did the free cash flow margin ({fcf}, as a percentage of "
                    f"{lbl['revenue']}) change from {pb} to {pa}?")
            if "net" in a and "net" in b:
                add("net_margin_bps", 0, (a["net"] / ra - b["net"] / rb) * 1e4,
                    f"By how many basis points did the net margin ({lbl['net']} as a percentage of {lbl['revenue']}) "
                    f"change from {pb} to {pa}?")
        if all(a.get(k, 0) > 0 and b.get(k, 0) > 0 for k in ("pretax", "tax")):
            add("tax_rate_bps", 0, (a["tax"] / a["pretax"] - b["tax"] / b["pretax"]) * 1e4,
                f"By how many basis points did the effective tax rate ({lbl['tax']} as a percentage of "
                f"{lbl['pretax']}) change from {pb} to {pa}?")
    out += _per_share_growth(ix, rows, fcf)
    out += _implied_chains(ix, rows, lbl)
    out += _traps(ix, rows, lbl)
    for pa, pb in _periods(ix):
        a, b = _values(ix, rows, pa), _values(ix, rows, pb)
        ra, rb = a.get("revenue"), b.get("revenue")
        if ra and rb and ra > 0 and rb > 0 and "fcf" in a and "fcf" in b:
            if abs(ra / rb - 1) >= 0.02 and abs((a["fcf"] - b["fcf"]) / (ra - rb)) <= 5:
                add("incremental_fcf_margin", 1, (a["fcf"] - b["fcf"]) / (ra - rb) * 100,
                    f"What was the incremental free cash flow margin from {pb} to {pa}, that is the change in {fcf} "
                    f"divided by the change in {lbl['revenue']}, as a percentage?")
            add("rule_of_40", 1, pct_change(ra, rb) + a["fcf"] / ra * 100,
                f"What was the 'rule of 40' score {at(pa)}, that is the percentage change in {lbl['revenue']} from {pb} "
                f"to {pa} plus the free cash flow margin {at(pa)} ({fcf}, as a percentage of {lbl['revenue']})?")
    return out


def _interval(period: str | None) -> tuple[int, int] | None:
    """(end month index, length in months) of a period named in months; None otherwise."""
    sp = _span(period)
    return (sp[2].year * 12 + sp[2].month, sp[1]) if sp and sp[0] == "months" else None


def _derivable(target: tuple[int, int], printed: set) -> bool:
    """The target is printed, or one printed period minus another inside it leaves exactly the target."""
    if target in printed:
        return True
    for ea, la in printed:
        for eb, lb in printed:
            if lb < la and ((ea - la == eb - lb and (ea, la - lb) == target) or (ea == eb and (ea - lb, la - lb) == target)):
                return True
    return False


def _traps(ix: PageIndex, rows: dict, lbl: dict) -> list[dict]:
    """Questions that look answerable but are not: a margin or growth rate for a quarter that no printed period, and
    no difference of two printed periods, yields. Gold is 'none'."""
    out, text = [], ix.page["markdown"]
    prose = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("|"))
    if "revenue" in rows and not _SEQUENTIAL.search(prose):
        printed = {_interval(p) for t in ix.tables for p in ix.periods[id(t)]} - {None}
        quarters = {}
        for ea, la in sorted(printed):
            end = _months_before(_month_end(ea), 3) if la in (9, 12) else None
            if end is None or _printed(text, end) or _derivable((ea - 3, 3), printed):
                continue
            quarters[ea - 3] = f"the three months ended {end:%B} {end.day}, {end.year}"
            for k, metric in (("operating", "operating margin"), ("gross", "gross margin"), ("net", "net margin")):
                if k in rows:
                    out.append({"type": "trap_quarter", "question": f"{DERIVE} What was the {metric} ({lbl[k]} as a "
                                f"percentage of {lbl['revenue']}) in {quarters[ea - 3]}?"})
        for e, phrase in quarters.items():
            if e - 12 in quarters:
                out.append({"type": "trap_quarter_growth", "question": f"{DERIVE} By what percentage did "
                            f"{lbl['revenue']} change from {quarters[e - 12]} to {phrase}?"})
    return list({q["question"]: q for q in out}.values())


def _month_end(index: int) -> date:
    y, m = divmod(index - 1, 12)
    return date(y, m + 1, calendar.monthrange(y, m + 1)[1])


def _implied_chains(ix: PageIndex, rows: dict, lbl: dict) -> list[dict]:
    """Margin changes and growth between two implied periods a year apart: each implied period is a longer span minus
    the shorter span ending on the same date, for a period the release does not print."""
    text, found = ix.page["markdown"], {}
    for t in ix.tables:
        names = [plain_period(c) for c in t.columns]
        spans = [_span(p) for p in names]
        for j, sj in enumerate(spans):
            for i, si in enumerate(spans):
                if not (sj and si and sj[0] == si[0] and sj[2] == si[2] and sj[1] > si[1]):
                    continue
                gap = _implied_period(si[0], sj[1], si[1], si[2])
                if gap is None or _printed(text, gap[1]):
                    continue
                vj, vi = _values(ix, rows, names[j]), _values(ix, rows, names[i])
                vals = {k: vj[k] - vi[k] for k in ("revenue", "gross", "operating", "net") if k in vj and k in vi}
                if vals.get("revenue", 0) > 0:
                    found[(si[0], sj[1], si[1], si[2])] = (gap[0], vals)
    out = []
    for (unit, long, short, end), (phrase, a) in found.items():
        for (u2, l2, s2, e2), (prior, b) in found.items():
            if (u2, l2, s2) != (unit, long, short) or not 360 <= (end - e2).days <= 371:
                continue
            ra, rb = a["revenue"], b["revenue"]
            for k, metric in (("operating", "operating margin"), ("gross", "gross margin"), ("net", "net margin")):
                if k in a and k in b:
                    out.append({"type": "implied_margin_bps", "decimals": 0, "answer": (a[k] / ra - b[k] / rb) * 1e4,
                                "question": f"{DERIVE} By how many "
                                            f"basis points did the {metric} ({lbl[k]} as a percentage of "
                                            f"{lbl['revenue']}) change from {prior} to {phrase}?"})
            for k in ("revenue", "gross", "operating", "net"):
                if a.get(k, 0) > 0 and b.get(k, 0) > 0 and abs(pct_change(a[k], b[k])) <= 300:
                    out.append({"type": "implied_growth", "decimals": 1, "answer": pct_change(a[k], b[k]),
                                "question": f"{DERIVE} By what "
                                            f"percentage did {lbl[k]} change from {prior} to {phrase}?"})
    return out


def _per_share_growth(ix: PageIndex, rows: dict, fcf: str) -> list[dict]:
    """Percentage change in revenue and in free cash flow per diluted share, each figure at the scale its table states."""
    out = []
    for t in filter(_reported, ix.tables):
        revenue = _find(t, REVENUE)
        shares = [r for r in t.rows if r.cells and all(v is not None for v in r.values)
                  and re.search(r"diluted", r.label, re.I) and re.search(r"weighted|shares", r.label + " " + r.section, re.I)
                  and not re.search(r"per share|per diluted|\$|eps|earnings|income|loss", r.label + " " + r.section, re.I)]
        if not (revenue and len(shares) == 1 and t.unit):
            continue
        block = t.caption + " " + shares[0].section + " " + shares[0].label
        m = _SHARES_IN.search(block)
        scale = _SCALE[m.group(1).lower()] if m else 1.0 if _SHARES_EXCEPT.search(t.unit_note + " " + block) else _SCALE[t.unit]
        names = [plain_period(c) for c in t.columns]
        for a, b in column_pairs(t.columns):
            ra, rb, sa, sb = revenue.values[a], revenue.values[b], shares[0].values[a], shares[0].values[b]
            if names[a] and names[b] and min(ra, rb, sa, sb) > 0 and ix.unique(revenue, t, names[a]) and ix.unique(revenue, t, names[b]):
                per_a, per_b = ra * _SCALE[t.unit] / (sa * scale), rb * _SCALE[t.unit] / (sb * scale)
                fa, fb = _values(ix, rows, names[a]).get("fcf"), _values(ix, rows, names[b]).get("fcf")
                if fa and fb and fa > 0 and fb > 0 and abs(pct_change(fa / sa, fb / sb)) <= 300:
                    out.append({"type": "fcf_per_share_growth", "decimals": 1, "answer": pct_change(fa / sa, fb / sb),
                                "question": f"By what percentage did free cash flow per diluted share ({fcf}, divided by "
                                            f"the weighted-average diluted share count, each at the scale its table "
                                            f"states) change from {names[b]} to {names[a]}?"})
                if 0.01 <= per_b <= 10_000 and abs(pct_change(per_a, per_b)) <= 300:
                    out.append({"type": "revenue_per_share_growth", "decimals": 1, "answer": pct_change(per_a, per_b),
                                "question": f"By what percentage did {revenue.label.lower()} per diluted share ("
                                            f"{revenue.label.lower()} divided by the weighted-average diluted share "
                                            f"count) change from {names[b]} to {names[a]}?"})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pages", required=True)
    p.add_argument("--page_list", required=True, help="file naming the page files to use, one per line (split.py)")
    p.add_argument("--per_page", type=int, default=12, help="most items from one page")
    p.add_argument("--max_doc_chars", type=int, default=60_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = random.Random(args.seed)
    keep = set(Path(args.page_list).read_text(encoding="utf-8").split())
    items, by_type = [], defaultdict(int)
    for f in sorted(Path(args.pages).glob("*.json")):
        if f.name not in keep:
            continue
        page = json.loads(f.read_text(encoding="utf-8"))
        if not page.get("ok") or len(page["markdown"]) > args.max_doc_chars:
            continue
        ix = PageIndex(page)
        qs = [q for q in chains(ix) if q.get("answer", 0) == q.get("answer", 0)]  # drop NaN gold
        rng.shuffle(qs)
        for q in qs[:args.per_page]:
            items.append(_item(page, ix, "document", None, {**q, "family": "chain"}))
            by_type[q["type"]] += 1
    Path(args.out).write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")
    print(json.dumps({"items": len(items), "companies": len({it["group"] for it in items}), "by_type": by_type}))


if __name__ == "__main__":
    main()
