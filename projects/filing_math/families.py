"""Item families for the headroom bake-off: lookups in the full release, derived metrics, and unanswerable questions.

    python projects/filing_math/families.py --pages <dir of fetched pages> --per_family 40 --out bakeoff.jsonl

Rows and periods are named in plain words. A full-release question is kept only when its row and period name one
value across every table of the page, and only when the row's label appears in no table the parser could not read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from make_items import MONTHS, column_pairs, pct_change, printed_decimals
from sources import issuer_name
from tables import Row, Table, parse_page, table_cells

_TICKER = re.compile(r"\((?:NYSE|NASDAQ|Nasdaq|NYSE American|NYSE MKT|OTCQX|OTCQB|TSX|TSXV|CSE|LSE|AMEX)"
                     r"(?: [A-Za-z]+)?\s*:\s*([A-Z][A-Z0-9.\-]{0,6})\s*\)")
_CURRENCY = re.compile(r"\b(?:US\$|USD|RMB|HK\$|CAD|EUR|GBP)(?=\s|$)|\$|€")
_PAREN = re.compile(r"\([^)]*\)")
_PERIOD = re.compile(r"^(?:for\s+(?:the\s+)?)?(?:as\s+of\s+)?(?P<head>.*?)(?P<year>(?:19|20)\d\d)$", re.I)
_MONTH = re.compile(r"\b(" + "|".join(MONTHS) + r")\b", re.I)
_FOOTNOTE = re.compile(r"(\s*\([a-z0-9]{1,2}\))+$")
REVENUE = re.compile(r"(total )?(net )?(revenues?|sales|net sales)(, net)?", re.I)
OPERATING = re.compile(r"operating (income|loss|income \(loss\)|\(loss\) income)|"
                       r"(income|loss|income \(loss\)|\(loss\) income) from operations", re.I)
GROSS = re.compile(r"gross (profit|margin)", re.I)
OPERATING_CASH = re.compile(r"net cash (provided by|from|\(used in\)|used in|provided by \(used in\)|"
                            r"\(used in\) provided by) operating activities", re.I)
CAPEX = re.compile(r"(purchases? of|payments for|additions to|acquisitions? of) (property(, plant)?,? and equipment|"
                   r"property and equipment|capital assets)|capital expenditures", re.I)


def company_key(page: dict) -> str:
    """The issuer's ticker when the release prints one, else a normalized issuer name from the title."""
    m = _TICKER.search(page.get("markdown", ""))
    return m.group(1).upper() if m else issuer_name(page.get("title") or page["url"])


def plain_period(column: str) -> str | None:
    """'For the 13 Weeks Ended October 31, 2026 US$' -> 'the 13 weeks ended October 31, 2026', 'As of December 31,
    2025' -> 'December 31, 2025'; None for a column that is not a plain period."""
    text = re.sub(r"\s+", " ", _PAREN.sub(" ", _CURRENCY.sub(" ", column))).strip()
    m = _PERIOD.match(text)
    if not m:
        return None
    head = _MONTH.sub(lambda w: w.group(1).capitalize(), m.group("head").strip().lower())
    period = f"{head} {m.group('year')}".strip()
    return period if _MONTH.match(head) else f"the {period}"


def at(period: str) -> str:
    """'in the 13 weeks ended ...' for a span, 'at September 30, 2026' for a balance-sheet date."""
    return f"in {period}" if period.startswith("the ") else f"at {period}"


def _row_name(row: Row) -> str:
    label = _FOOTNOTE.sub("", row.label)
    return label if not row.section else f"{label} (under {_FOOTNOTE.sub('', row.section)})"


def label_key(label: str) -> str:
    return _FOOTNOTE.sub("", label).strip().lower()


class PageIndex:
    """Every parsed row of one page by its label without footnote marks, to tell which questions have one answer."""

    def __init__(self, page: dict):
        self.page = page
        self.tables = parse_page(page["markdown"])
        self.label_count = Counter(label_key(r.label) for t in self.tables for r in t.rows if r.cells)
        self.raw_count = Counter(label_key(table_cells(line)[0]) for line in page["markdown"].splitlines()
                                 if line.lstrip().startswith("|"))
        self.periods = {id(t): [plain_period(c) for c in t.columns] for t in self.tables}

    def unique(self, row: Row, table: Table, period: str) -> bool:
        """The row's label sits on one row of the whole page, in parsed tables only, and the period names one cell."""
        key = label_key(row.label)
        if self.label_count[key] != 1 or self.raw_count[key] != 1:
            return False
        cells = {v for p, v in zip(self.periods[id(table)], row.values) if p == period}
        return len(cells) == 1


def _find(table: Table, pattern: re.Pattern) -> Row | None:
    hits = [r for r in table.rows if r.cells and pattern.fullmatch(r.label.strip().rstrip(":"))
            and all(v is not None for v in r.values)]
    return hits[0] if len(hits) == 1 else None


def lookups(ix: PageIndex) -> list[dict]:
    out = []
    for t in ix.tables:
        periods = [plain_period(c) for c in t.columns]
        for a, b in column_pairs(t.columns):
            if not (periods[a] and periods[b]):
                continue
            for r in t.rows:
                if not r.cells or not r.is_amount or not (ix.unique(r, t, periods[a]) and ix.unique(r, t, periods[b])):
                    continue
                va, vb, name = r.values[a], r.values[b], _row_name(r)
                if va > 0 and vb > 0 and va != vb and abs(pct_change(va, vb)) <= 300:
                    out.append({"type": "pct_change", "decimals": 1, "answer": pct_change(va, vb),
                                "question": f"What was the percentage change in {name} from {periods[b]} to "
                                            f"{periods[a]}?"})
                if va != vb and (va > 0 or vb > 0):  # an all-parentheses expense row has no agreed sign of change
                    out.append({"type": "difference", "decimals": printed_decimals(r.cells[a], r.cells[b]),
                                "answer": va - vb,
                                "question": f"By how much did {name} change from {periods[b]} to {periods[a]}, in "
                                            f"the units the release reports it in?"})
    return out


def derived(ix: PageIndex) -> list[tuple[Table, dict]]:
    out = []
    for t in ix.tables:
        periods = [plain_period(c) for c in t.columns]
        revenue = _find(t, REVENUE)
        for numerator, metric in ((_find(t, OPERATING), "operating margin"), (_find(t, GROSS), "gross margin")):
            if not (revenue and numerator) or numerator is revenue:
                continue
            what = f"the {metric} ({numerator.label.lower()} as a percentage of {revenue.label.lower()})"
            margins = [n / d * 100 if d and d > 0 else None for n, d in zip(numerator.values, revenue.values)]
            for c, m in enumerate(margins):
                if m is not None and periods[c]:
                    out.append((t, {"type": metric.replace(" ", "_"), "decimals": 1, "answer": m, "rows": [numerator, revenue],
                                    "periods": [periods[c]], "question": f"What was {what} {at(periods[c])}?"}))
            for a, b in column_pairs(t.columns):
                if margins[a] is not None and margins[b] is not None and periods[a] and periods[b]:
                    out.append((t, {"type": f"{metric.split()[0]}_margin_bps", "decimals": 0,
                                    "answer": (margins[a] - margins[b]) * 100, "rows": [numerator, revenue],
                                    "periods": [periods[a], periods[b]],
                                    "question": f"By how many basis points did {what} change from {periods[b]} to "
                                                f"{periods[a]}?"}))
        cash, capex = _find(t, OPERATING_CASH), _find(t, CAPEX)
        if cash and capex:
            for c in range(len(t.columns)):
                if periods[c]:
                    out.append((t, {"type": "free_cash_flow", "decimals": printed_decimals(cash.cells[c], capex.cells[c]),
                                    "answer": cash.values[c] - abs(capex.values[c]), "rows": [cash, capex],
                                    "periods": [periods[c]],
                                    "question": f"What was free cash flow, defined as {cash.label.lower()} minus "
                                                f"{capex.label.lower()}, {at(periods[c])}, in the units the release "
                                                f"reports it in?"}))
    return out


def unanswerable(ix: PageIndex, foreign_labels: list[str], rng: random.Random) -> list[tuple[Table, dict]]:
    out = []
    text = ix.page["markdown"].lower()
    for t in ix.tables:
        periods = [plain_period(c) for c in t.columns]
        years = sorted({int(p[-4:]) for p in periods if p})
        rows = [r for r in t.rows if r.cells and r.is_amount and periods[0] and ix.unique(r, t, periods[0])]
        if years and rows and str(years[0] - 1) not in text:
            r = rng.choice(rows)
            p = next(p for p in periods if p and int(p[-4:]) == years[0])
            out.append((t, {"type": "absent_period",
                            "question": f"What was {_row_name(r)} {at(p[:-4] + str(years[0] - 1))}?"}))
        real = [p for p in periods if p]
        for label in foreign_labels:
            words = re.findall(r"[a-z]{5,}", label.lower())
            if real and len(words) >= 2 and not any(w in text for w in words):
                out.append((t, {"type": "absent_item", "question": f"What was {label} {at(rng.choice(real))}?"}))
                break
    return out


def _item(page: dict, ix: PageIndex, form: str, table: Table | None, q: dict) -> dict:
    body = {"document": page["markdown"]} if form == "document" else {"table": table.render()}
    uid = hashlib.sha1(f"{page['url']}|{form}|{q['question']}".encode()).hexdigest()[:16]
    answerable = "answer" in q
    return {"id": f"fb-{uid}", "family": q["family"], "form": form, "type": q["type"], "group": company_key(page),
            "source": page["url"], "published": page.get("published"), "question": q["question"],
            "decimals": q.get("decimals", 1), "answer": round(q["answer"], 10) if answerable else None,
            "answerable": answerable, "allow_abstain": True, **body}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pages", required=True)
    p.add_argument("--per_family", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = random.Random(args.seed)
    pages = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(args.pages).glob("*.json"))]
    pages = [pg for pg in pages if pg.get("ok")]
    indexes = [PageIndex(pg) for pg in pages]
    labels = sorted({r.label for ix in indexes for t in ix.tables for r in t.rows if r.cells and r.is_amount})
    pools: dict[str, list[list[dict]]] = defaultdict(list)
    for pg, ix in zip(pages, indexes):
        per = defaultdict(list)
        for q in lookups(ix):
            per["lookup/document"].append(_item(pg, ix, "document", None, {**q, "family": "lookup"}))
        for t, q in derived(ix):
            rows, periods = q.pop("rows"), q.pop("periods")
            q["family"] = "derived"
            per["derived/table"].append(_item(pg, ix, "table", t, q))
            if all(ix.unique(r, t, period) for r in rows for period in periods):
                per["derived/document"].append(_item(pg, ix, "document", t, q))
        own = [lb for lb in labels if lb.lower() not in pg["markdown"].lower()]
        rng.shuffle(own)
        for t, q in unanswerable(ix, own, rng):
            q |= {"family": "unanswerable"}
            per["unanswerable/table"].append(_item(pg, ix, "table", t, q))
            per["unanswerable/document"].append(_item(pg, ix, "document", t, q))
        for key, lst in per.items():
            rng.shuffle(lst)
            pools[key].append(lst)
    quota = {"lookup/document": args.per_family, "derived/table": args.per_family // 2,
             "derived/document": args.per_family // 2, "unanswerable/table": args.per_family // 2,
             "unanswerable/document": args.per_family // 2}
    items = []
    for key, n in quota.items():
        lists, picked = pools[key], []
        while len(picked) < n and any(lists):
            for lst in lists:  # round-robin over pages so no company dominates
                if lst and len(picked) < n:
                    picked.append(lst.pop())
        items += picked
        print(f"{key}: {len(picked)} items from {sum(1 for lst in pools[key])} pages")
    Path(args.out).write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    print(f"{len(items)} items")


if __name__ == "__main__":
    main()
