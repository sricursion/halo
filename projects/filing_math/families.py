"""Item families for the headroom bake-off: lookups in the full release, derived metrics, and unanswerable questions.

    python projects/filing_math/families.py --pages <dir of fetched pages> --per_family 40 --out bakeoff.jsonl

Rows and periods are named in plain words. A full-release question is kept only when its row and period name one
value across every table of the page, and only when the row's label appears in no table the parser could not read.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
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
_OUTFLOW = re.compile(r"(payments?|purchases?|repayments?|repurchases?|distributions?|dividends? paid)\b", re.I)
REVENUE = re.compile(r"(total )?(net )?(revenues?|sales|net sales)(, net)?", re.I)
OPERATING = re.compile(r"operating (income|loss|income \(loss\)|\(loss\) income)|"
                       r"(income|loss|income \(loss\)|\(loss\) income) from operations", re.I)
GROSS = re.compile(r"gross (profit|margin)", re.I)
OPERATING_CASH = re.compile(r"net cash (provided by|from|\(used in\)|used in|provided by \(used in\)|"
                            r"\(used in\) provided by) operating activities", re.I)
CAPEX = re.compile(r"(purchases? of|payments for|additions to|acquisitions? of) (property(, plant)?,? and equipment|"
                   r"property and equipment|capital assets)|capital expenditures", re.I)


def has_ticker(page: dict) -> bool:
    return bool(_TICKER.search(page.get("markdown", "")))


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
    """The row's label without footnote marks; PageIndex.unique has made it name one row of the page."""
    return _FOOTNOTE.sub("", row.label).strip()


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
                if not (va > 0 and vb > 0 and va != vb) or _OUTFLOW.match(name):
                    continue  # a negative or outflow row has no agreed sign of change
                if abs(pct_change(va, vb)) <= 300:
                    out.append({"type": "pct_change", "decimals": 1, "answer": pct_change(va, vb),
                                "question": f"What was the percentage change in {name} from {periods[b]} to "
                                            f"{periods[a]}?"})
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


_SPAN = re.compile(r"^the (?:(three|six|nine|twelve) months|(13|26|39|52) weeks|(?:fiscal )?year) ended "
                   r"([a-z]+) (\d{1,2}), (\d{4})$", re.I)
_SPAN_WORDS = {"three": 3, "six": 6, "nine": 9, "twelve": 12}
NET_INCOME = re.compile(r"net (income|earnings|loss|income \(loss\)|\(loss\) income|earnings \(loss\)|"
                        r"\(loss\) earnings)( attributable to .{3,60})?", re.I)
_SCALE = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}
_SHARES_IN = re.compile(r"shares? (?:in|are in|amounts in) (thousands|millions|billions)", re.I)
_SHARES_EXCEPT = re.compile(r"except\s+(?:for\s+)?(?:the\s+)?(?:number\s+of\s+)?shares?\b", re.I)  # not "except per share"


def _span(period: str | None) -> tuple[str, int, date] | None:
    """('months', 9, 2026-09-30) for 'the nine months ended September 30, 2026'; weeks for a 52-53 week calendar."""
    m = _SPAN.match(period or "")
    if not m or m.group(3).lower() not in MONTHS:
        return None
    end = date(int(m.group(5)), MONTHS[m.group(3).lower()], int(m.group(4)))
    if m.group(2):
        return "weeks", int(m.group(2)), end
    return "months", _SPAN_WORDS[m.group(1).lower()] if m.group(1) else 12, end


def _months_before(end: date, months: int) -> date | None:
    """The month-end `months` before a month-end date; None when `end` is not a month-end."""
    if end.day != calendar.monthrange(end.year, end.month)[1]:
        return None
    y, mth = divmod(end.year * 12 + end.month - 1 - months, 12)
    return date(y, mth + 1, calendar.monthrange(y, mth + 1)[1])


def _implied_period(unit: str, long: int, short: int, end: date) -> tuple[str, date] | None:
    """The period that the longer span holds before the shorter one, as a phrase and its end date."""
    diff = long - short
    if unit == "weeks":
        stop = end - timedelta(weeks=short)
        return f"the {diff} weeks ended {stop:%B} {stop.day}, {stop.year}", stop
    stop = _months_before(end, short)
    word = {v: k for k, v in _SPAN_WORDS.items()}.get(diff)
    if stop is None or word is None:
        return None
    return f"the {word} months ended {stop:%B} {stop.day}, {stop.year}", stop


def _printed(text: str, day: date) -> bool:
    return bool(re.search(rf"{day:%B}[\s*]*{day.day},?[\s*]*(?:<br>)?[\s*]*{day.year}", text, re.I))


def _page_value(ix: PageIndex, row: Row, period: str) -> float | None:
    """The row's value for the period when every table of the page that prints both agrees on it."""
    seen = {v for t in ix.tables for r in t.rows if r.cells and label_key(r.label) == label_key(row.label)
            for p, v in zip(ix.periods[id(t)], r.values) if p == period and v is not None}
    return seen.pop() if len(seen) == 1 else None


def implied(ix: PageIndex) -> list[tuple[Table, dict]]:
    """Values, margins and growth for a period the release does not print but implies: a longer span minus the
    shorter span that ends on the same date (nine months minus three months gives the six months before)."""
    out = []
    text = ix.page["markdown"]
    for t in ix.tables:
        periods = [plain_period(c) for c in t.columns]
        spans = [_span(p) for p in periods]
        rows = {name: _find(t, pattern) for name, pattern in
                (("revenue", REVENUE), ("operating", OPERATING), ("gross", GROSS), ("net", NET_INCOME))}
        found = {}
        for j, sj in enumerate(spans):
            for i, si in enumerate(spans):
                if not (sj and si and sj[0] == si[0] and sj[2] == si[2] and sj[1] > si[1]):
                    continue
                gap = _implied_period(si[0], sj[1], si[1], si[2])
                if gap is None or _printed(text, gap[1]):
                    continue
                phrase = gap[0]
                values = {}
                for name, r in rows.items():
                    if r is None:
                        continue
                    vj, vi = _page_value(ix, r, periods[j]), _page_value(ix, r, periods[i])
                    if vj is None or vi is None:
                        continue
                    values[name] = vj - vi
                    out.append((t, {"type": "implied_value", "decimals": printed_decimals(r.cells[j], r.cells[i]),
                                    "answer": vj - vi, "question": f"What was {_row_name(r)} in {phrase}, in the units "
                                                                 f"the release reports it in?"}))
                rev = values.get("revenue")
                for name, metric in (("operating", "operating margin"), ("gross", "gross margin")):
                    if rev and rev > 0 and name in values:
                        what = f"the {metric} ({rows[name].label.lower()} as a percentage of {rows['revenue'].label.lower()})"
                        out.append((t, {"type": "implied_margin", "decimals": 1, "answer": values[name] / rev * 100,
                                        "question": f"What was {what} in {phrase}?"}))
                found[(sj[0], sj[1], si[1], sj[2])] = (phrase, rev)
        for (unit, long, short, end), (phrase, rev) in found.items():
            prior = [v for (u, lg, sh, e), v in found.items() if (u, lg, sh) == (unit, long, short)
                     and 360 <= (end - e).days <= 371]
            if prior and rev and rev > 0 and prior[0][1] and prior[0][1] > 0 and abs(rev / prior[0][1] - 1) <= 3:
                out.append((t, {"type": "implied_growth", "decimals": 1, "answer": (rev / prior[0][1] - 1) * 100,
                                "question": f"By what percentage did {rows['revenue'].label.lower()} change from "
                                            f"{prior[0][0]} to {phrase}?"}))
    return out


def per_share(ix: PageIndex) -> list[tuple[Table, dict]]:
    """Revenue per diluted share, which the release does not print: revenue over the diluted share count, each at
    the scale its table states (dollars in millions over shares in thousands, say)."""
    out = []
    for t in ix.tables:
        revenue = _find(t, REVENUE)
        shares = [r for r in t.rows if r.cells and all(v is not None for v in r.values)
                  and re.search(r"diluted", r.label, re.I) and re.search(r"weighted|shares", r.label + " " + r.section, re.I)
                  and not re.search(r"per share|per diluted|\$|eps|earnings|income|loss", r.label + " " + r.section, re.I)]
        if not (revenue and len(shares) == 1 and t.unit):
            continue
        block = t.caption + " " + shares[0].section + " " + shares[0].label
        if _SHARES_IN.search(block):
            share_scale = _SCALE[_SHARES_IN.search(block).group(1).lower()]
        elif _SHARES_EXCEPT.search(t.unit_note + " " + block):
            share_scale = 1.0  # "in thousands, except share data": the share count is printed in whole shares
        else:
            share_scale = _SCALE[t.unit]
        periods = [plain_period(c) for c in t.columns]
        for c, p in enumerate(periods):
            rv, sv = revenue.values[c], shares[0].values[c]
            if p and rv and sv and rv > 0 and sv > 0:
                value = rv * _SCALE[t.unit] / (sv * share_scale)
                if 0.01 <= value <= 10_000:
                    out.append((t, {"type": "revenue_per_share", "decimals": 2, "answer": value,
                                    "question": f"What was {revenue.label.lower()} per diluted share, that is "
                                                f"{revenue.label.lower()} divided by the weighted-average diluted share "
                                                f"count, {at(p)}, in the release's currency per share?"}))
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
    p.add_argument("--page_list", default=None, help="file naming the page files to use, one per line (split.py)")
    p.add_argument("--per_family", type=int, default=40)
    p.add_argument("--per_page", type=int, default=0, help="most items of one family and form from one page; 0 = all")
    p.add_argument("--max_doc_chars", type=int, default=60_000,
                   help="longest release asked about whole; about 21k tokens, so a reply fits a 32k-token context")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = random.Random(args.seed)
    files = sorted(Path(args.pages).glob("*.json"))
    if args.page_list:
        keep = set(Path(args.page_list).read_text(encoding="utf-8").split())
        files = [f for f in files if f.name in keep]
    pages = [json.loads(f.read_text(encoding="utf-8")) for f in files]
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
        for t, q in implied(ix):
            per["implied/document"].append(_item(pg, ix, "document", t, {**q, "family": "implied"}))
        for t, q in per_share(ix):
            per["per_share/document"].append(_item(pg, ix, "document", t, {**q, "family": "per_share"}))
        own = [lb for lb in labels if lb.lower() not in pg["markdown"].lower()]
        rng.shuffle(own)
        for t, q in unanswerable(ix, own, rng):
            q |= {"family": "unanswerable"}
            per["unanswerable/table"].append(_item(pg, ix, "table", t, q))
            per["unanswerable/document"].append(_item(pg, ix, "document", t, q))
        if len(pg["markdown"]) > args.max_doc_chars:
            per = {k: v for k, v in per.items() if not k.endswith("/document")}
        for key, lst in per.items():
            rng.shuffle(lst)
            pools[key].append(lst[-args.per_page:] if args.per_page else lst)
    quota = {"lookup/document": args.per_family, "derived/table": args.per_family // 2,
             "derived/document": args.per_family // 2, "unanswerable/table": args.per_family // 2,
             "unanswerable/document": args.per_family // 2, "implied/document": args.per_family,
             "per_share/document": args.per_family}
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
