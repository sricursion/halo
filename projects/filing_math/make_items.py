"""Build filing-math items from fetched pages: question templates over normalized tables, gold computed in Python.

    python projects/filing_math/make_items.py --pages <dir of fetched pages> --out items.jsonl

Each item carries its table exactly as the model sees it, its question type and its company group, so splits can
hold out whole companies and whole question types.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from tables import Row, Table, parse_page

UNIT_TO_MILLIONS = {"thousands": 1e-3, "millions": 1.0, "billions": 1e3}


def _name(row: Row, rows: list[Row]) -> str:
    same = [r for r in rows if r.label == row.label and r.cells]
    return f"{row.label} (under {row.section})" if len(same) > 1 and row.section else row.label


def pct_change(a: float, b: float) -> float:
    return (a - b) / abs(b) * 100.0


def printed_decimals(*cells: str) -> int:
    """The most decimal places printed in the cells, so an exact difference or sum keeps its precision."""
    return max((len(m.group(1)) for c in cells for m in [re.search(r"\.(\d+)", c)] if m), default=0)


MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}
_DATE = re.compile(r"(?:([A-Za-z]+)\.?\s+(\d{1,2}),?\s+)?((?:19|20)\d\d)")


def date_key(label: str) -> tuple[tuple[int, int, int] | None, str]:
    """(date, rest): the column's date as (year, month, day), and the label with the date removed."""
    m = _DATE.search(label)
    if not m:
        return None, label
    month = MONTHS.get((m.group(1) or "").lower(), 12 if not m.group(1) else 0)
    date = (int(m.group(3)), month, int(m.group(2) or 31))
    return date, re.sub(r"\s+", " ", (label[:m.start()] + label[m.end():])).strip().lower()


def column_pairs(columns: list[str]) -> list[tuple[int, int]]:
    """(later, earlier) column pairs that differ only by date: same period length, same currency."""
    keys = [date_key(c) for c in columns]
    pairs = []
    for i, (di, ri) in enumerate(keys):
        for j, (dj, rj) in enumerate(keys):
            if di and dj and ri == rj and di > dj and di[0] - dj[0] <= 1:
                pairs.append((i, j))
    return pairs


def questions(table: Table, rng: random.Random, per_table: int) -> list[dict]:
    seen = [(r.label, r.section) for r in table.rows if r.cells]
    rows = [r for r in table.rows if r.cells and r.is_amount and seen.count((r.label, r.section)) == 1]
    n = len(table.columns)
    pairs = column_pairs(table.columns)
    cols = [f"'{c}' column" for c in table.columns]
    out = []

    def add(qtype: str, question: str, answer: float, decimals: int, rel_tol: float) -> None:
        out.append({"type": qtype, "question": question, "answer": round(answer, 10), "decimals": decimals,
                    "rel_tol": rel_tol})

    for r in rows:
        name = _name(r, table.rows)
        for a, b in pairs:
            va, vb = r.values[a], r.values[b]
            ca, cb = cols[a], cols[b]
            if va is not None and vb is not None and va > 0 and vb > 0 and abs(pct_change(va, vb)) <= 500:
                add("pct_change", f"What was the percentage change in {name} from the {cb} to the {ca}?",
                    pct_change(va, vb), 2, 0.001)
            if va is not None and vb is not None and va != vb:
                add("difference", f"What was {name} in the {ca} minus {name} in the {cb}, in the units of the table?",
                    va - vb, printed_decimals(r.cells[a], r.cells[b]), 0.0)
        if table.unit in ("thousands", "billions"):
            c = rng.randrange(n)
            if r.values[c] not in (None, 0):
                add("to_millions", f"What was {name} in the {cols[c]}, expressed in millions?",
                    r.values[c] * UNIT_TO_MILLIONS[table.unit], 1, 0.0)
    totals = [r for r in rows if re.fullmatch(r"(total )?(net )?(revenues?|sales|net sales)(, net)?", r.label.strip(), re.I)
              and all(v and v > 0 for v in r.values)]
    for t in totals:
        for r in rows:
            if r is t or not all(v is not None and 0 < v < t.values[k] for k, v in enumerate(r.values)):
                continue
            num, den = _name(r, table.rows), _name(t, table.rows)
            c = rng.randrange(n)
            add("share", f"What was {num} as a percentage of {den} in the {cols[c]}?",
                r.values[c] / t.values[c] * 100.0, 2, 0.001)
            for a, b in pairs:
                bps = (r.values[a] / t.values[a] - r.values[b] / t.values[b]) * 1e4
                add("bps_change", f"By how many basis points did {num} as a percentage of {den} change from the "
                    f"{cols[b]} to the {cols[a]}?", bps, 1, 0.001)
    for _ in range(min(3, len(rows) // 2)):
        r1, r2 = rng.sample(rows, 2)
        c = rng.randrange(n)
        add("sum", f"What is the sum of {_name(r1, table.rows)} and {_name(r2, table.rows)} in the "
            f"{cols[c]}, in the units of the table?", r1.values[c] + r2.values[c],
            printed_decimals(r1.cells[c], r2.cells[c]), 0.0)
    rng.shuffle(out)
    return out[:per_table]


def company_key(page: dict) -> str:
    title = page.get("title") or page["url"]
    m = re.match(r"(.+?)\s+(?:reports|announces|posts|delivers)\b", title, re.I)
    return re.sub(r"[^a-z0-9]+", "-", (m.group(1) if m else title).lower()).strip("-")[:60]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pages", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per_table", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)
    items = []
    for f in sorted(Path(args.pages).glob("*.json")):
        page = json.loads(f.read_text(encoding="utf-8"))
        if not page.get("ok"):
            continue
        group = company_key(page)
        for t_idx, table in enumerate(parse_page(page["markdown"])):
            rendered = table.render()
            for q in questions(table, rng, args.per_table):
                uid = hashlib.sha1(f"{page['url']}|{t_idx}|{q['question']}".encode()).hexdigest()[:16]
                items.append({"id": f"fm-{uid}", "group": group, "source": page["url"],
                              "published": page.get("published"), "table": rendered, **q})
    Path(args.out).write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    print(f"{len(items)} items from {len({it['group'] for it in items})} companies")


if __name__ == "__main__":
    main()
