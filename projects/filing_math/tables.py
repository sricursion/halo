"""Parse the markdown tables of a scraped filing page into normalized tables: caption, column labels, rows of cells.

A table is kept only when its column labels map onto its value columns without guessing; the model is shown the
normalized table, and every gold answer is computed from the same cells.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from grading import parse_number

_TABLE_BLOCK = re.compile(r"(?:^\|.*\|[ \t]*\n?){3,}", re.M)
_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}")
_DASH = {"—", "–", "-", "— ", "$ —", "$—", "$ -", "$-"}
_UNIT = re.compile(r"in (thousands|millions|billions)", re.I)
_NOT_AMOUNT = re.compile(r"per share|per common share|per diluted|per basic|\bshares?\b|\beps\b|ratio|margin|%|percent|"
                         r"days|employees|stores|units|headcount|per unit", re.I)


@dataclass
class Row:
    label: str
    section: str
    cells: list[str]
    values: list[float | None]

    @property
    def is_amount(self) -> bool:
        return not _NOT_AMOUNT.search(self.label + " " + self.section) and all(v is not None for v in self.values)


@dataclass
class Table:
    caption: str
    unit: str | None
    columns: list[str]
    rows: list[Row] = field(default_factory=list)
    unit_note: str = ""  # the unit phrase as printed, e.g. "in thousands, except share and per share data"

    def render(self) -> str:
        head = "| Line item | " + " | ".join(self.columns) + " |"
        sep = "|---|" + "---|" * len(self.columns)
        body = []
        for r in self.rows:
            label = r.label if r.cells else f"**{r.label}**"
            body.append("| " + label + " | " + " | ".join(r.cells or [""] * len(self.columns)) + " |")
        return "\n".join(([self.caption] if self.caption else []) + [head, sep] + body)


def _clean(cell: str) -> str:
    cell = cell.replace("<br>", " ").replace("**", "").replace("\\*", "*").replace("\\", "")
    return re.sub(r"\s+", " ", cell).strip()


def _close_paren(cell: str) -> str:
    """'(139.6' -> '(139.6)': filing HTML puts a negative number's closing parenthesis in a cell of its own."""
    return cell + ")" if re.fullmatch(r"\$?\s*\(\s*\$?\s*[\d.,]+", cell) else cell


def table_cells(line: str) -> list[str]:
    return [_close_paren(_clean(c)) for c in line.strip().strip("|").split("|")]


def _value(cell: str) -> float | None:
    if cell.strip() in _DASH:
        return 0.0
    if re.search(r"[A-Za-z]", cell.replace("$", "")) or not re.search(r"\d", cell):
        return None
    return parse_number(cell)


def _is_date_or_year(cell: str) -> bool:
    return bool(re.fullmatch(r"(?:[A-Za-z]+\.? \d{1,2}, )?(?:19|20)\d\d|(?:Q[1-4]|FY) ?(?:19|20)?\d\d", cell.strip()))


def parse_table(block: str) -> Table | None:
    raw = [table_cells(l) for l in block.strip().splitlines() if not _SEPARATOR.match(l.strip())]
    raw = [r for r in raw if any(r)]
    data_idx = [i for i, r in enumerate(raw) if r[0] and sum(_value(c) is not None for c in r[1:]) >= 1
                and not any(_is_date_or_year(c) for c in r[1:] if c)]
    if len(data_idx) < 3:
        return None
    width = max(len(r) for r in raw)
    raw = [r + [""] * (width - len(r)) for r in raw]
    value_cols = [j for j in range(1, width) if sum(_value(raw[i][j]) is not None for i in data_idx) >= len(data_idx) / 2]
    if not 2 <= len(value_cols) <= 8:
        return None
    first = data_idx[0]
    header_idx = [i for i in range(first) if not raw[i][0] and any(raw[i][1:])]
    body_start = header_idx[-1] + 1 if header_idx else first
    headers = [[c for c in raw[i][1:] if c] for i in header_idx]
    captions = [r[0] for r in raw[:body_start] if r[0] and not any(r[1:])]
    columns = _column_labels(headers, len(value_cols))
    if columns is None:
        return None
    caption = " ".join(captions)
    unit_text = caption + " " + block[:400]
    unit_match = _UNIT.search(unit_text)
    unit_note = unit_text[unit_match.start():].split(")")[0][:120] if unit_match else ""
    table = Table(caption=caption, unit=unit_match.group(1).lower() if unit_match else None, columns=columns,
                  unit_note=unit_note)
    section = ""
    for r in raw[body_start:]:
        vals = [r[j] for j in value_cols]
        if r[0] and not any(vals):
            section = r[0].rstrip(":")
            table.rows.append(Row(label=r[0], section=section, cells=[], values=[]))
        elif r[0]:
            table.rows.append(Row(label=r[0], section=section, cells=vals, values=[_value(c) for c in vals]))
    return table


def _column_labels(headers: list[list[str]], n: int) -> list[str] | None:
    """Labels for n value columns from the header rows: a row with n cells maps one to one, a row with k cells that
    divides n spans n/k columns each. Returns None when no header row has n cells."""
    if not any(len(h) == n for h in headers):
        return None
    labels = [""] * n
    for h in headers:
        if len(h) == n:
            labels = [f"{a} {b}".strip() for a, b in zip(labels, h)]
        elif h and n % len(h) == 0:
            span = n // len(h)
            labels = [f"{a} {h[i // span]}".strip() for i, a in enumerate(labels)]
        else:
            return None
    return labels if len(set(labels)) == n else None


def parse_page(markdown: str) -> list[Table]:
    return [t for t in (parse_table(b) for b in _TABLE_BLOCK.findall(markdown)) if t is not None]
