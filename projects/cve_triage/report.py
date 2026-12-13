"""Accuracy, calibration and selective accuracy for CVSS predictions that carry per-metric probabilities.

    python projects/cve_triage/report.py --items eval2000.jsonl --pred tuned/predictions_seed0.jsonl \
        [--fit_items dev.jsonl --fit_pred tuned_dev/predictions_seed0.jsonl]

With --fit_*, one temperature per metric is fitted on the dev predictions (grid search on log loss) and applied to the
eval probabilities before scoring; eval labels never touch the fit.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from cvss import COMPONENTS, VALUES, gold


def _load(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _probs(row: dict, comp: str, temp: float) -> dict:
    p = (row.get("probs") or {}).get(comp)
    if not p:
        return {}
    if isinstance(p, list):
        p = dict(zip(VALUES[comp], p))
    logits = {v: math.log(max(x, 1e-9)) / temp for v, x in p.items()}
    z = max(logits.values())
    e = {v: math.exp(l - z) for v, l in logits.items()}
    s = sum(e.values())
    return {v: x / s for v, x in e.items()}


def fit_temperatures(items: dict, rows: list[dict]) -> dict:
    temps = {}
    for k, comp in enumerate(COMPONENTS):
        best = (float("inf"), 1.0)
        for t in [0.5 + 0.05 * i for i in range(111)]:
            ll, n = 0.0, 0
            for r in rows:
                p = _probs(r, comp, t)
                if p:
                    ll -= math.log(max(p.get(gold(items[r["id"]]["nvd"])[k], 0.0), 1e-9)); n += 1
            if n and ll / n < best[0]:
                best = (ll / n, t)
        temps[comp] = round(best[1], 2)
    return temps


def report(items: dict, rows: list[dict], temps: dict | None = None) -> dict:
    temps = temps or {c: 1.0 for c in COMPONENTS}
    acc, ll, brier, n, conf = [0] * 8, 0.0, 0.0, 0, []
    for r in rows:
        g = gold(items[r["id"]]["nvd"])
        c = 1.0
        for k, comp in enumerate(COMPONENTS):
            acc[k] += bool(r.get("pred")) and r["pred"][k] == g[k]
            p = _probs(r, comp, temps[comp])
            if p:
                ll -= math.log(max(p.get(g[k], 0.0), 1e-9)); n += 1
                brier += sum((p.get(v, 0.0) - (v == g[k])) ** 2 for v in VALUES[comp])
                c *= max(p.values())
        conf.append((c, sum(bool(r.get("pred")) and r["pred"][k] == g[k] for k in range(8)) / 8))
    conf.sort(key=lambda x: -x[0])
    sel = {f"top_{int(q * 100)}pct": round(sum(x[1] for x in conf[:max(1, int(len(conf) * q))]) / max(1, int(len(conf) * q)), 4)
           for q in (0.25, 0.5, 0.75)}
    m = len(rows)
    return {"items": m, "mean_component": round(sum(acc) / (8 * m), 4),
            "exact": round(sum(1 for r in rows if r.get("pred") and tuple(r["pred"]) == gold(items[r["id"]]["nvd"])) / m, 4),
            "per_component": dict(zip(COMPONENTS, [round(a / m, 3) for a in acc])),
            "log_loss": round(ll / n, 4) if n else None, "brier": round(brier / n, 4) if n else None,
            "selective_accuracy": sel, "temperatures": temps}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--fit_items")
    p.add_argument("--fit_pred")
    p.add_argument("--subset_below_cosine", type=float, default=None, help="score only items with max_cos_train below this")
    args = p.parse_args()
    items = {r["id"]: r for r in _load(args.items)}
    rows = [r for r in _load(args.pred) if r["id"] in items]
    if args.subset_below_cosine is not None:
        rows = [r for r in rows if items[r["id"]].get("max_cos_train", 0) < args.subset_below_cosine]
    temps = None
    if args.fit_items and args.fit_pred:
        fit_items = {r["id"]: r for r in _load(args.fit_items)}
        temps = fit_temperatures(fit_items, [r for r in _load(args.fit_pred) if r["id"] in fit_items])
    print(json.dumps(report(items, rows, temps)))


if __name__ == "__main__":
    main()
