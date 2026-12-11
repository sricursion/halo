"""Hashed word-gram logistic regression per CVSS component: the cheap floor every model has to beat.

    python projects/cve_triage/tfidf_baseline.py --train splits/train.jsonl --eval pilot.jsonl --out tfidf_pilot.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cvss import COMPONENTS, VALUES, gold, score
from data import features


def fit(x, y: np.ndarray, k: int, steps: int = 150, lr: float = 0.5, l2: float = 1e-6) -> np.ndarray:
    """Multinomial logistic regression by full-batch Adam on sparse features."""
    w = np.zeros((x.shape[1], k), dtype=np.float32)
    m = np.zeros_like(w); v = np.zeros_like(w)
    onehot = np.eye(k, dtype=np.float32)[y]
    for t in range(1, steps + 1):
        z = x @ w
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        g = (x.T @ (p - onehot)) / x.shape[0] + l2 * w
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    load = lambda f: [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    tr, ev = load(args.train), load(args.eval)
    xtr, xev = features([r["desc"] for r in tr]).astype(np.float32), features([r["desc"] for r in ev]).astype(np.float32)
    probs = []
    for k, comp in enumerate(COMPONENTS):
        vals = VALUES[comp]
        y = np.array([vals.index(gold(r["nvd"])[k]) for r in tr])
        w = fit(xtr, y, len(vals))
        z = xev @ w; z -= z.max(axis=1, keepdims=True); pr = np.exp(z); pr /= pr.sum(axis=1, keepdims=True)
        probs.append(pr)
    rows, comp_hits, exact = [], np.zeros(8), 0
    for i, r in enumerate(ev):
        pred = tuple(VALUES[c][int(probs[k][i].argmax())] for k, c in enumerate(COMPONENTS))
        s = score(pred, r)
        comp_hits += np.array(s["components"]); exact += s["exact"]
        rows.append({"id": r["id"], "pred": pred, **s,
                     "probs": {c: [round(float(x), 4) for x in probs[k][i]] for k, c in enumerate(COMPONENTS)}})
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    acc = comp_hits / len(ev)
    print(json.dumps({"items": len(ev), "per_component": dict(zip(COMPONENTS, acc.round(3).tolist())),
                      "mean_component": round(float(acc.mean()), 4), "exact": round(exact / len(ev), 4)}))


if __name__ == "__main__":
    main()
