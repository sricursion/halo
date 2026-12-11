"""Temporal train/dev/eval splits of NVD-scored CVEs, with eval items that near-duplicate a training description dropped.

    python projects/cve_triage/data.py --records records.jsonl --out splits/

Train: published 2022-01-01 to 2025-09-30. Dev: 2025-10-01 to 2025-12-31. Eval: published on or after 2026-01-05,
after Muse Glimmer's knowledge cutoff. Gold is NVD's own (Primary) CVSS v3.1 vector.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

_WORD = re.compile(r"[a-z][a-z0-9_\-]+")
DIM = 1 << 20


def features(texts: list[str]) -> sparse.csr_matrix:
    """L2-normalised hashed word unigram and bigram counts."""
    rows, cols, vals = [], [], []
    for i, t in enumerate(texts):
        words = _WORD.findall(t.lower())
        grams = Counter(words + [a + " " + b for a, b in zip(words, words[1:])])
        for g, c in grams.items():
            rows.append(i); cols.append(hash(g) % DIM); vals.append(float(c))
    m = sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), DIM))
    norms = np.sqrt(m.multiply(m).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    return sparse.diags(1.0 / norms) @ m


def max_cosine(query: sparse.csr_matrix, base: sparse.csr_matrix, chunk: int = 400) -> np.ndarray:
    out = np.zeros(query.shape[0])
    bt = base.T.tocsr()
    for s in range(0, query.shape[0], chunk):
        out[s:s + chunk] = (query[s:s + chunk] @ bt).max(axis=1).toarray().ravel()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--records", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dup_cosine", type=float, default=0.8, help="eval/dev items at or above this cosine to training are dropped")
    args = p.parse_args()
    import os
    os.environ.setdefault("PYTHONHASHSEED", "0")
    recs = [json.loads(l) for l in Path(args.records).read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r.get("nvd") and r.get("nvd", "").startswith("CVSS:3.1/") and len(r.get("desc", "")) >= 40
            and r.get("status") != "Rejected"]
    train = [r for r in recs if "2022-01-01" <= r["published"] < "2025-10-01"]
    dev = [r for r in recs if "2025-10-01" <= r["published"] < "2026-01-01"]
    ev = [r for r in recs if r["published"] >= "2026-01-05"]
    ft = features([r["desc"] for r in train])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stats = {"train": len(train)}
    for name, rows in (("dev", dev), ("eval", ev)):
        sim = max_cosine(features([r["desc"] for r in rows]), ft)
        kept = [dict(r, max_cos_train=round(float(c), 3)) for r, c in zip(rows, sim) if c < args.dup_cosine]
        stats[name] = {"before": len(rows), "kept": len(kept), "dropped_as_near_duplicates": len(rows) - len(kept)}
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train), encoding="utf-8")
    (out / "split.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
