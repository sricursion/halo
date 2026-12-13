"""Run 8 training mix: the newest 32,000 NIST-scored CVEs available before the headline eval (train from late 2024,
dev, and the 2026 eval pool minus eval2000), plus run 6's 16,012 replay rows unchanged.

Any candidate with word-gram cosine >= 0.8 to an eval2000 item or to a held-out pool item is dropped. 1,000 pool items
are held out for checkpoint choice and bias fitting, since dev is now in training.

    PYTHONHASHSEED=0 python build_run8_mix.py
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"Z:\pr\halo-wc\halo-private\projects\cve_triage")
from cvss import SYSTEM, gold, user_prompt  # noqa: E402
from data import features  # noqa: E402

CVE = Path(r"Z:\pr\halo-wc\build\cve")
N_CVE, N_HOLD, DUP = 32000, 1000, 0.8
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

train, dev, pool, ev = (load(CVE / "splits" / "train.jsonl"), load(CVE / "splits" / "dev.jsonl"),
                        load(CVE / "splits" / "eval.jsonl"), load(CVE / "eval2000.jsonl"))
ev_ids = {r["id"] for r in ev}
rest = [r for r in pool if r["id"] not in ev_ids]


def max_cos(cands, refs, chunk=1500):
    xr = features([r["desc"] for r in refs]).astype(np.float32).tocsr().T.tocsc()
    out = np.zeros(len(cands), dtype=np.float32)
    for s in range(0, len(cands), chunk):
        xc = features([r["desc"] for r in cands[s:s + chunk]]).astype(np.float32).tocsr()
        out[s:s + chunk] = (xc @ xr).max(axis=1).toarray().ravel()
    return out


# Pool items too close to the headline eval never enter training or the holdout.
rest = [r for r, c in zip(rest, max_cos(rest, ev)) if c < DUP]
rng = random.Random(0)
rng.shuffle(rest)
hold, pool_train = rest[:N_HOLD], rest[N_HOLD:]

# Newest first: pool, then dev, then train from the end backwards, until 32,000 survive the duplicate check.
cands = sorted(pool_train + dev + train, key=lambda r: r["published"], reverse=True)
refs = ev + hold
picked, i = [], 0
while len(picked) < N_CVE and i < len(cands):
    block = cands[i:i + 6000]
    i += len(block)
    picked += [r for r, c in zip(block, max_cos(block, refs)) if c < DUP]
picked = picked[:N_CVE]

rows = []
for r in picked:
    vector = "CVSS:3.1/" + "/".join(f"{c}:{v}" for c, v in zip(["AV", "AC", "PR", "UI", "S", "C", "I", "A"], gold(r["nvd"])))
    rows.append({"id": r["id"], "group": r["id"], "published": r["published"], "reasoning_effort": "low",
                 "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(r)},
                              {"role": "assistant", "content": vector}]})
replay = [r for r in load(CVE / "rows_run6.jsonl") if not r["group"].startswith("CVE-")]
mix = rows + replay
random.Random(0).shuffle(mix)
(CVE / "rows_run8.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mix), encoding="utf-8")
(CVE / "holdout_pool1000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in hold), encoding="utf-8")
src = lambda r: "pool" if r["published"] >= "2026-01-05" else ("dev" if r["published"] >= "2025-10-01" else "train")
stats = {"cve_rows": len(rows), "replay_rows": len(replay), "total": len(mix), "holdout": len(hold),
         "pool_rest_after_eval_dedup": len(rest), "candidates_scanned": i,
         "oldest": min(r["published"] for r in picked)[:10], "newest": max(r["published"] for r in picked)[:10],
         "by_source": {s: sum(1 for r in picked if src(r) == s) for s in ("train", "dev", "pool")}}
(CVE / "rows_run8_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
print(json.dumps(stats))
