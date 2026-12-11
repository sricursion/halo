"""SFT rows for the CVSS decision task: the CVE description in, NVD's vector out, with no reasoning text.

    python projects/cve_triage/build_sft.py --train splits/train.jsonl --recent_from 2025-01-01 --out cve_rows.jsonl

Each row renders as a direct reply to the user under the task's system prompt, the same shape eval_glimmer.py's
--mode none prompts for. Rows published on or after --recent_from are written twice, since NVD's practice drifts.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from cvss import SYSTEM, gold, user_prompt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train", required=True)
    p.add_argument("--recent_from", default="2025-01-01")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows = []
    for line in Path(args.train).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        g = gold(r["nvd"])
        vector = "CVSS:3.1/" + "/".join(f"{c}:{v}" for c, v in zip(["AV", "AC", "PR", "UI", "S", "C", "I", "A"], g))
        row = {"id": r["id"], "group": r["id"], "published": r["published"], "reasoning_effort": "low",
               "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(r)},
                            {"role": "assistant", "content": vector}]}
        rows += [row] * (2 if r["published"] >= args.recent_from else 1)
    random.Random(args.seed).shuffle(rows)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "unique": len({r["id"] for r in rows})}))


if __name__ == "__main__":
    main()
