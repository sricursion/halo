"""Training rows for the CVSS decision model: direct-answer CVE rows plus replay of the base model's own reasoned replies.

    python projects/cve_triage/build_mix.py --cve cve_rows.jsonl --graded_replay replay_graded.jsonl \
        --free_replay ultrachat=uc_items.jsonl::uc_gen.jsonl explain=explain_items.jsonl::explain_gen.jsonl --out rows.jsonl

Graded replay rows come from filing_math/build_self_sft.py (correct answers only). Free replay keeps every reply that
was not cut at the token cap and that is one reasoning message plus one answer; an explain reply that writes a CVSS
vector is dropped, so only the CVSS system prompt ever leads to a vector.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from cvss import parse as parse_vector

_GEN = re.compile(r"\s*to=self<\|message\|>(?P<reasoning>.*?)<\|eom\|><\|start\|>assistant to=user<\|message\|>"
                  r"(?P<answer>.*?)(?:<\|eot\|>)?\s*", re.S)


def _split(text: str) -> tuple[str, str] | None:
    m = _GEN.fullmatch(text or "")
    if not m or "<|start|>" in m["reasoning"] or "<|start|>" in m["answer"]:
        return None
    return m["reasoning"], m["answer"].strip()


def _load(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cve", required=True)
    p.add_argument("--graded_replay", nargs="*", default=[])
    p.add_argument("--free_replay", nargs="*", default=[], help="name=items.jsonl::generations.jsonl, effort high")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows, stats = _load(args.cve), Counter()
    stats["cve"] = len(rows)
    for f in args.graded_replay:
        g = _load(f)
        rows += g; stats["graded_replay"] += len(g)
    for spec in args.free_replay:
        name, paths = spec.split("=", 1)
        items_path, gen_path = paths.split("::", 1)
        items = {it["id"]: it for it in _load(items_path)}
        for g in _load(gen_path):
            parsed = _split(g["text"])
            if g.get("truncated") or parsed is None:
                stats[f"{name}_dropped_unparsed"] += 1
                continue
            if name == "explain" and (parse_vector(parsed[0]) or parse_vector(parsed[1]) or "CVSS" in parsed[1]):
                stats[f"{name}_dropped_vector"] += 1
                continue
            rows.append({"id": g["id"], "group": name, "teacher": "self:high", "reasoning_effort": "high",
                         "messages": items[g["id"]]["messages"] + [{"role": "assistant", "reasoning_content": parsed[0],
                                                                    "content": parsed[1]}]})
            stats[f"{name}_kept"] += 1
    random.Random(args.seed).shuffle(rows)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    stats["total"] = len(rows)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
