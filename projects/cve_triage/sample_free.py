"""Sample Muse Glimmer's own free-form replies, reasoning included, through a running vLLM server.

    python projects/cve_triage/sample_free.py --items prompts.jsonl --effort high --out out.jsonl

Each item is {"id", "messages": [...]} ending in a user turn. The output keeps the whole generation, so build rows can
replay the model's own reasoning and answer, and the generated-token count, for the reasoning-length probe.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

from eval_glimmer import MODEL, REVISION, TEMPLATE


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--effort", choices=["low", "medium", "high"], default="high")
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--served_name", default=MODEL)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    items = [json.loads(l) for l in Path(args.items).read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tpl = TEMPLATE.read_text(encoding="utf-8")

    def one(item):
        prompt = tok.apply_chat_template(item["messages"], chat_template=tpl, add_generation_prompt=True, tokenize=False,
                                         reasoning_effort=args.effort)
        body = {"model": args.served_name, "prompt": prompt, "max_tokens": args.max_tokens, "temperature": 0.6, "top_p": 0.95,
                "seed": args.seed, "skip_special_tokens": False, "stop": ["<|eot|>"]}
        req = urllib.request.Request(f"{args.base_url}/completions", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            c = json.loads(r.read())
        ch = c["choices"][0]
        return {"id": item["id"], "text": ch["text"], "gen_tokens": c.get("usage", {}).get("completion_tokens"),
                "truncated": ch.get("finish_reason") == "length"}

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(one, items))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    toks = [r["gen_tokens"] or 0 for r in rows]
    print(json.dumps({"items": len(rows), "mean_gen_tokens": round(sum(toks) / max(1, len(toks)), 1),
                      "truncated": sum(r["truncated"] for r in rows)}))


if __name__ == "__main__":
    main()
