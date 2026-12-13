"""Score hosted models on the CVSS task with the shared prompt.

    python projects/cve_triage/api_baseline.py --items pilot.jsonl --model mistral:zai-glm-5-3 --out glm53.jsonl
    python projects/cve_triage/api_baseline.py --items pilot.jsonl --model anthropic:claude-sonnet-5-5 --out sonnet.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic

from cvss import SYSTEM, parse, score, user_prompt

OPENAI_COMPATIBLE = {
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "meta": ("https://api.meta.ai/v1", "META_API_KEY"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1", "BASETEN_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def _openai_compatible(platform: str, model: str, prompt: str, reasoning: str, max_tokens: int = 8192) -> tuple[str, dict]:
    base, key = OPENAI_COMPATIBLE[platform]
    body = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "system", "content": SYSTEM},
                                                             {"role": "user", "content": prompt}]}
    if reasoning:
        body["reasoning_effort"] = reasoning
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {os.environ[key]}", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 425, 429) and e.code < 500 or attempt == 5:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 0) or 4 * 2 ** attempt)
    text = resp["choices"][0]["message"].get("content") or ""
    usage = dict(resp.get("usage", {}))
    if isinstance(text, list):  # Mistral returns thinking and text chunks
        final = "".join(c.get("text", "") for c in text if c.get("type") == "text")
        if not final:  # the model ended inside its thinking: read the last vector it wrote there
            usage["answer_from_thinking"] = True
            final = "".join(t.get("text", "") for c in text if c.get("type") == "thinking"
                            for t in (c.get("thinking") if isinstance(c.get("thinking"), list) else [{"text": c.get("thinking") or ""}]))
        text = final
    return text, usage


def _anthropic(client: anthropic.Anthropic, model: str, prompt: str) -> tuple[str, dict]:
    resp = client.messages.create(model=model, max_tokens=16000, system=SYSTEM,
                                  messages=[{"role": "user", "content": prompt}])
    if resp.stop_reason == "refusal":
        return "", {"prompt_tokens": resp.usage.input_tokens, "completion_tokens": resp.usage.output_tokens}
    return ("".join(b.text for b in resp.content if b.type == "text"),
            {"prompt_tokens": resp.usage.input_tokens, "completion_tokens": resp.usage.output_tokens})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--model", required=True, help="platform:model, platform in mistral, meta, anthropic")
    p.add_argument("--reasoning_effort", default="")
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    platform, model = args.model.split(":", 1)
    items = [json.loads(l) for l in Path(args.items).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = Path(args.out)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("ok")} \
        if out.exists() else set()
    client = anthropic.Anthropic(max_retries=6) if platform == "anthropic" else None
    lock = threading.Lock()

    def one(item):
        try:
            text, usage = (_anthropic(client, model, user_prompt(item)) if client
                           else _openai_compatible(platform, model, user_prompt(item), args.reasoning_effort, args.max_tokens))
        except Exception as e:  # recorded and left for a rerun; one failure must not stop the batch
            return {"id": item["id"], "ok": False, "error": type(e).__name__}
        pred = parse(text)
        return {"id": item["id"], "ok": True, "pred": pred, **score(pred, item), "usage": usage, "text": text[-300:]}

    with ThreadPoolExecutor(args.workers) as pool, out.open("a", encoding="utf-8") as f:
        for fut in as_completed([pool.submit(one, it) for it in items if it["id"] not in done]):
            with lock:
                f.write(json.dumps(fut.result()) + "\n"); f.flush()
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = {r["id"]: r for r in rows if r.get("ok")}
    n = len(ok)
    comp = [sum(r["components"][k] for r in ok.values()) / max(1, n) for k in range(8)]
    print(json.dumps({"model": args.model, "reasoning_effort": args.reasoning_effort, "answered": n, "of": len(items),
                      "unparsed": sum(r["pred"] is None for r in ok.values()),
                      "mean_component": round(sum(comp) / 8, 4), "exact": round(sum(r["exact"] for r in ok.values()) / max(1, n), 4),
                      "per_component": [round(c, 3) for c in comp]}))


if __name__ == "__main__":
    main()
