"""Collect worked solutions from teacher models and keep only those whose final number matches the program gold.

    python projects/filing_math/teachers.py --items items.jsonl --teacher meta:muse-spark-1.3 --samples 2 --out traces.jsonl

A teacher is <platform>:<model>; platforms are OpenAI-compatible endpoints keyed by environment variables.
Every call is written to the usage ledger with its token counts.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from grading import extract_answer, is_correct, user_prompt
from sources import record

PLATFORMS = {
    "meta": ("https://api.meta.ai/v1", "META_API_KEY"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1", "BASETEN_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
}
SYSTEM = (
    "You are a careful financial analyst. Read the table exactly as printed: a value in parentheses is negative, "
    "a dash means zero, and the caption or header states the units. Solve the question in a few short steps: name "
    "the cells you use with their values, write the formula with those numbers, and compute it. Do not restate the "
    "table. Finish with the final line 'Answer: <number>'."
)

EXPLICIT = (
    "You are a careful financial analyst. Read the release exactly as printed: a value in parentheses is negative, a "
    "dash means zero, and the caption or header states the units. Work step by step and show every calculation in "
    "full: name each value you use with its row and period; write each subtraction and each division with its numbers "
    "and its result to at least six significant figures; multiply by 100 or 10,000 only where the question asks for a "
    "percentage or basis points, and round once, at the end, to the precision asked. If the release does not contain "
    "what the question needs, say which figure is missing and end with 'Answer: none'. Finish with the final line "
    "'Answer: <number>'."
)
STYLES = {"short": SYSTEM, "explicit": EXPLICIT}


def chat(platform: str, model: str, prompt: str, max_tokens: int, temperature: float, reasoning: str = "",
         system: str = SYSTEM) -> dict:
    base, key_var = PLATFORMS[platform]
    body = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if reasoning:
        body["reasoning_effort"] = reasoning
    if platform == "openai":  # OpenAI's reasoning models take max_completion_tokens and only the default temperature
        body["max_completion_tokens"] = body.pop("max_tokens")
        body.pop("temperature")
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {os.environ[key_var]}",
                                          "Content-Type": "application/json"})
    tries = 6
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 425, 429) and e.code < 500 or attempt == tries - 1:
                raise
            wait = float(e.headers.get("Retry-After") or 0) or 4 * 2 ** attempt
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError):
            if attempt == tries - 1:
                raise
            wait = 4 * 2 ** attempt
        time.sleep(wait + random.random())
    raise RuntimeError("unreachable")


def solve(job: tuple[dict, str, str, int, float, str, str]) -> dict:
    item, platform, model, max_tokens, temperature, reasoning, style = job
    t0 = time.time()
    try:
        resp = chat(platform, model, user_prompt(item), max_tokens, temperature, reasoning, STYLES[style])
    except Exception as e:  # one failed call must not stop the batch; it is recorded and dropped
        record(platform, "chat", model=model, ok=False, error=type(e).__name__, status=getattr(e, "code", None))
        return {"id": item["id"], "teacher": f"{platform}:{model}", "ok": False}
    choice = resp["choices"][0]
    text = choice["message"].get("content") or ""
    if isinstance(text, list):  # Mistral returns thinking and text chunks; the answer is in the text chunks
        text = "".join(c.get("text", "") for c in text if c.get("type") == "text")
    usage = resp.get("usage", {})
    record(platform, "chat", model=model, ok=True, prompt_tokens=usage.get("prompt_tokens"),
           completion_tokens=usage.get("completion_tokens"), seconds=round(time.time() - t0, 2))
    pred = extract_answer(text)
    return {"id": item["id"], "teacher": f"{platform}:{model}", "ok": True, "text": text, "pred": pred,
            "correct": is_correct(pred, item), "finish": choice.get("finish_reason"),
            "completion_tokens": usage.get("completion_tokens")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--teacher", required=True, help="<platform>:<model>")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--reasoning_effort", default="", help="sent as reasoning_effort (OpenAI, Mistral-hosted models)")
    p.add_argument("--style", default="short", choices=list(STYLES), help="system prompt: short steps or every step written out")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true", help="skip items that already have an answered row in --out")
    args = p.parse_args()
    items = [json.loads(line) for line in Path(args.items).read_text(encoding="utf-8").splitlines() if line.strip()]
    items = items[:args.limit] if args.limit else items
    if args.resume and Path(args.out).exists():
        answered = {r["id"] for r in (json.loads(line) for line in Path(args.out).read_text(encoding="utf-8").splitlines()
                                      if line.strip()) if r["ok"]}
        items = [it for it in items if it["id"] not in answered]
    platform, model = args.teacher.split(":", 1)
    jobs = [(it, platform, model, args.max_tokens, args.temperature, args.reasoning_effort, args.style)
            for it in items for _ in range(args.samples)]
    with ThreadPoolExecutor(args.workers) as pool, Path(args.out).open("a", encoding="utf-8") as out:
        results = []
        for fut in as_completed([pool.submit(solve, job) for job in jobs]):
            res = fut.result()
            out.write(json.dumps(res) + "\n")
            out.flush()
            results.append(res)
    done = [r for r in results if r["ok"]]
    acc = sum(r["correct"] for r in done) / max(len(done), 1)
    toks = sum(r.get("completion_tokens") or 0 for r in done) / max(len(done), 1)
    print(f"{args.teacher}: {len(done)}/{len(results)} answered, accuracy vs gold {acc:.3f}, "
          f"mean completion tokens {toks:.0f}")


if __name__ == "__main__":
    main()
