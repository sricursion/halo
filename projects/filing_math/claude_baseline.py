"""Score Claude Sonnet 5.5 on filing-math items through the Anthropic Messages API, with the teachers' prompt.

    python projects/filing_math/claude_baseline.py --items hard_eval_v1.jsonl --mode default --out sonnet.jsonl

--mode default leaves thinking at the model's default (adaptive, effort high); --mode thinking_off sends
thinking {"type": "between_tools"}, the model's way to answer without thinking. No refusal fallback is set, so every
answer is the named model's own; a refusal is scored as a wrong answer.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic

from grading import extract_answer, is_correct, user_prompt
from sources import record
from teachers import SYSTEM

MODEL = "claude-sonnet-5-5"


def solve(client: anthropic.Anthropic, item: dict, mode: str, max_tokens: int) -> dict:
    kwargs = {"thinking": {"type": "between_tools"}} if mode == "thinking_off" else {}
    try:
        resp = client.messages.create(model=MODEL, max_tokens=max_tokens, system=SYSTEM,
                                      messages=[{"role": "user", "content": user_prompt(item)}], **kwargs)
    except anthropic.BadRequestError as e:
        record("anthropic", "messages", model=MODEL, ok=False, error="BadRequestError", status=400)
        return {"id": item["id"], "teacher": f"anthropic:{MODEL}:{mode}", "ok": False, "error": e.message[:300]}
    except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        record("anthropic", "messages", model=MODEL, ok=False, error=type(e).__name__)
        return {"id": item["id"], "teacher": f"anthropic:{MODEL}:{mode}", "ok": False, "error": type(e).__name__}
    text = "".join(b.text for b in resp.content if b.type == "text")
    record("anthropic", "messages", model=MODEL, ok=True, prompt_tokens=resp.usage.input_tokens,
           completion_tokens=resp.usage.output_tokens)
    pred = None if resp.stop_reason == "refusal" else extract_answer(text, item)
    return {"id": item["id"], "teacher": f"anthropic:{MODEL}:{mode}", "ok": True, "finish": resp.stop_reason,
            "pred": pred, "correct": is_correct(pred, item), "prompt_tokens": resp.usage.input_tokens,
            "completion_tokens": resp.usage.output_tokens, "text": text}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--mode", choices=["default", "thinking_off"], default="default")
    p.add_argument("--max_tokens", type=int, default=16000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    items = [json.loads(l) for l in Path(args.items).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = Path(args.out)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("ok")} \
        if out.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    client = anthropic.Anthropic(max_retries=6)
    lock = threading.Lock()
    with ThreadPoolExecutor(args.workers) as pool, out.open("a", encoding="utf-8") as f:
        for fut in as_completed([pool.submit(solve, client, it, args.mode, args.max_tokens) for it in todo]):
            with lock:
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
    rows = {json.loads(l)["id"]: json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    ok = [r for r in rows.values() if r.get("ok")]
    acc = sum(r["correct"] for r in ok) / max(1, len(ok))
    toks = sum(r["completion_tokens"] for r in ok) / max(1, len(ok))
    cost = sum(r["prompt_tokens"] * 2e-6 + r["completion_tokens"] * 10e-6 for r in ok)
    print(f"anthropic:{MODEL}:{args.mode}: {len(ok)}/{len(items)} answered, accuracy vs gold {acc:.3f}, "
          f"mean completion tokens {toks:.0f}, list-price cost ${cost:.2f}")


if __name__ == "__main__":
    main()
