"""Score a model on filing-arithmetic items: one JSONL file in, accuracy per seed and per question type out.

    python projects/filing_math/eval.py --model meta-models/Muse-Glimmer-30B --data <items.jsonl> --seeds 0,1,2
    python projects/filing_math/eval.py ... --adapter <hub repo or path of a LoRA adapter>

The hf backend needs only what the Halo image ships (transformers, PEFT). The openai backend sends the same rendered
prompt to an OpenAI-compatible /v1/completions server, such as vLLM, for faster development runs.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from grading import extract_answer, is_correct, user_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = REPO_ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
_FINAL = re.compile(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|<\|end\|>|$)", re.S)


def load_items(path: str, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def render(tokenizer, item: dict, effort: str) -> str:
    messages = [{"role": "user", "content": user_prompt(item)}]
    return tokenizer.apply_chat_template(
        messages, chat_template=TEMPLATE.read_text(encoding="utf-8"), add_generation_prompt=True, tokenize=False,
        reasoning_effort=effort,
    )


def final_text(generated: str) -> str:
    """The model's last message to the user; the whole text when it wrote no recipient header."""
    hits = _FINAL.findall(generated)
    return hits[-1].strip() if hits else generated.strip()


def generate_hf(args, prompts: list[str], seed: int) -> list[str]:
    tokenizer = args.tokenizer
    model = args.hf_model
    eot = tokenizer.convert_tokens_to_ids("<|eot|>")
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[str] = [""] * len(prompts)
    torch.manual_seed(seed)
    for start in range(0, len(order), args.batch_size):
        idx = order[start:start + args.batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0,
                temperature=args.temperature or None, top_p=args.top_p if args.temperature > 0 else None,
                eos_token_id=eot, pad_token_id=tokenizer.pad_token_id,
            )
        new = gen[:, enc["input_ids"].shape[1]:]
        for i, row in zip(idx, new):
            out[i] = tokenizer.decode(row, skip_special_tokens=False)
    return out


def generate_openai(args, prompts: list[str], seed: int) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415 - only the development backend needs it
    import urllib.request  # noqa: PLC0415

    def one(prompt: str) -> str:
        body = {"model": args.served_name or args.model, "prompt": prompt, "max_tokens": args.max_new_tokens,
                "temperature": args.temperature, "top_p": args.top_p, "seed": seed,
                "skip_special_tokens": False, "stop": ["<|eot|>"]}
        req = urllib.request.Request(args.base_url.rstrip("/") + "/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["choices"][0]["text"]

    with ThreadPoolExecutor(args.concurrency) as pool:
        return list(pool.map(one, prompts))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--adapter", default=None, help="LoRA adapter to score instead of the base model")
    p.add_argument("--data", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--reasoning_effort", default="low", choices=["low", "medium", "high"])
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--backend", default="hf", choices=["hf", "openai"])
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--served_name", default=None)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--out", required=True, help="directory for scores.json and predictions")
    args = p.parse_args()

    items = load_items(args.data, args.limit)
    args.tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    args.tokenizer.padding_side = "left"
    if args.tokenizer.pad_token is None:
        args.tokenizer.pad_token = args.tokenizer.eos_token
    if args.backend == "hf":
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16, device_map="cuda")
        if args.adapter:
            from peft import PeftModel  # noqa: PLC0415 - only an adapter run needs PEFT
            model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        args.hf_model = model.eval()
    prompts = [render(args.tokenizer, it, args.reasoning_effort) for it in items]
    generate = generate_hf if args.backend == "hf" else generate_openai

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed, by_type = {}, defaultdict(list)
    for seed in [int(s) for s in args.seeds.split(",")]:
        t0 = time.time()
        texts = generate(args, prompts, seed)
        rows = []
        for it, text in zip(items, texts):
            reply = final_text(text)
            pred = extract_answer(reply)
            ok = is_correct(pred, it)
            by_type[it.get("type", "all")].append(ok)
            rows.append({"id": it["id"], "type": it.get("type"), "gold": it["answer"], "pred": pred, "correct": ok,
                         "chars": len(text), "reply": reply[-400:]})
        per_seed[seed] = sum(r["correct"] for r in rows) / len(rows)
        (out_dir / f"predictions_seed{seed}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"seed {seed}: accuracy {per_seed[seed]:.4f} on {len(rows)} items in {time.time() - t0:.0f} s", flush=True)
    accs = list(per_seed.values())
    scores = {"model": args.model, "adapter": args.adapter, "data": args.data, "items": len(items),
              "reasoning_effort": args.reasoning_effort, "max_new_tokens": args.max_new_tokens,
              "temperature": args.temperature, "per_seed": per_seed, "mean": statistics.mean(accs),
              "stdev": statistics.stdev(accs) if len(accs) > 1 else 0.0,
              "by_type": {k: sum(v) / len(v) for k, v in sorted(by_type.items())}}
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
