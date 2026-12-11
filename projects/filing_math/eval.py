"""Score a model on filing-arithmetic items: one JSONL file in, accuracy per seed and per question type out.

    python projects/filing_math/eval.py --model meta-models/Muse-Glimmer-30B --data <items.jsonl> --seeds 0,1,2
    python projects/filing_math/eval.py ... --adapter <hub repo or path of a LoRA adapter>

The hf backend needs only what the Halo image ships (transformers, PEFT). The openai backend sends the same rendered
prompt to an OpenAI-compatible /v1/completions server, such as vLLM, for faster development runs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForImageTextToText, AutoTokenizer

from grading import ABSTAIN, extract_answer, is_correct, user_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
MAX_NEW_TOKENS = {"low": 2048, "medium": 8192, "high": 8192}
TEMPLATE = REPO_ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
_FINAL = re.compile(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|<\|end\|>|$)", re.S)


def load_items(path: str, limit: int) -> list[dict]:
    """Items from a local JSONL file, or from a public dataset file named hf://<owner>/<dataset>/<path in repo>."""
    if path.startswith("hf://"):
        owner, name, file = path[5:].split("/", 2)
        path = hf_hub_download(f"{owner}/{name}", file, repo_type="dataset")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def render(tokenizer, item: dict, effort: str, system: str | None = None) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_prompt(item)}]
    return tokenizer.apply_chat_template(
        messages, chat_template=TEMPLATE.read_text(encoding="utf-8"), add_generation_prompt=True, tokenize=False,
        reasoning_effort=effort,
    )


def final_text(generated: str) -> str:
    """The model's last message to the user; the whole text when it wrote no recipient header."""
    hits = _FINAL.findall(generated)
    return hits[-1].strip() if hits else generated.strip()


def _batches(lengths: list[int], max_new: int, batch_size: int, max_batch_tokens: int) -> list[list[int]]:
    """Indices grouped by prompt length so that no batch holds more than max_batch_tokens prompt-plus-new tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) == batch_size or (len(cur) + 1) * (lengths[i] + max_new) > max_batch_tokens):
            batches.append(cur)
            cur = []
        cur.append(i)
    return batches + ([cur] if cur else [])


def generate_hf(args, prompts: list[str], seed: int) -> list[dict]:
    """One dict per prompt: decoded text up to the end-of-turn token, generated token count, and whether the cap hit."""
    tokenizer = args.tokenizer
    model = args.hf_model
    eot = tokenizer.convert_tokens_to_ids("<|eot|>")
    lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    out: list[dict] = [{}] * len(prompts)
    torch.manual_seed(seed)
    for idx in _batches(lengths, args.max_new_tokens, args.batch_size, args.max_batch_tokens):
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0,
                temperature=args.temperature or None, top_p=args.top_p if args.temperature > 0 else None,
                eos_token_id=eot, pad_token_id=tokenizer.pad_token_id,
            )
        for i, row in zip(idx, gen[:, enc["input_ids"].shape[1]:].tolist()):
            n = row.index(eot) + 1 if eot in row else len(row)
            out[i] = {"text": tokenizer.decode(row[:n], skip_special_tokens=False), "tokens": n,
                      "hit_cap": eot not in row, "prompt_tokens": lengths[i]}
    return out


def generate_openai(args, prompts: list[str], seed: int) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415 - only the development backend needs it
    import urllib.request  # noqa: PLC0415

    def one(prompt: str) -> dict:
        ids = args.tokenizer(prompt, add_special_tokens=False)["input_ids"]  # the same tokens the hf backend feeds
        body = {"model": args.served_name or args.model, "prompt": ids, "max_tokens": args.max_new_tokens,
                "temperature": args.temperature, "top_p": args.top_p, "seed": seed,
                "skip_special_tokens": False, "stop": ["<|eot|>"]}
        headers = {"Content-Type": "application/json"}
        if args.api_key_env:
            headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"
        req = urllib.request.Request(args.base_url.rstrip("/") + "/completions", data=json.dumps(body).encode(),
                                     headers=headers)
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            resp = json.loads(r.read())
        choice, usage = resp["choices"][0], resp.get("usage", {})
        return {"text": choice["text"], "tokens": usage.get("completion_tokens"),
                "hit_cap": choice.get("finish_reason") == "length", "prompt_tokens": usage.get("prompt_tokens"),
                "seconds": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(args.concurrency) as pool:
        return list(pool.map(one, prompts))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--adapter", default=None, help="LoRA adapter to score instead of the base model")
    p.add_argument("--data", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--reasoning_effort", default="low", choices=["low", "medium", "high"])
    p.add_argument("--max_new_tokens", type=int, default=None, help=f"default per effort: {MAX_NEW_TOKENS}")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_batch_tokens", type=int, default=200_000, help="prompt plus new tokens held per batch")
    p.add_argument("--backend", default="hf", choices=["hf", "openai"])
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--served_name", default=None)
    p.add_argument("--api_key_env", default=None, help="environment variable holding a bearer key for a hosted endpoint")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--system_prompt", default=None, help="optional system turn, for a prompted baseline")
    p.add_argument("--save_text", action="store_true", help="keep each full generation, reasoning included, in predictions")
    p.add_argument("--out", required=True, help="directory for scores.json and predictions")
    args = p.parse_args()
    args.max_new_tokens = args.max_new_tokens or MAX_NEW_TOKENS[args.reasoning_effort]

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
    prompts = [render(args.tokenizer, it, args.reasoning_effort, args.system_prompt) for it in items]
    generate = generate_hf if args.backend == "hf" else generate_openai

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed, by_type, gen_tokens, capped, abstain = {}, defaultdict(list), [], [], defaultdict(int)
    for seed in [int(s) for s in args.seeds.split(",")]:
        t0 = time.time()
        gens = generate(args, prompts, seed)
        rows = []
        for it, g in zip(items, gens):
            reply = final_text(g["text"])
            truncated = bool(g["hit_cap"]) or not _FINAL.search(g["text"])
            pred = extract_answer(reply, it)
            ok = is_correct(pred, it)
            by_type[it.get("type", "all")].append(ok)
            gen_tokens.append(g["tokens"] or 0)
            capped.append(truncated)
            unanswerable = it.get("answerable") is False
            abstain["unanswerable"] += unanswerable
            abstain["abstained"] += pred == ABSTAIN
            abstain["abstained_correctly"] += unanswerable and pred == ABSTAIN
            rows.append({"id": it["id"], "type": it.get("type"), "gold": it.get("answer"), "pred": pred, "correct": ok,
                         "gen_tokens": g["tokens"], "prompt_tokens": g["prompt_tokens"], "truncated": truncated,
                         "seconds": g.get("seconds"), "reply": reply[-400:], **({"text": g["text"]} if args.save_text else {})})
        per_seed[seed] = sum(r["correct"] for r in rows) / len(rows)
        (out_dir / f"predictions_seed{seed}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"seed {seed}: accuracy {per_seed[seed]:.4f} on {len(rows)} items in {time.time() - t0:.0f} s, "
              f"truncated {sum(r['truncated'] for r in rows)}", flush=True)
    accs = list(per_seed.values())
    scores = {"model": args.model, "revision": args.revision, "adapter": args.adapter, "backend": args.backend,
              "served_name": args.served_name, "data": args.data,
              "items": len(items), "reasoning_effort": args.reasoning_effort, "max_new_tokens": args.max_new_tokens,
              "temperature": args.temperature, "system_prompt": args.system_prompt, "per_seed": per_seed, "mean": statistics.mean(accs),
              "stdev": statistics.stdev(accs) if len(accs) > 1 else 0.0,
              "by_type": {k: sum(v) / len(v) for k, v in sorted(by_type.items())},
              "mean_gen_tokens": statistics.mean(gen_tokens), "truncation_rate": sum(capped) / len(capped),
              "abstain_recall": abstain["abstained_correctly"] / abstain["unanswerable"] if abstain["unanswerable"] else None,
              "abstain_precision": abstain["abstained_correctly"] / abstain["abstained"] if abstain["abstained"] else None}
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
