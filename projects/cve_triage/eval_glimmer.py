"""Score Muse Glimmer 30B (or a LoRA served as 'tuned') on the CVSS task through a running vLLM server.

    python projects/cve_triage/eval_glimmer.py --backend hf --items hf://0sz/<dataset>/eval2000.jsonl --out out/ [--adapter REPO]
    python projects/cve_triage/eval_glimmer.py --backend vllm --items eval.jsonl --out out/ [--served_name tuned]

--mode none answers at once: the prompt opens the reply to the user, so no reasoning tokens are spent, decoding is
greedy, and each metric's probabilities are read from the top logprobs at its value token. --mode high lets the model
reason at high effort first.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForImageTextToText, AutoTokenizer

from cvss import COMPONENTS, SYSTEM, VALUES, parse, score, user_prompt

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
_FINAL = re.compile(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|<\|end\|>|$)", re.S)
DIRECT = " to=user<|message|>"


def load_items(path: str) -> list[dict]:
    """A local JSONL file, or a public dataset file named hf://<owner>/<dataset>/<path in repo>."""
    if path.startswith("hf://"):
        owner, name, file = path[5:].split("/", 2)
        path = hf_hub_download(f"{owner}/{name}", file, repo_type="dataset")
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def render(tok, item: dict, mode: str) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(item)}]
    text = tok.apply_chat_template(messages, chat_template=TEMPLATE.read_text(encoding="utf-8"), add_generation_prompt=True,
                                   tokenize=False, reasoning_effort="low" if mode == "none" else "high")
    return text + DIRECT if mode == "none" else text


def component_probs(text: str, lp: dict) -> dict:
    """For each metric, the model's probability over its legal values at the token that wrote the value."""
    out = {}
    offsets, tops = lp.get("text_offset") or [], lp.get("top_logprobs") or []
    for comp in COMPONENTS:
        m = re.search(rf"(?<![A-Z]){comp}:([A-Z])", text)
        if not m or not offsets:
            continue
        pos = m.start(1)
        k = max(i for i, o in enumerate(offsets) if o <= pos)
        mass = {}
        for t, l in (tops[k] or {}).items():
            v = t.replace(":", "").replace("/", "").strip()
            if v in VALUES[comp]:
                mass[v] = mass.get(v, 0.0) + math.exp(l)
        z = sum(mass.values())
        if z > 0:
            out[comp] = {v: round(mass.get(v, 0.0) / z, 5) for v in VALUES[comp]}
    return out


def complete(base_url: str, served: str, prompt: str, mode: str, seed: int) -> dict:
    body = {"model": served, "prompt": prompt, "max_tokens": 64 if mode == "none" else 8192, "seed": seed,
            "temperature": 0.0 if mode == "none" else 0.6, "top_p": 1.0 if mode == "none" else 0.95,
            "skip_special_tokens": False, "stop": ["<|eot|>"], **({"logprobs": 20} if mode == "none" else {})}
    req = urllib.request.Request(f"{base_url}/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        c = json.loads(r.read())["choices"][0]
    return {"text": c["text"], "logprobs": c.get("logprobs") or {}, "finish": c.get("finish_reason")}


def generate_hf(model, tok, prompts: list[str], mode: str, seed: int, batch_size: int) -> list[dict]:
    """The same contract as complete(): text, vLLM-style logprobs (tokens, text_offset, top_logprobs) and finish."""
    eot = tok.convert_tokens_to_ids("<|eot|>")
    torch.manual_seed(seed)
    out: list[dict] = [{}] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=64 if mode == "none" else 8192, do_sample=mode != "none",
                                 temperature=None if mode == "none" else 0.6, top_p=None if mode == "none" else 0.95,
                                 eos_token_id=eot, pad_token_id=tok.pad_token_id, output_scores=mode == "none",
                                 return_dict_in_generate=True)
        new = gen.sequences[:, enc["input_ids"].shape[1]:]
        for b, i in enumerate(idx):
            row = new[b].tolist()
            n = row.index(eot) if eot in row else len(row)
            lp = {}
            if mode == "none":
                tokens, offsets, tops, text = [], [], [], ""
                for t in range(n):
                    logp = torch.log_softmax(gen.scores[t][b].float(), dim=-1)
                    vals, ids = logp.topk(20)
                    offsets.append(len(text)); piece = tok.decode([row[t]]); tokens.append(piece); text += piece
                    tops.append({tok.decode([int(j)]): float(v) for v, j in zip(vals, ids)})
                lp = {"tokens": tokens, "text_offset": offsets, "top_logprobs": tops}
            out[i] = {"text": tok.decode(row[:n], skip_special_tokens=False), "logprobs": lp,
                      "finish": "stop" if eot in row else "length"}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--mode", choices=["none", "high"], default="none")
    p.add_argument("--seeds", default="0")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    p.add_argument("--adapter", default=None, help="LoRA adapter (HF repo or path) for the hf backend")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--served_name", default=MODEL)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    items = load_items(args.items)
    items = items[:args.limit] if args.limit else items
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts = [render(tok, it, args.mode) for it in items]
    model = None
    if args.backend == "hf":
        model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda")
        if args.adapter:
            from peft import PeftModel  # noqa: PLC0415 - only an adapter run needs PEFT
            model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        model.eval()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    summary = {"model": MODEL, "adapter": args.adapter, "backend": args.backend, "served_name": args.served_name,
               "mode": args.mode, "items": len(items), "per_seed": {}}
    for seed in [int(s) for s in args.seeds.split(",")]:
        t0 = time.time()
        if args.backend == "hf":
            gens = generate_hf(model, tok, prompts, args.mode, seed, args.batch_size)
        else:
            with ThreadPoolExecutor(args.concurrency) as pool:
                gens = list(pool.map(lambda pr: complete(args.base_url, args.served_name, pr, args.mode, seed), prompts))
        rows, comp, exact, toks = [], [0] * 8, 0, 0
        for it, g in zip(items, gens):
            answer = g["text"] if args.mode == "none" else (_FINAL.findall(g["text"]) or [""])[-1]
            pred = parse(answer)
            s = score(pred, it)
            comp = [a + b for a, b in zip(comp, s["components"])]; exact += s["exact"]
            ntok = len(g["logprobs"].get("tokens") or []) if args.mode == "none" else None
            rows.append({"id": it["id"], "pred": pred, **s, "finish": g["finish"], "reply": answer[-200:],
                         **({"probs": component_probs(g["text"], g["logprobs"]), "gen_tokens": ntok} if args.mode == "none" else
                            {"gen_chars": len(g["text"])})})
        (out / f"predictions_seed{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        per = [c / len(items) for c in comp]
        summary["per_seed"][seed] = {"mean_component": round(sum(per) / 8, 4), "exact": round(exact / len(items), 4),
                                     "per_component": dict(zip(COMPONENTS, [round(x, 3) for x in per])),
                                     "unparsed": sum(r["pred"] is None for r in rows), "seconds": round(time.time() - t0)}
        print(f"seed {seed}: {json.dumps(summary['per_seed'][seed])}", flush=True)
    (out / "scores.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
