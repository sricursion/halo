# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, baseten, nebius, openrouter, lovable
- Team lead: @sricursion
- Branch of the public fork that holds the final code: work

## Links

- Writeup: https://cve-backlog-scored.lovable.app/writeup
- Demo (backlog app): https://cve-backlog-scored.lovable.app
- Model: https://huggingface.co/0sz/muse-glimmer-30b-cvss-decision-lora
- Data and eval set: https://huggingface.co/datasets/0sz/cvss-decision-nvd
- X post: https://x.com/yes_zed_x/status/2132313846480244903

## What changed and why

Muse Glimmer 30B, LoRA-tuned with Halo's SFT on one B200, becomes a fast CVSS decision model: given a CVE description it writes the CVSS v3.1 base vector at once, with no reasoning text, and its token probabilities give a confidence for each of the eight metrics. NIST's analysts score CVEs by conventions the description does not state, and since April 2026 they score only prioritised ones; frontier models know the CVSS spec but not those conventions. The model learns them from NIST's own vectors on the newest 32,000 NIST-scored CVEs (August 2024 to December 2026, leaving out the eval set, a 1,000-CVE holdout and their near-duplicates), and is scored only on CVEs published after the base model's knowledge cutoff. This adapter is run 8: it replaced the first submission (run 6r, trained on CVEs up to September 2025) under a pre-registered amendment, after scoring higher on the holdout (0.891 vs 0.886) and passing the same general-ability checks. Replay of the base model's own reasoned answers keeps its general reasoning intact. The code is in `projects/cve_triage/` and the recipe in `examples/sft/muse_glimmer/muse-glimmer-30b-cvss-decision-lora.yaml`.

## Result

Mean accuracy over the eight CVSS v3.1 base metrics, answering with no reasoning, on 2,000 NVD-scored CVEs published
after the base model's knowledge cutoff (near-duplicates of training removed): 0.8397 for Muse Glimmer 30B, 0.902 with
the adapter. One H200, the transformers eval path on Halo's training image, greedy decoding, seeds 0, 1 and 2 (identical,
so three repeats agree).

- Exact-vector accuracy: 0.328 to 0.5625.
- Run 8 also trained on other 2026 CVEs, so the eval set shares months with its training data (near-duplicates at cosine 0.8 removed).
- Per-metric accuracy on the 1,344 eval items least similar to the adapter's training descriptions: 0.8357 to 0.8976.
- General check (GSM8K + MMLU-Pro) at high effort: 0.887 to 0.886.
- Pre-registered gate 3 (beat the word-gram baseline on log loss) failed on raw probabilities: 0.398 vs 0.366.

## How to reproduce

```bash
python projects/cve_triage/eval_glimmer.py --backend hf --mode none --items hf://0sz/cvss-decision-nvd/eval/eval2000.jsonl --adapter 0sz/muse-glimmer-30b-cvss-decision-lora --limit 200 --out /tmp/cvss-eval
```

One GPU; measured on an H200 from a clean checkout: about 2 minutes for its 200 items, with the weights already downloaded. Training uses the recipe in `finetune.recipe` on one B200.

To score CVEs NIST adds vectors for later, build them from two releases of the fkie-cad NVD feed and pass the file to the same command with `--items fresh.jsonl`:

```bash
python projects/cve_triage/fresh.py --old <older CVE-2026.json.xz> --new <newer CVE-2026.json.xz> --train hf://0sz/cvss-decision-nvd/splits/train.jsonl --out fresh.jsonl
```

## What it builds on

Data only: NVD CVE records and NIST vectors from fkie-cad/nvd-json-data-feeds (releases v2026.12.11-010015 for training and eval, v2026.12.12-010015 and v2026.12.13-010015 for the later checks and the backlog); GSM8K, ARC and UltraChat 200k prompts for replay; GSM8K and MMLU-Pro for the general check.

## Limits

Labels are one NIST analyst's record per CVE, and the model reads only the description. Its raw probabilities are overconfident on some metrics (gate 3 above). It supports analyst triage; it does not replace NVD analysis.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sricursion, 2026-12-11
