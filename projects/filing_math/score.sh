#!/usr/bin/env bash
# Score Muse Glimmer 30B, or a LoRA adapter on it, on the frozen filing-math eval. Runs inside Halo's vLLM image:
#   docker run --rm --gpus all --ipc=host --entrypoint bash -v "$PWD":/workspace -w /workspace \
#     public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1 projects/filing_math/score.sh [--adapter REPO] [--effort low]
# Serves the model with vllm, renders each prompt with the reasoning-effort template, prints scores.json.
set -euo pipefail

MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
DATA_REPO=0sz/glimmer-filing-math
DATA_FILE=eval/hard_eval_v1.jsonl
ADAPTER=""
DATA=""
EFFORT=low
SEEDS=0,1,2
LIMIT=0
OUT=/tmp/filing-math-eval
while [ $# -gt 0 ]; do
  case "$1" in
    --adapter) ADAPTER=$2; shift 2 ;;
    --effort) EFFORT=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --limit) LIMIT=$2; shift 2 ;;
    --data_file) DATA_FILE=$2; shift 2 ;;
    --data) DATA=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT"
[ -n "$DATA" ] || DATA=$(python -c "from huggingface_hub import hf_hub_download as d; print(d('$DATA_REPO', '$DATA_FILE', repo_type='dataset'))")
SERVE=(vllm serve "$MODEL" --revision "$REVISION" --served-model-name "$MODEL" --port 8000
       --max-model-len 32768 --gpu-memory-utilization 0.92)
NAME=$MODEL
if [ -n "$ADAPTER" ]; then
  LOCAL=$(python -c "from huggingface_hub import snapshot_download as s; print(s('$ADAPTER'))")
  SERVE+=(--enable-lora --max-lora-rank 64 --lora-modules "tuned=$LOCAL")
  NAME=tuned
fi
"${SERVE[@]}" > "$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
healthy() { python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=5)" 2>/dev/null; }
for _ in $(seq 240); do
  if healthy; then break; fi
  if ! kill -0 $SERVER 2>/dev/null; then tail -50 "$OUT/vllm.log" >&2; exit 1; fi
  sleep 10
done
healthy || { echo "vllm not healthy after 40 min" >&2; exit 1; }

python projects/filing_math/eval.py --backend openai --model "$MODEL" --revision "$REVISION" --served_name "$NAME" \
  --data "$DATA" --limit "$LIMIT" --seeds "$SEEDS" --reasoning_effort "$EFFORT" --concurrency 64 --out "$OUT"
cat "$OUT/scores.json"
