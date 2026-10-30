#!/usr/bin/env bash
# Track A accuracy for one checkpoint: WikiText-2 perplexity + ARC-Easy, via
# lm-evaluation-harness on the vLLM backend.
#   bash scripts/eval_gpu/eval_accuracy.sh <checkpoint dir or HF id> <name>
set -euo pipefail
MODEL=$1
NAME=$2
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/results/gpu/$NAME"
mkdir -p "$OUT"

"$ROOT/.venv-gpu/bin/lm_eval" \
  --model vllm \
  --model_args "pretrained=$MODEL,dtype=auto,gpu_memory_utilization=0.8,max_model_len=2048,seed=0" \
  --tasks wikitext,arc_easy \
  --batch_size auto \
  --seed 0 \
  --output_path "$OUT/lm_eval"
