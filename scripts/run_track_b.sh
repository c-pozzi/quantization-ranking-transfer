#!/usr/bin/env bash
# Track B on the GPU VM: WikiText-2 perplexity under every analog config for
# each checkpoint. Run from the project root.
#   bash scripts/run_track_b.sh               # all checkpoints
#   bash scripts/run_track_b.sh awq_w4        # one
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

declare -A CKPT=(
  [bf16]=checkpoints/Llama-3.2-1B
  [rtn_int8]=checkpoints/Llama-3.2-1B-W8A16-RTN
  [awq_w4]=checkpoints/Llama-3.2-1B-AWQ-W4A16
  [fp8_block]=checkpoints/Llama-3.2-1B-FP8-BLOCK
  [rtn_w4]=checkpoints/Llama-3.2-1B-W4A16-RTN
)

NAMES=("${@:-bf16 rtn_int8 awq_w4 fp8_block rtn_w4}")
cd scripts/eval_aihwkit
for name in ${NAMES[@]}; do
  echo "== track b $name"
  ../../.venv/bin/python eval_analog.py --model "../../${CKPT[$name]}" --name "$name" \
    2>&1 | tee "../../logs/track_b_$name.log"
done
