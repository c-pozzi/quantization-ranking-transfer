#!/usr/bin/env bash
# Track A end to end on the GPU VM: quantize, then accuracy + systems for
# BF16 (reference) and each format. Run from the project root.
#   bash scripts/run_track_a.sh            # everything
#   bash scripts/run_track_a.sh awq_w4     # one format (quantizes if missing)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-gpu/bin/python
QPY=.venv-quant/bin/python
# torch inductor shells out to ninja; it must be on PATH
export PATH="$PWD/.venv-gpu/bin:$PATH"
mkdir -p logs
# Local copy of the HF snapshot (gated model; no token on the VM)
BASE=checkpoints/Llama-3.2-1B

declare -A CKPT=(
  [bf16]=$BASE
  [rtn_int8]=checkpoints/Llama-3.2-1B-W8A16-RTN
  [awq_w4]=checkpoints/Llama-3.2-1B-AWQ-W4A16
  [fp8_block]=checkpoints/Llama-3.2-1B-FP8-BLOCK
  [rtn_w4]=checkpoints/Llama-3.2-1B-W4A16-RTN
)
declare -A QSCRIPT=(
  [rtn_int8]=scripts/quantize/quantize_rtn_int8.py
  [awq_w4]=scripts/quantize/quantize_awq_w4.py
  [fp8_block]=scripts/quantize/quantize_fp8_block.py
  [rtn_w4]=scripts/quantize/quantize_rtn_w4.py
)

NAMES=("${@:-bf16 rtn_int8 awq_w4 fp8_block}")
# SYSTEMS_REPEATS=N: only the systems benchmark, N fresh launches per format,
# 5 throughput runs each (results/gpu/<name>/systems_r<k>.json)
if [[ -n "${SYSTEMS_REPEATS:-}" ]]; then
  for k in $(seq 1 "$SYSTEMS_REPEATS"); do
    for name in ${NAMES[@]}; do
      echo "== systems $name launch $k"
      $PY scripts/eval_gpu/bench_systems.py --model "${CKPT[$name]}" --name "$name" --runs 5 --tag "r$k" \
        2>&1 | tee "logs/systems_${name}_r$k.log"
    done
  done
  exit 0
fi
for name in ${NAMES[@]}; do
  ckpt=${CKPT[$name]}
  if [[ -n "${QSCRIPT[$name]:-}" && ! -f "$ckpt/config.json" ]]; then
    echo "== quantize $name"
    $QPY "${QSCRIPT[$name]}" --model_id "$BASE" --output_dir "$ckpt" 2>&1 | tee "logs/quantize_$name.log"
  fi
  echo "== systems $name"
  $PY scripts/eval_gpu/bench_systems.py --model "$ckpt" --name "$name" 2>&1 | tee "logs/systems_$name.log"
  echo "== accuracy $name"
  bash scripts/eval_gpu/eval_accuracy.sh "$ckpt" "$name" 2>&1 | tee "logs/accuracy_$name.log"
done
