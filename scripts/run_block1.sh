#!/usr/bin/env bash
# Block-1 mechanism experiments (block1_mechanism.py) on the GPU VM, in order of
# information per GPU-minute. Run from the project root:
#   bash scripts/run_block1.sh            # all four
#   bash scripts/run_block1.sh sublayer   # one mode: sublayer | scaling | alpha | massive
# Results merge into results/aihwkit/<name>/block1.json.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
BF16=../../checkpoints/Llama-3.2-1B
AWQ=../../checkpoints/Llama-3.2-1B-AWQ-W4A16
declare -A CKPT=([bf16]=$BF16 [awq_w4]=$AWQ
                 [rtn_w4]=../../checkpoints/Llama-3.2-1B-W4A16-RTN
                 [rtn_int8]=../../checkpoints/Llama-3.2-1B-W8A16-RTN)
PY=../../.venv/bin/python
MODES=("${@:-sublayer scaling alpha massive}")
cd scripts/eval_aihwkit
for mode in ${MODES[@]}; do
  case $mode in
    sublayer)
      for n in bf16 awq_w4 rtn_w4; do
        $PY block1_mechanism.py --model "${CKPT[$n]}" --name $n --mode sublayer 2>&1 | tee "../../logs/block1_sublayer_$n.log"
      done ;;
    scaling)
      $PY block1_mechanism.py --model $BF16 --name bf16 --mode scaling --awq $AWQ 2>&1 | tee ../../logs/block1_scaling_bf16.log ;;
    alpha)
      for g in down gateup qkv; do
        $PY block1_mechanism.py --model $BF16 --name bf16 --mode alpha --group $g --awq $AWQ 2>&1 | tee "../../logs/block1_alpha_${g}_bf16.log"
      done ;;
    massive)
      for n in bf16 awq_w4 rtn_w4 rtn_int8; do
        $PY block1_mechanism.py --model "${CKPT[$n]}" --name $n --mode massive --seeds 2 2>&1 | tee "../../logs/block1_massive_$n.log"
      done ;;
    *) echo "unknown mode $mode" >&2; exit 1 ;;
  esac
done
