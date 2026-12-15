#!/usr/bin/env bash
# Track B on the GPU VM: WikiText-2 perplexity under every analog config for
# each checkpoint. Run from the project root.
#   bash scripts/run_track_b.sh               # all checkpoints
#   bash scripts/run_track_b.sh awq_w4        # one
#   CONFIGS="pcm_prog pcm_drift_1d pcm_drift_1y pcm_io" bash scripts/run_track_b.sh   # ablations
#   SEEDS=2 CONFIGS="cd_adc7_w0.2" bash scripts/run_track_b.sh   # charge-domain sweep point
#   STATS=1 bash scripts/run_track_b.sh       # conductance stats only (no perplexity)
#   OUTERR=1 bash scripts/run_track_b.sh      # activation-weighted PCM error per layer
#   DEPTH=depth bash scripts/run_track_b.sh   # hidden-state divergence per block (PCM 1 day)
#   DEPTH=blocks bash scripts/run_track_b.sh  # one analog block at a time (PCM 1 day)
# Results merge into results/aihwkit/<name>/analog.json (existing configs are kept).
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
  if [[ -n "${DEPTH:-}" ]]; then
    echo "== depth analysis $name $DEPTH"
    ../../.venv/bin/python depth_analysis.py --model "../../${CKPT[$name]}" --name "$name" --mode "$DEPTH" \
      ${SEEDS:+--seeds $SEEDS} \
      2>&1 | tee "../../logs/depth_${DEPTH}_$name.log"
    continue
  fi
  if [[ -n "${OUTERR:-}" ]]; then
    echo "== output error $name"
    ../../.venv/bin/python output_error.py --model "../../${CKPT[$name]}" --name "$name" \
      2>&1 | tee "../../logs/output_error_$name.log"
    continue
  fi
  if [[ -n "${STATS:-}" ]]; then
    echo "== conductance stats $name"
    ../../.venv/bin/python conductance_stats.py --model "../../${CKPT[$name]}" --name "$name" \
      2>&1 | tee "../../logs/conductance_$name.log"
    continue
  fi
  echo "== track b $name ${CONFIGS:-}"
  tag=${CONFIGS:+_ablation}
  ../../.venv/bin/python eval_analog.py --model "../../${CKPT[$name]}" --name "$name" \
    ${CONFIGS:+--configs $CONFIGS} ${SEEDS:+--seeds $SEEDS} 2>&1 | tee "../../logs/track_b_$name$tag.log"
done
