#!/usr/bin/env bash
# Sync between the local repo (source of truth) and the GCP VM.
#   bash scripts/sync_vm.sh push   # code/configs -> VM
#   bash scripts/sync_vm.sh pull   # VM results/ -> local
# Requires the "sllm-l4" Host entry in ~/.ssh/config (IAP tunnel).
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE=sllm-l4:finalProject/

case "${1:-}" in
  push)
    rsync -az --info=stats1 \
      --exclude '.git/' --exclude '.venv*/' --exclude 'checkpoints/' --exclude 'results/' \
      --exclude '__pycache__/' --exclude '.logits_*' --exclude '*.docx' --exclude '*.pdf' \
      ./ "$REMOTE"
    ;;
  pull)
    rsync -az --info=stats1 --exclude '.gitkeep' "${REMOTE}results/" results/
    ;;
  *)
    echo "usage: $0 push|pull" >&2
    exit 1
    ;;
esac
