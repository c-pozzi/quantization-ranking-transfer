#!/usr/bin/env bash
# Sync between the local repo (source of truth) and the GCP VM.
#   bash scripts/sync_vm.sh push   # code/configs -> VM (+ CODE_VERSION for provenance)
#   bash scripts/sync_vm.sh pull   # VM results/ and logs/ -> local; logs gzipped into results/logs/
# Requires the "sllm-l4" (or $VM) Host entry in ~/.ssh/config (IAP tunnel).
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE=${VM:-sllm-l4}:finalProject/   # VM=sllm-l4-b for the copy in another zone

case "${1:-}" in
  push)
    # The VM copy has no .git; scripts/provenance.py reads this instead.
    dirty=$(git status --porcelain -- scripts | grep -q . && echo " dirty" || true)
    echo "$(git rev-parse HEAD)$dirty" > CODE_VERSION
    rsync -az --info=stats1 \
      --exclude '.git/' --exclude '.venv*/' --exclude 'checkpoints/' --exclude 'results/' \
      --exclude 'logs/' --exclude '__pycache__/' --exclude '.logits_*' --exclude '*.docx' --exclude '*.pdf' \
      ./ "$REMOTE"
    ;;
  pull)
    rsync -az --info=stats1 --exclude '.gitkeep' "${REMOTE}results/" results/
    rsync -az --info=stats1 "${REMOTE}logs/" logs/
    # Compressed copies are committed (logs/ itself is gitignored).
    mkdir -p results/logs
    for f in logs/*.log; do
      gz="results/logs/$(basename "$f").gz"
      [[ -f "$gz" && "$gz" -nt "$f" ]] || gzip -9 -n -c "$f" > "$gz"
    done
    ;;
  *)
    echo "usage: $0 push|pull" >&2
    exit 1
    ;;
esac
