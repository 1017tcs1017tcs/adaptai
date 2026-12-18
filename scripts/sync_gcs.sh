#!/usr/bin/env bash
# S0.5: keep results/ and models/ (weights + checkpoints) in GCS so a preempted spot VM loses at most 5 minutes.
#   scripts/sync_gcs.sh push   # upload once
#   scripts/sync_gcs.sh pull   # download once (new VM: train.py then resumes from the latest checkpoint)
#   scripts/sync_gcs.sh loop   # upload every 5 minutes (started by setup_vm.sh)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
BUCKET=${BUCKET:-gs://adaptai-coms4995}
mkdir -p results models
push() { for d in results models; do gcloud storage rsync --recursive "$d" "$BUCKET/$d" --quiet; done; }
pull() { for d in results models; do gcloud storage rsync --recursive "$BUCKET/$d" "$d" --quiet || true; done; }
case "${1:-push}" in
  push) push ;;
  pull) pull ;;
  loop) while true; do push || echo "sync failed at $(date)"; sleep 300; done ;;
  *) echo "usage: sync_gcs.sh push|pull|loop" >&2; exit 2 ;;
esac
