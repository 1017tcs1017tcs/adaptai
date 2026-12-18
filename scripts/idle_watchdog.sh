#!/usr/bin/env bash
# S0.6: stop (not delete) this VM once the GPU has been idle for IDLE_MINUTES consecutive minutes
# (default 20) AND no train / eval / benchmark process is running. Before stopping it pushes results and
# models to GCS and writes a shutdown record (for costs.csv) to gs://<bucket>/shutdowns/.
# Installed as the systemd service `adaptai-idle-watchdog` by setup_vm.sh, so it survives VM restarts.
# The --max-run-duration=8h flag on the VM stays as a backstop.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUCKET=${BUCKET:-gs://adaptai-coms4995}
IDLE_MINUTES=${IDLE_MINUTES:-20}
BUSY_PATTERN='adaptai\.(train|export|eval_[a-z0-9]+|bench_[a-z]+)'
idle=0
while true; do
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${util:-0}" -lt 5 ] && ! pgrep -f "$BUSY_PATTERN" >/dev/null; then
    idle=$((idle + 1))
  else
    idle=0
  fi
  if [ "$idle" -ge "$IDLE_MINUTES" ]; then
    echo "$(date -Is): GPU idle ${IDLE_MINUTES} min, no jobs running; syncing and stopping."
    "$ROOT/scripts/sync_gcs.sh" push || true
    record="host=$(hostname) stopped=$(date -Is) uptime_s=$(cut -d. -f1 /proc/uptime) reason=idle_${IDLE_MINUTES}min"
    echo "$record" | gcloud storage cp - "$BUCKET/shutdowns/$(hostname)-$(date +%Y%m%dT%H%M%S).txt" || true
    sudo shutdown -h now
    exit 0
  fi
  sleep 60
done
