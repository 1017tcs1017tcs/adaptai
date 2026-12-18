#!/usr/bin/env bash
# Install the GCS sync loop (S0.5) and the idle watchdog (S0.6) as systemd services so both restart
# automatically when the VM is stopped and started again. Safe to re-run.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
unit() {  # name, description, command, extra [Service] line
  sudo tee "/etc/systemd/system/$1.service" >/dev/null <<UNIT
[Unit]
Description=$2
After=network-online.target
[Service]
User=$USER
WorkingDirectory=$ROOT
$4
ExecStart=$3
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
}
unit adaptai-sync "AdaptAI: sync results/ and models/ to GCS every 5 minutes" "$ROOT/scripts/sync_gcs.sh loop" ""
unit adaptai-idle-watchdog "AdaptAI: stop the VM when the GPU is idle" "$ROOT/scripts/idle_watchdog.sh" "Environment=IDLE_MINUTES=${IDLE_MINUTES:-20}"
sudo systemctl daemon-reload
sudo systemctl enable --now adaptai-sync adaptai-idle-watchdog
systemctl is-active adaptai-sync adaptai-idle-watchdog
