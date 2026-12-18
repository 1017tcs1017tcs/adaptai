#!/usr/bin/env bash
# Filtered GSM8K validation search. Safe to invoke again on the same disk after preemption.
set -euo pipefail
cd "$(dirname "$0")/.."
export ADAPTAI_VARIANT=gsm8k_filtered PYTHONPATH=src HF_HUB_DISABLE_XET=1
export SAVE_STEPS=327
py=.venv-train/bin/python
out=results/variants/gsm8k_filtered
mkdir -p logs
exec 9>logs/filtered_full_search.lock
flock -n 9 || { echo "Filtered full search is already running."; exit 0; }
"$py" scripts/audit_filtered_gsm8k.py
"$py" scripts/verify_full_validation.py
probe() {
  local file="$out/memory_micro$1.json"
  if [[ -f "$file" ]]; then
    "$py" -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit({"passed":0,"out_of_memory":42}[r["status"]])' "$file"
  else
    "$py" scripts/check_full_memory.py "$1"
  fi
}
if probe 8; then
  export FULL_MEMORY_FALLBACK=0
else
  status=$?
  [[ "$status" == 42 ]] || exit "$status"
  probe 4
  export FULL_MEMORY_FALLBACK=1
fi
rates=$("$py" -c 'from adaptai.config import load_yaml; from adaptai.train import format_lr; print(" ".join(map(format_lr, load_yaml("lr_grids.yaml")["full"])))')
for lr in $rates; do
  bash scripts/run_search.sh full "$lr"
  "$py" scripts/verify_full_validation.py "full_lr${lr}_s0"
  gcloud storage rsync --recursive "$out" "gs://adaptai-coms4995/$out" --quiet
done
echo "All four validation trials verified."
