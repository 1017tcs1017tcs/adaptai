#!/usr/bin/env bash
# S7.1: pass the micro-batch that passed the full FT memory check.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_DISABLE_XET=1
export ADAPTAI_VARIANT=${ADAPTAI_VARIANT:-smollm2_1p7b}
case "$*" in
  8) set -- ;;
  4) set -- --full-memory-fallback ;;
  *) echo "usage: $0 8|4 (measured full FT micro-batch)" >&2; exit 2 ;;
esac
for method in full lora qlora; do
  "${VENV_TRAIN:-.venv-train}/bin/python" -m adaptai.bench_train --method "$method" "$@"
done
