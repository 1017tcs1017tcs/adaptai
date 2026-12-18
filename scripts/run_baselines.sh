#!/usr/bin/env bash
# Untuned references for the active variant, including HF-to-HF comparisons for QLoRA.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export PYTHONPATH=src HF_HUB_DISABLE_XET=1
TRAIN=${VENV_NF4:-.venv-train}/bin/python
EVAL=${VENV_EVAL:-.venv-eval}/bin/python
RESULTS=$("$TRAIN" -c 'from adaptai.config import results_root; print(results_root())')
MODELS=$("$TRAIN" -c 'from adaptai.config import models_root; print(models_root())')
BF16="$RESULTS/base_bf16/eval"
NF4="$RESULTS/base_nf4/eval"

SPLITS="val test" scripts/eval_all.sh base "$BF16" --baseline
for split in val test; do
  "$EVAL" -m adaptai.eval_gsm8k --model base --baseline --split "$split" --fewshot 4 \
    --out "$BF16/gsm8k_${split}_4shot"
  "$TRAIN" -m adaptai.eval_gsm8k --model base --baseline --split "$split" --engine hf \
    --out "$BF16/gsm8k_${split}_hf"
done

[[ -d "$MODELS/base_nf4/model" ]] || "$TRAIN" -m adaptai.export --nf4-base
if [[ ! -f "$RESULTS/base_nf4/export_check.json" ]] && ! "$TRAIN" -m adaptai.export --nf4-base --check; then
  [[ -f "$RESULTS/base_nf4/export_check.json" ]] || { echo "NF4 export check crashed." >&2; exit 1; }
fi
SPLITS="val test" scripts/eval_all.sh base "$NF4" --nf4 --baseline
for split in val test; do
  "$TRAIN" -m adaptai.eval_gsm8k --model base --nf4 --baseline --engine hf --split "$split" --fewshot 4 \
    --out "$NF4/gsm8k_${split}_4shot"
done
