#!/usr/bin/env bash
# S5.1-S5.2: learning-rate search for one method at the search seed, scored on GSM8K val only.
#   scripts/run_search.sh full|lora|qlora            # the grid in configs/lr_grids.yaml
#   scripts/run_search.sh lora 1e-3                  # one extra (edge-extension) point
# Re-running skips finished steps and resumes interrupted training from its checkpoint.
# Honours ADAPTAI_VARIANT. SAVE_STEPS sets the checkpoint interval (default 100).
#
# QLoRA (plan §6, §8 Dec 6): the S3.5 export check still runs and is recorded in export_check.json, but a failed
# check no longer stops the search. Every QLoRA run is evaluated as trained (NF4 base + unmerged adapter, HF
# generate; scripts/eval_all.sh --nf4), and the result goes to the usual eval/gsm8k_val for select_lr.
set -euo pipefail
METHOD=${1:?usage: run_search.sh full|lora|qlora [lr ...]}; shift
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export PYTHONPATH=src HF_HUB_DISABLE_XET=1
TRAIN=.venv-train/bin/python
RESULTS=$($TRAIN -c "from adaptai.config import results_root; print(results_root())")
MODELS=$($TRAIN -c "from adaptai.config import models_root; print(models_root())")
SEED=$($TRAIN -c "from adaptai.config import load_base_config; print(load_base_config()['training']['search_seed'])")
LRS=${*:-$($TRAIN -c "from adaptai.config import load_yaml; print(' '.join(str(x) for x in load_yaml('lr_grids.yaml')['$METHOD']))")}
train_args=(--save-steps "${SAVE_STEPS:-100}")
if [[ "$METHOD" == full && "${FULL_MEMORY_FALLBACK:-0}" == 1 ]]; then
  train_args+=(--full-memory-fallback)
fi
# A QLoRA eval found on disk must be the as-trained form; never mistake an older merged-model eval for it.
qlora_eval_done() {
  [ -f "$1" ] || return 1
  grep -q '"model_form": "nf4+adapter (unmerged)"' "$1" && return 0
  echo "$1 is not an as-trained QLoRA evaluation (plan §6); move it aside and re-run." >&2; exit 1
}
for LR in $LRS; do
  RUN=$($TRAIN -c "from adaptai.train import make_run_id; print(make_run_id('$METHOD', float('$LR'), $SEED, None, None, 16))")
  echo "=== $RUN"
  [ -f "$RESULTS/$RUN/train_log.json" ] || $TRAIN -m adaptai.train --method "$METHOD" --lr "$LR" --seed "$SEED" "${train_args[@]}"
  if [ "$METHOD" != full ]; then
    [ -d "$MODELS/$RUN/model" ] || $TRAIN -m adaptai.export --run "$RUN"
  fi
  if [ "$METHOD" = qlora ]; then
    if [ ! -f "$RESULTS/$RUN/export_check.json" ] && ! $TRAIN -m adaptai.export --run "$RUN" --check; then
      [ -f "$RESULTS/$RUN/export_check.json" ] || { echo "S3.5 check crashed for $RUN (no export_check.json)." >&2; exit 1; }
      echo "S3.5 check FAILED for $RUN (recorded in export_check.json); evaluating it as trained (plan §6)."
    fi
    qlora_eval_done "$RESULTS/$RUN/eval/gsm8k_val/metrics.json" \
      || SPLITS=val scripts/eval_all.sh base "$RESULTS/$RUN/eval" --nf4 --adapter "$MODELS/$RUN/adapter"
  else
    [ -f "$RESULTS/$RUN/eval/gsm8k_val/metrics.json" ] || SPLITS=val scripts/eval_all.sh "$MODELS/$RUN/model" "$RESULTS/$RUN/eval"
  fi
done
$TRAIN -m adaptai.select_lr
