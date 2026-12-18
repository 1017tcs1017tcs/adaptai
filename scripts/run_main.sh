#!/usr/bin/env bash
# S6.1-S6.2: main runs for one method at its selected LR, seeds from configs/base.yaml (1, 2, 3),
# each followed by the full evaluation (GSM8K val + test, MMLU, HellaSwag). Honours ADAPTAI_VARIANT.
#   scripts/run_main.sh full|lora|qlora
#   SEEDS=1 scripts/run_main.sh full     # one registered main seed (interleave the methods seed by seed)
# QLoRA (plan §6, §8 Dec 6): the S3.5 check is run and recorded but does not stop the script; every QLoRA run is
# evaluated as trained (NF4 base + unmerged adapter; scripts/eval_all.sh --nf4) into the usual eval/ folders.
set -euo pipefail
METHOD=${1:?usage: run_main.sh full|lora|qlora}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export PYTHONPATH=src HF_HUB_DISABLE_XET=1
TRAIN=.venv-train/bin/python
RESULTS=$($TRAIN -c "from adaptai.config import results_root; print(results_root())")
MODELS=$($TRAIN -c "from adaptai.config import models_root; print(models_root())")
LRFILE=$($TRAIN -c "from adaptai.config import selected_lrs_relpath; print(selected_lrs_relpath())")
git ls-files --error-unmatch "$LRFILE" >/dev/null 2>&1 || { echo "Commit $LRFILE first (S5.3)." >&2; exit 1; }
LR=$($TRAIN -c "import yaml; print(yaml.safe_load(open('$LRFILE'))['$METHOD'])")
MAIN_SEEDS=$($TRAIN -c "from adaptai.config import load_base_config; print(' '.join(map(str, load_base_config()['training']['main_seeds'])))")
SEEDS=${SEEDS:-$MAIN_SEEDS}  # e.g. SEEDS=1 to interleave methods seed by seed; only registered main seeds are allowed
for SEED in $SEEDS; do [[ " $MAIN_SEEDS " == *" $SEED "* ]] || { echo "Seed $SEED is not a main seed ($MAIN_SEEDS)." >&2; exit 1; }; done
qlora_eval_done() {  # an eval on disk must be the as-trained form
  [ -f "$1" ] || return 1
  grep -q '"model_form": "nf4+adapter (unmerged)"' "$1" && return 0
  echo "$1 is not an as-trained QLoRA evaluation (plan §6); move it aside and re-run." >&2; exit 1
}
train_args=(--save-steps "${SAVE_STEPS:-100}")
if [[ "$METHOD" == full && "${FULL_MEMORY_FALLBACK:-0}" == 1 ]]; then
  train_args+=(--full-memory-fallback)
fi
for SEED in $SEEDS; do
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
    qlora_eval_done "$RESULTS/$RUN/eval/hellaswag/metrics.json" \
      || scripts/eval_all.sh base "$RESULTS/$RUN/eval" --nf4 --adapter "$MODELS/$RUN/adapter"
  else
    [ -f "$RESULTS/$RUN/eval/hellaswag/metrics.json" ] || scripts/eval_all.sh "$MODELS/$RUN/model" "$RESULTS/$RUN/eval"
  fi
done
