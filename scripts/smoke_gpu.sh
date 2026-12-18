#!/usr/bin/env bash
# S3.4 GPU smoke test (+ S0.5 resume check). For each method: train 20 steps on 256 examples, kill the run
# right after its step-10 checkpoint, re-run the same command (must resume from checkpoint-10), export,
# run the S3.5 agreement check (QLoRA), then GSM8K val on 50 items (as-trained HF for QLoRA).
#   scripts/smoke_gpu.sh                 # lora qlora full
#   METHODS="qlora" scripts/smoke_gpu.sh
# Smoke runs are prefixed smoke_ and never used in the analysis; their weights are deleted at the end.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export PYTHONPATH=src HF_HUB_DISABLE_XET=1
TRAIN=.venv-train/bin/python
EVAL=.venv-eval/bin/python
MODEL_ROOT=$($TRAIN -c 'from adaptai.config import REPO_ROOT, models_root; print(models_root().relative_to(REPO_ROOT))')
RESULT_ROOT=$($TRAIN -c 'from adaptai.config import REPO_ROOT, results_root; print(results_root().relative_to(REPO_ROOT))')
BUCKET=${BUCKET:-gs://adaptai-coms4995}
LOGS="logs/${ADAPTAI_VARIANT:-default}"
mkdir -p "$LOGS"
declare -A LR=([full]=1e-5 [lora]=2e-4 [qlora]=2e-4)
for METHOD in ${METHODS:-lora qlora full}; do
  RUN="smoke_${METHOD}_lr${LR[$METHOD]}_s0"
  ARGS=(--method "$METHOD" --lr "${LR[$METHOD]}" --seed 0 --limit 256 --max-steps 20 --save-steps 10)
  if [[ "$METHOD" == full && "${FULL_MEMORY_FALLBACK:-0}" == 1 ]]; then
    ARGS+=(--full-memory-fallback)
  fi
  echo "=== $RUN: part 1 (killed after checkpoint-10)"
  rm -rf "$MODEL_ROOT/$RUN" "$RESULT_ROOT/$RUN"
  $TRAIN -m adaptai.train "${ARGS[@]}" > "$LOGS/$RUN.part1.log" 2>&1 &
  PID=$!
  until [ -f "$MODEL_ROOT/$RUN/checkpoints/checkpoint-10/trainer_state.json" ] || ! kill -0 "$PID" 2>/dev/null; do sleep 2; done
  sleep 3
  kill "$PID" 2>/dev/null && echo "killed pid $PID" || { echo "part 1 ended before the kill:"; tail -20 "$LOGS/$RUN.part1.log"; exit 1; }
  wait "$PID" 2>/dev/null || true
  echo "=== $RUN: part 2 (resume)"
  $TRAIN -m adaptai.train "${ARGS[@]}" > "$LOGS/$RUN.part2.log" 2>&1 || { tail -30 "$LOGS/$RUN.part2.log"; exit 1; }
  $TRAIN - "$RESULT_ROOT/$RUN/train_log.json" <<'PY'
import json, sys
log = json.load(open(sys.argv[1]))
assert log["resumed_from"] and log["resumed_from"].endswith("checkpoint-10"), log["resumed_from"]
assert log["optimizer_steps"] == 20, log["optimizer_steps"]
mem = log["peak_memory_allocated_gib"]
print(f"resume OK from {log['resumed_from'].split('/')[-1]}; trainable {log['trainable_params']:,}; "
      f"sec/step {log['sec_per_step']:.2f}; peak alloc {mem:.1f} GiB (after resume); val_loss {log['val_loss']:.4f}")
PY
  if [ "$METHOD" != full ]; then $TRAIN -m adaptai.export --run "$RUN" 2>&1 | tail -1; fi
  if [[ "$METHOD" == qlora ]]; then
    if ! "$TRAIN" -m adaptai.export --run "$RUN" --check; then
      [[ -f "$RESULT_ROOT/$RUN/export_check.json" ]] || exit 1
    fi
    "$TRAIN" -m adaptai.eval_gsm8k --model base --nf4 --adapter "$MODEL_ROOT/$RUN/adapter" --engine hf \
      --split val --limit 50 --out "$RESULT_ROOT/$RUN/eval/gsm8k_val"
  else
    "$EVAL" -m adaptai.eval_gsm8k --model "$MODEL_ROOT/$RUN/model" --split val --limit 50 \
      --out "$RESULT_ROOT/$RUN/eval/gsm8k_val"
  fi
  rm -rf "$MODEL_ROOT/$RUN"; gcloud storage rm -r "$BUCKET/$MODEL_ROOT/$RUN" --quiet >/dev/null 2>&1 || true
done
echo "Smoke test passed for: ${METHODS:-lora qlora full}"
