#!/usr/bin/env bash
# S2.5: full evaluation of one model.
#   scripts/eval_all.sh <model_dir|base> <out_dir> [--baseline]
#   scripts/eval_all.sh base <out_dir> --nf4 [--adapter <adapter_dir>] [--baseline]
# GSM8K (val + test) uses vLLM; MMLU and HellaSwag use transformers. All run in the eval venv
# (VENV_EVAL, default .venv-eval), each in its own process so GPU memory is released in between.
# Override the GSM8K splits with SPLITS="val" (e.g. during the LR search).
#
# --nf4 is the registered S3.5 fallback (plan §6; §8 Dec 6): the configured base loaded in NF4 with the training
# quantization config, plus an unmerged QLoRA adapter (--adapter), or none for the NF4 base itself. GSM8K then runs
# with HF generate at batch 32 (as in the S3.5 check), and all three evaluations run in the venv that has
# bitsandbytes and peft (VENV_NF4, default .venv-train: the check's environment).
#
# Each benchmark is skipped when its output folder already holds a complete full-size result (metrics.json and
# predictions.jsonl, no --limit) in the right model form: "nf4+adapter (unmerged)" with --nf4 --adapter, "nf4" with
# --nf4 alone, and a non-NF4 form otherwise. So a run interrupted by a spot preemption redoes only what is missing.
set -euo pipefail
MODEL=$1; OUT=$2; shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${VENV_EVAL:-$ROOT/.venv-eval}/bin/python
gsm8k_args=(--engine vllm)
FORM=dense
for a in "$@"; do
  if [ "$a" = --nf4 ]; then
    PY=${VENV_NF4:-$ROOT/.venv-train}/bin/python
    gsm8k_args=(--engine hf --batch-size 32)
    FORM=nf4
  fi
done
for a in "$@"; do [ "$a" = --adapter ] && FORM="nf4+adapter (unmerged)"; done
export PYTHONPATH="$ROOT/src"
done_eval() {  # $1 = output folder; true when a complete, full-size result in the expected model form is there
  [ -f "$1/metrics.json" ] && [ -f "$1/predictions.jsonl" ] || return 1
  "$PY" - "$1/metrics.json" "$FORM" <<'PY' || return 1
import json, sys
m = json.load(open(sys.argv[1])); meta, form = m.get("meta") or {}, sys.argv[2]
full = meta.get("limit") is None and meta.get("limit_per_subject") is None
same_form = (m.get("model_form") == form) if form.startswith("nf4") else not str(m.get("model_form", "")).startswith("nf4")
sys.exit(0 if full and same_form else 1)
PY
  echo "skip $1 (complete result already there)"
}
for split in ${SPLITS:-val test}; do
  done_eval "$OUT/gsm8k_$split" || \
    "$PY" -m adaptai.eval_gsm8k --model "$MODEL" --split "$split" --out "$OUT/gsm8k_$split" "${gsm8k_args[@]}" "$@"
done
if [[ "${SPLITS:-val test}" == *test* ]]; then
  done_eval "$OUT/mmlu" || "$PY" -m adaptai.eval_mmlu --model "$MODEL" --out "$OUT/mmlu" "$@"
  done_eval "$OUT/hellaswag" || "$PY" -m adaptai.eval_hellaswag --model "$MODEL" --out "$OUT/hellaswag" "$@"
fi
echo "Evaluation finished: $OUT"
