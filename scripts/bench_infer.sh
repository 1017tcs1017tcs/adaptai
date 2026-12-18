#!/usr/bin/env bash
# S7.3: benchmark artifacts under the supplied variant models directory at the
# selected LRs. Use bench_infer.py directly for an individual export/adapter.
set -euo pipefail
models=$(cd "${1:?usage: bench_infer.sh MODELS_DIRECTORY [seed]}" && pwd)
seed=${2:-1}
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_DISABLE_XET=1
export ADAPTAI_VARIANT=${ADAPTAI_VARIANT:-smollm2_1p7b}
train=${VENV_TRAIN:-.venv-train}/bin/python
eval_py=${VENV_EVAL:-.venv-eval}/bin/python
for method in full lora qlora; do
  run=$("$train" -c '
import sys, yaml
from adaptai.config import REPO_ROOT, selected_lrs_relpath
from adaptai.train import make_run_id
method, seed = sys.argv[1:]
lr = float(yaml.safe_load((REPO_ROOT / selected_lrs_relpath()).read_text())[method])
print(make_run_id(method, lr, int(seed), None, None, 16))
' "$method" "$seed")
  case "$method" in
    full) "$eval_py" -m adaptai.bench_infer --form full --model-dir "$models/$run/model" ;;
    lora)
      "$eval_py" -m adaptai.bench_infer --form lora-merged --model-dir "$models/$run/model"
      "$eval_py" -m adaptai.bench_infer --form lora-unmerged --model-dir "$models/$run/adapter" ;;
    qlora) "$train" -m adaptai.bench_infer --form qlora --model-dir "$models/$run/adapter" ;;
  esac
done
