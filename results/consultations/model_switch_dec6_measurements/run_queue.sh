#!/bin/bash
# Sequential local queue (MPS). Runs each candidate once its weights are cached, highest priority first.
cd "$(dirname "$0")/../../.."
D=results/consultations/model_switch_dec6_measurements
SP="${ADAPTAI_DOWNLOAD_LOG_DIR:-${TMPDIR:-/tmp}/adaptai-downloads}"
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 PYTHONPATH=src
run() { .venv/bin/python -u $D/measure.py "$@" 2>&1 | grep -v "Warning\|Using the latest\|Found the latest\|Loading weights\|^W1206"; }
# wait for the Pythia main run to finish
while pgrep -f "measure.py --model EleutherAI/pythia-1.4b --tasks probe" >/dev/null; do sleep 5; done
run --model EleutherAI/pythia-1.4b --tasks perturb >> $D/logs/pythia-1.4b.log
run --model Qwen/Qwen2.5-1.5B-Instruct --tasks perturb >> $D/logs/qwen_instruct_probe.log
logof() { case $1 in
  HuggingFaceTB/SmolLM-1.7B) echo dl_SmolLM-1.7B;; TinyLlama/TinyLlama_v1.1) echo dl_TinyLlama_v1.1;;
  allenai/OLMo-1B-0724-hf) echo dl_OLMo-1B-0724-hf;; HuggingFaceTB/SmolLM2-1.7B) echo dl_smol;; esac; }
TODO=("HuggingFaceTB/SmolLM-1.7B" "TinyLlama/TinyLlama_v1.1" "allenai/OLMo-1B-0724-hf" "HuggingFaceTB/SmolLM2-1.7B")
while [ ${#TODO[@]} -gt 0 ]; do
  picked=""
  for m in "${TODO[@]}"; do
    if grep -q "DONE\|/snapshots/" $SP/$(logof $m).log 2>/dev/null; then picked=$m; break; fi
  done
  if [ -z "$picked" ]; then sleep 10; continue; fi
  name=$(basename $picked)
  echo "$(date) START $picked" >> $D/logs/queue.log
  run --model $picked --tasks probe,perturb,hellaswag,mmlu,gsm8k4,gsm8k --mmlu-per-subject 40 --hellaswag-n 500 --gsm8k-n 100 --max-new-tokens 256 > $D/logs/$name.log
  echo "$(date) END $picked" >> $D/logs/queue.log
  NEW=(); for m in "${TODO[@]}"; do [ "$m" != "$picked" ] && NEW+=("$m"); done; TODO=("${NEW[@]}")
done
echo "$(date) QUEUE DONE" >> $D/logs/queue.log
