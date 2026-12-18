# AdaptAI

We compare full fine-tuning, LoRA, and QLoRA on SmolLM2-1.7B across GSM8K, MMLU, and HellaSwag. The [final report](output/pdf/AdaptAI_Final_Report.pdf) covers accuracy, memory use, and cost.

## Tables and figures (CPU)

Install Matplotlib 3.11.2 with Python 3.12. From the repository root, `python docs/final_report/build_results.py` rebuilds Figures 1–2 and Tables 1–8 from saved results. The outputs are in `docs/final_report/evidence/`.

| Report item | Files under `results/variants/smollm2_1p7b/` |
|---|---|
| Figure 1 · Learning rates | `search_summary.csv` |
| Figure 2 · Method comparisons | `report/main/pairwise.csv` |
| Table 1 · Accuracy | `report/main/main_table.csv`, per-run `metrics.json` |
| Table 2 · QLoRA effects | `report/main/decomposition.csv` |
| Table 3 · LoRA ablations | `report/ablations/lora_ablations.csv` |
| Table 4 · Training cost | `bench/train_*.json`, `*/train_log.json`, `search_summary.csv` |
| Table 5 · Serving cost | `bench/infer_*.json` |
| Tables 6–7 · Seeds and subjects | `*/eval/*/metrics.json`, `report/main/mmlu_subjects.csv` |
| Table 8 · Qwen pilots | `../gsm8k_filtered/prefreeze_test_check.json` |

## Experiments (GPU)

Training, evaluation, and benchmarking require Linux and CUDA. Use Python 3.12 with `requirements-train.lock` in `.venv-train` and `requirements-eval.lock` in `.venv-eval`. Set `ADAPTAI_VARIANT=smollm2_1p7b` for the study configuration in `configs/variants/`.

| Experiment | GPU | Files |
|---|---|---|
| Baselines, search, and main runs | A100 (40 GB) | `scripts/run_baselines.sh`, `scripts/run_search.sh`, `scripts/run_main.sh` |
| LoRA ablations (Table 3) | A100 | `src/adaptai/train.py`, `src/adaptai/export.py`, `scripts/eval_all.sh` |
| Training benchmark (Table 4) | A100 | `scripts/bench_train.sh` |
| Serving benchmark (Table 5) | L4 | `scripts/bench_infer.sh` and seed-1 models and adapters |
