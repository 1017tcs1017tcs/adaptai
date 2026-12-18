# AdaptAI slide sources

Slide numbers follow the presentation. Paths are relative to the repository root.

## 1. Comparing full fine-tuning, LoRA, and QLoRA

- ../4995 project/COMS_4995_Topic_9_Project_Abstract_AdaptAI (1).pdf (title and course)
- [output/pdf/AdaptAI_Final_Report.pdf](https://github.com/1017tcs1017tcs/adaptai/blob/main/output/pdf/AdaptAI_Final_Report.pdf)

## 2. Can adapters learn as much and forget less?

- [configs/base.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/base.yaml)
- [results/variants/smollm2_1p7b/bench/train_full.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/bench/train_full.json)
- [results/variants/smollm2_1p7b/bench/train_lora.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/bench/train_lora.json)
- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json)

## 3. The three methods differ in what they train and store

- [results/variants/smollm2_1p7b/bench/train_{full,lora,qlora}.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/variants/smollm2_1p7b/bench) (trainable weights, quantization, artifacts and rank-16 target modules)

## 4. We trained SmolLM2-1.7B on GSM8K and measured three things

- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json) (sample sizes and benchmark groups)
- [configs/mmlu_subjects.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/mmlu_subjects.yaml)
- [results/variants/smollm2_1p7b/bench/train_full.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/bench/train_full.json)
- [configs/base.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/base.yaml)
- [results/contamination/instruct_minK.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/contamination/instruct_minK.json)

## 5. One spot A100 ran every job in sequence, with checkpoint and resume

- costs.csv and README.md (Compute and costs)
- [scripts/run_search.sh](https://github.com/1017tcs1017tcs/adaptai/blob/main/scripts/run_search.sh) and [scripts/run_main.sh](https://github.com/1017tcs1017tcs/adaptai/blob/main/scripts/run_main.sh) (SAVE_STEPS and resume workflow)
- [results/variants/smollm2_1p7b/pilot_gate.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/pilot_gate.json)
- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json)
- [scripts/eval_all.sh](https://github.com/1017tcs1017tcs/adaptai/blob/main/scripts/eval_all.sh)
- [configs/base.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/base.yaml)

## 6. Both adapters recovered 95–97% of full fine-tuning's math gain

- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json)
- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json) (GSM8K pairwise comparisons and H1 verdicts)
- [results/variants/smollm2_1p7b/base_bf16/eval/gsm8k_test_4shot/metrics.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/base_bf16/eval/gsm8k_test_4shot/metrics.json)
- [results/variants/smollm2_1p7b/base_bf16/eval/gsm8k_test_hf/metrics.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/base_bf16/eval/gsm8k_test_hf/metrics.json)

Pairwise GSM8K differences in points, with 95% intervals. Full FT minus LoRA was +0.8 [−1.6, +3.1]. Full FT minus QLoRA was +1.8 [−0.6, +4.3]. QLoRA minus LoRA was −1.0 [−3.1, +1.1]. The last interval crosses the −2-point equivalence boundary.

## 7. Full FT showed no consistent extra forgetting

- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json)
- [results/variants/smollm2_1p7b/report/main/decomposition.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/decomposition.csv)
- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json) (pairwise comparisons and H2 verdicts)
- [results/variants/smollm2_1p7b/report/main/pairwise.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/pairwise.csv)
- [results/variants/smollm2_1p7b/report/main/main_table.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/main_table.csv)

Non-math MMLU changes in points were +0.3 [−0.5, +1.1] for Full FT and −0.6 [−1.7, +0.4] for LoRA. For QLoRA, compression contributed −6.8 [−8.6, −5.1] and training contributed +2.3 [+0.8, +3.8]. Full FT minus LoRA was +0.9 [+0.1, +1.7] on non-math MMLU and −0.5 [−0.8, −0.2] on HellaSwag.

## 8. QLoRA's MMLU loss came from 4-bit compression, not fine-tuning

- [results/variants/smollm2_1p7b/report/main/decomposition.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/decomposition.csv)
- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json) (two-level paired bootstrap and matched base)

## 9. How we scored the models, and what the scores miss

- [src/adaptai/answer.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/answer.py)
- [src/adaptai/eval_gsm8k.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/eval_gsm8k.py)
- [src/adaptai/eval_mmlu.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/eval_mmlu.py)
- [src/adaptai/eval_hellaswag.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/eval_hellaswag.py)
- [src/adaptai/stats.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/stats.py)
- [results/base_bf16/eval/gsm8k_test/metrics.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/base_bf16/eval/gsm8k_test/metrics.json)
- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json)

## 10. Qwen had already memorized GSM8K's training questions

- [results/consultations/slides_restructure_dec8/qwen_step_counts.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/consultations/slides_restructure_dec8/qwen_step_counts.csv)
- [results/base_bf16/eval/gsm8k_{val,test}/metrics.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/base_bf16/eval)
- [results/contamination/instruct_minK.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/contamination/instruct_minK.json)
- [results/variants/gsm8k_filtered/prefreeze_test_check.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/gsm8k_filtered/prefreeze_test_check.json)
- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json)
- [results/variants/smollm2_1p7b/contamination/min_k.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/contamination/min_k.json)
- [results/consultations/model_switch_dec6_measurements/outputs/*/results.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/consultations/model_switch_dec6_measurements/outputs)

Reweighting uses the registered GSM8K val/test splits, the reference solution lines before #### (eight or more grouped together), and Qwen’s correct_flexible flag per question. Sum each test bucket’s accuracy weighted by its validation share. The validation-minus-test interval uses an unpaired two-proportion normal approximation. "Chance it predicts each next word" is exp(mean log-probability of each actual question token), the geometric-mean probability over the question text, from token_logprob_mean in the probe files: Qwen2.5-1.5B-Instruct 0.758 on the 500 validation questions (0.742 on 1,000 other training questions) vs 0.101 on the 1,319 test questions; SmolLM2-1.7B 0.156 vs 0.132. Qwen scored raw question text; SmolLM2 scored each question after its plain prompt prefix. The same probe's Min-K% AUC (Qwen 1.00, SmolLM2 0.615) is on backup slide 9.

## 11. Adapters cut memory 5–7× and storage 45× but trained more slowly

- [results/variants/smollm2_1p7b/search_summary.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/search_summary.csv)
- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json)
- [results/variants/smollm2_1p7b/*/train_log.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/variants/smollm2_1p7b)
- [results/variants/smollm2_1p7b/*/eval/gsm8k_test/metrics.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/variants/smollm2_1p7b)
- [results/variants/smollm2_1p7b/bench/train_*.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/variants/smollm2_1p7b/bench)
- costs.csv and README.md (Compute and costs)

Per-method training cost uses the mean of complete 654-step runs at frozen rates (Full FT seeds 1–3, LoRA/QLoRA seeds 2–3). Each complete seed-0 rate search is charged once. For serving, sum GSM8K wall seconds across all three main seeds, divide by all answers generated, then multiply by 1,000 × $2.23/3,600. Includes model loading and scoring. The planned S7.3 L4 benchmark remains unmeasured.

## 12. Adapters learned nearly as much, so cost decides

- [results/variants/smollm2_1p7b/report/main/summary.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/summary.json) (recovery 97% and 95%; forgetting verdicts)
- [results/variants/smollm2_1p7b/report/main/decomposition.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/decomposition.csv) (compression vs fine-tuning)
- [results/variants/smollm2_1p7b/bench/train_{full,lora,qlora}.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/variants/smollm2_1p7b/bench) (memory 5.1× and 6.8×)
- [results/contamination/instruct_minK.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/contamination/instruct_minK.json) (first model's exposure)
- [output/pdf/AdaptAI_Final_Report.pdf](https://github.com/1017tcs1017tcs/adaptai/blob/main/output/pdf/AdaptAI_Final_Report.pdf)

## 13. SmolLM2 results across all seven outcomes

- [results/variants/smollm2_1p7b/report/main/main_table.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/main_table.csv)
- [results/variants/smollm2_1p7b/base_bf16/eval/gsm8k_test_hf/metrics.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/base_bf16/eval/gsm8k_test_hf/metrics.json)

## 14. The GSM8K checker accepts three answer formats

- [results/base_bf16/eval/gsm8k_test/metrics.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/base_bf16/eval/gsm8k_test/metrics.json)
- [src/adaptai/answer.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/answer.py#L38-L40), lines 38–40, 71–76, 79–80

## 15. We score fixed choices to measure forgetting

- [src/adaptai/eval_mmlu.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/eval_mmlu.py#L124), line 124 (candidate letter IDs)
- [src/adaptai/scoring.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/scoring.py#L165-L201), lines 165–201 (letter and continuation scoring)
- [src/adaptai/eval_mmlu.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/eval_mmlu.py#L145-L147), lines 145–147, 149–150
- [src/adaptai/eval_hellaswag.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/eval_hellaswag.py#L89-L90), lines 89–90, 93

## 16. We fixed the comparison rules before training

- [configs/base.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/base.yaml)
- [configs/variants/smollm2_1p7b.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/variants/smollm2_1p7b.yaml)
- [configs/variants/smollm2_1p7b.selected_lrs.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/variants/smollm2_1p7b.selected_lrs.yaml)
- [results/variants/smollm2_1p7b/search_summary.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/search_summary.csv)

## 17. The LoRA pilot cleared the validation gate

- [results/variants/smollm2_1p7b/pilot_gate.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/pilot_gate.json) (counts, paired intervals and gate)

## 18. Validation selected the learning rate for each method

- [results/variants/smollm2_1p7b/search_summary.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/search_summary.csv)
- [configs/variants/smollm2_1p7b.selected_lrs.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/variants/smollm2_1p7b.selected_lrs.yaml)
- [src/adaptai/select_lr.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/select_lr.py#L44-L53), lines 44–53 (selection)

## 19. Why we started with Qwen

- [results/base_bf16/eval/gsm8k_test/metrics.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/base_bf16/eval/gsm8k_test/metrics.json)
- [results/base_bf16/eval/gsm8k_val/metrics.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/base_bf16/eval/gsm8k_val/metrics.json)
- [results/variants/gsm8k_filtered/memory_micro8.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/gsm8k_filtered/memory_micro8.json)
- https://arxiv.org/abs/2412.15115 (Table 10)

## 20. Fine-tuning lowered Qwen’s official test accuracy

- [results/variants/gsm8k_filtered/prefreeze_test_check.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/gsm8k_filtered/prefreeze_test_check.json) (all baselines, means and intervals)
- [output/pdf/AdaptAI_Final_Report.pdf](https://github.com/1017tcs1017tcs/adaptai/blob/main/output/pdf/AdaptAI_Final_Report.pdf)

## 21. Qwen had memorized GSM8K training questions

- [results/contamination/instruct_minK.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/contamination/instruct_minK.json)
- [results/variants/gsm8k_filtered/prefreeze_test_check.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/gsm8k_filtered/prefreeze_test_check.json) (matched prediction paths and lost counts)
- Test reference length: [src/adaptai/data.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/src/adaptai/data.py#L107-L113), lines 107–113 (clean_solution), and the Qwen tokenizer registered in [configs/base.yaml](https://github.com/1017tcs1017tcs/adaptai/blob/main/configs/base.yaml), applied to all 1,319 official GSM8K test answers (median 86 tokens, mean 92.1).
- [results/variants/gsm8k_filtered/prefreeze_test_check.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/gsm8k_filtered/prefreeze_test_check.json)
- Shi et al. (2023), Detecting Pretraining Data from Large Language Models, arXiv:2310.16789
- [scripts/check_contamination.py](https://github.com/1017tcs1017tcs/adaptai/blob/main/scripts/check_contamination.py#L21-L23), lines 21–23

## 22. We chose SmolLM2 despite mild benchmark exposure

- [results/consultations/model_switch_dec6_measurements/outputs/*/results.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/consultations/model_switch_dec6_measurements/outputs)
- [results/consultations/model_switch_dec6_measurements/outputs/qwen_instruct_reference_subsets.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/consultations/model_switch_dec6_measurements/outputs/qwen_instruct_reference_subsets.json)
- [results/variants/smollm2_1p7b/contamination/min_k.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/contamination/min_k.json)
- https://arxiv.org/abs/2502.02737

## 23. Compression losses varied across MMLU subjects

- [results/variants/smollm2_1p7b/report/main/mmlu_subjects.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/mmlu_subjects.csv)
- [results/variants/smollm2_1p7b/report/main/decomposition.csv](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/report/main/decomposition.csv)

## 24. We evaluated QLoRA with its adapter attached

- [results/smoke_qlora_lr2e-4_s0/export_check.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/smoke_qlora_lr2e-4_s0/export_check.json)
- [results/variants/gsm8k_filtered/qlora_lr5e-5_s0/export_check.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/gsm8k_filtered/qlora_lr5e-5_s0/export_check.json)
- [results/variants/smollm2_1p7b/qlora_*/export_check.json](https://github.com/1017tcs1017tcs/adaptai/tree/main/results/variants/smollm2_1p7b)

## 25. Lower peak memory came with slower optimizer steps

- [results/variants/smollm2_1p7b/bench/train_full.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/bench/train_full.json)
- [results/variants/smollm2_1p7b/bench/train_lora.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/bench/train_lora.json)
- [results/variants/smollm2_1p7b/bench/train_qlora.json](https://github.com/1017tcs1017tcs/adaptai/blob/main/results/variants/smollm2_1p7b/bench/train_qlora.json)

## 26. Spot GPU time totaled $57.71 across both models

- costs.csv and README.md (Compute and costs)
- costs.csv (SmolLM2 stage rows)
