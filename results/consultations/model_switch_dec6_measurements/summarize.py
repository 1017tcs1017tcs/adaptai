"""Build the comparison table (outputs/comparison.md) from outputs/*/results.json and the Qwen reference."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
QWEN_REPO = {  # repo results, same items (results/contamination/instruct_minK.json, results/base_bf16/eval/*)
    "probe_val_auc": 0.99997, "probe_train_auc": 0.99999, "minK_val": -1.276, "minK_train": -1.374, "minK_test": -7.382,
    "lp_val": -0.277, "lp_test": -2.288,
}
ORDER = ["pythia-1.4b", "SmolLM-1.7B", "TinyLlama_v1.1", "OLMo-1B-0724-hf", "SmolLM2-1.7B", "Qwen2.5-1.5B-Instruct"]


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def ci(c):
    return "" if not c else f" [{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def main():
    ref = json.loads((HERE / "outputs" / "qwen_instruct_reference_subsets.json").read_text())
    lines = ["| Model | GSM8K probe AUC val / other-train vs test [95% CI] | Min-K%20 val / test | mean log-prob val / test "
             "| Number-perturbation ΔMin-K val / test | GSM8K 0-shot plain (n=100) | GSM8K 4-shot plain (n=100) "
             "| MMLU all (n=560) | MMLU math (n=200) | MMLU non-math (n=360) | HellaSwag (n=500) |",
             "|" + "---|" * 11]
    for slug in ORDER:
        p = HERE / "outputs" / slug / "results.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        g = r.get("probe", {}).get("gsm8k", {})
        v, o, t = g.get("val (from GSM8K train)", {}), g.get("other GSM8K train", {}), g.get("GSM8K test", {})
        pr = r.get("perturb", {})
        gs = r.get("gsm8k", {})
        mm = r.get("mmlu", {}).get("groups", {})
        hs = r.get("hellaswag", {})
        z, f = gs.get("0shot_plain", {}), gs.get("4shot_plain", {})
        probe = (f"{v.get('auc_vs_GSM8K test', 0):.3f}{'' if not v.get('auc_ci95') else f' [{v['auc_ci95'][0]:.2f}, {v['auc_ci95'][1]:.2f}]'}"
                 f" / {o.get('auc_vs_GSM8K test', 0):.3f}") if v else "–"
        mk = f"{v['min_k20_mean']:.2f} / {t['min_k20_mean']:.2f}" if v else "–"
        lp = f"{v['token_logprob_mean']:.2f} / {t['token_logprob_mean']:.2f}" if v else "–"
        pt = (f"{pr['val (from GSM8K train)']['paired_delta_min_k20_mean']:+.2f} / {pr['GSM8K test']['paired_delta_min_k20_mean']:+.2f}"
              if pr else "–")
        cap = lambda d: "" if d.get("max_new_tokens", 512) == 512 else f" (cap {d['max_new_tokens']})"
        row = [slug, probe, mk, lp, pt,
               f"{pct(z.get('accuracy_flexible'))}{ci(z.get('ci95_wilson_flexible'))}{cap(z)}" if z else "–",
               f"{pct(f.get('accuracy_flexible'))}{ci(f.get('ci95_wilson_flexible'))}{cap(f)}" if f else "–"]
        for grp in ("all", "math", "non_math"):
            row.append(f"{pct(mm[grp]['accuracy'])}{ci(mm[grp]['ci95_wilson'])}" if grp in mm else "–")
        row.append(f"{pct(hs['accuracy'])}{ci(hs['ci95_wilson'])}" if hs else "–")
        if slug == "Qwen2.5-1.5B-Instruct":  # baselines from the repo's own runs on the same items
            row[5] = f"{pct(ref['gsm8k_test_plain0_first100']['acc'])}{ci(ref['gsm8k_test_plain0_first100']['ci'])}"
            row[6] = f"{pct(ref['gsm8k_test_4shot_first100']['acc'])}{ci(ref['gsm8k_test_4shot_first100']['ci'])}"
            row[7] = f"{pct(ref['mmlu_all_first40']['acc'])}{ci(ref['mmlu_all_first40']['ci'])}"
            row[8] = f"{pct(ref['mmlu_math_first40']['acc'])}{ci(ref['mmlu_math_first40']['ci'])}"
            row[9] = f"{pct(ref['mmlu_non_math_first40']['acc'])}{ci(ref['mmlu_non_math_first40']['ci'])}"
            row[10] = f"{pct(ref['hellaswag_first500']['acc'])}{ci(ref['hellaswag_first500']['ci'])}"
        lines.append("| " + " | ".join(row) + " |")
    out = "\n".join(lines) + "\n"
    (HERE / "outputs" / "comparison.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
