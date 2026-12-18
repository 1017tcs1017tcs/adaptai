"""Model-switch consultation (Dec 6): can H2 forgetting be detected on MMLU and HellaSwag?

Normal approximation to the registered paired bootstrap (items resampled; 3 seeds averaged):
    SE(Δ) ≈ sqrt((d − Δ²) / n + σ_seed² / 3),  d = share of items whose correctness differs (base vs tuned run).
Minimum detectable drop (80% power, two-sided 5%) ≈ 2.80·SE, and it must also exceed the seed range
(E[range of 3 normals] ≈ 1.69·σ_seed). Headroom = base accuracy − chance (25% for MMLU and HellaSwag).

The discordance d for a fine-tuned model is unknown locally; anchors: Qwen bf16 vs NF4 base (the mildest
perturbation in this repo, computed from results/base_*/eval/*/predictions.jsonl) and larger assumed values.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIZES = {"MMLU math (registered, 1,064)": 1064, "MMLU non-math (registered, 2,676)": 2676,
         "MMLU non-math without the 2 over-2,048-token subjects (2,307)": 2307, "HellaSwag val (10,042)": 10042}
ANCHOR = {"MMLU": 0.1176, "HellaSwag": 0.0511}  # Qwen bf16 vs NF4 base, measured below


def anchors():
    out = {}
    for t in ("hellaswag", "mmlu"):
        root = HERE.parents[2]
        a = [json.loads(x) for x in open(root / f"results/base_bf16/eval/{t}/predictions.jsonl")]
        b = [json.loads(x) for x in open(root / f"results/base_nf4/eval/{t}/predictions.jsonl")]
        out[t] = float(np.mean([x["correct"] != y["correct"] for x, y in zip(a, b)]))
    return out


def mde(n, d, seed_sd):
    se = np.sqrt(d / n + seed_sd**2 / 3)
    return max(2.80 * se, 1.69 * seed_sd)


def main():
    anc = anchors()
    rows = []
    for name, n in SIZES.items():
        for d in (anc["mmlu" if "MMLU" in name else "hellaswag"], 0.10, 0.20, 0.40):
            for sd in (0.003, 0.005, 0.01):
                rows.append({"set": name, "n": n, "discordance": round(d, 4), "seed_sd_pp": 100 * sd,
                             "mde_pp": round(100 * mde(n, d, sd), 2)})
    out = {"anchors_qwen_bf16_vs_nf4_discordance": anc, "rows": rows}
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "power_h2.json").write_text(json.dumps(out, indent=1) + "\n")
    print("anchors (Qwen bf16 vs NF4 discordance):", anc)
    for r in rows:
        if r["seed_sd_pp"] == 0.5:
            print(f"{r['set']:64s} d={r['discordance']:.3f}  MDE≈{r['mde_pp']:.2f} pp")


if __name__ == "__main__":
    main()
