"""H1 second half: how often is QLoRA judged "similar" to LoRA (95% CI of QLoRA − LoRA within ±2 pp, plan §1)?

Same generative model as power.py; LoRA and QLoRA have 3 seeds each and the given true accuracies.
    PYTHONPATH=src .venv/bin/python results/consultations/model_switch_dec6_measurements/power_similar.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from power import N, run_rows  # noqa: E402

from adaptai.stats import bootstrap_means, percentile_ci, similarity  # noqa: E402


def main(sims=300, n_boot=2000, rho2=0.5):
    rows = []
    for tau in (0.0, 0.1):
        for p_lora in (0.06, 0.10, 0.15):
            for diff in (0.0, -0.01, -0.03):
                rng = np.random.default_rng(3)
                verdicts = {}
                widths = []
                for s in range(sims):
                    u = rng.standard_normal(N)
                    lora = run_rows(rng, u, p_lora, 3, rho2, tau)
                    qlora = run_rows(rng, u, p_lora + diff, 3, rho2, tau)
                    reps = bootstrap_means({"lora": lora, "qlora": qlora}, {"lora": (1, 2, 3), "qlora": (1, 2, 3)},
                                           None, n_boot, 2026 + s)
                    d = percentile_ci(reps["qlora"] - reps["lora"], qlora.mean() - lora.mean())
                    v = similarity(d)
                    verdicts[v] = verdicts.get(v, 0) + 1
                    widths.append(d.high - d.low)
                rows.append({"tau": tau, "p_lora": p_lora, "true_diff_pp": 100 * diff,
                             "verdicts": {k: v / sims for k, v in sorted(verdicts.items())},
                             "diff_ci95_width_pp_median": 100 * float(np.median(widths))})
                print(json.dumps(rows[-1]), flush=True)
    out = Path(__file__).resolve().parent / "outputs" / "power_similar.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
