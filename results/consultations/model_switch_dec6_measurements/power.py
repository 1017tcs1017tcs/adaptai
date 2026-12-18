"""Model-switch consultation (Dec 6): power of the registered GSM8K statistics at a low baseline.

Simulates per-item 0/1 correctness for the untuned base (1 deterministic run), Full FT and LoRA (3 seeds each)
on the 1,319 GSM8K test questions, then applies the repo's own statistics (adaptai.stats: the paired two-level
bootstrap, the "real difference" rule and the H1 recovery-ratio verdict) exactly as S9 would.

Generative model (assumption, stated in the report): item ease u_i ~ N(0,1) shared by every model; run r of
model m answers item i correctly iff  sqrt(rho2)*u_i + sqrt(1-rho2)*e_{r,i} + d_r > theta_m,  e ~ N(0,1) fresh per
run, d_r ~ N(0, tau^2) a whole-run shift (seed effect); theta_m is set so the expected accuracy is the target.

    PYTHONPATH=src .venv/bin/python results/consultations/model_switch_dec6_measurements/power.py --p0 0.02
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from adaptai.stats import bootstrap_means, percentile_ci, real_difference, recovery_ratio

N = 1319
ND = NormalDist()


def threshold(p, rho2, tau):
    # P(sqrt(rho2) u + sqrt(1-rho2) e + d > theta) = p with total variance 1 + tau^2
    return -ND.inv_cdf(p) * np.sqrt(1 + tau**2)


def run_rows(rng, u, p, n_runs, rho2, tau):
    theta = threshold(p, rho2, tau)
    e = rng.standard_normal((n_runs, len(u)))
    d = rng.normal(0, tau, (n_runs, 1)) if tau > 0 else 0.0
    return (np.sqrt(rho2) * u + np.sqrt(1 - rho2) * e + d > theta).astype(float)


def simulate(p0, d_full, ratio, rho2, tau, sims, n_boot, seed):
    rng = np.random.default_rng(seed)
    out = {"real_full": 0, "ci_excl0_full": 0, "verdict": {}, "ratio_ci_width": [], "ratio_low": [],
           "seed_sd_full": [], "full_range": [], "disc_base_full": []}
    for s in range(sims):
        u = rng.standard_normal(N)
        base = run_rows(rng, u, p0, 1, rho2, 0.0)
        full = run_rows(rng, u, p0 + d_full, 3, rho2, tau)
        lora = run_rows(rng, u, p0 + ratio * d_full, 3, rho2, tau)
        reps = bootstrap_means({"base": base, "full": full, "lora": lora},
                               {"full": (1, 2, 3), "lora": (1, 2, 3)}, None, n_boot, 2026 + s)
        df = percentile_ci(reps["full"] - reps["base"], full.mean() - base.mean())
        dl = percentile_ci(reps["lora"] - reps["base"], lora.mean() - base.mean())
        rule = real_difference(df, full.mean(1), base.mean(1))
        out["real_full"] += rule.real
        out["ci_excl0_full"] += df.excludes_zero
        rec = recovery_ratio(reps["lora"] - reps["base"], reps["full"] - reps["base"], dl, df)
        out["verdict"][rec.verdict] = out["verdict"].get(rec.verdict, 0) + 1
        if rec.defined:
            out["ratio_ci_width"].append(rec.ratio.high - rec.ratio.low)
            out["ratio_low"].append(rec.ratio.low)
        out["seed_sd_full"].append(float(np.std(full.mean(1), ddof=1)))
        out["full_range"].append(float(np.ptp(full.mean(1))))
        out["disc_base_full"].append(float(np.mean(base[0] != full[0])))
    w = out["ratio_ci_width"]
    return {"p0": p0, "d_full_pp": 100 * d_full, "true_ratio": ratio, "rho2": rho2, "tau": tau, "sims": sims,
            "n_boot": n_boot,
            "P_full_real": out["real_full"] / sims, "P_full_ci_excludes_0": out["ci_excl0_full"] / sims,
            "verdicts": {k: v / sims for k, v in sorted(out["verdict"].items())},
            "ratio_ci95_width_median": float(np.median(w)) if w else None,
            "ratio_ci95_halfwidth_median": float(np.median(w)) / 2 if w else None,
            "ratio_ci_low_median": float(np.median(out["ratio_low"])) if w else None,
            "seed_sd_full_pp_median": 100 * float(np.median(out["seed_sd_full"])),
            "seed_range_full_pp_median": 100 * float(np.median(out["full_range"])),
            "discordance_base_vs_full_median": float(np.median(out["disc_base_full"]))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--p0", type=float, required=True, help="untuned base accuracy on GSM8K test (measured)")
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--rho2", type=float, default=0.5)
    p.add_argument("--taus", default="0.0,0.1")
    p.add_argument("--d-grid", default="0.03,0.06,0.10", help="true Full-FT gains for the ratio scenarios")
    p.add_argument("--skip-mde", action="store_true")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "outputs" / "power_gsm8k.json")
    args = p.parse_args()
    rows = []
    taus = [float(t) for t in args.taus.split(",")]
    for tau in ([] if args.skip_mde else taus):  # minimum detectable Full-FT gain
        for d in (0.01, 0.015, 0.02, 0.03):
            r = simulate(args.p0, d, 1.0, args.rho2, tau, args.sims, args.n_boot, 1)
            rows.append({"kind": "mde", **r})
            print(json.dumps(rows[-1]), flush=True)
    for tau in taus:  # recovery ratio precision and H1 verdicts
        for d in [float(x) for x in args.d_grid.split(",")]:
            for ratio in (0.6, 0.8, 1.0):
                r = simulate(args.p0, d, ratio, args.rho2, tau, args.sims, args.n_boot, 2)
                rows.append({"kind": "ratio", **r})
                print(json.dumps(rows[-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
