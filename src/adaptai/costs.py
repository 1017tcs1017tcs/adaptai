"""S7.2. Training cost from Trainer wall times in one results namespace.

ADAPTAI_VARIANT=smollm2_1p7b python -m adaptai.costs [--json]
A recovered run may have a train_runtime_parts.json beside train_log.json:
a list of ALL per-process durations in seconds, chronological, including the
logged final process exactly once. Without that evidence, a resumed time is
only a lower bound. No extrapolation from steps or checkpoint timestamps.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import yaml

from adaptai.config import REPO_ROOT, load_base_config, load_yaml, results_root, selected_lrs_relpath
from adaptai.select_lr import METHODS

SPOT, ON_DEMAND = 2.23, 3.67
RUN = re.compile(r"(full|lora|qlora)_lr[\deE.+-]+_s(\d+)")


def _seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid process training duration: {value!r}")
    return value


def _runtime(path, log):
    last = _seconds(log["train_runtime_s"])
    resumed = bool(log.get("resumed_from"))
    if log.get("steps_this_process") is not None and log.get("optimizer_steps") is not None:
        resumed |= log["steps_this_process"] < log["optimizer_steps"]
    parts = path.with_name("train_runtime_parts.json")
    if not parts.exists():
        return last, resumed
    times = json.loads(parts.read_text())
    if not isinstance(times, list) or not times or times[-1] != last or (resumed and len(times) < 2):
        raise ValueError(f"{parts}: expected all process durations, ending in train_runtime_s={last}.")
    return sum(_seconds(t) for t in times), False


def _cost_row(method, phase, runs, *, incomplete=False):
    seconds = sum(r["seconds"] for r in runs) if runs else None
    return {
        "method": method, "phase": phase, "runs": [r["run_id"] for r in runs], "seconds": seconds,
        "spot_usd": seconds / 3600 * SPOT if runs else None,
        "on_demand_usd": seconds / 3600 * ON_DEMAND if runs else None,
        "lower_bound": bool(runs) and (incomplete or any(r["partial"] for r in runs)),
        "partial_runtime_runs": [r["run_id"] for r in runs if r["partial"]],
    }


def cost_table(root: Path, selected_lrs=None):
    """Sum every logged seed-0 trial and each main run at its selected LR.

    Emit one search-plus-one-run cost per observed main seed, so all such
    prices correspond to real runs. Other LRs at main seeds can be S8 stress
    runs. Smoke, rank and placement ablations are excluded by the run schema.
    """
    cfg = load_base_config()
    search_seed = cfg["training"]["search_seed"]
    main_seeds = cfg["training"]["main_seeds"]
    grids = load_yaml("lr_grids.yaml")
    selected_lrs = selected_lrs or {}
    rows = []
    for method in METHODS:
        search, main = [], []
        seen = set()
        for path in sorted(Path(root).glob(f"{method}_lr*_s*/train_log.json")):
            match = RUN.fullmatch(path.parent.name)
            if not match:
                continue
            log = json.loads(path.read_text())
            seed = int(match[2])
            if log.get("smoke"):
                continue
            if log["method"] != method or log["seed"] != seed:
                raise ValueError(f"{path}: logged method/seed disagrees with run directory.")
            lr = float(log["lr"])
            if seed != search_seed and (seed not in main_seeds or method not in selected_lrs
                                        or lr != float(selected_lrs[method])):
                continue
            if (lr, seed) in seen:
                raise ValueError(f"Duplicate {method} LR={lr}, seed={seed} under {root}")
            seen.add((lr, seed))
            seconds, partial = _runtime(path, log)
            run = {"run_id": path.parent.name, "lr": lr, "seconds": seconds, "partial": partial, "seed": seed}
            (search if seed == search_seed else main).append(run)
        expected = set(grids[method])
        if method in selected_lrs:
            expected.add(float(selected_lrs[method]))  # The winner can be an edge extension.
        missing = sorted(expected - {r["lr"] for r in search})
        search_row = _cost_row(method, "search logged", search)
        search_row["missing_grid_lrs"] = missing
        rows.extend([search_row, _cost_row(method, "main logged", main)])
        for run in sorted(main, key=lambda r: r["seed"]):
            rows.append(_cost_row(method, f"search + seed {run['seed']}", search + [run] if search else [],
                                  incomplete=bool(missing)))
        if not main:
            rows.append(_cost_row(method, "search + one main", []))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, help="one results namespace; supply its --selected-lrs for main runs")
    p.add_argument("--selected-lrs", type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    root = args.results_root or results_root()
    freeze = args.selected_lrs
    if freeze is None and root.resolve() == results_root().resolve():
        default = REPO_ROOT / selected_lrs_relpath()
        freeze = default if default.is_file() else None
    selected = yaml.safe_load(freeze.read_text()) if freeze else None
    rows = cost_table(root, selected)
    if args.json:
        print(json.dumps({"results_root": str(root), "selected_lrs": str(freeze) if freeze else None,
                          "spot_usd_per_h": SPOT, "on_demand_usd_per_h": ON_DEMAND, "rows": rows}, indent=2))
        return 0
    print(f"Training time only | {root} | spot ${SPOT}/h | on-demand ${ON_DEMAND}/h")
    print("method  phase               runs    seconds    spot USD   on-demand USD")
    for row in rows:
        mark = ">=" if row["lower_bound"] else ""
        values = [mark + f"{row[key]:.{digits}f}" if row[key] is not None else "n/a"
                  for key, digits in (("seconds", 2), ("spot_usd", 4), ("on_demand_usd", 4))]
        print(f"{row['method']:7s} {row['phase']:19s} {len(row['runs']):4d} {values[0]:>10} "
              f"{values[1]:>11} {values[2]:>15}")
        if row["partial_runtime_runs"]:
            print("  Missing earlier process time:", ", ".join(row["partial_runtime_runs"]))
        if row.get("missing_grid_lrs"):
            print("  Grid points without training logs:", ", ".join(f"{lr:g}" for lr in row["missing_grid_lrs"]))
    if not selected:
        print("Selected LRs unavailable; main and search-plus-one-run costs pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
