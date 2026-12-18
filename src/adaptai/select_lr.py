"""S5.3: apply the registered learning-rate selection rule to the search runs (seed = search_seed).

Rule (configs/base.yaml lr_selection): highest GSM8K val accuracy (flexible); tie -> lower val loss.
If the winner sits at the edge of what was tried and the method has used fewer than
max_trials_per_method, one more point beyond that edge is allowed (and suggested here).

    python -m adaptai.select_lr            # print the table, write results/search_summary.csv
    python -m adaptai.select_lr --write    # also write configs/selected_lrs.yaml (then commit it)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import yaml

from adaptai.config import REPO_ROOT, load_base_config, results_root, selected_lrs_relpath

METHODS = ("full", "lora", "qlora")


def collect(method: str, seed: int, results_root: Path) -> list[dict[str, Any]]:
    pattern = re.compile(rf"^{method}_lr([0-9.e+-]+)_s{seed}$")  # excludes ablations and smoke runs
    rows = []
    for run_dir in sorted(results_root.iterdir()) if results_root.exists() else []:
        if not pattern.match(run_dir.name):
            continue
        train_log, val = run_dir / "train_log.json", run_dir / "eval" / "gsm8k_val" / "metrics.json"
        if not (train_log.exists() and val.exists()):
            continue
        t, v = json.loads(train_log.read_text()), json.loads(val.read_text())
        if t.get("smoke") or v.get("meta", {}).get("limit") is not None:
            continue
        rows.append({"method": method, "run_id": run_dir.name, "lr": t["lr"], "val_loss": t["val_loss"],
                     "val_acc_flexible": v["accuracy_flexible"], "val_acc_strict": v["accuracy_strict"],
                     "train_runtime_s": t["train_runtime_s"]})
    return sorted(rows, key=lambda r: r["lr"])


def select(rows: list[dict[str, Any]], max_trials: int) -> dict[str, Any]:
    best = min(rows, key=lambda r: (-r["val_acc_flexible"], r["val_loss"]))
    lrs = [r["lr"] for r in rows]
    edge = None
    if len(rows) < max_trials:
        if best["lr"] == min(lrs):
            edge = {"side": "low", "suggested_lr": best["lr"] / 2}
        elif best["lr"] == max(lrs):
            edge = {"side": "high", "suggested_lr": best["lr"] * 2}
    return {"best": best, "n_trials": len(rows), "edge_extension": edge}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m adaptai.select_lr")
    p.add_argument("--write", action="store_true", help="write configs/selected_lrs.yaml")
    p.add_argument("--results-root", type=Path, default=None)
    args = p.parse_args(argv)
    args.results_root = args.results_root or results_root()

    cfg = load_base_config()
    seed, rule = cfg["training"]["search_seed"], cfg["lr_selection"]
    all_rows, choices, blocked = [], {}, []
    for method in METHODS:
        rows = collect(method, seed, args.results_root)
        all_rows += rows
        if not rows:
            blocked.append(f"{method}: no completed search runs")
            continue
        sel = select(rows, rule["max_trials_per_method"])
        choices[method] = sel["best"]["lr"]
        for r in rows:
            mark = "  <- best" if r is sel["best"] else ""
            print(f"{method:6s} lr={r['lr']:<8g} val_acc={r['val_acc_flexible']:.4f} "
                  f"(strict {r['val_acc_strict']:.4f}) val_loss={r['val_loss']:.4f}{mark}")
        if sel["edge_extension"]:
            e = sel["edge_extension"]
            blocked.append(f"{method}: best LR is at the {e['side']} edge after {sel['n_trials']} trials; "
                           f"run one more at lr={e['suggested_lr']:g} (scripts/run_search.sh {method} {e['suggested_lr']:g})")
    if all_rows:
        out = args.results_root / "search_summary.csv"
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    for message in blocked:
        print("PENDING:", message)
    if args.write:
        if blocked:
            raise SystemExit("Not writing configs/selected_lrs.yaml until every PENDING item is resolved.")
        path = REPO_ROOT / selected_lrs_relpath()
        path.write_text("# S5.3: chosen by `python -m adaptai.select_lr` on GSM8K val (seed "
                        f"{seed}). Commit before any final evaluation.\n" + yaml.safe_dump(choices))
        print(f"Wrote {path}: {choices}. Commit it before running scripts/run_main.sh.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
