"""S9.3–S9.4: results tables, hypothesis verdicts and figures for the AdaptAI study.

    python -m adaptai.report            # main study: seeds 1-3 at the committed selected LRs, GSM8K test
    python -m adaptai.report --search   # LR-search runs: seed 0 at each method's val-selected LR, GSM8K val

Everything is written under the selected results namespace in report/<main|search>/ (override with --out):
    report.md              all tables, verdicts, the runs used and any warnings
    main_table.md/.csv     S9.3 table 1: bf16 base, NF4 base, Full, LoRA, QLoRA × outcomes
    pairwise.md/.csv       S9.3 table 2: method differences with the §1 rule, recovery and H1/H2 verdicts
    decomposition.csv      QLoRA = compression (NF4 − bf16) + fine-tuning (QLoRA − NF4)
    mmlu_subjects.csv      per-subject MMLU Δ vs the bf16 base
    efficiency.csv         peak memory and sec/step from train_log.json
    search_grid.csv        (--search) every search run's GSM8K val Δ vs the bf16 base
    fig_*.png              S9.4 figures
    summary.json           the same numbers, machine-readable
Missing runs, tasks or seeds are shown as n/a and listed in report.md; the report never stops on them.
Δ is always vs the bf16 base, in percentage points, with the paired bootstrap 95% CI from
adaptai.stats (B = 10,000, RNG seed 2026). "± x" is the sample std (ddof = 1) over seeds.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from adaptai.config import REPO_ROOT, load_yaml
from adaptai.stats import (
    N_BOOT, RNG_SEED, Interval, ItemMismatchError, JointBootstrap, ModelRuns, check_same_items,
    load_eval, mmlu_groups, qlora_decomposition, recovery_ratio, similarity,
)

DEFAULT_VARIANT = "gsm8k_filtered"
METHODS = ("full", "lora", "qlora")
MODELS = ("bf16", "nf4") + METHODS
LABELS = {"bf16": "bf16 base", "nf4": "NF4 base", "bf16_hf": "bf16 base (HF)", "full": "Full FT", "lora": "LoRA", "qlora": "QLoRA"}
BASE_DIRS = {"bf16": "base_bf16", "nf4": "base_nf4"}


@dataclass(frozen=True)
class Outcome:
    key: str
    task: str       # "gsm8k" is replaced by the study's GSM8K split (gsm8k_test / gsm8k_val)
    metric: str
    label: str


OUTCOMES = (
    Outcome("gsm8k_flexible", "gsm8k", "flexible", "GSM8K flexible"),
    Outcome("gsm8k_strict", "gsm8k", "strict", "GSM8K strict"),
    Outcome("gsm8k_parse_fail", "gsm8k", "parse_fail", "GSM8K parse failures"),
    Outcome("mmlu_math", "mmlu", "math", "MMLU math"),
    Outcome("mmlu_college_math", "mmlu", "college_mathematics", "MMLU college math"),
    Outcome("mmlu_non_math", "mmlu", "non_math", "MMLU non-math"),
    Outcome("hellaswag", "hellaswag", "accuracy", "HellaSwag"),
)
BY_KEY = {o.key: o for o in OUTCOMES}
PAIRWISE_OUTCOMES = ("gsm8k_flexible", "mmlu_non_math", "hellaswag", "mmlu_math", "mmlu_college_math")
PAIRS = (("full", "lora"), ("full", "qlora"), ("qlora", "lora"))
DECOMP_OUTCOMES = ("gsm8k_flexible", "mmlu_math", "mmlu_non_math", "hellaswag")

# Light-mode categorical slots 1-3 (validated all-pairs) for the methods; neutral grays for the bases.
COLORS = {"full": "#2a78d6", "lora": "#eb6834", "qlora": "#1baf7a", "nf4": "#8a8985", "bf16": "#52514e"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
RUN_RE = re.compile(r"^(full|lora|qlora)_lr([0-9.e+-]+)_s(\d+)$")  # excludes ablations and smoke runs


# --------------------------------------------------------------------------------------------
# Discovering runs
# --------------------------------------------------------------------------------------------

@dataclass
class Study:
    label: str
    gsm8k_task: str
    results_root: Path
    variant_root: Path
    run_dirs: dict[str, dict[Any, Path]]   # model -> {seed (None for bases): run folder}
    seeds: list[int]
    lrs: dict[str, float]
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def task(self, outcome: Outcome) -> str:
        return self.gsm8k_task if outcome.task == "gsm8k" else outcome.task


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def find_runs(variant_root: Path, method: str, lr: float, seeds: list[int]) -> dict[int, Path]:
    """Run folders ``<method>_lr*_s<seed>`` whose train_log.json has this LR (matched numerically)."""
    found: dict[int, Path] = {}
    if not variant_root.is_dir():
        return found
    for d in sorted(variant_root.iterdir()):
        m = RUN_RE.match(d.name)
        if not (d.is_dir() and m and m.group(1) == method and int(m.group(3)) in seeds):
            continue
        log = _read_json(d / "train_log.json") or {}
        if log.get("smoke"):
            continue
        run_lr = log.get("lr")
        if run_lr is None:
            try:
                run_lr = float(m.group(2))
            except ValueError:
                continue
        if math.isclose(float(run_lr), lr, rel_tol=1e-6):
            found[int(m.group(3))] = d
    return found


def selected_lrs_path(variant: str | None) -> Path:
    rel = f"configs/variants/{variant}.selected_lrs.yaml" if variant else "configs/selected_lrs.yaml"
    return REPO_ROOT / rel


def search_selected_lrs(variant_root: Path, notes: list[str]) -> dict[str, float]:
    """Each method's LR by the registered val rule (adaptai.select_lr) among the search runs so far."""
    from adaptai.select_lr import collect, select

    cfg = load_yaml("base.yaml")
    seed, max_trials = cfg["training"]["search_seed"], cfg["lr_selection"]["max_trials_per_method"]
    lrs = {}
    for method in METHODS:
        try:
            rows = collect(method, seed, variant_root)
        except (KeyError, ValueError, OSError) as e:
            notes.append(f"{LABELS[method]}: could not read the search runs ({type(e).__name__}: {e}).")
            continue
        if not rows:
            notes.append(f"{LABELS[method]}: no completed search runs yet.")
            continue
        sel = select(rows, max_trials)
        lrs[method] = sel["best"]["lr"]
        extra = " (best LR at the grid edge; an edge point is still allowed)" if sel["edge_extension"] else ""
        notes.append(f"{LABELS[method]}: LR {lrs[method]:g} chosen on GSM8K val among {len(rows)} search "
                     f"run(s){extra}.")
    return lrs


def discover(results_root: Path, variant: str | None, search: bool = False, seeds: list[int] | None = None,
             lrs: dict[str, float] | None = None, gsm8k_split: str | None = None,
             selected_lrs: Path | None = None) -> Study:
    cfg = load_yaml("base.yaml")
    variant_root = results_root / "variants" / variant if variant else results_root
    notes: list[str] = []
    if seeds is None:
        seeds = [cfg["training"]["search_seed"]] if search else list(cfg["training"]["main_seeds"])
    if lrs is None:
        if search:
            lrs = search_selected_lrs(variant_root, notes)
        else:
            path = selected_lrs or selected_lrs_path(variant)
            if path.exists():
                lrs = {k: float(v) for k, v in (yaml.safe_load(path.read_text()) or {}).items() if k in METHODS}
                notes.append(f"Selected LRs from {_rel(path)}: " +
                             ", ".join(f"{LABELS[k]} {v:g}" for k, v in lrs.items()) + ".")
            else:
                lrs = {}
                notes.append(f"{_rel(path)} is not committed yet, so the method rows are n/a.")
    split = gsm8k_split or ("val" if search else "test")
    run_dirs: dict[str, dict[Any, Path]] = {}
    for model, folder in BASE_DIRS.items():
        d = variant_root / folder
        run_dirs[model] = {None: d} if d.is_dir() else {}
        if not d.is_dir():
            notes.append(f"{LABELS[model]}: {_rel(d)} not found.")
    run_dirs["bf16_hf"] = run_dirs["bf16"]
    for method in METHODS:
        run_dirs[method] = find_runs(variant_root, method, lrs[method], seeds) if method in lrs else {}
        if method in lrs and len(run_dirs[method]) < len(seeds):
            missing = sorted(set(seeds) - set(run_dirs[method]))
            notes.append(f"{LABELS[method]} at LR {lrs[method]:g}: no run folder for seed(s) {missing}.")
    label = "search" if search else "main"
    return Study(label, f"gsm8k_{split}", results_root, variant_root, run_dirs, seeds, lrs, notes)


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------------------------
# Loading and bootstrapping one outcome
# --------------------------------------------------------------------------------------------

def load_task(study: Study, task: str) -> dict[str, ModelRuns]:
    """Every model with complete results for ``task`` (seeds with partial or missing evals are skipped)."""
    out: dict[str, ModelRuns] = {}
    for model in (MODELS + ("bf16_hf",) if task.startswith("gsm8k") else MODELS):
        dirs, seeds = [], []
        for seed, run_dir in sorted(study.run_dirs.get(model, {}).items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
            ev = run_dir / "eval" / (task + "_hf" if model == "bf16_hf" else task)
            metrics = _read_json(ev / "metrics.json")
            if metrics is None or not (ev / "predictions.jsonl").exists():
                continue
            if (metrics.get("meta") or {}).get("limit") is not None:
                study.warnings.append(f"{_rel(ev)}: partial evaluation (limit set); skipped.")
                continue
            dirs.append(ev)
            seeds.append(seed)
        if not dirs:
            expected_missing = study.label == "search" and not task.startswith("gsm8k")
            if model in METHODS and study.run_dirs.get(model) and not expected_missing:
                study.warnings.append(f"{LABELS[model]} {task}: run folder(s) exist but no completed evaluation.")
            continue
        try:
            out[model] = ModelRuns.from_dirs(model, dirs, seeds)
        except Exception as e:  # unreadable or inconsistent files
            study.warnings.append(f"{LABELS[model]} {task}: could not load ({e}); shown as n/a.")
            continue
        expected = 1 if model in BASE_DIRS else len(study.seeds)
        if model in METHODS and len(dirs) < expected:
            study.warnings.append(f"{LABELS[model]} {task}: {len(dirs)} of {expected} seeds available "
                                  f"(seeds {list(out[model].seeds)}).")
    # Drop any model whose items differ from the reference (bf16 if present).
    if out:
        ref_name = "bf16" if "bf16" in out else next(iter(out))
        ref = out[ref_name].evals[0]
        for model in list(out):
            try:
                for ev in out[model].evals:
                    check_same_items(ref, ev)
            except ItemMismatchError as e:
                study.warnings.append(f"ITEM MISMATCH, {LABELS[model]} {task} excluded: {e}")
                del out[model]
    return out


@dataclass
class OutcomeResult:
    outcome: Outcome
    task: str
    jb: JointBootstrap | None
    models: list[str]

    def has(self, *models: str) -> bool:
        return self.jb is not None and all(m in self.models for m in models)


def bf16_reference(task: str, model: str) -> str:
    return "bf16_hf" if task.startswith("gsm8k") and model in ("nf4", "qlora") else "bf16"


def bootstrap_outcome(study: Study, outcome: Outcome, runs: dict[str, ModelRuns], n_boot: int,
                      rng_seed: int) -> OutcomeResult:
    task = study.task(outcome)
    if not runs:
        return OutcomeResult(outcome, task, None, [])
    try:
        jb = JointBootstrap(runs, outcome.metric, n_boot, rng_seed)
    except (KeyError, ValueError) as e:
        study.warnings.append(f"{outcome.label}: {e}; shown as n/a.")
        return OutcomeResult(outcome, task, None, [])
    if not jb.seeds_paired:
        study.warnings.append(f"{outcome.label}: methods have different seed sets, so seeds were resampled "
                              "independently per method (not paired).")
    return OutcomeResult(outcome, task, jb, list(runs))


# --------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------

NA = "n/a"


def pct(x: float | None, digits: int = 1) -> str:
    return NA if x is None else f"{100 * x:.{digits}f}"


def cell(res: OutcomeResult, model: str) -> dict[str, Any]:
    """Numbers for one main-table cell (proportions; None when unavailable)."""
    out = {"model": model, "outcome": res.outcome.key, "task": res.task, "metric": res.outcome.metric,
           "n_seeds": 0, "seeds": "", "n_items": None, "mean": None, "std": None, "seed_range": None,
           "delta": None, "ci_low": None, "ci_high": None}
    if not res.has(model):
        return out
    jb = res.jb
    seeds = jb.models[model].seeds
    out.update(n_seeds=len(seeds), seeds=" ".join("base" if s is None else str(s) for s in seeds),
               n_items=jb.n_items, mean=jb.mean(model), std=jb.std(model), seed_range=jb.seed_range(model))
    reference = bf16_reference(res.task, model)
    if model != "bf16" and res.has(reference):
        d = jb.delta(model, reference)
        out.update(delta=d.point, ci_low=d.low, ci_high=d.high)
    return out


def cell_md(c: dict[str, Any]) -> str:
    if c["mean"] is None:
        return NA
    text = pct(c["mean"])
    if c["std"] is not None:
        text += f" ± {pct(c['std'])}"
    elif c["model"] in METHODS:
        text += " (1 seed)"
    if c["model"] != "bf16":
        text += "<br>Δ " + (NA if c["delta"] is None else Interval(c["delta"], c["ci_low"], c["ci_high"]).pp())
    return text


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def _pp_or_none(x: float | None) -> float | None:
    return None if x is None else 100 * x


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------

def main_table(results: dict[str, OutcomeResult]) -> tuple[str, list[dict[str, Any]]]:
    header = ["Model"] + [results[o.key].outcome.label for o in OUTCOMES]
    rows_md, rows_csv = [], []
    for model in MODELS:
        row = [LABELS[model]]
        for o in OUTCOMES:
            c = cell(results[o.key], model)
            row.append(cell_md(c))
            rows_csv.append({"model": model, "outcome": o.key, "task": c["task"], "metric": c["metric"],
                             "n_seeds": c["n_seeds"], "seeds": c["seeds"], "n_items": c["n_items"],
                             "mean_pct": _pp_or_none(c["mean"]), "std_pct": _pp_or_none(c["std"]),
                             "seed_range_pp": _pp_or_none(c["seed_range"]),
                             "delta_pp": _pp_or_none(c["delta"]), "ci_low_pp": _pp_or_none(c["ci_low"]),
                             "ci_high_pp": _pp_or_none(c["ci_high"])})
        rows_md.append(row)
    return md_table(header, rows_md), rows_csv


def rule_summary(res: OutcomeResult, a: str, b: str) -> dict[str, Any]:
    row = {"outcome": res.outcome.key, "task": res.task, "a": a, "b": b, "n_seeds_a": None, "n_seeds_b": None,
           "delta_pp": None, "ci_low_pp": None, "ci_high_pp": None, "seed_range_a_pp": None,
           "seed_range_b_pp": None, "beyond_seed_range": None, "ci_excludes_zero": None, "result": NA}
    if not res.has(a, b):
        return row
    r = res.jb.rule(a, b)
    row.update(n_seeds_a=r.n_seeds_a, n_seeds_b=r.n_seeds_b, delta_pp=100 * r.delta.point,
               ci_low_pp=100 * r.delta.low, ci_high_pp=100 * r.delta.high, seed_range_a_pp=100 * r.range_a,
               seed_range_b_pp=100 * r.range_b, beyond_seed_range=r.beyond_seed_range,
               ci_excludes_zero=r.ci_excludes_zero,
               result=("real: " + (f"{LABELS[a]} > {LABELS[b]}" if r.delta.point > 0 else f"{LABELS[a]} < {LABELS[b]}"))
               if r.real else "not a real difference")
    return row


def pairwise_table(results: dict[str, OutcomeResult]) -> tuple[str, list[dict[str, Any]]]:
    rows, md_rows = [], []
    for key in PAIRWISE_OUTCOMES:
        res = results[key]
        for a, b in PAIRS:
            row = rule_summary(res, a, b)
            rows.append(row)
            if row["delta_pp"] is None:
                md_rows.append([res.outcome.label, f"{LABELS[a]} − {LABELS[b]}", NA, NA, NA, NA, NA])
                continue
            d = Interval(row["delta_pp"] / 100, row["ci_low_pp"] / 100, row["ci_high_pp"] / 100)
            md_rows.append([res.outcome.label, f"{LABELS[a]} − {LABELS[b]}", d.pp(),
                            f"{row['seed_range_a_pp']:.1f} / {row['seed_range_b_pp']:.1f}",
                            "yes" if row["beyond_seed_range"] else "no",
                            "yes" if row["ci_excludes_zero"] else "no", row["result"]])
    header = ["Outcome", "Comparison (A − B)", "Δ pp [95% CI]", "Seed range A / B (pp)",
              "|Δ| > range", "CI excludes 0", "§1 rule"]
    return md_table(header, md_rows), rows


def verdicts(results: dict[str, OutcomeResult]) -> tuple[str, dict[str, Any]]:
    """H1 and H2 verdicts (S9.2) as markdown lines plus a dict for summary.json."""
    g = results["gsm8k_flexible"]
    lines, out = [], {}

    def better(res: OutcomeResult, a: str, b: str, want_positive: bool) -> str:
        if not res.has(a, b):
            return NA
        r = res.jb.rule(a, b)
        if not r.real:
            return "no (not a real difference)"
        return "yes" if (r.delta.point > 0) == want_positive else "no (real difference in the other direction)"

    lines.append("**H1: learning (GSM8K flexible Δ)**")
    for m in ("lora", "qlora"):
        v = better(g, "full", m, True)
        out[f"H1_full_gt_{m}"] = v
        lines.append(f"- Full FT > {LABELS[m]} (§1 rule): {v}")
    for m in ("lora", "qlora"):
        key = f"H1_recovery_{m}"
        reference = bf16_reference(g.task, m)
        if not g.has("bf16", reference, "full", m):
            out[key] = {"verdict": NA}
            lines.append(f"- Large recovery, {LABELS[m]} (ratio ≥ 80%): {NA}")
            continue
        jb = g.jb
        rec = recovery_ratio(jb.delta_reps(m, reference), jb.delta_reps("full", "bf16"),
                             jb.delta(m, reference), jb.delta("full", "bf16"))
        raw = f"Δ {LABELS[m]} {rec.delta_method.pp()} pp; Δ Full FT {rec.delta_full.pp()} pp"
        if rec.defined:
            r = rec.ratio
            lines.append(f"- Large recovery, {LABELS[m]}: ratio {100 * r.point:.0f}% "
                         f"[{100 * r.low:.0f}%, {100 * r.high:.0f}%] → **{rec.verdict}** ({raw}; "
                         f"{rec.n_dropped} of {rec.n_dropped + rec.n_used} replicates dropped with Full Δ ≤ 0)")
            out[key] = {"verdict": rec.verdict, "ratio": r.point, "ci": [r.low, r.high],
                        "dropped_replicates": rec.n_dropped}
        else:
            lines.append(f"- Large recovery, {LABELS[m]}: **undefined** ({rec.reason}); raw: {raw}")
            out[key] = {"verdict": "undefined", "reason": rec.reason}
    if g.has("qlora", "lora"):
        d = g.jb.delta("qlora", "lora")
        v = similarity(d)
        lines.append(f"- QLoRA ≈ LoRA (95% CI of QLoRA − LoRA within ±2 pp): {d.pp()} pp → **{v}**")
        out["H1_qlora_similar_lora"] = {"verdict": v, "delta": d.point, "ci": [d.low, d.high]}
    else:
        lines.append(f"- QLoRA ≈ LoRA (±2 pp): {NA}")
        out["H1_qlora_similar_lora"] = {"verdict": NA}
    lines.append("")
    lines.append("**H2: forgetting (Full FT Δ below the adapter Δ)**")
    for key in ("mmlu_non_math", "hellaswag"):
        for m in ("lora", "qlora"):
            v = better(results[key], "full", m, False)
            out[f"H2_{key}_full_below_{m}"] = v
            lines.append(f"- {results[key].outcome.label}: Full FT < {LABELS[m]} (§1 rule): {v}")
    return "\n".join(lines), out


def decomposition_rows(results: dict[str, OutcomeResult]) -> tuple[str, list[dict[str, Any]]]:
    rows, md_rows = [], []
    for key in DECOMP_OUTCOMES:
        res = results[key]
        parts: dict[str, Interval | None] = {"compression": None, "finetuning": None, "total": None}
        reference = bf16_reference(res.task, "qlora")
        if res.has(reference, "nf4", "qlora"):
            dec = qlora_decomposition(res.jb, bf16=reference)
            parts = {"compression": dec.compression, "finetuning": dec.finetuning, "total": dec.total}
        elif res.has(reference, "nf4"):
            parts["compression"] = res.jb.delta("nf4", reference)
        for part, iv in parts.items():
            rows.append({"outcome": key, "component": part,
                         "delta_pp": None if iv is None else 100 * iv.point,
                         "ci_low_pp": None if iv is None else 100 * iv.low,
                         "ci_high_pp": None if iv is None else 100 * iv.high})
        md_rows.append([res.outcome.label] + [NA if iv is None else iv.pp() for iv in parts.values()])
    header = ["Outcome", "Compression (NF4 − bf16)", "Fine-tuning (QLoRA − NF4)", "Total (QLoRA − bf16)"]
    return md_table(header, md_rows), rows


def subject_rows(study: Study, mmlu_runs: dict[str, ModelRuns], n_boot: int, rng_seed: int) -> list[dict[str, Any]]:
    rows = []
    if "bf16" not in mmlu_runs:
        return rows
    groups = mmlu_groups()
    present = set(mmlu_runs["bf16"].evals[0].subjects.tolist())
    for group, subjects in (("math", groups["math"]), ("non_math", groups["non_math"])):
        for subject in subjects:
            if subject not in present:
                study.warnings.append(f"MMLU {subject}: not in the bf16 base results.")
                continue
            try:
                jb = JointBootstrap(mmlu_runs, subject, n_boot, rng_seed)
            except (KeyError, ValueError) as e:
                study.warnings.append(f"MMLU {subject}: {e}")
                continue
            for model in mmlu_runs:
                if model == "bf16":
                    continue
                d = jb.delta(model, "bf16")
                rows.append({"group": group, "subject": subject, "model": model, "n_items": jb.n_items,
                             "n_seeds": len(mmlu_runs[model].seeds), "bf16_pct": 100 * jb.mean("bf16"),
                             "mean_pct": 100 * jb.mean(model), "delta_pp": 100 * d.point,
                             "ci_low_pp": 100 * d.low, "ci_high_pp": 100 * d.high})
    return rows


def efficiency_rows(study: Study) -> list[dict[str, Any]]:
    keys = ("peak_memory_allocated_gib", "peak_memory_reserved_gib", "sec_per_step", "train_runtime_s",
            "wall_time_s")
    rows = []
    for method in METHODS:
        logs = [(s, _read_json(d / "train_log.json")) for s, d in sorted(study.run_dirs.get(method, {}).items())]
        logs = [(s, log) for s, log in logs if log]
        row: dict[str, Any] = {"method": method, "lr": study.lrs.get(method), "n_runs": len(logs),
                               "seeds": " ".join(str(s) for s, _ in logs),
                               "trainable_params": logs[0][1].get("trainable_params") if logs else None,
                               "resumed_runs": sum(1 for _, log in logs if log.get("resumed_from"))}
        for k in keys:
            vals = [float(log[k]) for _, log in logs if log.get(k) is not None]
            row[f"{k}_mean"] = float(np.mean(vals)) if vals else None
            row[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        rows.append(row)
    return rows


def search_grid(study: Study, n_boot: int, rng_seed: int) -> list[dict[str, Any]]:
    """Every seed-0 search run in the variant: GSM8K val flexible Δ vs the bf16 base."""
    from adaptai.select_lr import collect

    rows = []
    base_dir = study.run_dirs.get("bf16", {}).get(None)
    bases = {}
    for ref, folder in (("bf16", "gsm8k_val"), ("bf16_hf", "gsm8k_val_hf")):
        if base_dir and (base_dir / "eval" / folder / "predictions.jsonl").exists():
            bases[ref] = ModelRuns.from_dirs(ref, [base_dir / "eval" / folder], [None])
    for method in METHODS:
        try:
            search_rows = collect(method, study.seeds[0], study.variant_root)
        except (KeyError, ValueError, OSError) as e:
            study.warnings.append(f"search grid {method}: {type(e).__name__}: {e}")
            continue
        for r in search_rows:
            ev = study.variant_root / r["run_id"] / "eval" / "gsm8k_val"
            row = {"method": method, "run_id": r["run_id"], "lr": r["lr"], "val_loss": r["val_loss"],
                   "val_flexible_pct": 100 * r["val_acc_flexible"], "val_strict_pct": 100 * r["val_acc_strict"],
                   "selected": math.isclose(r["lr"], study.lrs.get(method, -1.0), rel_tol=1e-6),
                   "delta_pp": None, "ci_low_pp": None, "ci_high_pp": None}
            reference = bf16_reference("gsm8k_val", method)
            if reference not in bases:
                rows.append(row)
                continue
            try:
                jb = JointBootstrap({"run": ModelRuns.from_dirs(method, [ev], [study.seeds[0]]), "bf16": bases[reference]},
                                    "flexible", n_boot, rng_seed)
                d = jb.delta("run", "bf16")
                row.update(delta_pp=100 * d.point, ci_low_pp=100 * d.low, ci_high_pp=100 * d.high)
            except Exception as e:
                study.warnings.append(f"search grid {r['run_id']}: {e}")
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------
# Figures (matplotlib, PNG)
# --------------------------------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "legend.frameon": False,
    })
    return plt


def _empty_note(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=INK_2, fontsize=9, wrap=True)


def fig_learning_forgetting(study: Study, results: dict[str, OutcomeResult], path: Path) -> None:
    plt = _plt()
    g, f = results["gsm8k_flexible"], results["mmlu_non_math"]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.axhline(0, color=INK_2, lw=0.8, zorder=2)
    ax.axvline(0, color=INK_2, lw=0.8, zorder=2)
    plotted = 0
    if g.has("bf16") and f.has("bf16"):
        fb = f.jb.mean("bf16")
        ax.scatter([0], [0], marker="s", s=60, color=COLORS["bf16"], edgecolor=SURFACE, lw=1.5, zorder=3)
        ax.annotate("bf16 base", (0, 0), xytext=(6, 6), textcoords="offset points", color=INK_2, fontsize=9)
        if g.has("nf4", "bf16_hf") and f.has("nf4"):
            x, y = 100 * (g.jb.mean("nf4") - g.jb.mean("bf16_hf")), 100 * (f.jb.mean("nf4") - fb)
            ax.scatter([x], [y], marker="D", s=55, color=COLORS["nf4"], edgecolor=SURFACE, lw=1.5, zorder=3)
            ax.annotate("NF4 base", (x, y), xytext=(6, -12), textcoords="offset points", color=INK_2, fontsize=9)
        for m in METHODS:
            reference = bf16_reference(g.task, m)
            if not (g.has(m, reference) and f.has(m)):
                continue
            gs = dict(zip(g.jb.models[m].seeds, g.jb.seed_scores(m)))
            fs = dict(zip(f.jb.models[m].seeds, f.jb.seed_scores(m)))
            common = [s for s in gs if s in fs]
            if not common:
                continue
            xs = [100 * (gs[s] - g.jb.mean(reference)) for s in common]
            ys = [100 * (fs[s] - fb) for s in common]
            ax.scatter(xs, ys, s=70, color=COLORS[m], edgecolor=SURFACE, lw=1.5, zorder=4,
                       label=f"{LABELS[m]} ({len(common)} seed{'s' if len(common) > 1 else ''})")
            plotted += len(common)
    if plotted == 0:
        _empty_note(ax, "No fine-tuned run has both GSM8K and MMLU non-math results yet.")
    else:
        ax.legend(loc="best")
    ax.margins(0.2)
    split = study.gsm8k_task.replace("gsm8k_", "")
    ax.set_xlabel(f"GSM8K {split} Δ vs bf16 base (pp, flexible)")
    ax.set_ylabel("MMLU non-math Δ vs bf16 base (pp)")
    ax.set_title("Learning vs forgetting (one point per seed)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_subjects(rows: list[dict[str, Any]], path: Path) -> None:
    plt = _plt()
    subjects = list(dict.fromkeys(r["subject"] for r in rows))
    models = [m for m in ("nf4",) + METHODS if any(r["model"] == m for r in rows)]
    fig, ax = plt.subplots(figsize=(7.2, max(3.0, 0.42 * max(len(subjects), 1) * max(len(models), 1) ** 0.5 + 1.2)))
    if not rows:
        _empty_note(ax, "No MMLU results to compare with the bf16 base.")
    else:
        height = 0.8 / len(models)
        for j, m in enumerate(models):
            by = {r["subject"]: r for r in rows if r["model"] == m}
            ys = [i + (j - (len(models) - 1) / 2) * height for i, s in enumerate(subjects) if s in by]
            vals = [by[s]["delta_pp"] for s in subjects if s in by]
            lo = [by[s]["delta_pp"] - by[s]["ci_low_pp"] for s in subjects if s in by]
            hi = [by[s]["ci_high_pp"] - by[s]["delta_pp"] for s in subjects if s in by]
            ax.barh(ys, vals, height=height * 0.9, color=COLORS[m], label=LABELS[m], zorder=3)
            ax.errorbar(vals, ys, xerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=0.8, capsize=0, zorder=4)
        ax.set_yticks(range(len(subjects)))
        ax.set_yticklabels([s.replace("_", " ") for s in subjects])
        ax.invert_yaxis()
        n_math = sum(1 for s in subjects if any(r["subject"] == s and r["group"] == "math" for r in rows))
        if 0 < n_math < len(subjects):
            ax.axhline(n_math - 0.5, color=INK_2, lw=0.8, ls="--")
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower right")
    ax.set_xlabel("Δ accuracy vs bf16 base (pp), 95% CI")
    ax.set_title("MMLU per subject (math above the dashed line)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_efficiency(rows: list[dict[str, Any]], path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
    have = [r for r in rows if r["n_runs"]]
    panels = (("peak_memory_allocated_gib", "Peak memory allocated (GiB)"), ("sec_per_step", "Seconds per optimizer step"))
    for ax, (k, title) in zip(axes, panels):
        by = {r["method"]: r for r in have if r[f"{k}_mean"] is not None}
        if not by:
            _empty_note(ax, "No train_log.json yet.")
        x = np.arange(len(METHODS))  # one fixed slot per method, n/a when missing
        for xi, m in zip(x, METHODS):
            if m not in by:
                ax.annotate("n/a", (xi, 0), xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=9, color=INK_2)
                continue
            v, err = by[m][f"{k}_mean"], by[m][f"{k}_std"] or 0.0
            ax.bar([xi], [v], width=0.6, color=COLORS[m], zorder=3)
            ax.errorbar([xi], [v], yerr=[err], fmt="none", ecolor=INK_2, elinewidth=0.8, zorder=4)
            ax.annotate(f"{v:.1f}" if v >= 10 else f"{v:.2f}", (xi, v + err), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{LABELS[m]}\n(n={by[m]['n_runs'] if m in by else 0})" for m in METHODS])
        ax.set_xlim(-0.6, len(METHODS) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left")
    fig.suptitle("Training cost from train_log.json (the S7.1 benchmark is the controlled measurement)",
                 fontsize=9, color=INK_2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_decomposition(rows: list[dict[str, Any]], path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    parts = (("compression", "Compression (NF4 − bf16)", COLORS["nf4"]),
             ("finetuning", "Fine-tuning (QLoRA − NF4)", COLORS["qlora"]),
             ("total", "Total (QLoRA − bf16)", "#6250d6"))
    outcomes = [o for o in DECOMP_OUTCOMES if any(r["outcome"] == o and r["delta_pp"] is not None for r in rows)]
    if not outcomes:
        _empty_note(ax, "Needs the bf16 and NF4 bases (and QLoRA for the fine-tuning part).")
    else:
        width = 0.26
        for j, (part, label, color) in enumerate(parts):
            by = {r["outcome"]: r for r in rows if r["component"] == part and r["delta_pp"] is not None}
            xs = [i + (j - 1) * width for i, o in enumerate(outcomes) if o in by]
            if not xs:
                continue
            vals = [by[o]["delta_pp"] for o in outcomes if o in by]
            err = [[by[o]["delta_pp"] - by[o]["ci_low_pp"] for o in outcomes if o in by],
                   [by[o]["ci_high_pp"] - by[o]["delta_pp"] for o in outcomes if o in by]]
            ax.bar(xs, vals, width=width * 0.9, color=color, label=label, zorder=3)
            ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor=INK_2, elinewidth=0.8, zorder=4)
        ax.set_xticks(range(len(outcomes)))
        ax.set_xticklabels([BY_KEY[o].label for o in outcomes])
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="best", fontsize=9)
    ax.set_ylabel("Δ vs bf16 base (pp), 95% CI")
    ax.set_title("QLoRA decomposition", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------

def build_report(study: Study, out_dir: Path, n_boot: int = N_BOOT, rng_seed: int = RNG_SEED,
                 figures: bool = True) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    task_runs: dict[str, dict[str, ModelRuns]] = {}
    results: dict[str, OutcomeResult] = {}
    for o in OUTCOMES:
        task = study.task(o)
        if task not in task_runs:
            task_runs[task] = load_task(study, task)
        results[o.key] = bootstrap_outcome(study, o, task_runs[task], n_boot, rng_seed)

    main_md, main_csv = main_table(results)
    pair_md, pair_csv = pairwise_table(results)
    verdict_md, verdict_json = verdicts(results)
    dec_md, dec_csv = decomposition_rows(results)
    subj_csv = subject_rows(study, task_runs.get("mmlu", {}), n_boot, rng_seed)
    eff_csv = efficiency_rows(study)
    grid_csv = search_grid(study, n_boot, rng_seed) if study.label == "search" else []

    (out_dir / "main_table.md").write_text(main_md + "\n")
    write_csv(out_dir / "main_table.csv", main_csv)
    (out_dir / "pairwise.md").write_text(pair_md + "\n\n" + verdict_md + "\n")
    write_csv(out_dir / "pairwise.csv", pair_csv)
    write_csv(out_dir / "decomposition.csv", dec_csv)
    write_csv(out_dir / "mmlu_subjects.csv", subj_csv)
    write_csv(out_dir / "efficiency.csv", eff_csv)
    if study.label == "search":
        write_csv(out_dir / "search_grid.csv", grid_csv)

    fig_files = []
    if figures:
        jobs = (("fig_learning_vs_forgetting.png", lambda p: fig_learning_forgetting(study, results, p)),
                ("fig_mmlu_subjects.png", lambda p: fig_subjects(subj_csv, p)),
                ("fig_efficiency.png", lambda p: fig_efficiency(eff_csv, p)),
                ("fig_qlora_decomposition.png", lambda p: fig_decomposition(dec_csv, p)))
        for name, job in jobs:
            try:
                job(out_dir / name)
                fig_files.append(name)
            except ImportError:
                study.warnings.append("matplotlib is not installed; figures skipped.")
                break
            except Exception as e:  # a figure must never stop the report
                study.warnings.append(f"{name}: {type(e).__name__}: {e}")

    md = render_markdown(study, results, main_md, pair_md, verdict_md, dec_md, subj_csv, eff_csv, grid_csv,
                         fig_files, n_boot, rng_seed)
    (out_dir / "report.md").write_text(md)
    summary = {"study": study.label, "gsm8k_task": study.gsm8k_task, "seeds": study.seeds, "lrs": study.lrs,
               "n_boot": n_boot, "rng_seed": rng_seed,
               "runs": {m: {str(s): _rel(d) for s, d in runs.items()} for m, runs in study.run_dirs.items()},
               "main_table": main_csv, "pairwise": pair_csv, "verdicts": verdict_json,
               "decomposition": dec_csv, "efficiency": eff_csv, "search_grid": grid_csv,
               "notes": study.notes, "warnings": study.warnings, "figures": fig_files}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def render_markdown(study: Study, results: dict[str, OutcomeResult], main_md: str, pair_md: str, verdict_md: str,
                    dec_md: str, subj: list[dict[str, Any]], eff: list[dict[str, Any]], grid: list[dict[str, Any]],
                    figs: list[str], n_boot: int, rng_seed: int) -> str:
    split = study.gsm8k_task
    title = "Main study" if study.label == "main" else "LR-search runs (provisional)"
    n_items = {o.label: results[o.key].jb.n_items for o in OUTCOMES if results[o.key].jb is not None}
    parts = [f"# AdaptAI results: {title}", "",
             f"GSM8K split: `{split}`. Seeds: {', '.join(map(str, study.seeds))}. "
             f"Δ is vs the bf16 base in percentage points with the paired two-level bootstrap 95% CI "
             f"(B = {n_boot:,}, RNG seed {rng_seed}; MMLU resampled within subject). Cells show mean ± sample "
             f"std over seeds. Items per outcome: " + ", ".join(f"{k} {v:,}" for k, v in n_items.items()) + "."]
    g = results["gsm8k_flexible"]
    hf_acc = pct(g.jb.mean("bf16_hf")) + "%" if g.has("bf16_hf") else NA
    parts += ["", f"GSM8K NF4 and QLoRA deltas use the bf16 HF reference ({hf_acc} flexible). "
                  "Full FT and LoRA use the bf16 vLLM reference."]
    if study.label == "search":
        parts += ["", "> Seed-0 search uses validation. The seed range is zero for these preliminary "
                  "comparisons. The registered outcome uses the official GSM8K test split."]
        if study.variant_root.name == "gsm8k_filtered":
            parts.append("Qwen's historical 84.4% validation baseline was inflated by prior exposure "
                         "to GSM8K training questions.")
    parts += ["", "## Main results (S9.3 table 1)", "", main_md, "",
              "## Method differences and verdicts (S9.3 table 2, S9.2)", "", pair_md, "", verdict_md, "",
              "## QLoRA decomposition", "", dec_md, ""]
    if subj:
        header = ["Subject"] + [LABELS[m] for m in ("nf4",) + METHODS if any(r["model"] == m for r in subj)]
        models = [m for m in ("nf4",) + METHODS if any(r["model"] == m for r in subj)]
        rows = []
        for s in dict.fromkeys(r["subject"] for r in subj):
            by = {r["model"]: r for r in subj if r["subject"] == s}
            rows.append([s] + [NA if m not in by else
                               Interval(by[m]["delta_pp"] / 100, by[m]["ci_low_pp"] / 100, by[m]["ci_high_pp"] / 100).pp()
                               for m in models])
        parts += ["## MMLU per subject (Δ vs bf16 base, pp [95% CI])", "", md_table(header, rows), ""]
    eff_rows = [[LABELS[r["method"]], str(r["n_runs"]) + (f" ({r['resumed_runs']} resumed)" if r["resumed_runs"] else ""),
                 NA if r["peak_memory_allocated_gib_mean"] is None else f"{r['peak_memory_allocated_gib_mean']:.1f}",
                 NA if r["peak_memory_reserved_gib_mean"] is None else f"{r['peak_memory_reserved_gib_mean']:.1f}",
                 NA if r["sec_per_step_mean"] is None else f"{r['sec_per_step_mean']:.2f}",
                 NA if r["train_runtime_s_mean"] is None else f"{r['train_runtime_s_mean'] / 60:.1f}",
                 NA if r["trainable_params"] is None else f"{r['trainable_params'] / 1e6:.1f}M"] for r in eff]
    parts += ["## Training cost from train_log.json", "",
              md_table(["Method", "Runs", "Peak alloc (GiB)", "Peak reserved (GiB)", "sec/step",
                        "train_runtime (min)", "Trainable params"], eff_rows), "",
              "sec/step and train_runtime cover only the steps run in the final process when a run resumed "
              "from a checkpoint; the S7.1 benchmark is the controlled measurement.", ""]
    if grid:
        rows = [[LABELS[r["method"]], f"{r['lr']:g}", f"{r['val_flexible_pct']:.1f}",
                 NA if r["delta_pp"] is None else Interval(r["delta_pp"] / 100, r["ci_low_pp"] / 100, r["ci_high_pp"] / 100).pp(),
                 f"{r['val_loss']:.3f}", "selected" if r["selected"] else ""] for r in grid]
        parts += ["## LR search (seed 0, GSM8K val, flexible)", "",
                  md_table(["Method", "LR", "Val acc (%)", "Δ vs bf16 base pp [95% CI]", "Val loss", ""], rows), ""]
    if figs:
        parts += ["## Figures", ""] + [f"![{f}]({f})" for f in figs] + [""]
    parts += ["## Runs used", ""]
    for m in MODELS:
        runs = study.run_dirs.get(m, {})
        listed = ", ".join(f"`{_rel(d)}`" for _, d in sorted(runs.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)))
        parts.append(f"- {LABELS[m]}: {listed or NA}")
    if study.notes:
        parts += ["", "## Notes", ""] + [f"- {n}" for n in study.notes]
    if study.warnings:
        parts += ["", "## Warnings", ""] + [f"- {w}" for w in dict.fromkeys(study.warnings)]
    return "\n".join(parts) + "\n"


def _parse_lrs(items: list[str] | None) -> dict[str, float] | None:
    if not items:
        return None
    out = {}
    for item in items:
        method, _, value = item.partition("=")
        if method not in METHODS or not value:
            raise SystemExit(f"--lr expects method=value with method in {METHODS}, got {item!r}")
        out[method] = float(value)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m adaptai.report", description=__doc__.split("\n\n")[0])
    p.add_argument("--search", action="store_true",
                   help="report the seed-0 search runs at each method's val-selected LR (GSM8K val)")
    p.add_argument("--variant", default=os.environ.get("ADAPTAI_VARIANT") or DEFAULT_VARIANT,
                   help=f"results/variants/<variant> to read (default {DEFAULT_VARIANT}; 'none' for results/)")
    p.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--out", type=Path, default=None, help="output folder (default <variant results>/report/<main|search>)")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--lr", nargs="+", default=None, metavar="METHOD=LR", help="override the LRs, e.g. full=5e-6")
    p.add_argument("--selected-lrs", type=Path, default=None, help="selected-LR yaml (default: the variant's)")
    p.add_argument("--gsm8k-split", choices=("test", "val"), default=None)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--rng-seed", type=int, default=RNG_SEED)
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)

    variant = None if args.variant in ("", "none") else args.variant
    study = discover(args.results_root, variant, args.search, args.seeds, _parse_lrs(args.lr), args.gsm8k_split,
                     args.selected_lrs)
    out = args.out or study.variant_root / "report" / study.label
    summary = build_report(study, out, args.n_boot, args.rng_seed, figures=not args.no_figures)
    print((out / "main_table.md").read_text())
    print((out / "pairwise.md").read_text())
    for w in dict.fromkeys(summary["warnings"]):
        print("WARNING:", w, file=sys.stderr)
    print(f"Wrote {out}/ (report.md, tables, {len(summary['figures'])} figures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
