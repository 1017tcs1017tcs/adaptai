"""Bind the deck to the saved metrics and VM accounting."""

import csv
import json
import math
import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

import make_figures as figures
import yaml
from adaptai.costs import SPOT, cost_table
from adaptai.report import LABELS, MODELS, OUTCOMES

HERE, ROOT, SMOL = figures.HERE, figures.ROOT, figures.SMOL
MAIN = SMOL / "report/main"


def official_table(summary):
    cells = {(row["model"], row["outcome"]): row for row in summary["main_table"]}
    rows = []
    for outcome in OUTCOMES:
        row = [outcome.label]
        for method in MODELS:
            c = cells[method, outcome.key]
            text = f"{c['mean_pct']:.1f}"
            if c["std_pct"] is not None:
                text += f" ± {c['std_pct']:.1f}"
            if c["delta_pp"] is not None:
                text += f"\nΔ {c['delta_pp']:+.1f} [{c['ci_low_pp']:+.1f}, {c['ci_high_pp']:+.1f}]"
            row.append(text.replace("-", "−"))
        rows.append(row)
    hf = figures.metric(SMOL / "base_bf16", "gsm8k_test_hf")["accuracy_flexible"]
    rows[0][1] += f"\n(HF {100 * hf:.1f})"
    return ["Outcome", *(LABELS[model] for model in MODELS)], rows


def spend_table():
    # VM history through the presentation, documented in README.md.
    qwen_hours = Decimal("12.89")
    rate = Decimal(str(SPOT))
    with (ROOT / "costs.csv").open(newline="") as file:
        sessions = [
            row
            for row in csv.DictReader(file)
            if row["run_ids"].startswith("SmolLM2-1.7B stage") and row["date"] <= "2026-12-07"
        ]
    smol_hours = sum(Decimal(row["hours"]) for row in sessions)
    (final_session,) = [row for row in sessions if row["run_ids"].startswith("SmolLM2-1.7B stage 3:")]
    last_logged = re.search(r"-(\d\d:\d\d:\d\d) UTC", final_session["run_ids"]).group(1)
    stopped_at = "5:02"
    when = final_session["date"]
    last_logged = datetime.fromisoformat(f"{when}T{last_logged}").replace(tzinfo=UTC)
    stopped_at = datetime.strptime(f"{when} {stopped_at} AM", "%Y-%m-%d %I:%M %p").replace(
        tzinfo=ZoneInfo("America/New_York")
    )
    smol_hours += Decimal(int((stopped_at - last_logged).total_seconds())) / 3600
    return [
        [label, f"{hours:.2f}", f"${hours * rate:.2f}"]
        for label, hours in (
            ("Qwen · Dec 3–6", qwen_hours),
            ("SmolLM2 · Dec 6–7", smol_hours),
            ("Total spot A100 time", qwen_hours + smol_hours),
        )
    ]


def training_cost_table(summary):
    """Price the full LR search and a main run averaged over complete trainer processes."""
    prices = {(r["method"], r["phase"]): r for r in cost_table(SMOL, summary["lrs"])}
    with (SMOL / "search_summary.csv").open(newline="") as file:
        search_runs = list(csv.DictReader(file))
    benches = {method: figures.read(SMOL / f"bench/train_{method}.json") for method in figures.METHODS}
    (padded_length,) = {bench["sequence_length"] for bench in benches.values()}
    trial_counts = " / ".join(str(len(prices[method, "search logged"]["runs"])) for method in figures.METHODS)
    measures = [
        f"Seconds per step ({padded_length}-padded)", "Peak training memory (GiB)", "One main run: min and $",
        f"Search + one run ({trial_counts} search trials)", "Saved per task",
        "$ per 1,000 GSM8K test answers",
    ]
    columns = [measures]
    for method in figures.METHODS:
        search = prices[method, "search logged"]
        main = prices[method, "main logged"]
        paths = [ROOT / summary["runs"][method][str(seed)] for seed in summary["seeds"]]
        if set(main["runs"]) != {path.name for path in paths} or set(search["runs"]) != {
            r["run_id"] for r in search_runs if r["method"] == method
        }:
            raise ValueError(f"Cost runs differ from the registered {method} results.")
        bench = benches[method]
        logs = [figures.read(path / "train_log.json") for path in paths]
        seconds = mean(log["train_runtime_s"] for log in logs
                       if not log["resumed_from"] and log["steps_this_process"] == log["optimizer_steps"] == 654)
        evals = [figures.metric(path, "gsm8k_test") for path in paths]
        eval_usd = sum(r["wall_time_s"] for r in evals) / sum(r["n"] for r in evals) * 1000 * SPOT / 3600
        ((engine, form),) = {(r["engine"], r["model_form"]) for r in evals}
        if (engine, form) == ("vllm", "bf16"):
            serving = f"${eval_usd:.3f} vLLM"
        elif (engine, form) == ("hf", "nf4+adapter (unmerged)"):
            serving = f"${eval_usd:.2f} HF, NF4 + adapter"
        else:
            raise ValueError(f"Review the serving label for {method}: {engine}, {form}")
        stats = bench["summary"]
        size = bench["artifact_bytes"]
        columns.append([
            f"{stats['sec_per_step']['mean']:.3f}",
            f"{stats['peak_allocated_bytes'] / 2**30:.1f}",
            f"{seconds / 60:.1f} min, ${seconds * SPOT / 3600:.2f}",
            f"${(seconds + search['seconds']) * SPOT / 3600:.2f}",
            f"{size / 1e9:.2f} GB" if method == "full" else f"{size / 1e6:.0f} MB",
            serving,
        ])
    return ["SmolLM2 on one A100", *figures.METHODS.values()], list(map(list, zip(*columns, strict=True)))


def loss_lengths(row):
    def predictions(folder):
        path = ROOT / folder / "predictions.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    lost = []
    for base, tuned in zip(predictions(row["b"]), predictions(row["a"]), strict=True):
        if base["index"] != tuned["index"] or base["question"] != tuned["question"]:
            raise ValueError("Qwen prediction rows do not align.")
        if base["correct_flexible"] and not tuned["correct_flexible"]:
            if tuned["truncated"] or tuned["parse_fail"] or not tuned["has_hash_format"]:
                raise ValueError("Review Qwen's error-audit wording.")
            lost.append((base["n_output_tokens"], tuned["n_output_tokens"]))
    if len(lost) != row["lost"]:
        raise ValueError("Lost-question count disagrees with the pre-freeze report.")
    return [f"{median(col):g}" for col in zip(*lost, strict=True)]


def values(summary):
    out = {}
    _, smol, total = spend_table()
    out["smol_hours"], out["smol_spend"] = smol[1:]
    out["project_hours"], out["project_spend"] = total[1:]
    zero = figures.metric(ROOT / "results/base_bf16", "gsm8k_test")
    validation = figures.metric(ROOT / "results/base_bf16", "gsm8k_val")
    qval = validation["accuracy_flexible"]
    for name, key in [
        ("q_test", "accuracy_flexible"),
        ("q_strict", "accuracy_strict"),
        ("q_hash", "hash_format_rate"),
    ]:
        out[name] = f"{100 * zero[key]:.1f}%"
    out["q_val"] = f"{100 * qval:.1f}%"
    out["q_val_gap"] = f"{100 * (qval - zero['accuracy_flexible']):.1f}"
    gap = 100 * (qval - zero["accuracy_flexible"])
    margin = 196 * sum(m["accuracy_flexible"] * (1 - m["accuracy_flexible"]) / m["n"]
                       for m in (validation, zero))**0.5
    out["q_gap_ci"] = f"[{gap - margin:.1f}, {gap + margin:.1f}]"
    with (ROOT / "results/consultations/slides_restructure_dec8/qwen_step_counts.csv").open(newline="") as f:
        buckets = list(csv.DictReader(f))
    for group, m in (("validation", validation), ("test", zero)):
        if sum(int(b[f"{group}_n"]) for b in buckets) != m["n"] or (
            sum(int(b[f"{group}_correct"]) for b in buckets) != round(m["n"] * m["accuracy_flexible"])
        ):
            raise ValueError("Step-count groups disagree with the Qwen evaluation.")
    weighted_correct = sum(int(b["validation_n"]) * int(b["test_correct"]) / int(b["test_n"]) for b in buckets)
    out["q_reweighted"] = f"{100 * weighted_correct / validation['n']:.1f}%"
    out["q_correct"] = f"{round(zero['n'] * zero['accuracy_flexible']):,}"
    out["q_n"] = f"{zero['n']:,}"
    for key, filename in [
        ("q_probe", ROOT / "results/contamination/instruct_minK.json"),
        ("s_probe", SMOL / "contamination/min_k.json"),
    ]:
        groups = figures.read(filename)["groups"]
        auc = groups["val (from GSM8K train)"]["auc_vs_test"]
        out[key] = f"{auc:.2f}" if key == "q_probe" else f"{auc:.3f}"
        # Typical (geometric-mean) probability the model gives each next word of a question.
        for split, group in (("train", "val (from GSM8K train)"), ("test", "GSM8K test")):
            out[f"{key[0]}_word_{split}"] = f"{math.exp(groups[group]['token_logprob_mean']):.0%}"
    rows = figures.main_rows(summary)
    for method in figures.METHODS:
        out[f"{method}_gain"] = f"{rows[method, 'gsm8k_flexible']['delta_pp']:+.1f}"
        out[f"{method}_nonmath"] = f"{rows[method, 'mmlu_non_math']['delta_pp']:+.1f}".replace("-", "−")
    for outcome in ("gsm8k_flexible", "mmlu_math", "mmlu_non_math", "hellaswag"):
        out[f"{outcome}_n"] = f"{rows['full', outcome]['n_items']:,}"
    for p in summary["pairwise"]:
        if (p["a"], p["b"]) == ("full", "lora") and p["outcome"] in ("mmlu_non_math", "hellaswag"):
            out[f"{p['outcome']}_comparison"] = (
                f"{p['delta_pp']:+.1f} [{p['ci_low_pp']:+.1f}, {p['ci_high_pp']:+.1f}]".replace("-", "−")
            )
    hellaswag = [rows[m, "hellaswag"]["delta_pp"] for m in figures.METHODS]
    out["hellaswag_range"] = f"{min(hellaswag):.1f} to {max(hellaswag):.1f}"
    scores = [rows[m, "gsm8k_flexible"]["mean_pct"] for m in figures.METHODS]
    out["test_mean_range"] = f"{min(scores):.1f} to {max(scores):.1f}"
    out["bootstrap_draws"] = f"{summary['n_boot']:,}"
    for key in ("lora", "qlora"):
        v = summary["verdicts"][f"H1_recovery_{key}"]
        out[f"{key}_recovery"] = f"{v['ratio']:.0%}"
        out[f"{key}_ci"] = f"[{v['ci'][0]:.0%}, {v['ci'][1]:.0%}]"
    gate = figures.read(SMOL / "pilot_gate.json")
    pilot = gate["comparisons"]
    out["pilot_zero"], out["pilot_four"] = [f"{r['delta_pp']:+.1f}" for r in pilot]
    zero_shot = pilot[0]
    out["pilot_threshold"] = f"{100 * (gate['threshold_correct'] - zero_shot['b_correct']) / zero_shot['n']:g}"
    out["val_n"] = f"{zero_shot['n']:,}"
    out["test_n"] = f"{figures.metric(SMOL / 'base_bf16', 'gsm8k_test')['n']:,}"
    out["methods"] = str(len(figures.METHODS))
    out["seeds"] = str(len(summary["seeds"]))
    out["main_runs"] = str(sum(len(summary["runs"][k]) for k in figures.METHODS))
    with (MAIN / "decomposition.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["outcome"] == "mmlu_non_math" and row["component"] in ("compression", "finetuning"):
                part = row["component"]
                estimate, low, high = (f"{float(row[key]):+.1f}".replace("-", "−")
                                       for key in ("delta_pp", "ci_low_pp", "ci_high_pp"))
                out[part] = estimate
                out[f"{part}_ci"] = f"[{low}, {high}]"
    out["compression_loss"] = out["compression"].removeprefix("−")
    out["finetuning_gain"] = out["finetuning"].removeprefix("+")
    benchmarks = {m: figures.read(SMOL / f"bench/train_{m}.json") for m in figures.METHODS}
    full = benchmarks["full"]
    for key in ("trainable_params", "artifact_bytes"):
        if benchmarks["qlora"][key] != benchmarks["lora"][key]:
            raise ValueError(f"Review the shared LoRA and QLoRA slide value for {key}.")
    cfg = yaml.safe_load((ROOT / "configs/base.yaml").read_text())
    out["epochs"] = str(cfg["training"]["epochs"])
    out["batch"] = str(full["effective_batch"])
    out["rank"] = str(benchmarks["lora"]["adapter"]["rank"])
    out["targets"] = str(len(benchmarks["lora"]["adapter"]["target_modules"]))
    out["recovery_target"] = f"{cfg['recovery']['large_threshold']:.0%}"
    out["equivalence_margin"] = f"{cfg['significance']['equivalence_margin_pp']:g}"
    for method, bench in benchmarks.items():
        out[f"{method}_gib"] = f"{bench['summary']['peak_allocated_bytes'] / 2**30:.1f}"
    out["train_n"] = f"{full['dataset']['filter']['size']:,}"
    for key in ("lora", "qlora"):
        s = benchmarks[key]["summary"]
        out[f"{key}_slower"] = (
            f"{s['sec_per_step']['mean'] / full['summary']['sec_per_step']['mean'] - 1:.0%}"
        )
        out[f"{key}_memory"] = f"{full['summary']['peak_allocated_bytes'] / s['peak_allocated_bytes']:.1f}"
    out["size_ratio"] = f"{full['artifact_bytes'] / benchmarks['lora']['artifact_bytes']:.0f}"
    out["weights"] = f"{benchmarks['lora']['trainable_params'] / 1e6:.1f}M"
    out["full_weights"] = f"{full['trainable_params'] / 1e9:.2f}B"
    out["adapter_mb"] = f"{benchmarks['lora']['artifact_bytes'] / 1e6:.0f}"
    out["full_file"] = f"{full['artifact_bytes'] / 1e9:.2f}"
    out["q_memory"] = (
        f"{figures.read(ROOT / 'results/variants/gsm8k_filtered/memory_micro8.json')['peak_allocated_gib']:.1f}"
    )
    check = figures.read(ROOT / "results/variants/gsm8k_filtered/prefreeze_test_check.json")
    primary = [r["delta_pp"] for r in check["comparisons"] if r["primary"]]
    out["q_tuning_range"] = f"{max(primary):.1f} to {min(primary):.1f}".replace("-", "−")
    for split in ("val", "test"):
        m = figures.metric(SMOL / "base_bf16", f"gsm8k_{split}")
        out[f"s_{split}"] = f"{m['accuracy_flexible']:.1%}"
    for row in check["comparisons"]:
        method = Path(row["a"]).parents[1].name.split("_")[0]
        if row["primary"] and method in ("full", "lora"):
            out[f"{method}_lost"] = str(row["lost"])
            out[f"{method}_before"], out[f"{method}_after"] = loss_lengths(row)
    return out


def expand(obj, fields):
    if isinstance(obj, str):
        return re.sub(r"\{\{(\w+)\}\}", lambda m: fields[m.group(1)], obj)
    if isinstance(obj, list):
        return [expand(v, fields) for v in obj]
    if isinstance(obj, dict):
        return {k: expand(v, fields) for k, v in obj.items()}
    return obj


def prepare(items, verified_values=None):
    tags = [s.get("story") for s in items]
    if any("story" in s for s in items):
        if any(not isinstance(tag, str) or not tag.strip() for tag in tags) or len(tags) != len(set(tags)):
            raise ValueError("Give every slide a unique story tag.")
    summary = figures.read(MAIN / "summary.json")
    fields = values(summary)
    for key, expected in (verified_values or {}).items():
        if fields[key] != str(expected):
            raise ValueError(f"Recheck slide wording: {key} is {fields[key]}, expected {expected}.")
    prepared = []
    for raw in items:
        item = expand(raw, fields)
        tag = item.get("story", "")
        if item.get("table_source") == "official":
            item["headers"], item["rows"] = official_table(summary)
        elif item.get("table_source") == "spend":
            item["rows"] = spend_table()
        elif item.get("table_source") == "cost":
            item["headers"], item["rows"] = training_cost_table(summary)
        item.setdefault("backup", tag.startswith("Appendix "))
        if not isinstance(item["backup"], bool):
            raise ValueError("Use a YAML boolean for backup.")
        prepared.append(item)
    # A stable partition keeps the declared order within the talk and its backup.
    return sorted(prepared, key=lambda s: s["backup"])
