"""Rebuild the presentation figures from the checked-in AdaptAI results (CPU only)."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SMOL = ROOT / "results/variants/smollm2_1p7b"
AUDIT = ROOT / "results/consultations/model_switch_dec6_measurements/outputs"
FIGURES = HERE / "figures"
DARK, GRAY, BLUE = "#1a1a1a", "#6b6b6b", "#1f4e79"
METHODS = {"full": "Full FT", "lora": "LoRA", "qlora": "QLoRA"}
COLORS = {"full": BLUE, "lora": "#a26327", "qlora": "#27786e", "base": GRAY}
POINTS = {"full": "o", "lora": "s", "qlora": "^"}


def read(path):
    return json.loads(path.read_text())


def metric(run, task):
    return read(run / "eval" / task / "metrics.json")


def configure():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 17,
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "axes.edgecolor": "#bdbdbd",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.labelpad": 9,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "svg.fonttype": "none",
            "svg.hashsalt": "AdaptAI",
        }
    )


def save(fig, stem):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", dpi=240, facecolor="white")
    svg = FIGURES / f"{stem}.svg"
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def horizontal_scores(labels, values, counts, colors, xlabel, stem):
    fig, ax = plt.subplots(figsize=(11.8, 4.5))
    fig.subplots_adjust(left=0.26, right=0.93, bottom=0.20, top=0.99)
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors, height=0.46)
    for pos, val, count in zip(y, values, counts):
        ax.annotate(
            f"{val:.1f}%  ({count})",
            (val, pos),
            xytext=(8, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=17,
        )
    ax.set_yticks(y, labels, color=DARK, fontsize=18)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.invert_yaxis()
    ax.set_xlim(0, math.ceil(max(values) / 10) * 10 + 7)
    ax.set_xlabel(xlabel)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    save(fig, stem)


def qwen():
    report = read(ROOT / "results/variants/gsm8k_filtered/prefreeze_test_check.json")
    primary = [row for row in report["comparisons"] if row["primary"]]
    (extra,) = [row for row in report["comparisons"] if "fallback_b/" in row["a"]]
    rows = {Path(row["a"]).parents[1].name.split("_")[0]: row for row in primary}
    comparisons = [rows[key] for key in METHODS] + [extra]
    base = rows["full"]
    for row in comparisons:
        for side in ("a", "b"):
            data = read(ROOT / row[side] / "metrics.json")
            if data["n"] != row["n"] or not math.isclose(100 * data["accuracy_flexible"], row[f"{side}_pct"]):
                raise ValueError(f"Qwen pre-freeze check disagrees with {row[side]}")
    fig, (ax, delta) = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True, width_ratios=[2.3, 1.1])
    fig.subplots_adjust(left=0.23, right=0.97, bottom=0.19, top=0.86, wspace=0.11)
    labels = ["Untuned (vLLM)", "Untuned (HF)", *METHODS.values(), "LoRA + MetaMathQA"]
    values = [base["b_pct"], rows["qlora"]["b_pct"], *[r["a_pct"] for r in comparisons]]
    colors = [GRAY, GRAY, *[COLORS[k] for k in METHODS], COLORS["lora"]]
    ax.barh(range(len(labels)), values, color=colors, height=0.46)
    for i, v in enumerate(values):
        ax.annotate(f"{v:.1f}%", (v, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=16)
    ax.set_xlim(0, max(values) * 1.22)
    ax.set_yticks(range(len(labels)), labels, color=DARK, fontsize=17)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("GSM8K test accuracy (%)")
    ax.invert_yaxis()
    delta.set_title("Change in points [95% CI]", loc="left", fontsize=15, color=GRAY, pad=7)
    delta.axis("off")
    for i in range(2):
        delta.text(0.02, i, "Reference", va="center", color=GRAY, fontsize=15)
    for i, row in enumerate(comparisons, 2):
        lo, hi = row["ci_pp"]
        delta.text(
            0.02,
            i,
            f"{row['delta_pp']:+.1f}  [{lo:+.1f}, {hi:+.1f}]".replace("-", "−"),
            va="center",
            fontsize=16,
        )
    save(fig, "qwen_test")


def model_choice():
    candidates = ("pythia-1.4b", "SmolLM-1.7B", "TinyLlama_v1.1", "OLMo-1B-0724-hf",
                  "SmolLM2-1.7B", "Qwen2.5-1.5B-Instruct")
    rows = []
    for name in candidates:
        r = read(AUDIT / name / "results.json")
        auc = r["probe"]["gsm8k"]["val (from GSM8K train)"]["auc_vs_GSM8K test"]
        if name == "Qwen2.5-1.5B-Instruct":
            ref = read(AUDIT / "qwen_instruct_reference_subsets.json")
            mmlu = ref["mmlu_all_first40"]["acc"]
            zero = ref["gsm8k_test_plain0_first100"]["acc"]
            four = ref["gsm8k_test_4shot_first100"]["acc"]
        else:
            mmlu = r["mmlu"]["groups"]["all"]["accuracy"]
            zero = r["gsm8k"]["0shot_plain"]["accuracy_flexible"]
            four = r["gsm8k"]["4shot_plain"]["accuracy_flexible"]
        vals = [f"{auc:.3f}", f"{100 * mmlu:.1f}", f"{100 * zero:.1f}", f"{100 * four:.1f}"]
        rows.append((name, vals))
    fig, ax = plt.subplots(figsize=(11.8, 4.5))
    fig.subplots_adjust(left=0.025, right=0.98, top=0.97, bottom=0.04)
    ax.axis("off")
    x = [0.0, 0.39, 0.60, 0.74, 0.79]
    headings = ["Model", "Probe AUC", "GSM8K\nzero- / four-shot", "MMLU", "Assessment"]
    decisions = {
        "Qwen2.5-1.5B-Instruct": "Original model",
        "pythia-1.4b": "Near chance",
        "TinyLlama_v1.1": "Near chance",
        "SmolLM-1.7B": "Weak MMLU math",
        "OLMo-1B-0724-hf": "Weak MMLU",
        "SmolLM2-1.7B": "Selected",
    }
    for col, heading in enumerate(headings):
        ax.text(
            x[col],
            0.91,
            heading,
            ha="left" if col in (0, 4) else "right",
            va="center",
            fontsize=15,
            color=GRAY,
            transform=ax.transAxes,
        )
    for n, (name, vals) in enumerate(sorted(rows, key=lambda row: list(decisions).index(row[0]))):
        selected = name == "SmolLM2-1.7B"
        label = name.replace("_", " ").removesuffix("-hf").replace("pythia-1.4b", "Pythia-1.4B")
        if name.startswith("Qwen"):
            vals[0] = f"{float(vals[0]):.2f}"
        gsm = "—" if name.startswith("Qwen") else f"{vals[2]}% / {vals[3]}%"
        for col, item in enumerate([label, vals[0], gsm, vals[1] + "%", decisions[name]]):
            ax.text(
                x[col],
                0.74 - n * 0.138,
                item,
                ha="left" if col in (0, 4) else "right",
                va="center",
                fontsize=18,
                weight="bold" if selected else "normal",
                color=DARK,
                transform=ax.transAxes,
            )
    save(fig, "model_choice")


def pilot():
    paired = read(SMOL / "pilot_gate.json")["comparisons"]
    plain, few = paired
    horizontal_scores(
        ["Untuned, zero-shot", "Untuned, four-shot", "LoRA pilot, zero-shot"],
        [plain["b_pct"], few["b_pct"], plain["a_pct"]],
        [plain["b_correct"], few["b_correct"], plain["a_correct"]],
        [GRAY, GRAY, COLORS["lora"]],
        f"GSM8K validation accuracy (% of {plain['n']} questions)",
        "smol_pilot",
    )


def lr_search(summary):
    with (SMOL / "search_summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.5), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.86, wspace=0.17)
    rates = [float(row["val_acc_flexible"]) * 100 for row in rows]
    for ax, key in zip(axes, METHODS):
        points = sorted(
            (float(r["lr"]), float(r["val_acc_flexible"]) * 100) for r in rows if r["method"] == key
        )
        lrs, vals = zip(*points)
        x = range(len(lrs))
        ax.plot(x, vals, marker=POINTS[key], color=COLORS[key], linewidth=2, markersize=7)
        idx = lrs.index(summary["lrs"][key])
        ax.plot(idx, vals[idx], marker="o", fillstyle="none", color=COLORS[key], markersize=17, mew=2)
        ax.annotate(
            f"{vals[idx]:.1f}%",
            (idx, vals[idx]),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            color=COLORS[key],
            fontsize=16,
            weight="bold",
        )
        labels = [f"{rate / 1e-5:g}" for rate in lrs]
        ax.set_xticks(list(x), labels, fontsize=15.5)
        ax.set_xlim(-0.35, len(lrs) - 0.65)
        ax.set_ylim(math.floor(min(rates)) - 0.6, math.ceil(max(rates)) + 1.2)
        ax.set_title(METHODS[key], loc="left", color=COLORS[key], pad=7, fontsize=19)
        if key != "full":
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("Validation accuracy (%)")
    fig.supxlabel("Learning rate (×10⁻⁵)", fontsize=17, y=0.035)
    save(fig, "lr_search")


def main_rows(summary):
    return {(r["model"], r["outcome"]): r for r in summary["main_table"]}


def seed_points(summary):
    base = SMOL / "base_bf16"
    nonmath = metric(base, "mmlu")["groups"]["non_math"]["accuracy"] * 100
    rows = main_rows(summary)
    result = {}
    for key in METHODS:
        task = "gsm8k_test_hf" if key == "qlora" else "gsm8k_test"
        ref = metric(base, task)["accuracy_flexible"] * 100
        points = []
        for seed in summary["seeds"]:
            run = ROOT / summary["runs"][key][str(seed)]
            score = metric(run, "gsm8k_test")["accuracy_flexible"] * 100
            knowledge = metric(run, "mmlu")["groups"]["non_math"]["accuracy"] * 100
            points.append((score, score - ref, knowledge - nonmath))
        for j, (outcome, field) in enumerate(
            [("gsm8k_flexible", "mean_pct"), ("gsm8k_flexible", "delta_pp"), ("mmlu_non_math", "delta_pp")]
        ):
            if not math.isclose(mean(p[j] for p in points), rows[key, outcome][field], abs_tol=1e-7):
                raise ValueError(f"Seed values disagree with the report for {key} {outcome} {field}")
        result[key] = np.asarray(points)
    return result


def learning(summary, seeds):
    fig, ax = plt.subplots(figsize=(7.65, 3.95))
    fig.subplots_adjust(left=0.135, right=0.98, top=0.96, bottom=0.25)
    rows = main_rows(summary)
    for idx, (key, series) in enumerate(seeds.items()):
        val = rows[key, "gsm8k_flexible"]["mean_pct"]
        ax.bar(idx, val, width=0.49, color=COLORS[key], alpha=0.18, zorder=2)
        ax.hlines(val, idx - 0.245, idx + 0.245, color=COLORS[key], linewidth=2.5, zorder=3)
        xpos = idx + np.linspace(-0.11, 0.11, len(series))
        ax.scatter(
            xpos,
            series[:, 0],
            s=72,
            marker=POINTS[key],
            color=COLORS[key],
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
        )
        ax.text(
            idx,
            max(series[:, 0]) + 1.5,
            f"{val:.1f}%",
            color=COLORS[key],
            weight="bold",
            ha="center",
            fontsize=18,
        )
    base = SMOL / "base_bf16"
    for task, label, style in (("gsm8k_test_4shot", "Four-shot", "--"), ("gsm8k_test", "Zero-shot", ":")):
        value = metric(base, task)["accuracy_flexible"] * 100
        ax.hlines(value, -0.45, 2.5, color=GRAY, linestyle=style, linewidth=1.2, zorder=1)
        ax.text(2.56, value, f"{label}  {value:.1f}%", va="center", fontsize=15, color=GRAY)
    ax.set_ylim(bottom=0, top=max(arr[:, 0].max() for arr in seeds.values()) + 6)
    ax.set_xlim(-0.45, 3.85)
    ax.set_xticks(range(len(METHODS)), METHODS.values(), fontsize=18, color=DARK)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_xlabel("Training method")
    ax.set_ylabel("GSM8K test accuracy (%)")
    save(fig, "main_learning")


def forgetting(summary, seeds):
    rows = main_rows(summary)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True, width_ratios=(1, 3.4))
    fig.subplots_adjust(left=0.105, right=0.975, top=0.96, bottom=0.22, wspace=0.07)
    nf_x, nf_y = (rows["nf4", outcome]["delta_pp"] for outcome in ("gsm8k_flexible", "mmlu_non_math"))
    left.scatter(nf_x, nf_y, color=GRAY, marker="D", s=85, zorder=3)
    left.scatter(0, 0, facecolor="white", edgecolor=GRAY, marker="o", s=85, zorder=3)
    left.annotate(
        "bf16 base", (0, 0), xytext=(-2, 12), textcoords="offset points", ha="center", color=GRAY, fontsize=15
    )
    left.annotate(
        "NF4 base", (nf_x, nf_y), xytext=(0, 13), textcoords="offset points", ha="center", color=GRAY
    )
    left.set_xlim(math.floor(nf_x) - 0.8, 1)
    left.set_xticks([math.floor(nf_x), 0])
    largest = max(arr[:, 1].max() for arr in seeds.values())
    smallest = min(arr[:, 1].min() for arr in seeds.values())
    for key, arr in seeds.items():
        right.scatter(
            arr[:, 1],
            arr[:, 2],
            s=94,
            marker=POINTS[key],
            color=COLORS[key],
            edgecolor="white",
            linewidth=1,
            zorder=4,
        )
        right.text(
            largest + 0.32,
            mean(arr[:, 2]) + (0.15 if key == "full" else 0),
            METHODS[key],
            color=COLORS[key],
            va="center",
            fontsize=17,
        )
    right.set_xlim(smallest - 0.45, largest + 1.35)
    right.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    left.set_ylim(math.floor(nf_y) - 0.5, max(arr[:, 2].max() for arr in seeds.values()) + 0.7)
    left.set_ylabel("MMLU non-math change (points)")
    for ax in (left, right):
        ax.axhline(0, color="#a9a9a9", lw=1, linestyle="--", zorder=1)
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", left=False)
    for ax, x in ((left, 1), (right, 0)):
        ax.plot(
            [x],
            [0],
            transform=ax.transAxes,
            marker=[(-1, -0.65), (1, 0.65)],
            markersize=11,
            linestyle="none",
            color=GRAY,
            clip_on=False,
        )
    fig.supxlabel("GSM8K test change (points)", y=0.025, fontsize=17)
    save(fig, "learning_forgetting")


def decomposition_rows():
    with (SMOL / "report/main/decomposition.csv").open(newline="") as file:
        return {(r["outcome"], r["component"]): r for r in csv.DictReader(file)}


def component_intervals(entries, outcomes, part):
    rows = [entries[k, part] for k in outcomes]
    return tuple(np.array([float(r[col]) for r in rows]) for col in ("delta_pp", "ci_low_pp", "ci_high_pp"))


def decomposition():
    entries = decomposition_rows()
    outcomes = {
        "gsm8k_flexible": "GSM8K",
        "mmlu_math": "MMLU math",
        "mmlu_non_math": "MMLU non-math",
        "hellaswag": "HellaSwag",
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.84, bottom=0.22, wspace=0.22)
    for ax, part, title, color in (
        (left, "compression", "Compression (NF4 − bf16)", GRAY),
        (right, "finetuning", "Fine-tuning (QLoRA − NF4)", COLORS["qlora"]),
    ):
        values, low, high = component_intervals(entries, outcomes, part)
        ax.barh(range(len(values)), values, color=color, height=0.42,
                xerr=[values - low, high - values], capsize=4, ecolor=DARK, error_kw={"elinewidth": 1.4})
        ax.axvline(0, color="#a9a9a9", lw=0.9)
        xmin, xmax = min(0, min(low)), max(0, max(high))
        margin = (xmax - xmin) * 0.24
        ax.set_xlim(xmin - (margin if min(values) < 0 else 0), xmax + (margin if max(values) > 0 else 0))
        for y, val in enumerate(values):
            ax.annotate(
                f"{val:+.1f}".replace("-", "−"),
                (low[y] if val < 0 else high[y], y),
                xytext=(-6 if val < 0 else 6, 0),
                textcoords="offset points",
                ha="right" if val < 0 else "left",
                va="center",
                fontsize=16,
            )
        ax.set_title(title, loc="left", fontsize=17, pad=14)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
    left.set_yticks(range(len(outcomes)), outcomes.values(), fontsize=17, color=DARK)
    left.set_ylabel("Benchmark")
    left.invert_yaxis()
    fig.supxlabel("Accuracy change (percentage points)", y=0.025, fontsize=17)
    save(fig, "qlora_decomposition")


def costs():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.94, bottom=0.31, wspace=0.30)
    benches = [read(SMOL / f"bench/train_{key}.json") for key in METHODS]
    results = [bench["summary"] for bench in benches]
    seconds = [s["sec_per_step"]["mean"] for s in results]
    gib = [s["peak_allocated_bytes"] / 2**30 for s in results]
    for ax, vals, title, digits in zip(
        axes, [seconds, gib], ["Time per optimizer step (s)", "Peak allocated GPU memory (GiB)"], [3, 1]
    ):
        ax.barh(range(len(vals)), vals, color=[COLORS[k] for k in METHODS], height=0.42)
        for i, val in enumerate(vals):
            ax.annotate(
                f"{val:.{digits}f}",
                (val, i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=17,
            )
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_xlabel(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
    axes[0].set_yticks(range(len(METHODS)), METHODS.values(), fontsize=18, color=DARK)
    axes[0].set_ylabel("Training method")
    axes[0].invert_yaxis()
    ((repetitions, steps),) = {(b["repetitions"], b["timed_steps"]) for b in benches}
    sd_limit = math.ceil(1000 * max(s["sec_per_step"]["sample_std"] for s in results)) / 1000
    fig.text(0.5, 0.02, f"Timing SD ≤ {sd_limit:.3f} s/step across {repetitions} repetitions of "
             f"{steps} timed steps.", ha="center", color=GRAY, fontsize=15)
    save(fig, "training_cost")


def subject_changes():
    with (SMOL / "report/main/mmlu_subjects.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    labels = {"high_school": "HS", "mathematics": "math", "professional": "Prof."}
    fig, (ax, component) = plt.subplots(1, 2, figsize=(11.8, 4.56), width_ratios=(1.4, 1))
    fig.subplots_adjust(left=0.172, right=0.985, top=0.815, bottom=0.075, wspace=0.54)
    subjects = list(dict.fromkeys(r["subject"] for r in rows))
    for key in ("nf4", *METHODS):
        selected = {r["subject"]: float(r["delta_pp"]) for r in rows if r["model"] == key}
        ax.scatter(
            [selected[s] for s in subjects],
            range(len(subjects)),
            color=COLORS.get(key, GRAY),
            marker=POINTS.get(key, "D"),
            s=52,
            label=METHODS.get(key, "NF4"),
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
    names = []
    for s in subjects:
        for a, b in labels.items():
            s = s.replace(a, b)
        names.append(
            s.replace("_", " ")
            .capitalize()
            .replace("Hs ", "HS ")
            .replace(" us ", " US ")
            .replace(" european ", " European ")
        )
    ax.set_yticks(range(len(subjects)), names, fontsize=14, color=DARK)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.invert_yaxis()
    ax.set_title("MMLU subjects", loc="left", fontsize=18, pad=33)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.005),
        ncol=4,
        frameon=False,
        fontsize=14,
        handlelength=0.8,
        handletextpad=0.25,
        columnspacing=0.63,
    )
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color="#bdbdbd", lw=0.8)
    entries = decomposition_rows()
    names = ["GSM8K", "MMLU math", "MMLU non-math", "HellaSwag"]
    outcomes = ["gsm8k_flexible", "mmlu_math", "mmlu_non_math", "hellaswag"]
    for j, (part, label, color) in enumerate(
        [("compression", "Compression", GRAY), ("finetuning", "Fine-tuning", COLORS["qlora"])]
    ):
        yy = np.arange(4) + (j - 0.5) * 0.31
        vals, low, high = component_intervals(entries, outcomes, part)
        component.barh(yy, vals, height=0.23, color=color, label=label, xerr=[vals - low, high - vals],
                       capsize=3, ecolor=DARK, error_kw={"elinewidth": 1.2})
        for y, v, lower, upper in zip(yy, vals, low, high, strict=True):
            component.annotate(
                f"{v:+.1f}".replace("-", "−"),
                (upper if v >= 0 else lower, y),
                xytext=(3 if v >= 0 else -3, 0),
                textcoords="offset points",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=14,
            )
    component.set_xlim(-18, 42)
    component.set_yticks(range(4), names, fontsize=14, color=DARK)
    component.tick_params(axis="y", length=0, pad=3)
    component.invert_yaxis()
    component.axvline(0, color="#bdbdbd", lw=0.8)
    component.spines["left"].set_visible(False)
    component.set_title("QLoRA components", loc="left", fontsize=18, pad=33)
    component.legend(
        loc="lower left",
        bbox_to_anchor=(-0.045, 1.005),
        frameon=False,
        ncol=2,
        fontsize=14,
        handlelength=0.8,
        handletextpad=0.3,
        columnspacing=0.65,
    )
    save(fig, "mmlu_subjects_decomposition")


def main():
    configure()
    summary = read(SMOL / "report/main/summary.json")
    seeds = seed_points(summary)
    qwen()
    model_choice()
    pilot()
    lr_search(summary)
    learning(summary, seeds)
    forgetting(summary, seeds)
    decomposition()
    costs()
    subject_changes()


if __name__ == "__main__":
    main()
