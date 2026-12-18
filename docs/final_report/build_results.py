"""Rebuild the paper's tables and vector figures from the saved experiment records."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = here.parents[1] / "results/variants/smollm2_1p7b"
out = here / "evidence"
out.mkdir(exist_ok=True)
methods = ["full", "lora", "qlora"]
names = dict(zip(methods, ["Full FT", "LoRA", "QLoRA"]))
colors = ["#20578B", "#02776A", "#AD481A"]
keys = ["gsm8k_flexible", "gsm8k_strict", "mmlu_math", "mmlu_non_math", "hellaswag"]


def load(path):
    return json.loads((data / path).read_text())


def rows(path):
    with (data / path).open() as handle:
        return list(csv.DictReader(handle))


def table(name, lines):
    text = "\n".join(r"\midrule" if not cells else " & ".join(cells) + r" \\" for cells in lines)
    (out / (name + ".tex")).write_text(text + "\n")


def scores(run):
    def metric(task):
        return load(f"{run}/eval/{task}/metrics.json")
    val = metric("gsm8k_val")["accuracy_flexible"]
    gsm = metric("gsm8k_test")
    mmlu = metric("mmlu")["groups"]
    hs = metric("hellaswag")["accuracy"]
    return [100*x for x in (val, gsm["accuracy_flexible"], gsm["accuracy_strict"],
                             mmlu["math"]["accuracy"], mmlu["non_math"]["accuracy"], hs)]


summary = {(r["model"], r["outcome"]): r for r in rows("report/main/main_table.csv")}
runs = {m: [p.parent.name for p in sorted(data.glob(m+"_lr*_s[123]/train_log.json"))] for m in methods}
overall, seeds, train = [], [], []
search = rows("search_summary.csv")
for m, label in [("bf16", "BF16 base"), ("nf4", "NF4 base")]:
    overall.append([label] + [f"{float(summary[m, k]['mean_pct']):.2f}" for k in keys])
overall.append([])
for method in methods:
    these = runs[method]
    assert len(these) == 3
    individual = [scores(run) for run in these]
    if seeds:
        seeds.append([])
    for run, row in zip(these, individual):
        seeds.append([names[method], run[-1], f"{row[0]:.1f}", str(round(1319*row[1]/100))]
                     + [f"{x:.2f}" for x in row[1:]])
    result = [names[method]]
    for key, vals in zip(keys, list(zip(*individual))[1:]):
        ref = summary[method, key]
        assert abs(mean(vals) - float(ref["mean_pct"])) < 1e-5
        assert abs(stdev(vals) - float(ref["std_pct"])) < 1e-5
        result.append(f"{mean(vals):.2f}" + r"\,$\pm$\," + f"{stdev(vals):.2f}")
    overall.append(result)
    bench = load(f"bench/train_{method}.json")
    stats = bench["summary"]
    seconds = stats["sec_per_step"]["mean"]
    logs = [load(run+"/train_log.json") for run in these]
    elapsed = mean(log["train_runtime_s"] for log in logs if log["steps_this_process"] == 654)
    sweep = sum(float(row["train_runtime_s"]) for row in search if row["method"] == method)
    train.append([names[method], f"{stats['peak_allocated_bytes']/2**30:.1f}",
                  f"{seconds:.3f}", f"{stats['tokens_per_s']['mean']:,.0f}",
                  f"{bench['artifact_bytes']/1e6:,.1f}", f"{elapsed/60:.2f}",
                  f"{elapsed*2.23/3600:.2f}", f"{(elapsed+sweep)*2.23/3600:.2f}"])
table("scores", overall)
table("seeds", seeds)
table("training", train)

ablations = []
reference = runs["lora"][0]
for suffix, label in [("", "All, rank 16"), ("_r4_all","All, rank 4"), ("_r16_attn","Attention, rank 16")]:
    run = reference + suffix
    log = load(run + "/train_log.json")
    a, b, _, c, d, e = scores(run)
    assert log["lr"] == 1e-4 and log["seed"] == 1
    ablations.append([label, f"{log['trainable_params']/1e6:.2f}", f"{a:.1f}"] +
                     [f"{v:.2f}" for v in (b, c, d, e)])
table("ablations", ablations)

serving = []
for form, label, engine in [("full", "Full FT", "vLLM"), ("lora-merged", "LoRA, merged", "vLLM"),
                            ("lora-unmerged", "LoRA, separate", "vLLM"), ("qlora", "QLoRA, NF4", "HF")]:
    run = load(f"bench/infer_{form}.json")
    batch, single = run["offline"], run["latency"]
    assert run["input_tokens"] == run["output_tokens"] == 256
    assert batch["requests"] == 1000 and single["requests"] == 50
    seconds = batch["wall_time_s"]
    usd = seconds * 0.71 / 3600
    assert abs(usd - batch["usd_per_1000_requests"]) < 1e-8
    serving.append([label, engine, f"{seconds:.2f}", f"{1000/seconds:.2f}", f"{256000/seconds:,.0f}",
                    f"{single['p50_s']:.3f}", f"{single['p95_s']:.3f}", f"{usd:.5f}"])
table("serving", serving)

def interval(row):
    x, lo, hi = (float(row[k]) for k in ("delta_pp", "ci_low_pp", "ci_high_pp"))
    return f"{x:+.2f} [{lo:+.2f}, {hi:+.2f}]".replace("-", r"$-$")

decomp = {(r["outcome"], r["component"]): r for r in rows("report/main/decomposition.csv")}
table("components", [[label]+[interval(decomp[key, c]) for c in ["compression", "finetuning", "total"]]
                     for key, label in [("gsm8k_flexible", "GSM8K"), ("mmlu_math", "Math"),
                                        ("mmlu_non_math", "Non-math")]])

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.4, "axes.titleweight":"bold",
                     "axes.titlesize":9.3, "pdf.fonttype":42, "text.color":"#162838",
                     "xtick.color":"#263949", "ytick.color":"#263949", "axes.labelcolor":"#263949",
                     "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                     "axes.spines.bottom":False, "xtick.major.size":0, "ytick.major.size":0})
fig, axes = plt.subplots(1, 3, figsize=(5.47, 1.64), sharey=True)
fig.subplots_adjust(left=.093, right=.986, top=.822, bottom=.275, wspace=.16)
for i, (ax, m) in enumerate(zip(axes, methods)):
    pairs = sorted((float(r["lr"]), 100*float(r["val_acc_flexible"])) for r in search if r["method"] == m)
    vals = [y for _, y in pairs]
    win = vals.index(max(vals))
    assert pairs[win][0] == load(runs[m][0]+"/train_log.json")["lr"]
    ax.set_title(names[m], color=colors[i], pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DAE1E7", lw=.65)
    ax.set(ylim=(38.7,46.2), yticks=[40,42,44,46], xlim=(-.38,len(vals)-.62))
    ax.set_xticks(range(len(pairs)), [f"{lr*1e6:g}" for lr, _ in pairs])
    ax.plot(range(len(vals)), vals, "o-", lw=1.45, ms=4.3, color=colors[i],
            mfc="white", markeredgewidth=1.05)
    ax.scatter(win, vals[win], s=37, c=colors[i], zorder=4)
    ax.annotate(f"{max(vals):.1f}%", (win, vals[win]), xytext=(0,5.7),
                textcoords="offset points", ha="center", color=colors[i], weight="bold")
fig.text(.54,.01,"Learning rate (×10⁻⁶)",ha="center",va="bottom")
fig.savefig(out/"search.pdf")
plt.close(fig)

pairs = rows("report/main/pairwise.csv")
fig, axes = plt.subplots(1, 3, figsize=(5.47,1.63))
fig.subplots_adjust(left=.235,right=.975,top=.805,bottom=.275,wspace=.24)
for i, (key, name, limits, ticks) in enumerate([
        ("gsm8k_flexible","GSM8K",(-4.9,4.9),[-4,-2,0,2,4]),
        ("mmlu_non_math","Non-math MMLU",(-7.3,7.3),[-6,-3,0,3,6]),
        ("hellaswag","HellaSwag",(-1.12,1.12),[-1,0,1])]):
    ax = axes[i]
    ax.set_title(name,pad=5)
    ax.set(xlim=limits,ylim=(-.5,2.5),xticks=ticks,yticks=[2,1,0])
    ax.grid(axis="x",color="#DFE4E8",lw=.6)
    ax.axvline(0,lw=1,color="#70818C")
    ax.set_yticklabels(["Full − LoRA","Full − QLoRA","QLoRA − LoRA"] if i==0 else [])
    subset = [r for r in pairs if r["outcome"]==key]
    for j, r in enumerate(subset):
        x, lo, hi = (float(r[k]) for k in ("delta_pp","ci_low_pp","ci_high_pp"))
        ax.errorbar(x,2-j,xerr=[[x-lo],[hi-x]],color=colors[j],marker=["o","D","s"][j],
                    lw=1.55,ms=4.4,capsize=2.6,capthick=1.15)
fig.text(.59,.016,"Accuracy difference (percentage points)",ha="center",va="bottom")
fig.savefig(out/"contrasts.pdf")
plt.close(fig)

subjects = rows("report/main/mmlu_subjects.csv")
subject_rows = [[r["subject"].replace("_"," ").capitalize().replace("High school ", "HS ").replace(" us ", " US ").replace("european", "European"),
                    r["n_items"], f"{float(r['bf16_pct']):.1f}"] + [
                    f"{float(s['mean_pct']):.1f}" for m in ["nf4"]+methods for s in subjects
                    if s["model"]==m and s["subject"]==r["subject"]]
                   for r in subjects if r["model"]=="full"]
subject_rows.insert(5, [])
table("subjects", subject_rows)

# Pair predictions by item, including the four-example baseline.
def predictions(path):
    with (data / path / "predictions.jsonl").open() as file:
        rows = [json.loads(line) for line in file]
    assert len(rows) == 1319
    assert [r["index"] for r in rows] == list(range(1319))
    return rows

base = predictions("base_bf16/eval/gsm8k_test")
shots = predictions("base_bf16/eval/gsm8k_test_4shot")
nines = [predictions(f"{run}/eval/gsm8k_test") for method in methods for run in runs[method]]
assert all([r["question"] for r in run] == [r["question"] for r in base] for run in nines + [shots])
solved = [sum(row["correct_flexible"] for row in responses) for responses in zip(*nines)]
assert (solved.count(0), solved.count(9)) == (508, 209)
assert (sum(r["correct_flexible"] for r in base), sum(r["correct_flexible"] for r in shots)) == (116,382)

qwen = load("../gsm8k_filtered/prefreeze_test_check.json")["comparisons"]
pilot = []
for idx, label, lr in [(0,"Full FT","5"),(1,"LoRA","50"),(2,"QLoRA","50"),(4,"LoRA + MetaMathQA","200")]:
    r = qwen[idx]
    tuned = predictions(here.parents[1]/r["a"])
    ref = predictions(here.parents[1]/r["b"])
    assert [s["question"] for s in ref] == [s["question"] for s in tuned]
    gained = sum(a["correct_flexible"] and not b["correct_flexible"] for a,b in zip(tuned,ref))
    lost = sum(b["correct_flexible"] and not a["correct_flexible"] for a,b in zip(tuned,ref))
    assert (gained,lost)==(r["gained"],r["lost"])
    if idx == 0:
        for correct, expected in [(False,(291,95)),(True,(245,74))]:
            lengths = [(b["n_output_tokens"],a["n_output_tokens"]) for a,b in zip(tuned,ref)
                       if b["correct_flexible"] and a["correct_flexible"] == correct]
            assert tuple(map(median,zip(*lengths))) == expected
    pilot.append([label,lr,str(r["b_correct"]),str(r["a_correct"]),str(gained),str(lost),f"{r['a_pct']:.1f}",
                  f"{r['delta_pp']:.1f}".replace("-",r"$-$")])
table("pilots",pilot)
print("Verified the run summaries and rebuilt all tables and figures in", out)
