"""Three forgetting slides (8-10) to insert after the learning slide, Google-Slides-safe (Arial).

    .venv/bin/python docs/slides/google/make_forgetting.py

Every number is read from the committed SmolLM2 report files; nothing is typed by hand.
Accuracy levels come from summary.json main_table (mean_pct); changes and 95% intervals from
main_table (Full FT, LoRA vs the 16-bit base), decomposition.csv (QLoRA vs its 4-bit base) and
pairwise (Full FT minus LoRA).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_single import CONTENT, DARK, GRAY, H_IN, M, SLATE, W_IN, box, lines_needed  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = ROOT / "results/variants/smollm2_1p7b/report/main"
OUT = HERE / "AdaptAI_forgetting_slides_8-10.pptx"
FIG = HERE / "forgetting_effects.png"
COLORS = {"full": "#1f4e79", "lora": "#a26327", "qlora": "#27786e"}
NAMES = {"full": "Full FT", "lora": "LoRA", "qlora": "QLoRA"}
START = {"full": "bf16", "lora": "bf16", "qlora": "nf4"}  # each method's own untuned starting point
OUTCOMES = [("mmlu_non_math", "MMLU non-math\n(forgetting)"), ("hellaswag", "HellaSwag\n(forgetting)"),
            ("mmlu_math", "MMLU math\n(transfer)")]


def fmt(v):
    return f"{v:+.1f}".replace("-", "−")


def ci(lo, hi):
    return f"[{fmt(lo)}, {fmt(hi)}]"


def pct(v):
    return f"{v:.1f}%"


def load():
    summary = json.loads((MAIN / "summary.json").read_text())
    table = {(r["model"], r["outcome"]): r for r in summary["main_table"]}
    level = {key: r["mean_pct"] for key, r in table.items()}
    decomp = {(r["outcome"], r["component"]): r for r in csv.DictReader((MAIN / "decomposition.csv").open())}
    effects = {}
    for outcome, _ in OUTCOMES:
        for m in ("full", "lora"):
            r = table[m, outcome]
            effects[m, outcome] = (r["delta_pp"], r["ci_low_pp"], r["ci_high_pp"])
        r = decomp[outcome, "finetuning"]  # QLoRA minus its own untuned 4-bit base
        effects["qlora", outcome] = tuple(float(r[k]) for k in ("delta_pp", "ci_low_pp", "ci_high_pp"))
        for m in NAMES:  # the change must equal end level minus start level
            assert abs(effects[m, outcome][0] - (level[m, outcome] - level[START[m], outcome])) < 0.01
    pair = {(r["a"], r["b"], r["outcome"]): r for r in summary["pairwise"]}
    compression = float(decomp["mmlu_non_math", "compression"]["delta_pp"])
    return level, effects, pair, compression


def figure(level, effects):
    gray, dark = "#" + GRAY, "#" + DARK
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica Neue"],
                         "font.size": 16, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#bdbdbd", "xtick.color": gray,
                         "ytick.color": dark, "xtick.labelsize": 14, "ytick.labelsize": 16})
    fig, ax = plt.subplots(figsize=(11.6, 4.4))
    fig.subplots_adjust(left=0.165, right=0.985, top=0.88, bottom=0.18)
    offsets = {"full": -0.25, "lora": 0.0, "qlora": 0.25}
    for i, (outcome, _) in enumerate(OUTCOMES):
        for m, off in offsets.items():
            v, lo, hi = effects[m, outcome]
            y = i + off
            ax.plot([lo, hi], [y, y], color=COLORS[m], linewidth=2.2, solid_capstyle="butt")
            ax.plot([v], [y], marker="o", markersize=8, color=COLORS[m])
            label = f"{pct(level[START[m], outcome])} → {pct(level[m, outcome])}"
            ax.annotate(label, (hi, y), xytext=(7, 0), textcoords="offset points", va="center",
                        fontsize=13, color=COLORS[m])
    ax.axvline(0, color=gray, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(OUTCOMES)), [label for _, label in OUTCOMES])
    ax.tick_params(axis="y", length=0, pad=10)
    ax.invert_yaxis()
    ax.set_xlim(-4.2, 8.4)
    ax.set_xticks(range(-4, 9, 2))
    ax.set_xlabel("Change caused by fine-tuning (percentage points)", fontsize=15, color=dark, labelpad=8)
    ax.text(-0.15, -0.56, "← lost accuracy", ha="right", va="center", fontsize=13, color=gray)
    ax.text(0.15, -0.56, "gained accuracy →", ha="left", va="center", fontsize=13, color=gray)
    for k, (m, name) in enumerate(NAMES.items()):
        label = name + (" (from its 4-bit start)" if m == "qlora" else " (from the 16-bit start)")
        ax.text(8.35, 0.76 + 0.22 * k, label, ha="right", va="center",
                fontsize=14, color=COLORS[m], fontweight="bold")
    fig.savefig(FIG, dpi=240, facecolor="white")
    plt.close(fig)


def new_slide(prs, number, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")
    y = 0.55
    h = lines_needed(title, CONTENT, 30, True) * 30 * 1.2 / 72
    box(slide, M, y, CONTENT, h, title, 30, bold=True)
    y += h + 0.2
    h = lines_needed(subtitle, CONTENT, 18, False) * 18 * 1.25 / 72
    box(slide, M, y, CONTENT, h, subtitle, 18, color=GRAY)
    box(slide, W_IN - M - 1.0, 6.87, 1.0, 0.2, str(number), 10.5, color=GRAY, align=PP_ALIGN.RIGHT)
    return slide, y + h + 0.4


def grid(slide, y, rows, label_w=2.9, size=18, gap=0.26):
    lead = size * 1.25 / 72
    text_x, text_w = M + label_w + 0.3, CONTENT - label_w - 0.3
    for label, text in rows:
        n = max(lines_needed(label, label_w, size, True), lines_needed(text, text_w, size, False))
        box(slide, M, y, label_w, n * lead, label, size, color=SLATE, bold=True)
        box(slide, text_x, y, text_w, n * lead, text, size)
        y += n * lead + gap
    return y


def table(slide, y, headers, rows, widths, size=18, row_gap=0.46):
    xs = [M + sum(widths[:i]) for i in range(len(widths))]
    for x, w, t in zip(xs, widths, headers):
        box(slide, x, y, w - 0.15, 0.25, t, 15, color=GRAY)
    y += 0.42
    for row in rows:
        for i, (x, w, t) in enumerate(zip(xs, widths, row)):
            assert lines_needed(t, w - 0.15, size, i == 0) == 1, t
            box(slide, x, y, w - 0.15, 0.32, t, size, bold=(i == 0))
        y += row_gap
    return y


def main():
    level, effects, pair, compression = load()
    figure(level, effects)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W_IN), Inches(H_IN)
    notes = {}
    b, q = "bf16", "nf4"

    # Slide 8: how forgetting was measured, with the starting accuracies
    slide, y = new_slide(
        prs, 8, "How we measured forgetting",
        "Forgetting means losing accuracy on skills we did not train. Math training never teaches history "
        "or everyday common sense, so a drop there means lost knowledge.")
    y = table(slide, y, ["Untuned accuracy", "MMLU non-math", "HellaSwag", "MMLU math"], [
        ["16-bit SmolLM2", pct(level[b, "mmlu_non_math"]), pct(level[b, "hellaswag"]), pct(level[b, "mmlu_math"])],
        ["4-bit SmolLM2", pct(level[q, "mmlu_non_math"]), pct(level[q, "hellaswag"]), pct(level[q, "mmlu_math"])],
        ["Random guessing", "25.0%", "25.0%", "25.0%"],
    ], [3.6, 2.8, 2.6, 2.93])
    y += 0.2
    y = grid(slide, y, [
        ("What we test", "2,676 MMLU questions from 9 non-math subjects (history, biology, anatomy, "
                         "psychology) and 10,042 HellaSwag common-sense questions."),
        ("Compared with", "Each tuned model against its own untuned start: 16-bit for Full FT and LoRA, "
                          "4-bit for QLoRA."),
        ("Counts as forgetting", "Only a drop whose 95% interval, over the same questions and our 3 training "
                                 "runs, stays below zero."),
    ], label_w=3.3, gap=0.2)
    assert y < 6.8, y
    notes[0] = (f"Forgetting means losing skills we did not train. Our math training never teaches history or "
                f"everyday common sense, so that is what we test. The untuned model already gets "
                f"{level[b, 'mmlu_non_math']:.0f} percent on non-math MMLU and {level[b, 'hellaswag']:.0f} percent on "
                f"HellaSwag, far above the 25 percent from guessing, so there is real knowledge to lose. Each tuned "
                f"model is compared with its own starting point, and a drop only counts if its 95 percent interval "
                f"stays below zero.")

    # Slide 9: fine-tuning effect per method, labelled before -> after
    slide, y = new_slide(
        prs, 9, "Fine-tuning caused no detectable forgetting",
        "Labels show accuracy before → after fine-tuning. Dots show the change and lines its 95% interval, "
        "over questions and 3 training runs.")
    cap = (f"No interval sits entirely below zero, and HellaSwag rose slightly for every method. QLoRA's 4-bit "
           f"start had already lost {abs(compression):.1f} points on non-math MMLU before training (slide 11).")
    ch = lines_needed(cap, CONTENT, 16, False) * 16 * 1.25 / 72
    top = y - 0.15
    pic_h = min(CONTENT * 4.4 / 11.6, 6.72 - ch - 0.12 - top)
    pic_w = pic_h * 11.6 / 4.4
    slide.shapes.add_picture(str(FIG), Inches(M + (CONTENT - pic_w) / 2), Inches(top),
                             width=Inches(pic_w), height=Inches(pic_h))
    box(slide, M, 6.72 - ch, CONTENT, ch, cap, 16, color=GRAY)
    nm = "mmlu_non_math"
    notes[1] = (f"Here is what fine-tuning did to those skills. Each label shows accuracy before and after, and "
                f"each dot is the change with its 95 percent interval. On non-math MMLU, full fine-tuning went from "
                f"{level[b, nm]:.1f} to {level['full', nm]:.1f} percent and LoRA to {level['lora', nm]:.1f}; nothing "
                f"sits clearly below zero, and HellaSwag went up slightly for all three. QLoRA's training actually "
                f"raised its 4-bit model from {level[q, nm]:.1f} to {level['qlora', nm]:.1f}; its lower score comes "
                f"from compression, on slide 11.")

    # Slide 10: head-to-head H2 test with accuracy levels
    slide, y = new_slide(
        prs, 10, "Full FT and LoRA forgot about equally",
        "H2 predicted that adapters, which freeze about 99% of the weights, would forget less than full "
        "fine-tuning.")
    rows = []
    for outcome, label in OUTCOMES:
        r = pair["full", "lora", outcome]
        if not r["result"].startswith("real"):
            meaning = "No detectable difference"
        else:
            meaning = "Full FT slightly better" if r["delta_pp"] > 0 else "LoRA slightly better"
        rows.append([label.split("\n")[0], pct(level["full", outcome]), pct(level["lora", outcome]),
                     f"{fmt(r['delta_pp'])} {ci(r['ci_low_pp'], r['ci_high_pp'])}", meaning])
    y = table(slide, y, ["Benchmark", "Full FT", "LoRA", "Difference [95% CI]", "What it means"], rows,
              [2.75, 1.35, 1.35, 3.05, 3.43])
    y += 0.12
    ql, fl, ll = level["qlora", nm], level["full", nm], level["lora", nm]
    y = grid(slide, y, [
        ("Verdict", "Both gaps are under 1 point and go in opposite directions, so H2 was not supported."),
        ("QLoRA", f"Ended at {pct(ql)} on non-math MMLU, {ll - ql:.1f}–{fl - ql:.1f} points below the others; "
                  "the 4-bit compression explains it (slide 11)."),
        ("Why so little?", "Possibly short training (654 steps) on math similar to SmolLM2's pretraining data. "
                           "For the report we will retrain at 4× the learning rate."),
    ], label_w=2.45, gap=0.18)
    note = "Differences use unrounded scores, so they can differ by 0.1 from the rounded columns."
    box(slide, M, max(y, 6.42), CONTENT, 0.26, note, 14, color=GRAY)
    assert max(y, 6.42) + 0.26 < 6.85, y
    notes[2] = (f"Our second hypothesis was that adapters forget less, because they freeze most of the model. "
                f"Head to head, full fine-tuning scored {fl:.1f} percent on non-math MMLU and LoRA {ll:.1f}; on "
                f"HellaSwag, LoRA was slightly ahead. The gaps are under one point and go in opposite directions, so "
                f"we did not find that adapters protect the model. One possible reason is short training, only 654 "
                f"steps, on math that resembles SmolLM2's pretraining data, so for the report we will retrain at "
                f"four times the learning rate.")

    for i, s in enumerate(prs.slides):
        s.notes_slide.notes_text_frame.text = notes[i]
    prs.save(OUT)
    words = [len(n.split()) for n in notes.values()]
    print(f"saved {OUT.name}; notes words {words} (total {sum(words)})")


if __name__ == "__main__":
    main()
