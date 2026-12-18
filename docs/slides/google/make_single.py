"""Standalone, Google-Slides-safe copies of single deck slides (Arial, wrapped text, deck page size).

    .venv/bin/python docs/slides/google/make_single.py 9 12

Each slide here mirrors its entry in docs/slides/slides.yaml. Keep the two in sync when editing text.
"""
import sys
from pathlib import Path

from matplotlib import font_manager
from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
DARK, GRAY, SLATE = "1A1A1A", "6B6B6B", "414D54"
FONT = "Arial"
W_IN, H_IN, M = 40 / 3, 7.5, 0.7
CONTENT = W_IN - 2 * M

SLIDES = {
    10: {
        "file": "AdaptAI_slide10_memorization.pptx",
        "title": "Qwen had already memorized GSM8K's training questions",
        "subtitle": "A model that has seen a question before scores better on it and can predict its wording. "
        "Our validation questions come from GSM8K's training split.",
        "columns": [4.6, 3.55, 3.78],
        "headers": ["What we measured", "Qwen2.5-1.5B-Instruct", "SmolLM2-1.7B"],
        "table": [
            ["Accuracy: training-split vs test questions", "84.4% vs 72.9%", "8.8% vs 8.8%"],
            ["Chance it predicts each next word: training vs test questions", "76% vs 10%", "16% vs 13%"],
            ["Effect of fine-tuning on the test score", "−13.2 to −18.0 points (it copied the short answer key)", "+26.7 to +28.0 points"],
        ],
        "caption": "The two splits are about equally hard: matching Qwen's test questions to validation's "
        "difficulty moves its score only to 73.6%. So we switched to SmolLM2.",
        "notes": "How did we know our first model, Qwen, had already seen GSM8K? Our validation questions come "
        "from GSM8K's training split. Qwen scored 84 percent on them but only 73 percent on the test questions, "
        "which are about as hard. It also predicted the wording of training questions far better: a 76 percent "
        "chance on each next word, against 10 percent on test questions. Fine-tuning then cut its test score "
        "13 to 18 points, mainly by copying GSM8K's short answers. SmolLM2 scored the same on both splits and "
        "improved with training, so we switched.",
    },
    9: {
        "file": "AdaptAI_slide09_scoring.pptx",
        "title": "How we scored the models, and what the scores miss",
        "subtitle": "Both scoring rules ignore writing style, so a model cannot gain or lose points just by "
        "changing how it formats an answer.",
        "label_w": 3.55,
        "rows": [
            ("Math learning\n(GSM8K)",
             "The model writes out a solution. We compare only its final number with the answer key, "
             "using the same rule for every model."),
            ("Forgetting checks\n(MMLU, HellaSwag)",
             "It does not generate an answer. We take the option it rates most likely, so there is "
             "no text to parse and no AI judge."),
            ("Is a difference real?",
             "We trained each method 3 times. A gap counts only if it is bigger than the run-to-run "
             "spread and its 95% interval excludes zero."),
            ("What the scores miss",
             "Whether the reasoning steps are correct, long-form writing, code, chat, and safety."),
        ],
        "notes": "For math, the model writes a solution and we only check the final number, with the same rule "
        "for every model. For MMLU and HellaSwag the model does not generate anything; we take the option it "
        "rates most likely. So a change in writing style cannot look like learning or forgetting. A difference "
        "only counts if it beats the spread across our three training runs. What we miss: whether the "
        "reasoning is right, long writing, code, chat, and safety.",
    },
    12: {
        "file": "AdaptAI_slide12_conclusion.pptx",
        "title": 'Adapters learned nearly as much, so cost decides',
        "subtitle": 'Scope: one 1.7B model, one math dataset, three training runs per method.',
        "label_w": 2.75,
        "size": 18,
        "rows": [('Our answer', "Adapters kept 95–97% of the gain; tuning caused no detectable forgetting."), ('The trade-off', 'LoRA cut memory 5× but ran slower; QLoRA cut it 7× but lost accuracy.'), ('What we learned', "Check for benchmark exposure and compression loss before comparing."), ('For the final report', ['Measure serving speed and cost on an L4 GPU.', 'Vary adapter rank (4 vs 64) and placement (attention vs MLP layers).', 'Retrain at 4× the learning rate to see whether forgetting appears.', 'Scan for train–test overlap, and rerun one job from scratch.']), ('With 10× budget', 'A 7–8B model and a second task, with 5 runs per method.')],
        "notes": 'Back to our question. Adapters learned nearly as much as full fine-tuning, 95 to 97 percent of the math gain, and fine-tuning caused no detectable forgetting. So the choice comes down to cost: LoRA needs about a fifth of the memory, and QLoRA saves more but pays for it in compression. Our first model taught us to check for benchmark exposure first. For the final report, we will measure serving cost on an L4, vary adapter rank and placement, retrain at four times the learning rate to see if forgetting appears, and check overlap and reproducibility. With ten times the budget, we would repeat this on a larger model and a second task. Thank you.',
    },
}


def lines_needed(text, width_in, size, bold):
    path = font_manager.findfont(font_manager.FontProperties(family=FONT, weight="bold" if bold else "normal"))
    font = ImageFont.truetype(path, size=size * 4)
    limit = width_in * 72 * 4 * 0.98
    count = 0
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = f"{line} {word}" if line else word
            if line and font.getlength(trial) > limit:
                count, line = count + 1, word
            else:
                line = trial
        count += 1
    return count


def box(slide, x, y, w, h, text, size, color=DARK, bold=False, align=PP_ALIGN.LEFT):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.15
        run = p.add_run()
        run.text = line
        run.font.name, run.font.size, run.font.bold = FONT, Pt(size), bold
        run.font.color.rgb = RGBColor.from_string(color)


def draw_table(slide, spec, y):
    widths, size, gap = spec["columns"], 18, 0.28
    lead = size * 1.25 / 72
    xs = [M + sum(widths[:i]) for i in range(len(widths))]
    for x, w, text in zip(xs, widths, spec["headers"]):
        box(slide, x, y, w - 0.2, 16 * 1.25 / 72, text, 16, color=GRAY)
    y += 16 * 1.25 / 72 + 0.22
    for row in spec["table"]:
        h = max(lines_needed(t, w - 0.2, size, i == 0) for i, (t, w) in enumerate(zip(row, widths))) * lead
        for i, (x, w, t) in enumerate(zip(xs, widths, row)):
            box(slide, x, y, w - 0.2, h, t, size, bold=(i == 0))
        y += h + gap
    return y


def finish(slide, prs, spec, number, y):
    if cap := spec.get("caption"):
        h = lines_needed(cap, CONTENT, 16, False) * 16 * 1.25 / 72
        cy = max(y + 0.1, 6.7 - h)
        box(slide, M, cy, CONTENT, h, cap, 16, color=GRAY)
        y = cy + h
    if y > 6.8:
        raise ValueError(f"Slide {number} content runs to {y:.2f} in; shorten it.")
    box(slide, W_IN - M - 1.0, 6.87, 1.0, 0.2, str(number), 10.5, color=GRAY, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = spec["notes"]
    out = HERE / spec["file"]
    prs.save(out)
    print(f"slide {number}: {out.name}, content ends at {y:.2f} in, notes {len(spec['notes'].split())} words")


def build(number):
    spec = SLIDES[number]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W_IN), Inches(H_IN)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")

    y = 0.55
    title_h = lines_needed(spec["title"], CONTENT, 30, True) * 30 * 1.2 / 72
    box(slide, M, y, CONTENT, title_h, spec["title"], 30, bold=True)
    y += title_h + 0.2
    sub_h = lines_needed(spec["subtitle"], CONTENT, 18, False) * 18 * 1.25 / 72
    box(slide, M, y, CONTENT, sub_h, spec["subtitle"], 18, color=GRAY)
    y += sub_h + 0.45

    if "table" in spec:
        y = draw_table(slide, spec, y)
        finish(slide, prs, spec, number, y)
        return
    label_w, gap = spec["label_w"], 0.35
    size = spec.get("size", 19)
    lead = size * 1.25 / 72
    text_x, text_w = M + label_w + gap, CONTENT - label_w - gap
    for label, body in spec["rows"]:
        numbered = isinstance(body, list)
        yy = y
        for k, text in enumerate(body if numbered else [body], 1):
            line = f"{k}.  {text}" if numbered else text
            h = lines_needed(line, text_w, size, False) * lead
            box(slide, text_x, yy, text_w, h, line, size)
            yy += h + (0.07 if numbered else 0)
        lh = lines_needed(label, label_w, size, True) * lead
        box(slide, M, y, label_w, lh, label, size, color=SLATE, bold=True)
        y = max(yy, y + lh) + (0.24 if numbered or size < 19 else 0.32)
    if y > 6.75:
        raise ValueError(f"Slide {number} content runs to {y:.2f} in; shorten it.")

    box(slide, W_IN - M - 1.0, 6.87, 1.0, 0.2, str(number), 10.5, color=GRAY, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = spec["notes"]
    out = HERE / spec["file"]
    prs.save(out)
    print(f"slide {number}: {out.name}, content ends at {y:.2f} in, notes {len(spec['notes'].split())} words")


if __name__ == "__main__":
    for arg in sys.argv[1:] or SLIDES:
        build(int(arg))
