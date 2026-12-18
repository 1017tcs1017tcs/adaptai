"""Build the AdaptAI talk from YAML. Add --render to export PDF and slide PNGs."""

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import excerpts
import make_figures
import yaml
from deck_data import prepare
from lxml import etree
from matplotlib import font_manager
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.opc.package import Part
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
W, H, MARGIN = 40 / 3, 7.5, 0.70
CONTENT = W - 2 * MARGIN
SOURCE_PATH = re.compile(
    r"(?:configs|results|src|scripts|data|docs|output)/[A-Za-z0-9_./*+-]+"
    r"(?:\{[A-Za-z0-9_,.-]+\}[A-Za-z0-9_./*+-]*)*"
)
DARK, GRAY, ACCENT = "1a1a1a", "6b6b6b", "414d54"
FAMILIES = {font.name for font in font_manager.fontManager.ttflist}
SANS = "Helvetica Neue" if "Helvetica Neue" in FAMILIES else "Arial"
CODE = "Menlo"


def rgb(value):
    return RGBColor.from_string(value.upper())


def evidence_links(source):
    for match in SOURCE_PATH.finditer(source):
        label = match.group().rstrip(".")
        path = re.split(r"[*{]", label, maxsplit=1)[0].rsplit("/", 1)[0] if any(c in label for c in "*{") else label
        target = HERE.parents[1] / path
        if not target.exists():
            raise ValueError(f"Missing evidence source: {path}")
        kind = "blob" if target.is_file() else "tree"
        url = f"https://github.com/1017tcs1017tcs/adaptai/{kind}/main/{quote(path)}"
        span = re.match(r",?\s*lines?\s+(\d+)(?:[–-](\d+))?", source[match.end():])
        if span and target.is_file():
            start, end = map(int, (span[1], span[2] or span[1]))
            if not 1 <= start <= end <= len(target.read_text().splitlines()):
                raise ValueError(f"Invalid evidence line range: {source}")
            url += f"#L{start}" + (f"-L{end}" if end != start else "")
        yield label, url


def measured_lines(text, width, size, face, bold, wrap):
    file = font_manager.findfont(
        font_manager.FontProperties(family=face, weight="bold" if bold else "normal")
    )
    font = ImageFont.truetype(file, size=round(size * 4))
    # Measure in quarter points. Leave modest room for differences between renderers.
    limit = width * 72 * 4 * 0.97
    lines = []
    for paragraph in text.split("\n"):
        if not wrap:
            if font.getlength(paragraph) > limit:
                raise ValueError(f"{face} line is too wide for {width:.2f} inches: {paragraph}")
            lines.append(paragraph)
            continue
        line = ""
        for word in paragraph.split():
            combined = f"{line} {word}" if line else word
            if line and font.getlength(combined) > limit:
                lines.append(line)
                line = word
            else:
                line = combined
        if font.getlength(line) > limit:
            raise ValueError(f"Word exceeds text width: {line}")
        lines.append(line)
    return lines


def write_text(
    frame,
    text,
    w,
    h,
    size,
    color=DARK,
    face=SANS,
    bold=False,
    wrap=False,
    align=PP_ALIGN.LEFT,
    padding=0,
    line_ratio=1.22,
):
    frame.clear()
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.word_wrap = False
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = frame.margin_right = Inches(padding)
    frame.margin_top = frame.margin_bottom = 0
    lines = measured_lines(text, w - 2 * padding, size, face, bold, wrap)
    leading = size * line_ratio
    if len(lines) * leading > h * 72 + 1:
        raise ValueError(f"Text requires {len(lines) * leading:.0f} pt; available {h * 72:.0f} pt: {text}")
    for i, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = Pt(leading)
        paragraph.space_after = paragraph.space_before = Pt(0)
        run = paragraph.add_run()
        run.text = line
        run.font.name, run.font.size, run.font.bold = face, Pt(size), bold
        run.font.color.rgb = rgb(color)


def textbox(slide, name, x, y, w, h, text, size, *, fill=None, **kwargs):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    shape.name = name
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
    write_text(shape.text_frame, text, w, h, size, **kwargs)
    return shape


def picture(slide, stem, y, available_height, x=MARGIN, available_width=CONTENT):
    png = HERE / "figures" / f"{stem}.png"
    svg = png.with_suffix(".svg")
    with Image.open(png) as image:
        aspect = image.width / image.height
    w = min(available_width, available_height * aspect)
    h = w / aspect
    pic = slide.shapes.add_picture(
        str(png),
        Inches(x + (available_width - w) / 2),
        Inches(y + (available_height - h) / 2),
        width=Inches(w),
        height=Inches(h),
    )
    pic.name = stem
    # Store a vector original alongside the PNG fallback inside the PowerPoint picture.
    package = slide.part.package
    part = Part(package.next_partname("/ppt/media/figure%d.svg"), "image/svg+xml", package, svg.read_bytes())
    rid = slide.part.relate_to(part, RT.IMAGE)
    blip = pic._element.blipFill.blip
    extensions = etree.SubElement(blip, qn("a:extLst"))
    entry = etree.SubElement(extensions, qn("a:ext"), uri="{96DAC541-7B7A-43D3-8B79-37D633B846F1}")
    ns = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"
    vector = etree.SubElement(entry, f"{{{ns}}}svgBlip", nsmap={"asvg": ns})
    vector.set(qn("r:embed"), rid)


def editable_table(slide, item):
    rows = [item["headers"], *item["rows"]]
    ncols = len(rows[0])
    weights = item["widths"]
    if len(weights) != ncols or any(len(row) != ncols for row in rows):
        raise ValueError("Table column count differs from headers or widths.")
    width = item.get("table_width", CONTENT)
    x = item.get("table_x", MARGIN)
    widths = [width * w / sum(weights) for w in weights]
    row_h = item.get("row_height", min(0.77, 3.95 / len(rows)))
    header_h = item.get("header_height", 0.43)
    heights = [header_h] + [row_h] * (len(rows) - 1)
    top = item.get("table_top", 2.07)
    shape = slide.shapes.add_table(
        len(rows), ncols, Inches(x), Inches(top), Inches(width), Inches(sum(heights))
    )
    shape.name = "Comparison"
    table = shape.table
    table.first_row = table.last_row = table.horz_banding = table.vert_banding = False
    for j, width in enumerate(widths):
        table.columns[j].width = Inches(width)
    for i, row in enumerate(rows):
        table.rows[i].height = Inches(heights[i])
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb("ffffff")
            cell.margin_left = Inches(0 if j == 0 else 0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = 0
            for edge in ("lnL", "lnR", "lnT", "lnB"):
                border = etree.SubElement(cell._tc.get_or_add_tcPr(), qn("a:" + edge), w="0")
                etree.SubElement(border, qn("a:noFill"))
            align = PP_ALIGN.RIGHT if j in item.get("numeric_columns", []) else PP_ALIGN.LEFT
            size = item.get("table_size", 18)
            padding = 0 if j == 0 else item.get("cell_padding", 0.08)
            write_text(
                cell.text_frame,
                str(value),
                widths[j],
                heights[i],
                size if i else min(size, 16),
                color=GRAY if i == 0 else DARK,
                bold=(i > 0 and j == 0),
                wrap=True,
                align=align,
                padding=padding,
                line_ratio=1.13,
            )
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE


def code_block(slide, key, top, height, label=None):
    snippet = excerpts.EXCERPTS[key]
    code = (HERE / "excerpts" / f"{key}.txt").read_text().rstrip("\n")
    if code != snippet.extract().rstrip("\n"):
        raise ValueError(f"Stale excerpt: {snippet.caption}")
    if label:
        textbox(
            slide,
            "Source range",
            MARGIN,
            top - 0.39,
            CONTENT,
            0.34,
            label if key == "min_k" else f"{label}     {snippet.caption}",
            14,
            color=GRAY,
        )
    textbox(
        slide, "Source code", MARGIN, top, CONTENT, height, code, 14, face=CODE, fill="f5f5f5", padding=0.23
    )
    if not label:
        textbox(
            slide, "Source range", MARGIN, top + height + 0.11, CONTENT, 0.35, snippet.caption, 14, color=GRAY
        )


def stage_box(slide, title, x, y, w, h):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = f"{title} stage"
    box.fill.solid()
    box.fill.fore_color.rgb = rgb("ffffff")
    box.line.color.rgb = rgb("bdbdbd")
    box.line.width = Pt(0.75)
    box.shadow.inherit = False
    box._element.find(qn("p:style")).find(qn("a:effectRef")).set("idx", "0")


def stage_arrow(slide, x1, y1, x2, y2, color=GRAY, weight=1.15):
    arrow = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    arrow.name = "Next stage"
    arrow.shadow.inherit = False
    arrow._element.find(qn("p:style")).find(qn("a:effectRef")).set("idx", "0")
    arrow.line.color.rgb = rgb(color)
    arrow.line.width = Pt(weight)
    etree.SubElement(arrow._element.spPr.ln, qn("a:tailEnd"), type="triangle", w="sm", len="sm")


def workflow(slide, stages):
    gap = 0.46
    width = (CONTENT - gap * (len(stages) - 1)) / len(stages)
    top, height = 2.42, 2.28
    for i, (title, detail) in enumerate(stages):
        x = MARGIN + i * (width + gap)
        stage_box(slide, title, x, top, width, height)
        textbox(slide, "Stage name", x + 0.15, top + 0.19, width - 0.3, 0.46, title, 21, bold=True)
        body = textbox(slide, "Stage details", x + 0.15, top + 0.86, width - 0.3, 1.22, detail, 18, wrap=True)
        body.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        if i + 1 < len(stages):
            middle = top + height / 2
            stage_arrow(slide, x + width + 0.035, middle, x + width + gap - 0.035, middle,
                        ACCENT if i == 1 else GRAY, 1.65 if i == 1 else 0.85)
    train_x = MARGIN + width + gap
    textbox(
        slide,
        "Training recovery",
        train_x,
        4.9,
        W - MARGIN - train_x,
        0.89,
        "Checkpoint every 100 steps (adapters) or 327 steps (Full FT) → sync to the bucket every 5 min → resume from the last complete checkpoint.",
        17,
        color=GRAY,
        wrap=True,
    )


def system_diagram(slide, stages, top):
    if len(stages) != 6:
        raise ValueError("The system diagram needs six stages in execution order.")
    gap = 0.40
    width = (CONTENT - 2 * gap) / 3
    row_gap = 0.28
    height = (6.16 - top - row_gap) / 2
    xs = [MARGIN + col * (width + gap) for col in range(3)]
    for i, (title, detail) in enumerate(stages):
        row, col = divmod(i, 3)
        x = xs[col if row == 0 else 2 - col]
        y = top + row * (height + row_gap)
        stage_box(slide, title, x, y, width, height)
        textbox(slide, "Stage name", x + 0.14, y + 0.10, width - 0.28, 0.39, title, 21, bold=True)
        body = textbox(slide, "Stage details", x + 0.14, y + 0.50, width - 0.28, height - 0.55,
                       detail, 16.5, wrap=True, line_ratio=1.12)
        body.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    for col in range(2):
        left, right = xs[col] + width + 0.03, xs[col + 1] - 0.03
        stage_arrow(slide, left, top + height / 2, right, top + height / 2)
        y = top + 1.5 * height + row_gap
        stage_arrow(slide, right, y, left, y)
    turn = xs[-1] + width / 2
    stage_arrow(slide, turn, top + height + 0.03, turn, top + height + row_gap - 0.03)


def summary_rows(slide, pairs, top):
    if len(pairs) not in (3, 4):
        raise ValueError("A summary needs three or four rows.")
    top = max(2.02, top)
    step = min(1.31, (6.58 - top) / len(pairs))
    for i, (label, detail) in enumerate(pairs):
        y = top + i * step
        h = step - 0.04
        textbox(slide, "Topic", MARGIN, y, 2.48, h, label, 20, bold=True, color=ACCENT, wrap=True)
        textbox(slide, "Finding", MARGIN + 2.65, y, CONTENT - 2.65, h, detail, 21, wrap=True)


def grid_rows(slide, rows, top, size=18, gap=0.22):
    """Label column plus a sentence or a numbered list per row; every line is measured."""
    label_w, text_x = 2.6, MARGIN + 2.8
    text_w = CONTENT - 2.8
    lead = size * 1.22 / 72
    y = max(1.95, top)
    for label, body in rows:
        numbered = isinstance(body, list)
        yy = y
        for j, text in enumerate(body if numbered else [body], 1):
            line = f"{j}.  {text}" if numbered else text
            n = len(measured_lines(line, text_w, size, SANS, False, True))
            textbox(slide, "Grid text", text_x, yy, text_w, n * lead + 0.02, line, size, wrap=True)
            yy += n * lead + (0.07 if numbered else 0)
        n_label = len(measured_lines(label, label_w, size, SANS, True, True))
        textbox(
            slide, "Grid label", MARGIN, y, label_w, n_label * lead + 0.02, label, size,
            bold=True, color=ACCENT, wrap=True,
        )
        y = max(yy, y + n_label * lead) + gap
    if y - gap > 6.7:
        raise ValueError(f"Grid content ends at {y - gap:.2f} in; shorten it.")


def heading(slide, item):
    title = item["title"]
    size = 32
    min_size = 30 if item.get("backup") or "\n" in title else 28
    while size > min_size and len(measured_lines(title, CONTENT, size, SANS, True, True)) > 1:
        size -= 1
    n = len(measured_lines(title, CONTENT, size, SANS, True, True))
    h = n * size * 1.18 / 72 + 0.08
    textbox(slide, "Title", MARGIN, 0.50, CONTENT, h, title, size, bold=True, wrap=True, line_ratio=1.18)
    bottom = 0.50 + h
    if subtitle := item.get("subtitle"):
        n = len(measured_lines(subtitle, CONTENT, 18.5, SANS, False, True))
        h = n * 18.5 * 1.17 / 72 + 0.06
        textbox(
            slide,
            "Subtitle",
            MARGIN,
            bottom + 0.17,
            CONTENT,
            h,
            subtitle,
            18.5,
            color=GRAY,
            wrap=True,
            line_ratio=1.17,
        )
        bottom += 0.17 + h
    return max(1.88, bottom + 0.11)


def add_slide(prs, item, index, backup_index=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb("ffffff")
    layout = item["layout"]
    folio = f"Backup · {backup_index}" if backup_index is not None else str(index)
    textbox(
        slide,
        "Slide number",
        W - MARGIN - 1.25,
        6.87,
        1.25,
        0.20,
        folio,
        12,
        color=GRAY,
        align=PP_ALIGN.RIGHT,
    )
    if layout == "title":
        textbox(slide, "Project", MARGIN, 1.58, CONTENT, 0.49, item["project"], 22, color=ACCENT)
        textbox(slide, "Title", MARGIN, 2.20, CONTENT, 1.43, item["title"], 34, bold=True, wrap=True)
        if item.get("subtitle"):
            textbox(slide, "Subtitle", MARGIN, 3.66, CONTENT, 0.52, item["subtitle"], 21, color=GRAY)
        textbox(slide, "Authors", MARGIN, 4.41, CONTENT, 0.6, item["authors"], 21)
        textbox(slide, "Course", MARGIN, 5.08, CONTENT, 0.4, item["course"], 18, color=GRAY)
    else:
        top = heading(slide, item)
        if layout == "figure":
            if "flow" in item:
                workflow(slide, item["flow"])
            else:
                picture(slide, item["figure"], top, 6.05 - top)
        elif layout == "summary":
            summary_rows(slide, item["details"], top)
        elif layout == "grid":
            grid_rows(slide, item["grid"], top)
        elif layout == "system-diagram":
            system_diagram(slide, item["stages"], top)
        elif layout == "diagnosis":
            code_block(slide, item["excerpt"], top + 0.49, 1.02, item["code_legend"])
            textbox(
                slide,
                "Code source",
                MARGIN,
                top + 1.57,
                CONTENT,
                0.32,
                excerpts.EXCERPTS[item["excerpt"]].caption,
                14,
                color=GRAY,
            )
            editable_table(slide, item | {"table_top": max(item["table_top"], top + 2.05)})
        elif layout == "recovery":
            picture(slide, item["figure"], top + 0.06, 5.99 - top, available_width=7.64)
            tx = MARGIN + 7.98
            textbox(slide, "Table title", tx, 2.68, CONTENT - 7.98, 0.4, item["table_label"], 18, bold=True)
            editable_table(slide, item | {"table_x": tx, "table_width": CONTENT - 7.98, "table_top": 3.28})
        elif layout == "code":
            if "excerpts" in item:
                first, second = item["excerpts"]
                code_block(slide, first["key"], max(2.29, top + 0.43), 1.77, first["label"])
                code_block(slide, second["key"], 4.67, 1.25, second["label"])
            else:
                key = item["excerpt"]
                lines = len(excerpts.EXCERPTS[key].extract().splitlines())
                height = max(1.45, (lines * 17.1 + 39) / 72)
                code_block(slide, key, 2.0 + (3.7 - height) / 2, height)
        elif layout == "table":
            editable_table(slide, item | {"table_top": max(top, item.get("table_top", 2.07))})
        elif layout == "statement":
            claim_top = max(2.02, top)
            textbox(slide, "Claim", MARGIN, claim_top, CONTENT, 1.10, item["claim"], 24, bold=True, wrap=True)
            lines = item.get("lines", [])
            if len(lines) > 3:
                raise ValueError("A statement supports at most three lines of detail.")
            for j, line in enumerate(lines):
                textbox(slide, "Detail", MARGIN, claim_top + 1.44 + j * 0.83, CONTENT, 0.76, line, 20, wrap=True)
        elif layout == "two-column":
            gutter = 0.76
            width = (CONTENT - gutter) / 2
            for col, side in enumerate(("left", "right")):
                panel = item[side]
                x = MARGIN + col * (width + gutter)
                textbox(
                    slide, "Column heading", x, 2.59, width, 0.6, panel["title"], 23, color=ACCENT, bold=True
                )
                shape = textbox(
                    slide, "Column text", x, 3.46, width, 2.20, panel["text"], 23, wrap=True, line_ratio=1.32
                )
                shape.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        else:
            raise ValueError(f"Unknown layout: {layout}")
        if item.get("caption"):
            size = item.get("caption_size", 15.5)
            height = max(0.62, len(measured_lines(item["caption"], CONTENT, size, SANS, False, True))
                         * size * 1.18 / 72 + 0.01)
            textbox(
                slide,
                "Figure note",
                MARGIN,
                6.75 - height,
                CONTENT,
                height,
                item["caption"],
                size,
                color=GRAY,
                wrap=True,
                line_ratio=1.18,
            )
    notes = item.get("notes", "").strip()
    if not notes:
        raise ValueError(f"Slide {index} needs speaker notes.")
    if "/Users/" in notes or "\nSources" in notes or "—" in notes:
        raise ValueError("Spoken notes contain a source block, a local path or an em dash.")
    slide.notes_slide.notes_text_frame.text = notes
    sources = list(item.get("sources", []))
    sources.extend(excerpts.EXCERPTS[e["key"]].caption for e in item.get("excerpts", []))
    if "excerpt" in item:
        sources.append(excerpts.EXCERPTS[item["excerpt"]].caption)
    frame = slide.notes_slide.notes_text_frame
    links = list(dict.fromkeys(link for source in sources for link in evidence_links(source)))
    if links:
        frame.add_paragraph().text = "Evidence"
        for label, url in links:
            run = frame.add_paragraph().add_run()
            run.text = label
            run.hyperlink.address = url


def write_sources(items):
    lines = [
        "# AdaptAI slide sources",
        "",
        "Slide numbers follow the presentation. Paths are relative to the repository root.",
        "",
    ]
    for i, item in enumerate(items, 1):
        title = " ".join(item["title"].split())
        lines.extend([f"## {i}. {title}", ""])
        sources = list(item.get("sources", []))
        keys = [e["key"] for e in item.get("excerpts", [])]
        if "excerpt" in item:
            keys.append(item["excerpt"])
        sources.extend(excerpts.EXCERPTS[key].caption for key in keys)
        for source in dict.fromkeys(sources):
            links = dict(evidence_links(source))
            linked = SOURCE_PATH.sub(
                lambda m: f"[{m.group().rstrip('.')}]({links[m.group().rstrip('.')]})"
                + m.group()[len(m.group().rstrip('.')):], source
            )
            lines.append(f"- {linked}")
        lines.append("")
        if "source_detail" in item:
            lines.extend([item["source_detail"], ""])
    (HERE / "sources.md").write_text("\n".join(lines))


def render(pptx, count):
    for tool in ("soffice", "pdftoppm"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Install {tool} to render the presentation.")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        env = os.environ.copy()
        # macOS headless Impress otherwise sees only its bundled fonts.
        for conf in (Path("/opt/homebrew/etc/fonts/fonts.conf"), Path("/usr/local/etc/fonts/fonts.conf")):
            if conf.is_file():
                env.setdefault("FONTCONFIG_FILE", str(conf))
                break
        subprocess.run(
            [
                "soffice",
                f"-env:UserInstallation={(stage / 'office').as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(stage),
                str(pptx),
            ],
            check=True,
            env=env,
        )
        pdf = stage / pptx.with_suffix(".pdf").name
        subprocess.run(["pdftoppm", "-png", "-r", "144", str(pdf), str(stage / "slide")], check=True)
        pages = sorted(stage.glob("slide-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        if len(pages) != count:
            raise RuntimeError(f"Expected {count} PDF pages; rendered {len(pages)}.")
        out = HERE / "png"
        out.mkdir(exist_ok=True)
        for i, page in enumerate(pages, 1):
            page.replace(out / f"slide-{i:02d}.png")
        for old in out.glob("slide-*.png"):
            if old.stem.rsplit("-", 1)[-1].isdigit() and int(old.stem.rsplit("-", 1)[-1]) > count:
                old.unlink()
        pdf.replace(pptx.with_suffix(".pdf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=HERE / "slides.yaml")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    spec = yaml.safe_load(args.spec.read_text())
    make_figures.main()
    excerpts.main()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    prs.core_properties.author = "AdaptAI"
    prs.core_properties.last_modified_by = "AdaptAI"
    prs.core_properties.created = prs.core_properties.modified = datetime.now(UTC)
    prs.core_properties.comments = ""
    items = prepare(spec["slides"], spec.get("verified_values", {}))
    main_items = [item for item in items if not item["backup"]]
    if "main_note_limit" in spec and sum(len(s["notes"].split()) for s in main_items) > spec["main_note_limit"]:
        raise ValueError(f"Main notes exceed the {spec['main_note_limit']}-word budget.")
    prs.core_properties.title = items[0]["title"].replace("\n", " ")
    main_count = len(main_items)
    for i, item in enumerate(items, 1):
        try:
            add_slide(prs, item, i, i - main_count if item["backup"] else None)
        except ValueError as exc:
            raise ValueError(f"Slide {i}: {exc}") from exc
    pptx = HERE / "AdaptAI_slides.pptx"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        candidate = Path(tmp) / pptx.name
        prs.save(candidate)
        candidate.replace(pptx)
    if all("story" in item for item in items):
        write_sources(items)
    if args.render:
        render(pptx, len(prs.slides))
    print(f"{len(prs.slides)} slides written to {pptx}")


if __name__ == "__main__":
    main()
