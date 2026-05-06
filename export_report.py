"""Converts REPORT.md to a formatted REPORT.docx using python-docx."""

import re, os
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = os.path.dirname(os.path.abspath(__file__))
MD   = os.path.join(BASE, "REPORT.md")
OUT  = os.path.join(BASE, "CropScan_Project_Report.docx")


# ── helpers ────────────────────────────────────────────────────────────────────

def set_cell_bg(cell, hex_color: str):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def set_cell_bold(cell):
    for para in cell.paragraphs:
        for run in para.runs:
            run.bold = True
        if not para.runs:
            run = para.add_run(para.text)
            run.bold = True


def add_horizontal_rule(doc):
    para = doc.add_paragraph()
    pPr  = para._p.get_or_add_pPr()
    pb   = OxmlElement("w:pBdr")
    bot  = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single")
    bot.set(qn("w:sz"), "6")
    bot.set(qn("w:space"), "1")
    bot.set(qn("w:color"), "999999")
    pb.append(bot)
    pPr.append(pb)
    return para


def apply_inline_md(para, text: str):
    """Handle **bold**, *italic*, and `code` within a paragraph."""
    pattern = re.compile(r"(\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            para.add_run(text[pos:m.start()])
        if m.group(2):           # **bold**
            r = para.add_run(m.group(2))
            r.bold = True
        elif m.group(3):         # *italic*
            r = para.add_run(m.group(3))
            r.italic = True
        elif m.group(4):         # `code`
            r = para.add_run(m.group(4))
            r.font.name = "Courier New"
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0xC7, 0x25, 0x4E)
        pos = m.end()
    if pos < len(text):
        para.add_run(text[pos:])


def parse_table(lines: list, doc: Document):
    rows = []
    for line in lines:
        if re.match(r"^\s*\|[-:| ]+\|\s*$", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row_data in enumerate(rows):
        for j, cell_text in enumerate(row_data):
            if j >= ncols:
                break
            cell = tbl.cell(i, j)
            cell.text = ""
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            apply_inline_md(para, cell_text)
            if i == 0:
                set_cell_bg(cell, "2E4057")   # dark blue header
                for run in para.runs:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            elif i % 2 == 0:
                set_cell_bg(cell, "F2F4F7")
    doc.add_paragraph()


# ── main builder ───────────────────────────────────────────────────────────────

def build_docx():
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin   = Cm(3.0)
        section.right_margin  = Cm(2.5)

    # Default body font
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # Heading colour (dark blue)
    for level in range(1, 5):
        h = doc.styles[f"Heading {level}"]
        h.font.color.rgb = RGBColor(0x2E, 0x40, 0x57)
        h.font.name = "Calibri"

    with open(MD, encoding="utf-8") as f:
        raw = f.read()

    lines = raw.splitlines()
    i = 0
    in_code  = False
    in_table = False
    table_buf = []

    while i < len(lines):
        line = lines[i]

        # ── code block ──────────────────────────────────────────
        if line.startswith("```"):
            if not in_code:
                in_code = True
                i += 1
                continue
            else:
                in_code = False
                i += 1
                continue
        if in_code:
            para = doc.add_paragraph(style="No Spacing")
            run  = para.add_run(line)
            run.font.name = "Courier New"
            run.font.size = Pt(8.5)
            run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)
            para.paragraph_format.left_indent = Inches(0.4)
            i += 1
            continue

        # ── table accumulator ───────────────────────────────────
        if line.startswith("|"):
            table_buf.append(line)
            i += 1
            # peek: if next line is not a table row, flush
            if i >= len(lines) or not lines[i].startswith("|"):
                parse_table(table_buf, doc)
                table_buf = []
            continue

        # ── headings ────────────────────────────────────────────
        h_match = re.match(r"^(#{1,4})\s+(.*)", line)
        if h_match:
            level = len(h_match.group(1))
            text  = h_match.group(2).strip()
            para  = doc.add_heading(level=level)
            para.clear()
            apply_inline_md(para, text)
            if level == 1:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        # ── horizontal rule ─────────────────────────────────────
        if re.match(r"^---+\s*$", line):
            add_horizontal_rule(doc)
            i += 1
            continue

        # ── blank line ──────────────────────────────────────────
        if line.strip() == "":
            i += 1
            continue

        # ── bullet list ─────────────────────────────────────────
        bul = re.match(r"^(\s*)[*\-]\s+(.*)", line)
        if bul:
            indent = len(bul.group(1)) // 2
            style_name = "List Bullet 2" if indent > 0 else "List Bullet"
            para = doc.add_paragraph(style=style_name)
            apply_inline_md(para, bul.group(2))
            i += 1
            continue

        # ── numbered list ───────────────────────────────────────
        num = re.match(r"^\d+\.\s+(.*)", line)
        if num:
            para = doc.add_paragraph(style="List Number")
            apply_inline_md(para, num.group(1))
            i += 1
            continue

        # ── blockquote / math (render as styled paragraph) ──────
        if line.startswith(">") or line.startswith("$$") or line.startswith("\\"):
            para = doc.add_paragraph(style="No Spacing")
            run  = para.add_run(line.lstrip("> ").strip())
            run.italic = True
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            para.paragraph_format.left_indent = Inches(0.4)
            i += 1
            continue

        # ── normal paragraph ────────────────────────────────────
        para = doc.add_paragraph()
        apply_inline_md(para, line)
        i += 1

    doc.save(OUT)
    print(f"Word document saved → {OUT}")


if __name__ == "__main__":
    build_docx()
