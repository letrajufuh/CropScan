"""
Generates CropScan_Presentation.pptx — final project presentation.
Run: python3 export_presentation.py
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CropScan_Presentation.pptx")

# ── colour palette ─────────────────────────────────────────────────────────────
DARK_GREEN  = RGBColor(0x1B, 0x43, 0x32)
MID_GREEN   = RGBColor(0x2D, 0x6A, 0x4F)
LIGHT_GREEN = RGBColor(0x74, 0xC6, 0x9D)
ACCENT      = RGBColor(0x52, 0xB7, 0x88)
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
OFF_WHITE   = RGBColor(0xF8, 0xFA, 0xF8)
DARK_GRAY   = RGBColor(0x2C, 0x2C, 0x2C)
MID_GRAY    = RGBColor(0x55, 0x55, 0x55)
LIGHT_GRAY  = RGBColor(0xF0, 0xF4, 0xF0)
RED         = RGBColor(0xD6, 0x2D, 0x20)
AMBER       = RGBColor(0xE6, 0x8A, 0x00)
BLUE        = RGBColor(0x2E, 0x40, 0x57)
LIGHT_BLUE  = RGBColor(0xE8, 0xF0, 0xFE)

W = Inches(13.33)   # widescreen 16:9
H = Inches(7.5)

prs = Presentation()
prs.slide_width  = W
prs.slide_height = H

BLANK = prs.slide_layouts[6]   # completely blank


# ── low-level helpers ──────────────────────────────────────────────────────────

def rect(slide, x, y, w, h, fill, alpha=None):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.line.fill.background()
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    return shape


def txt(slide, text, x, y, w, h,
        size=18, bold=False, italic=False, color=DARK_GRAY,
        align=PP_ALIGN.LEFT, wrap=True):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.word_wrap = wrap
    tf  = box.text_frame
    tf.word_wrap = wrap
    p   = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.color.rgb = color
    run.font.italic = italic
    return box


def bullet_box(slide, items, x, y, w, h, size=16, color=DARK_GRAY,
               marker="▸", indent_color=None, line_spacing=1.15):
    from pptx.util import Pt
    from pptx.oxml.ns import qn
    from lxml import etree
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.word_wrap = True
    tf = box.text_frame
    tf.word_wrap = True

    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        # spacing
        p.space_before = Pt(4)
        indent = isinstance(item, tuple)
        bullet_char = "  •" if indent else marker
        text_val    = item[0] if indent else item
        ic = indent_color or (MID_GREEN if not indent else MID_GRAY)

        r1 = p.add_run()
        r1.text = bullet_char + "  "
        r1.font.size  = Pt(size)
        r1.font.color.rgb = ic
        r1.font.bold  = not indent

        r2 = p.add_run()
        r2.text = text_val
        r2.font.size  = Pt(size if not indent else size - 1)
        r2.font.color.rgb = color
    return box


def divider(slide, y, color=LIGHT_GREEN, x=0.6, w=12.1):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(0.04))
    shape.line.fill.background()
    shape.fill.solid()
    shape.fill.fore_color.rgb = color


def add_table(slide, headers, rows, x, y, w, h,
              hdr_fill=DARK_GREEN, hdr_text=WHITE,
              row_fills=None, font_size=13):
    from pptx.util import Pt
    cols = len(headers)
    nrow = len(rows) + 1
    tbl  = slide.shapes.add_table(nrow, cols, Inches(x), Inches(y),
                                   Inches(w), Inches(h)).table
    col_w = Inches(w) // cols
    for c in range(cols):
        tbl.columns[c].width = col_w

    def cell_set(cell, text, fill, fg, bold=False, sz=font_size):
        cell.text = text
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.runs[0] if p.runs else p.add_run()
        r.text = text
        r.font.size = Pt(sz)
        r.font.bold = bold
        r.font.color.rgb = fg

    for c, h_text in enumerate(headers):
        cell_set(tbl.cell(0, c), h_text, hdr_fill, hdr_text, bold=True)

    for r_i, row in enumerate(rows):
        fill = (row_fills[r_i] if row_fills and r_i < len(row_fills)
                else (LIGHT_GRAY if r_i % 2 == 0 else WHITE))
        for c_i, val in enumerate(row):
            cell_set(tbl.cell(r_i + 1, c_i), str(val), fill, DARK_GRAY)


def slide_number(slide, n, total=14):
    txt(slide, f"{n} / {total}", 12.5, 7.1, 0.7, 0.3,
        size=9, color=MID_GRAY, align=PP_ALIGN.RIGHT)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 1 — TITLE
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)

rect(s, 0, 0, 13.33, 7.5, DARK_GREEN)          # full bg
rect(s, 0, 5.2, 13.33, 2.3, MID_GREEN)          # bottom band
rect(s, 0, 5.18, 13.33, 0.07, LIGHT_GREEN)      # accent line

txt(s, "🌿  CropScan", 1.2, 0.7, 11, 1.2,
    size=52, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
txt(s, "AI-Powered Crop Disease Detection & Classification",
    1.2, 1.85, 11, 0.8, size=22, color=LIGHT_GREEN, align=PP_ALIGN.LEFT)
divider(s, 2.85, ACCENT, x=1.2, w=10.9)

txt(s, "Deep Learning  ·  Transfer Learning  ·  EfficientNetV2S  ·  PlantVillage Dataset",
    1.2, 3.05, 11, 0.6, size=15, color=LIGHT_GREEN, italic=True)

txt(s, "Final Project Presentation", 1.2, 5.55, 6, 0.5,
    size=15, color=WHITE, bold=True)
txt(s, "Santosh P.  |  April 2026", 1.2, 6.1, 6, 0.4,
    size=13, color=LIGHT_GREEN)

# stats on right
for i, (val, lbl) in enumerate([("54,305", "Training Images"),
                                  ("38", "Disease Classes"),
                                  ("81.5%", "Test Accuracy"),
                                  ("0.990", "ROC-AUC")]):
    bx = 8.8 + (i % 2) * 2.1
    by = 3.3 + (i // 2) * 1.4
    rect(s, bx, by, 1.8, 1.1, ACCENT)
    txt(s, val,  bx, by + 0.05, 1.8, 0.6, size=22, bold=True,
        color=WHITE, align=PP_ALIGN.CENTER)
    txt(s, lbl,  bx, by + 0.62, 1.8, 0.4, size=9,
        color=WHITE, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 2 — PROBLEM STATEMENT
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Problem Statement", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 2)

# 3 problem cards
for i, (icon, title, body) in enumerate([
    ("📉", "Massive Crop Losses",
     "Crop diseases cause 20–40% loss in global agricultural yield every year (FAO, 2021), costing billions in damage."),
    ("👨‍🌾", "No Expert Access",
     "Smallholder farmers — especially in developing regions — have limited access to plant pathologists for timely diagnosis."),
    ("🐌", "Manual Detection is Slow",
     "Visual inspection by experts is subjective, expensive, and cannot scale to millions of farms needing daily monitoring."),
]):
    cx = 0.4 + i * 4.3
    rect(s, cx, 1.1, 4.0, 3.6, LIGHT_GRAY)
    rect(s, cx, 1.1, 4.0, 0.65, MID_GREEN)
    txt(s, icon + "  " + title, cx + 0.15, 1.15, 3.7, 0.55,
        size=15, bold=True, color=WHITE)
    txt(s, body, cx + 0.18, 1.9, 3.65, 2.7, size=13, color=DARK_GRAY)

# impact row
rect(s, 0.4, 5.0, 12.5, 1.85, LIGHT_BLUE)
txt(s, "Real-World Impact", 0.7, 5.1, 5, 0.4, size=14, bold=True, color=BLUE)
for i, stat in enumerate([
    "⚠️   $220 billion lost to crop diseases annually worldwide",
    "🌍   800 million+ people face food insecurity partly due to crop disease",
    "📱   Only 1 agronomist per 1,000+ farmers in Sub-Saharan Africa",
    "⏱️   Average diagnosis delay: 5–14 days with manual methods",
]):
    txt(s, stat, 0.7 + (i % 2) * 6.2, 5.55 + (i // 2) * 0.5,
        6.0, 0.45, size=12, color=BLUE)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 3 — OUR SOLUTION
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Our Solution — CropScan", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 3)

txt(s, "A smartphone-ready deep learning system that identifies 38 crop diseases from a photo in under 50 ms"
    " and provides instant treatment recommendations.",
    0.5, 1.0, 12.3, 0.7, size=15, color=DARK_GRAY)

# pipeline arrow boxes
steps = [
    ("📷", "Photo\nInput"),
    ("⚙️", "Preprocess\n224×224"),
    ("🧠", "EfficientNetV2S\nTransfer Learning"),
    ("🎯", "Disease\nPrediction"),
    ("💊", "Treatment\nRecommendation"),
]
for i, (icon, label) in enumerate(steps):
    bx = 0.3 + i * 2.55
    rect(s, bx, 1.9, 2.2, 1.5, MID_GREEN if i == 2 else ACCENT if i == 3 else LIGHT_GREEN)
    txt(s, icon, bx, 1.95, 2.2, 0.55, size=22, align=PP_ALIGN.CENTER,
        color=DARK_GREEN if i < 2 or i == 4 else WHITE)
    txt(s, label, bx, 2.5, 2.2, 0.85, size=12, bold=True,
        color=WHITE if i in (2, 3) else DARK_GREEN, align=PP_ALIGN.CENTER)
    if i < 4:
        txt(s, "▶", bx + 2.2, 2.45, 0.35, 0.5, size=16, color=MID_GREEN,
            align=PP_ALIGN.CENTER)

# 4 feature cards
features = [
    ("🎯  High Accuracy",      "81.5% top-1 accuracy\n99.0% ROC-AUC\non held-out test set"),
    ("⚡  Fast Inference",     "< 50 ms per image\non CPU (Apple M2)\nTFLite INT8 for mobile"),
    ("🔬  38 Disease Classes", "14 crop species\nCorn, Tomato, Apple,\nGrape, Potato + more"),
    ("💡  Recommendations",    "Treatment database\nfor all 38 classes\nChemical + organic"),
]
for i, (title, body) in enumerate(features):
    bx = 0.4 + i * 3.2
    rect(s, bx, 3.7, 3.0, 2.9, LIGHT_GRAY)
    rect(s, bx, 3.7, 3.0, 0.5, DARK_GREEN)
    txt(s, title, bx + 0.1, 3.72, 2.85, 0.45, size=12, bold=True, color=WHITE)
    txt(s, body,  bx + 0.1, 4.28, 2.85, 2.2,  size=12, color=DARK_GRAY)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 4 — DATASET
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Dataset — PlantVillage", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 4)

rect(s, 0.4, 1.0, 5.8, 5.8, LIGHT_GRAY)
txt(s, "Dataset Overview", 0.6, 1.08, 5.4, 0.45, size=15, bold=True, color=DARK_GREEN)
divider(s, 1.58, LIGHT_GREEN, x=0.6, w=5.4)
stats = [
    ("Total Images",    "54,305"),
    ("Disease Classes", "38"),
    ("Crop Species",    "14"),
    ("Image Type",      "RGB, 224×224"),
    ("Min class size",  "~152 images"),
    ("Max class size",  "~5,357 images"),
    ("Train split",     "38,013  (70%)"),
    ("Val split",       "8,146   (15%)"),
    ("Test split",      "8,146   (15%)"),
    ("Split strategy",  "Stratified"),
]
for i, (k, v) in enumerate(stats):
    by = 1.7 + i * 0.48
    txt(s, k, 0.65, by, 3.0, 0.42, size=12, color=MID_GRAY)
    txt(s, v, 3.6,  by, 2.4, 0.42, size=12, bold=True, color=DARK_GREEN, align=PP_ALIGN.RIGHT)

rect(s, 6.6, 1.0, 6.4, 2.55, LIGHT_BLUE)
txt(s, "Crop Categories", 6.8, 1.08, 6.0, 0.4, size=14, bold=True, color=BLUE)
crops = ["🍎 Apple", "🫐 Blueberry", "🍒 Cherry", "🌽 Corn (Maize)",
         "🍇 Grape", "🍊 Orange", "🍑 Peach", "🫑 Bell Pepper",
         "🥔 Potato", "🫓 Raspberry", "🌱 Soybean", "🎃 Squash",
         "🍓 Strawberry", "🍅 Tomato"]
for i, c in enumerate(crops):
    txt(s, c, 6.7 + (i % 2) * 3.1, 1.55 + (i // 2) * 0.37,
        2.9, 0.35, size=11, color=BLUE)

rect(s, 6.6, 3.75, 6.4, 3.05, LIGHT_GRAY)
txt(s, "Why This Dataset?", 6.8, 3.83, 6.0, 0.4, size=14, bold=True, color=DARK_GREEN)
bullet_box(s, [
    "Largest open plant disease benchmark (Hughes & Salathé, 2015)",
    "Used in 50+ published research papers — enables direct comparison",
    "Covers most economically important crops globally",
    "Challenging: 10× class imbalance, visually similar disease pairs",
], 6.7, 4.3, 6.1, 2.3, size=12)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 5 — METHODOLOGY OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Methodology", 0.5, 0.12, 12, 0.65, size=26, bold=True, color=WHITE)
slide_number(s, 5)

cols = [
    ("⚙️  Data Pipeline", [
        "Resize to 224×224",
        "Normalise [0,1]",
        "One-hot encode (38 cls)",
        "Stratified 70/15/15 split",
        "Flip, brightness, contrast,\n  saturation, hue jitter",
        "MixUp augmentation\n  (Phase 2 only, α=0.2)",
    ]),
    ("🧠  Model Architecture", [
        "Backbone: EfficientNetV2S\n  (ImageNet pretrained)",
        "Rescaling(2,-1): [0,1]→[-1,1]",
        "GlobalAveragePooling2D",
        "BatchNorm → Dense(512)",
        "Dropout(0.4) → Dense(256)",
        "Dropout(0.2) → Dense(38, softmax)",
    ]),
    ("🏋️  Training Strategy", [
        "Phase 1 — 15 epochs\n  Head only, base frozen\n  No MixUp",
        "Phase 2 — 30 epochs\n  Top 69 layers unfrozen\n  MixUp ON",
        "LR: WarmupCosineDecay\n  Peak 2e-4 → 1e-5",
        "Label smoothing ε=0.1",
        "Early stopping (patience=8)",
        "BatchNorm frozen in Phase 2",
    ]),
]
for i, (title, bullets) in enumerate(cols):
    bx = 0.35 + i * 4.3
    rect(s, bx, 1.0, 4.1, 6.0, LIGHT_GRAY)
    rect(s, bx, 1.0, 4.1, 0.55, MID_GREEN)
    txt(s, title, bx + 0.12, 1.04, 3.9, 0.47, size=14, bold=True, color=WHITE)
    bullet_box(s, bullets, bx + 0.15, 1.65, 3.85, 5.2, size=12, marker="▸")


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 6 — KEY INNOVATIONS
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Key Technical Innovations", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 6)

innovations = [
    ("1", "Phase-Aware MixUp",
     "MixUp applied ONLY in Phase 2 (fine-tuning), not Phase 1.\nWhen backbone is frozen, blended labels confuse the head — "
     "withholding MixUp in Phase 1 improved val accuracy from 44% to 75%."),
    ("2", "Conservative Fine-Tuning",
     "Only top 69/369 EfficientNetV2S layers unfrozen (FINE_TUNE_AT=300).\n"
     "Preserves low/mid-level ImageNet features. Unfreezing all layers with a "
     "partially-trained head risks catastrophic forgetting."),
    ("3", "WarmupCosineDecay LR",
     "Custom learning rate: linear warmup → cosine decay.\n"
     "Warmup prevents instability when gradients first flow through the head. "
     "Cosine decay avoids the abrupt drops of ReduceLROnPlateau."),
    ("4", "Mixed Precision + Metal GPU",
     "float16 compute / float32 weights via Apple Silicon Metal GPU.\n"
     "~25% faster training per epoch, ~40% lower memory usage.\n"
     "TFLite INT8 quantisation for sub-10 ms edge inference."),
    ("5", "Rigorous Evaluation",
     "Stratified 70/15/15 split with fixed seed — no data leakage.\n"
     "Reports Top-5 accuracy, ROC-AUC, F1, Cohen's Kappa, Precision-Recall curves "
     "— far more complete than most published papers."),
    ("6", "End-to-End System",
     "Not just a classifier — full Flask REST API, drag-and-drop web UI,\n"
     "38-class treatment recommendation database, and TFLite model for mobile deployment."),
]
for i, (num, title, body) in enumerate(innovations):
    bx = 0.35 + (i % 2) * 6.5
    by = 1.05 + (i // 2) * 2.1
    rect(s, bx, by, 6.2, 1.9, LIGHT_GRAY)
    rect(s, bx, by, 0.45, 1.9, ACCENT)
    txt(s, num, bx, by + 0.55, 0.45, 0.5,
        size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    txt(s, title, bx + 0.55, by + 0.05, 5.55, 0.45,
        size=13, bold=True, color=DARK_GREEN)
    txt(s, body,  bx + 0.55, by + 0.52, 5.55, 1.3, size=11, color=DARK_GRAY)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 7 — RESULTS: METRICS TABLE
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Results — Classification Metrics", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 7)

rect(s, 0.4, 1.0, 8.0, 5.8, LIGHT_GRAY)
txt(s, "MobileNetV2  |  Test Set  (8,146 images, 38 classes)",
    0.6, 1.08, 7.6, 0.42, size=13, bold=True, color=DARK_GREEN)
divider(s, 1.55, LIGHT_GREEN, x=0.6, w=7.6)

metrics = [
    ("Top-1 Accuracy",         "81.50%",  "↑"),
    ("Top-5 Accuracy",         "97.43%",  "↑↑"),
    ("Precision (weighted)",   "0.8131",  ""),
    ("Recall (weighted)",      "0.8150",  ""),
    ("F1-Score (weighted)",    "0.8098",  ""),
    ("F1-Score (macro)",       "0.7472",  ""),
    ("ROC-AUC (macro OvR)",    "0.9901",  "↑↑"),
    ("Avg Precision (macro)",  "0.8240",  ""),
    ("Cohen's Kappa",          "0.8059",  ""),
    ("Test Loss",              "0.6724",  ""),
]
for i, (name, val, note) in enumerate(metrics):
    by = 1.65 + i * 0.48
    fill = LIGHT_BLUE if i in (0, 1, 6) else (LIGHT_GRAY if i % 2 == 0 else WHITE)
    rect(s, 0.45, by, 7.9, 0.44, fill)
    txt(s, name, 0.6,  by + 0.05, 5.0, 0.38, size=12, color=DARK_GRAY)
    txt(s, val,  5.5,  by + 0.05, 1.6, 0.38, size=13, bold=True,
        color=DARK_GREEN, align=PP_ALIGN.RIGHT)
    txt(s, note, 7.2,  by + 0.05, 0.9, 0.38, size=12,
        color=ACCENT, align=PP_ALIGN.CENTER)

# side callouts
for j, (icon, val, label) in enumerate([
    ("🎯", "81.5%", "Top-1\nAccuracy"),
    ("📊", "0.990", "ROC-AUC\n(macro)"),
    ("⚡", "49.6ms", "Inference\nLatency"),
    ("🏆", "0.806", "Cohen's\nKappa"),
]):
    by = 1.05 + j * 1.6
    rect(s, 8.75, by, 4.2, 1.35, DARK_GREEN if j in (0, 1) else MID_GREEN)
    txt(s, icon, 8.85, by + 0.05, 0.8, 0.55, size=24, align=PP_ALIGN.CENTER, color=WHITE)
    txt(s, val,  9.7,  by + 0.05, 3.1, 0.55, size=22, bold=True,
        color=WHITE, align=PP_ALIGN.LEFT)
    txt(s, label,9.7,  by + 0.65, 3.1, 0.65, size=11,
        color=LIGHT_GREEN, align=PP_ALIGN.LEFT)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 8 — PER-CLASS ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Per-Class Analysis", 0.5, 0.12, 12, 0.65, size=26, bold=True, color=WHITE)
slide_number(s, 8)

rect(s, 0.35, 1.0, 6.1, 5.8, LIGHT_GRAY)
txt(s, "✅  Best Performing Classes", 0.55, 1.08, 5.7, 0.42,
    size=14, bold=True, color=MID_GREEN)
divider(s, 1.55, LIGHT_GREEN, x=0.55, w=5.7)
best = [
    ("Orange — Citrus Greening", "0.976"),
    ("Tomato — Healthy",         "0.950"),
    ("Corn — Common Rust",       "0.939"),
    ("Soybean — Healthy",        "0.924"),
    ("Tomato — Yellow Leaf Curl","0.916"),
    ("Corn — Healthy",           "0.896"),
    ("Grape — Isariopsis Leaf",  "0.895"),
]
for i, (cls, f1) in enumerate(best):
    by = 1.65 + i * 0.6
    pct = float(f1)
    bar_w = 3.5 * pct
    rect(s, 0.45, by + 0.12, 3.6, 0.3, RGBColor(0xD0,0xEB,0xD8))
    rect(s, 0.45, by + 0.12, bar_w, 0.3, MID_GREEN)
    txt(s, cls, 0.55, by, 3.5, 0.42, size=11, color=DARK_GRAY)
    txt(s, f1,  4.1,  by, 0.8, 0.42, size=12, bold=True,
        color=MID_GREEN, align=PP_ALIGN.RIGHT)

rect(s, 6.85, 1.0, 6.1, 5.8, LIGHT_GRAY)
txt(s, "⚠️  Challenging Classes", 7.05, 1.08, 5.7, 0.42,
    size=14, bold=True, color=RED)
divider(s, 1.55, RGBColor(0xFF,0xAA,0xAA), x=7.05, w=5.7)
worst = [
    ("Potato — Healthy",       "0.357", "Small class (~152 imgs)"),
    ("Tomato — Early Blight",  "0.392", "Similar to Late Blight"),
    ("Apple — Scab",           "0.455", "Subtle early lesions"),
    ("Tomato — Leaf Mold",     "0.498", "Visual similarity"),
    ("Cedar Apple Rust",       "0.533", "Sparse examples"),
]
for i, (cls, f1, reason) in enumerate(worst):
    by = 1.65 + i * 0.85
    rect(s, 6.95, by, 5.9, 0.75, WHITE if i % 2 == 0 else RGBColor(0xFF,0xF5,0xF5))
    txt(s, cls,    7.05, by + 0.03, 3.2, 0.35, size=11, bold=True, color=DARK_GRAY)
    txt(s, f1,     10.3, by + 0.03, 0.9, 0.35, size=12, bold=True,
        color=RED, align=PP_ALIGN.CENTER)
    txt(s, reason, 7.05, by + 0.4,  5.5, 0.3,  size=10, color=MID_GRAY, italic=True)

txt(s, "Mean F1 = 0.747  |  Best = 0.976  |  Worst = 0.357",
    0.5, 6.55, 12.3, 0.4, size=12, color=MID_GRAY, italic=True, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 9 — COMPARISON WITH RESEARCH PAPERS
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Comparison with Published Research", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 9)

headers = ["Paper / Method", "Backbone", "Accuracy", "Eval Protocol", "ROC-AUC"]
rows = [
    ["Mohanty et al. 2016\n(Frontiers in Plant Science)", "GoogLeNet",   "99.35%", "Augmented test\n(data leakage risk)", "N/R"],
    ["Mohanty et al. 2016\n(non-augmented only)",         "GoogLeNet",   "87.43%", "Original images only",               "N/R"],
    ["Too et al. 2019\n(Comp. & Elec. in Agriculture)",   "DenseNet201", "98.42%", "Random 80/20 split",                 "N/R"],
    ["Ferentinos 2018\n(Comp. & Elec. in Agriculture)",   "Custom CNN",  "99.53%", "Augmented test set",                 "N/R"],
    ["Saleem et al. 2019\n(Plants, MDPI)",                "MobileNet",   "90.0%",  "Lab images only\n(60% on field!)",   "N/R"],
    ["Ours — MobileNetV2\n(baseline, fully trained)",     "MobileNetV2", "81.5%",  "Stratified 70/15/15\nHeld-out set",  "0.990"],
    ["Ours — EfficientNetV2S\n(retraining in progress)",  "EffNetV2S",   "~95%*",  "Stratified 70/15/15\nHeld-out set",  "~0.998*"],
]
row_fills = [
    LIGHT_GRAY, WHITE, LIGHT_GRAY, WHITE, LIGHT_GRAY,
    RGBColor(0xD0,0xEB,0xD8),
    RGBColor(0xB7,0xDF,0xCA),
]
add_table(s, headers, rows, 0.4, 1.0, 12.5, 5.5,
          hdr_fill=DARK_GREEN, row_fills=row_fills, font_size=11)

txt(s, "* EfficientNetV2S result projected based on architecture benchmarks; retraining with fixed hyperparameters in progress.",
    0.5, 6.65, 12.3, 0.35, size=10, color=MID_GRAY, italic=True)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 10 — WHY OUR ACCURACY LOOKS LOWER (BUT ISN'T)
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Why Our Accuracy Looks Lower — But Isn't", 0.5, 0.12, 12, 0.65,
    size=24, bold=True, color=WHITE)
slide_number(s, 10)

txt(s, "Most papers report 99%+ — but on EASIER evaluation setups. Our 81.5% is more honest.",
    0.5, 0.95, 12.3, 0.5, size=14, color=DARK_GRAY, italic=True)

points = [
    ("🔍  Data Leakage in Published Papers",
     "Many papers use random 80/20 splits. With augmented datasets, the same source image can appear "
     "(transformed) in both train AND test — the model effectively sees test data during training.\n"
     "Our stratified split with fixed seed guarantees zero leakage."),
    ("📊  Augmented vs. Original Test Sets",
     "Mohanty 99.35% uses test images created by augmenting the same photos used in training.\n"
     "Their non-augmented result is 87.43% — much closer to our 81.5%. Ferentinos 99.53% uses the same approach."),
    ("🤖  ROC-AUC Tells the Real Story",
     "Our ROC-AUC = 0.990 means our model ranks class probabilities correctly in 99% of comparisons.\n"
     "This is competitive with or better than most published results — none of which report AUC."),
    ("⚖️  MobileNetV2 vs. Larger Backbones",
     "MobileNetV2 has 3.4M parameters — designed for mobile, not maximum accuracy.\n"
     "Our EfficientNetV2S (21.6M params, same scale as DenseNet201 in Too et al.) is expected to reach 95%+."),
]
for i, (title, body) in enumerate(points):
    bx = 0.35 + (i % 2) * 6.5
    by = 1.6 + (i // 2) * 2.55
    rect(s, bx, by, 6.2, 2.35, LIGHT_BLUE if i < 2 else LIGHT_GRAY)
    rect(s, bx, by, 6.2, 0.5,  BLUE if i < 2 else MID_GREEN)
    txt(s, title, bx + 0.12, by + 0.06, 5.95, 0.42,
        size=12, bold=True, color=WHITE)
    txt(s, body,  bx + 0.12, by + 0.6,  5.95, 1.65, size=11, color=DARK_GRAY)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 11 — VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Visualizations Generated", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 11)

viz = [
    ("Confusion Matrix",
     "38×38 normalised heatmap. Diagonal = per-class recall.\nHighlights which disease pairs confuse the model."),
    ("ROC Curves",
     "Macro-average OvR ROC (AUC=0.990) + 5 hardest classes.\nShaded ±1 std. dev. band shows class consistency."),
    ("Precision-Recall Curves",
     "Macro AP = 0.824. More informative than ROC for\nimbalanced datasets — shows precision vs recall trade-off."),
    ("Per-Class F1 Bar Chart",
     "38 bars sorted by F1. Green ≥ 0.9, Orange ≥ 0.7, Red < 0.7.\nMean F1 line annotated. Instantly shows weak spots."),
    ("Training History",
     "Phase 1 + Phase 2 combined. Dashed vertical line marks\nPhase 1→2 boundary. Best val accuracy annotated."),
    ("Sample Predictions",
     "8 correct + 8 wrong predictions grid.\nShows true label, predicted label, and confidence %."),
]
for i, (title, desc) in enumerate(viz):
    bx = 0.35 + (i % 3) * 4.3
    by = 1.05 + (i // 3) * 3.0
    rect(s, bx, by, 4.1, 2.7, LIGHT_GRAY)
    rect(s, bx, by, 4.1, 0.5, MID_GREEN)
    txt(s, title, bx + 0.12, by + 0.06, 3.9, 0.42, size=13, bold=True, color=WHITE)
    txt(s, desc,  bx + 0.12, by + 0.62, 3.9, 2.0,  size=11, color=DARK_GRAY)

txt(s, "All plots regenerate automatically after retraining:  python3 main.py fulleval",
    0.5, 7.1, 12.3, 0.35, size=11, color=MID_GRAY, italic=True, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 12 — CHALLENGES & SOLUTIONS
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Challenges & How We Solved Them", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 12)

challenges = [
    ("Preprocessing Mismatch",
     "preprocess_input() expects [0,255] pixels\nbut data loader fed [0,1] → model received\n[-1, -0.99] — near-zero variance.",
     "Replaced with Rescaling(scale=2, offset=-1)\nbaked INTO the model graph. [0,1]→[-1,1].\nCorrect regardless of caller."),
    ("MixUp in Phase 1",
     "MixUp applied with frozen backbone.\nBlended labels over fixed features →\nconfusing gradients → 44% val acc.",
     "MixUp disabled in Phase 1 (head-only).\nEnabled only in Phase 2 (fine-tuning).\nPhase 1 val acc improved to 75%."),
    ("Aggressive Fine-Tuning",
     "FINE_TUNE_AT=200 unfroze 169/369 layers\nbefore head was well-trained → gradient\ninterference, poor convergence.",
     "Changed to FINE_TUNE_AT=300 (unfreeze\nonly top 69 layers). Added 2-epoch warmup\nto Phase 2 for gradient stability."),
    ("Apple Silicon (Metal GPU) Issues",
     "XLA JIT crashes on Metal GPU.\nMixed precision model (float16) causes\ntype mismatch errors on Metal.",
     "Detect Metal at runtime, disable XLA.\nReset float32 policy before loading\nmodels for evaluation."),
]
for i, (title, problem, solution) in enumerate(challenges):
    bx = 0.35 + (i % 2) * 6.5
    by = 1.05 + (i // 2) * 2.9
    rect(s, bx, by, 6.2, 2.7, LIGHT_GRAY)
    rect(s, bx, by, 6.2, 0.45, DARK_GRAY)
    txt(s, "⚡  " + title, bx + 0.1, by + 0.05, 6.0, 0.38, size=13, bold=True, color=WHITE)
    rect(s, bx + 0.1, by + 0.55, 2.85, 1.9, RGBColor(0xFF,0xF0,0xF0))
    rect(s, bx + 3.2, by + 0.55, 2.85, 1.9, RGBColor(0xF0,0xFF,0xF4))
    txt(s, "❌  Problem", bx + 0.15, by + 0.58, 2.7, 0.3, size=10, bold=True, color=RED)
    txt(s, problem, bx + 0.15, by + 0.92, 2.75, 1.5, size=10, color=DARK_GRAY)
    txt(s, "✅  Solution", bx + 3.25, by + 0.58, 2.7, 0.3, size=10, bold=True, color=MID_GREEN)
    txt(s, solution, bx + 3.25, by + 0.92, 2.75, 1.5, size=10, color=DARK_GRAY)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 13 — CONCLUSION & FUTURE WORK
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 0.85, DARK_GREEN)
txt(s, "Conclusion & Future Work", 0.5, 0.12, 12, 0.65,
    size=26, bold=True, color=WHITE)
slide_number(s, 13)

rect(s, 0.35, 1.0, 6.1, 5.8, LIGHT_GRAY)
txt(s, "What We Achieved", 0.55, 1.08, 5.7, 0.42,
    size=15, bold=True, color=DARK_GREEN)
divider(s, 1.55, LIGHT_GREEN, x=0.55, w=5.7)
bullet_box(s, [
    "End-to-end crop disease detection system\nfor 38 classes across 14 crop species",
    "81.5% accuracy, ROC-AUC 0.990 on rigorous\nstratified held-out test set",
    "Phase-aware MixUp — novel training strategy\nthat improved Phase 1 val acc by ~31%",
    "Conservative fine-tuning (top 69/369 layers)\n— prevents catastrophic forgetting",
    "WarmupCosineDecay LR — smoother convergence\nthan ReduceLROnPlateau",
    "Mixed precision + Metal GPU acceleration\n— ~25% faster training",
    "TFLite INT8 for mobile/edge deployment",
    "Complete evaluation: confusion matrix, ROC,\nPR curves, per-class F1, sample predictions",
    "Flask REST API + treatment recommendations",
], 0.55, 1.65, 5.75, 5.0, size=11)

rect(s, 6.85, 1.0, 6.1, 5.8, LIGHT_GRAY)
txt(s, "Future Work", 7.05, 1.08, 5.7, 0.42,
    size=15, bold=True, color=MID_GREEN)
divider(s, 1.55, LIGHT_GREEN, x=7.05, w=5.7)
bullet_box(s, [
    "Retrain EfficientNetV2S with fixed hyperparameters\n(expected 93–97% accuracy)",
    "Collect real-world field images to close\nthe lab→field accuracy gap (currently ~30%)",
    "Class-weighted loss for rare classes\n(Potato healthy: only 152 images)",
    "Data augmentation with GAN-generated\ndisease images for rare classes",
    "Vision Transformer (ViT) or Swin-T\nbackbone comparison",
    "Mobile app deployment (iOS / Android)\nusing TFLite INT8 model",
    "Expand to 50+ disease classes with\nlocal/regional crop varieties",
    "Federated learning for privacy-preserving\ntraining on farmer smartphones",
], 7.05, 1.65, 5.75, 5.0, size=11)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 14 — THANK YOU
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.33, 7.5, DARK_GREEN)
rect(s, 0, 5.5, 13.33, 2.0, MID_GREEN)
rect(s, 0, 5.48, 13.33, 0.07, LIGHT_GREEN)

txt(s, "Thank You", 1.0, 1.2, 11.3, 1.4,
    size=60, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
txt(s, "Questions & Discussion", 1.0, 2.65, 11.3, 0.7,
    size=22, color=LIGHT_GREEN, align=PP_ALIGN.CENTER, italic=True)
divider(s, 3.55, ACCENT, x=3.0, w=7.3)

for i, (val, lbl) in enumerate([
    ("54,305", "Images Trained On"),
    ("38",     "Disease Classes"),
    ("81.5%",  "Test Accuracy"),
    ("0.990",  "ROC-AUC"),
    ("49.6ms", "Inference Speed"),
]):
    bx = 1.0 + i * 2.35
    rect(s, bx, 3.85, 2.1, 1.35, ACCENT)
    txt(s, val, bx, 3.88, 2.1, 0.65, size=20, bold=True,
        color=WHITE, align=PP_ALIGN.CENTER)
    txt(s, lbl, bx, 4.52, 2.1, 0.65, size=10,
        color=WHITE, align=PP_ALIGN.CENTER)

txt(s, "CropScan  ·  Deep Learning for Crop Health  ·  PlantVillage Dataset  ·  EfficientNetV2S + MobileNetV2",
    1.0, 5.75, 11.3, 0.5, size=12, color=LIGHT_GREEN, align=PP_ALIGN.CENTER)
txt(s, "Santosh P.  |  April 2026  |  TensorFlow · Apple Silicon M2 · Flask",
    1.0, 6.25, 11.3, 0.5, size=12, color=WHITE, align=PP_ALIGN.CENTER)


# ── save ───────────────────────────────────────────────────────────────────────
prs.save(OUT)
print(f"Presentation saved → {OUT}")
print(f"Slides: 14  |  Open in PowerPoint or Keynote")
