"""
Generate ChessWala presentation as .pptx with dark theme and animations.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn, nsmap
import copy, os

# ── Colours ──────────────────────────────────────────────────────────────────
BG        = RGBColor(0x08, 0x08, 0x0a)
BG_CARD   = RGBColor(0x14, 0x14, 0x18)
BG_CARD2  = RGBColor(0x1a, 0x1a, 0x20)
BORDER_C  = RGBColor(0x2a, 0x2a, 0x32)
WHITE     = RGBColor(0xe8, 0xe8, 0xed)
DIM       = RGBColor(0x6e, 0x6e, 0x7a)
MUTED     = RGBColor(0x4a, 0x4a, 0x56)
ACCENT    = RGBColor(0xa7, 0x8b, 0xfa)   # purple
GREEN     = RGBColor(0x4a, 0xde, 0x80)
BLUE      = RGBColor(0x60, 0xa5, 0xfa)
ORANGE    = RGBColor(0xfb, 0x92, 0x3c)
RED       = RGBColor(0xf8, 0x71, 0x71)
CYAN      = RGBColor(0x22, 0xd3, 0xee)
TEAL      = RGBColor(0x1b, 0xac, 0xa6)
YELLOW    = RGBColor(0xf7, 0xc6, 0x31)

W = Inches(13.333)  # 16:9 widescreen
H = Inches(7.5)

prs = Presentation()
prs.slide_width = W
prs.slide_height = H

# ── Helpers ──────────────────────────────────────────────────────────────────

def dark_bg(slide):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG

def add_textbox(slide, left, top, width, height):
    return slide.shapes.add_textbox(left, top, width, height)

def set_text(tf, text, size=18, color=WHITE, bold=False, align=PP_ALIGN.LEFT, font_name="Calibri"):
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = font_name
    return p

def add_para(tf, text, size=16, color=DIM, bold=False, space_before=0, space_after=4,
             align=PP_ALIGN.LEFT, font_name="Calibri"):
    p = tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = font_name
    return p

def add_bullet(tf, text, size=15, color=DIM, bold=False, level=0):
    p = tf.add_paragraph()
    p.level = level
    p.space_before = Pt(2)
    p.space_after = Pt(3)
    # bullet character
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = "Calibri"
    return p

def add_rounded_rect(slide, left, top, width, height, fill_color=BG_CARD, border_color=None):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    return shape

def label_text(slide, left, top, text, color=ACCENT):
    tb = add_textbox(slide, left, top, Inches(4), Inches(0.4))
    set_text(tb.text_frame, text, size=11, color=color, bold=True)
    return tb

def title_text(slide, left, top, text, size=32, color=WHITE):
    tb = add_textbox(slide, left, top, Inches(10), Inches(0.6))
    set_text(tb.text_frame, text, size=size, color=color, bold=True)
    return tb

def subtitle_text(slide, left, top, text, width=10):
    tb = add_textbox(slide, left, top, Inches(width), Inches(0.5))
    set_text(tb.text_frame, text, size=17, color=DIM, bold=False)
    return tb

def add_flow_box(slide, left, top, title, desc, border_color=ACCENT):
    w, h = Inches(1.8), Inches(1.0)
    box = add_rounded_rect(slide, left, top, w, h, BG_CARD, BORDER_C)
    # colored top line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, w, Pt(3))
    line.fill.solid()
    line.fill.fore_color.rgb = border_color
    line.line.fill.background()
    # text
    tb = add_textbox(slide, left + Inches(0.1), top + Inches(0.15), w - Inches(0.2), h - Inches(0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    set_text(tf, title, size=12, color=border_color, bold=True, align=PP_ALIGN.CENTER)
    add_para(tf, desc, size=10, color=DIM, align=PP_ALIGN.CENTER, space_before=2)
    return box

def add_arrow(slide, left, top):
    tb = add_textbox(slide, left, top + Inches(0.3), Inches(0.4), Inches(0.4))
    set_text(tb.text_frame, "\u2192", size=18, color=MUTED, align=PP_ALIGN.CENTER)

def add_stat_box(slide, left, top, value, label, val_color=ACCENT):
    w = Inches(2.5)
    tb = add_textbox(slide, left, top, w, Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    set_text(tf, value, size=28, color=val_color, bold=True, align=PP_ALIGN.CENTER)
    add_para(tf, label, size=10, color=MUTED, align=PP_ALIGN.CENTER, space_before=2)

def card_with_bullets(slide, left, top, width, height, title, bullets,
                      title_color=WHITE, border_color=None):
    add_rounded_rect(slide, left, top, width, height, BG_CARD, border_color or BORDER_C)
    tb = add_textbox(slide, left + Inches(0.25), top + Inches(0.15),
                     width - Inches(0.5), height - Inches(0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    set_text(tf, title, size=16, color=title_color, bold=True)
    for b in bullets:
        add_bullet(tf, b, size=13, color=DIM)

def add_entrance_anim(shape, delay_ms=0):
    """Add a fade-in entrance animation to a shape."""
    slide = shape._element.getparent().getparent()

    # find or create timing node
    timing = slide.find(qn('p:timing'))
    if timing is None:
        timing = slide.makeelement(qn('p:timing'), {})
        slide.append(timing)

    tn_lst = timing.find(qn('p:tnLst'))
    if tn_lst is None:
        tn_lst = timing.makeelement(qn('p:tnLst'), {})
        timing.append(tn_lst)

    par = tn_lst.find(qn('p:par'))
    if par is None:
        par = timing.makeelement(qn('p:par'), {})
        tn_lst.append(par)
        c_tn_root = timing.makeelement(qn('p:cTn'), {'id': '1', 'dur': 'indefinite', 'restart': 'never', 'nodeType': 'tmRoot'})
        par.append(c_tn_root)
        child_tn_lst = timing.makeelement(qn('p:childTnLst'), {})
        c_tn_root.append(child_tn_lst)
    else:
        c_tn_root = par.find(qn('p:cTn'))
        child_tn_lst = c_tn_root.find(qn('p:childTnLst'))
        if child_tn_lst is None:
            child_tn_lst = timing.makeelement(qn('p:childTnLst'), {})
            c_tn_root.append(child_tn_lst)

    # count existing sequences to get next id
    existing = child_tn_lst.findall(qn('p:seq'))
    seq_count = len(existing)

    # We'll use "withPrev" so they all animate on slide entry
    seq = timing.makeelement(qn('p:seq'), {'concurrent': '1', 'nextAc': 'seek'})
    child_tn_lst.append(seq)

    seq_ctn = timing.makeelement(qn('p:cTn'), {
        'id': str(seq_count * 10 + 2),
        'dur': 'indefinite',
        'nodeType': 'mainSeq',
    })
    seq.append(seq_ctn)

    seq_child = timing.makeelement(qn('p:childTnLst'), {})
    seq_ctn.append(seq_child)

    # par for this animation
    anim_par = timing.makeelement(qn('p:par'), {})
    seq_child.append(anim_par)

    anim_ctn = timing.makeelement(qn('p:cTn'), {
        'id': str(seq_count * 10 + 3),
        'fill': 'hold',
    })
    anim_par.append(anim_ctn)

    stCondLst = timing.makeelement(qn('p:stCondLst'), {})
    anim_ctn.append(stCondLst)
    cond = timing.makeelement(qn('p:cond'), {'delay': '0'})
    stCondLst.append(cond)

    anim_child = timing.makeelement(qn('p:childTnLst'), {})
    anim_ctn.append(anim_child)

    # inner par
    inner_par = timing.makeelement(qn('p:par'), {})
    anim_child.append(inner_par)

    inner_ctn = timing.makeelement(qn('p:cTn'), {
        'id': str(seq_count * 10 + 4),
        'presetID': '10',
        'presetClass': 'entr',
        'presetSubtype': '0',
        'fill': 'hold',
        'nodeType': 'afterEffect' if delay_ms > 0 else 'withEffect',
    })
    inner_par.append(inner_ctn)

    st2 = timing.makeelement(qn('p:stCondLst'), {})
    inner_ctn.append(st2)
    cond2 = timing.makeelement(qn('p:cond'), {'delay': str(delay_ms)})
    st2.append(cond2)

    inner_child = timing.makeelement(qn('p:childTnLst'), {})
    inner_ctn.append(inner_child)

    # animEffect (fade)
    anim_effect = timing.makeelement(qn('p:animEffect'), {
        'transition': 'in',
        'filter': 'fade',
    })
    inner_child.append(anim_effect)

    ae_ctn = timing.makeelement(qn('p:cBhvr'), {})
    anim_effect.append(ae_ctn)

    ae_ctn2 = timing.makeelement(qn('p:cTn'), {
        'id': str(seq_count * 10 + 5),
        'dur': '700',
    })
    ae_ctn.append(ae_ctn2)

    tgtEl = timing.makeelement(qn('p:tgtEl'), {})
    ae_ctn.append(tgtEl)

    spTgt = timing.makeelement(qn('p:spTgt'), {'spid': str(shape.shape_id)})
    tgtEl.append(spTgt)

    # prevCondLst for seq
    prev_lst = timing.makeelement(qn('p:prevCondLst'), {})
    seq.append(prev_lst)
    prev_cond = timing.makeelement(qn('p:cond'), {'evt': 'onPrev', 'delay': '0'})
    prev_lst.append(prev_cond)
    prev_tgt = timing.makeelement(qn('p:tgtEl'), {})
    prev_cond.append(prev_tgt)
    prev_sn = timing.makeelement(qn('p:sldTgt'), {})
    prev_tgt.append(prev_sn)

    next_lst = timing.makeelement(qn('p:nextCondLst'), {})
    seq.append(next_lst)
    next_cond = timing.makeelement(qn('p:cond'), {'evt': 'onNext', 'delay': '0'})
    next_lst.append(next_cond)
    next_tgt = timing.makeelement(qn('p:tgtEl'), {})
    next_cond.append(next_tgt)
    next_sn = timing.makeelement(qn('p:sldTgt'), {})
    next_tgt.append(next_sn)


def add_slide_transition(slide, advance_ms=None):
    """Add a fade transition to the slide."""
    sld = slide._element
    transition = sld.makeelement(qn('p:transition'), {'spd': 'med'})
    fade = sld.makeelement(qn('p:fade'), {'thruBlk': '1'})
    transition.append(fade)
    if advance_ms:
        transition.set('advTm', str(advance_ms))
    sld.append(transition)


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 1: TITLE
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])  # blank
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.6), "ARTIFICIAL INTELLIGENCE PROJECT")

# Title with gradient effect (two overlapping texts for visual depth)
tb = add_textbox(sl, Inches(0.8), Inches(1.2), Inches(11), Inches(1.0))
set_text(tb.text_frame, "ChessWala", size=54, color=ACCENT, bold=True)

tb2 = add_textbox(sl, Inches(0.8), Inches(2.1), Inches(11), Inches(0.5))
set_text(tb2.text_frame, "A Budget AlphaZero Chess Engine  \u2014  Built from Scratch in Python",
         size=20, color=DIM)

# Presenter cards
presenters = [
    ("Saad Zaffar Laghari", "FA23-BCS-169"),
    ("Malik Faizan Ali", "FA23-BCS-29"),
    ("Matee ur Rehman", "FA23-BCS-30"),
    ("Faraz Ahmad", "FA23-BCS-079"),
]
card_w = Inches(2.7)
card_h = Inches(0.85)
start_x = Inches(0.8)
gap = Inches(0.3)
y = Inches(3.8)

for i, (name, pid) in enumerate(presenters):
    x = start_x + i * (card_w + gap)
    add_rounded_rect(sl, x, y, card_w, card_h, BG_CARD, BORDER_C)
    tb = add_textbox(sl, x + Inches(0.15), y + Inches(0.12), card_w - Inches(0.3), card_h)
    tf = tb.text_frame
    tf.word_wrap = True
    set_text(tf, name, size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_para(tf, pid, size=11, color=MUTED, align=PP_ALIGN.CENTER, space_before=2,
             font_name="Consolas")

# decorative line
line = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.4), Inches(3), Pt(2))
line.fill.solid()
line.fill.fore_color.rgb = ACCENT
line.line.fill.background()


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 2: THE CHALLENGE
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "INTRODUCTION")
title_text(sl, Inches(0.8), Inches(0.85), "The Challenge")
subtitle_text(sl, Inches(0.8), Inches(1.45),
              "Can a locally-trained AI learn chess at a professional level without cloud infrastructure?")

# Problem card
card_with_bullets(sl, Inches(0.8), Inches(2.3), Inches(5.5), Inches(3.5),
    "Problem", [
        "Traditional engines (Stockfish) use handcrafted evaluation \u2014 no learning",
        "DeepMind\u2019s AlphaZero required 5,000 TPUs \u2014 inaccessible for individuals",
        "No open-source tool combines training + play + analysis in one package",
        "Training large models requires crash resilience for long-running jobs",
    ], border_color=ACCENT)

# Solution card
card_with_bullets(sl, Inches(6.8), Inches(2.3), Inches(5.5), Inches(3.5),
    "Our Solution", [
        "A fully local AlphaZero implementation in Python",
        "Trains on a single consumer GPU (RTX 5070 TI)",
        "Integrated play + Chess.com-style game analysis",
        "Crash-resilient training with atomic checkpointing",
        "Pausable/resumable dataset downloads",
    ], title_color=GREEN, border_color=GREEN)


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 3: OBJECTIVES
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "GOALS")
title_text(sl, Inches(0.8), Inches(0.85), "Project Objectives")

objectives = [
    ("\U0001F9E0  Train a Deep Neural Network",
     "Build and train an AlphaZero-style residual network that learns chess from game data and self-play reinforcement learning."),
    ("\U0001F50D  Intelligent Game Analysis",
     "Classify every move as Brilliant, Best, Good, Inaccuracy, Mistake, or Blunder \u2014 just like Chess.com."),
    ("\U0001F3AE  Premium Play Interface",
     "A dark-themed PyQt6 GUI where users can play against the AI, import/export PGN files, and analyze games."),
    ("\U0001F4BE  Resilient Training Pipeline",
     "Atomic checkpointing that survives power outages \u2014 training resumes exactly where it left off."),
]

cw = Inches(5.6)
ch = Inches(1.9)
positions = [
    (Inches(0.8), Inches(1.8)),
    (Inches(6.8), Inches(1.8)),
    (Inches(0.8), Inches(4.0)),
    (Inches(6.8), Inches(4.0)),
]

for i, ((ttl, desc), (x, y)) in enumerate(zip(objectives, positions)):
    add_rounded_rect(sl, x, y, cw, ch, BG_CARD, BORDER_C)
    tb = add_textbox(sl, x + Inches(0.25), y + Inches(0.2), cw - Inches(0.5), ch - Inches(0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    set_text(tf, ttl, size=16, color=WHITE, bold=True)
    add_para(tf, desc, size=13, color=DIM, space_before=6)


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 4: TECH STACK
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "TECH STACK")
title_text(sl, Inches(0.8), Inches(0.85), "Technologies Used")

# Three cards
cols = [
    ("Core ML", ACCENT, ["PyTorch 2.11 \u2014 neural network", "CUDA 12.8 \u2014 GPU acceleration",
                          "AMP / FP16 \u2014 mixed precision"]),
    ("Chess Logic", BLUE, ["python-chess \u2014 board, moves, PGN", "Custom MCTS \u2014 tree search engine",
                           "Custom Encoding \u2014 18-plane tensor"]),
    ("Interface", GREEN, ["PyQt6 \u2014 desktop GUI", "TensorBoard \u2014 training monitor",
                          "Multiprocessing \u2014 parallel self-play"]),
]

for i, (ttl, clr, bullets) in enumerate(cols):
    x = Inches(0.8) + i * Inches(4.1)
    card_with_bullets(sl, x, Inches(1.7), Inches(3.8), Inches(2.4),
                      ttl, bullets, title_color=clr, border_color=clr)

# Stats row
stats = [
    ("22.5M", "Parameters", ACCENT),
    ("18", "Input Planes", GREEN),
    ("4,672", "Policy Outputs", BLUE),
    ("20", "Residual Blocks", ORANGE),
]
for i, (val, lbl, clr) in enumerate(stats):
    x = Inches(0.8) + i * Inches(3.1)
    add_stat_box(sl, x, Inches(4.5), val, lbl, clr)


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 5: ARCHITECTURE
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "ARCHITECTURE")
title_text(sl, Inches(0.8), Inches(0.85), "System Architecture")
subtitle_text(sl, Inches(0.8), Inches(1.4), "Modular Python codebase with clear separation of concerns")

# Flow boxes
flow_data = [
    ("model/", "Neural Network\nBoard Encoding", ACCENT),
    ("mcts/", "Tree Search\nPUCT Selection", BLUE),
    ("training/", "Supervised\nSelf-Play RL", GREEN),
    ("analysis/", "Move Classification\nAccuracy Scoring", ORANGE),
    ("gui/", "Play & Analyze\nPGN Export", CYAN),
]
for i, (t, d, c) in enumerate(flow_data):
    x = Inches(0.6) + i * Inches(2.4)
    add_flow_box(sl, x, Inches(2.1), t, d, c)
    if i < len(flow_data) - 1:
        add_arrow(sl, x + Inches(1.85), Inches(2.1))

# Table
rows = [
    ("model/network.py", "AlphaZeroNetwork", "ResNet with policy + value heads"),
    ("model/encoding.py", "encode_board", "Board \u2192 18\u00d78\u00d78 tensor + move mapping"),
    ("mcts/mcts.py", "MCTS", "Monte Carlo Tree Search with neural guidance"),
    ("training/supervised.py", "SupervisedTrainer", "Phase 1: Learn from grandmaster games"),
    ("training/self_play.py", "SelfPlayManager", "Phase 2: AlphaZero-style RL"),
    ("analysis/analyzer.py", "GameAnalyzer", "Move-by-move evaluation & classification"),
]
table_shape = sl.shapes.add_table(len(rows) + 1, 3, Inches(0.8), Inches(3.6),
                                    Inches(11.5), Inches(3.2))
tbl = table_shape.table
# style
for row_idx in range(len(rows) + 1):
    for col_idx in range(3):
        cell = tbl.cell(row_idx, col_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BG if row_idx == 0 else BG_CARD
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(11)
            p.font.color.rgb = MUTED if row_idx == 0 else DIM
            p.font.name = "Calibri"

headers = ["MODULE", "CLASS / FUNCTION", "RESPONSIBILITY"]
for i, h in enumerate(headers):
    cell = tbl.cell(0, i)
    cell.text = h
    for p in cell.text_frame.paragraphs:
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = MUTED

for r, (mod, cls_, resp) in enumerate(rows):
    for c, val in enumerate([mod, cls_, resp]):
        cell = tbl.cell(r + 1, c)
        cell.text = val
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(12)
            p.font.color.rgb = WHITE if c == 0 else DIM
            p.font.bold = (c == 0)
            if c == 1:
                p.font.name = "Consolas"
                p.font.color.rgb = CYAN


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 6: NEURAL NETWORK
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "DEEP LEARNING")
title_text(sl, Inches(0.8), Inches(0.85), "Neural Network Architecture")

# Architecture diagram on left
arch_blocks = [
    ("Input: 18 \u00d7 8 \u00d7 8 Tensor", CYAN, Inches(1.8)),
    ("Conv2d 3\u00d73 \u2192 256 filters \u2192 BN \u2192 ReLU", ACCENT, Inches(2.6)),
    ("20 \u00d7 Residual Blocks  (Conv \u2192 BN \u2192 ReLU \u2192 Conv \u2192 BN + Skip)", GREEN, Inches(3.4)),
]
for text, clr, y in arch_blocks:
    box = add_rounded_rect(sl, Inches(0.8), y, Inches(5.5), Inches(0.55), BG_CARD2, clr)
    tb = add_textbox(sl, Inches(1.0), y + Inches(0.08), Inches(5.1), Inches(0.4))
    set_text(tb.text_frame, text, size=13, color=clr, bold=True, align=PP_ALIGN.CENTER)

# arrows
for y in [Inches(2.35), Inches(3.15)]:
    tb = add_textbox(sl, Inches(3.2), y, Inches(0.5), Inches(0.3))
    set_text(tb.text_frame, "\u2193", size=16, color=MUTED, align=PP_ALIGN.CENTER)

# split arrow
tb = add_textbox(sl, Inches(2.4), y + Inches(0.8), Inches(2), Inches(0.3))
set_text(tb.text_frame, "\u2193                        \u2193", size=16, color=MUTED, align=PP_ALIGN.CENTER)

# Policy and Value heads
add_rounded_rect(sl, Inches(0.8), Inches(4.6), Inches(2.6), Inches(0.75), BG_CARD2, ORANGE)
tb = add_textbox(sl, Inches(0.9), Inches(4.65), Inches(2.4), Inches(0.65))
tf = tb.text_frame; tf.word_wrap = True
set_text(tf, "Policy Head", size=13, color=ORANGE, bold=True, align=PP_ALIGN.CENTER)
add_para(tf, "Conv 1\u00d71 \u2192 FC \u2192 4672 moves", size=10, color=DIM, align=PP_ALIGN.CENTER)

add_rounded_rect(sl, Inches(3.7), Inches(4.6), Inches(2.6), Inches(0.75), BG_CARD2, BLUE)
tb = add_textbox(sl, Inches(3.8), Inches(4.65), Inches(2.4), Inches(0.65))
tf = tb.text_frame; tf.word_wrap = True
set_text(tf, "Value Head", size=13, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
add_para(tf, "Conv 1\u00d71 \u2192 FC 256 \u2192 tanh \u2192 [-1,+1]", size=10, color=DIM, align=PP_ALIGN.CENTER)

# Right: encoding table card
card_with_bullets(sl, Inches(7.0), Inches(1.7), Inches(5.2), Inches(2.5),
    "Board Encoding (18 Planes)", [
        "Planes 0\u20135: White pieces (P, N, B, R, Q, K)",
        "Planes 6\u201311: Black pieces (p, n, b, r, q, k)",
        "Planes 12\u201315: Castling rights (4 binary)",
        "Plane 16: Turn indicator (1=White, 0=Black)",
        "Plane 17: En passant square",
    ])

card_with_bullets(sl, Inches(7.0), Inches(4.5), Inches(5.2), Inches(1.5),
    "Policy Output Space", [
        "4,672 possible moves = 73 types \u00d7 64 squares",
        "Covers queen moves, knight moves, underpromotions",
        "Illegal moves masked to zero before softmax",
    ], title_color=ORANGE)


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 7: MCTS
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "SEARCH ALGORITHM")
title_text(sl, Inches(0.8), Inches(0.85), "Monte Carlo Tree Search (MCTS)")
subtitle_text(sl, Inches(0.8), Inches(1.4),
              "Neural network-guided search balancing exploration and exploitation")

# 4-step flow
steps = [
    ("1. Select", "PUCT formula\npicks best child", ACCENT),
    ("2. Expand", "Add new node\nto the tree", BLUE),
    ("3. Evaluate", "Neural network\nscores position", GREEN),
    ("4. Backprop", "Update values\nup the tree", ORANGE),
]
for i, (t, d, c) in enumerate(steps):
    x = Inches(0.6) + i * Inches(2.8)
    add_flow_box(sl, x, Inches(2.1), t, d, c)
    if i < 3:
        add_arrow(sl, x + Inches(1.85), Inches(2.1))

# PUCT formula card
add_rounded_rect(sl, Inches(0.8), Inches(3.6), Inches(5.8), Inches(2.8), BG_CARD, BORDER_C)
tb = add_textbox(sl, Inches(1.0), Inches(3.75), Inches(5.4), Inches(0.3))
set_text(tb.text_frame, "PUCT Selection Formula", size=16, color=WHITE, bold=True)

tb = add_textbox(sl, Inches(1.0), Inches(4.2), Inches(5.4), Inches(2.0))
tf = tb.text_frame; tf.word_wrap = True
set_text(tf, "UCB(s,a) = Q(s,a) + c \u00d7 P(s,a) \u00d7 \u221aN(s) / (1 + N(s,a))",
         size=14, color=CYAN, bold=True, font_name="Consolas")
add_para(tf, "", size=6, color=BG)
add_para(tf, "Q(s,a) = mean value of action a from state s", size=12, color=DIM, font_name="Consolas")
add_para(tf, "P(s,a) = neural network prior probability", size=12, color=DIM, font_name="Consolas")
add_para(tf, "N(s)   = parent visit count", size=12, color=DIM, font_name="Consolas")
add_para(tf, "c_puct = 1.5 (exploration constant)", size=12, color=DIM, font_name="Consolas")

# params card
card_with_bullets(sl, Inches(7.0), Inches(3.6), Inches(5.2), Inches(2.8),
    "Key Parameters", [
        "1,600 simulations per move (play mode)",
        "600 simulations per move (self-play training)",
        "Dirichlet noise: \u03b1=0.3, \u03b5=0.25 (root exploration)",
        "Temperature: \u03c4=1.0 first 30 moves, then \u03c4\u21920",
        "Batch inference: 8 leaves per GPU call",
    ])


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 8: SUPERVISED PRETRAINING
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "TRAINING PHASE 1")
title_text(sl, Inches(0.8), Inches(0.85), "Supervised Pretraining")
subtitle_text(sl, Inches(0.8), Inches(1.4), "Learning from millions of grandmaster-level games")

# Flow
sup_flow = [
    ("Lichess DB", "95M games\n30.8 GB .zst", ACCENT),
    ("Filter 2200+", "Stream decompress\n~1-2M games", BLUE),
    ("Parse PGN", "Parallel workers\nextract positions", GREEN),
    ("Train", "FP16 on GPU\n2048 batch size", ORANGE),
]
for i, (t, d, c) in enumerate(sup_flow):
    x = Inches(0.6) + i * Inches(2.8)
    add_flow_box(sl, x, Inches(2.1), t, d, c)
    if i < 3:
        add_arrow(sl, x + Inches(1.85), Inches(2.1))

# Config card
card_with_bullets(sl, Inches(0.8), Inches(3.6), Inches(5.8), Inches(3.0),
    "Training Configuration", [
        "Dataset: Lichess December 2025 (2200+ ELO)",
        "Up to 5 million positions (memory-capped)",
        "Batch size: 2,048 (fills 16GB VRAM with AMP)",
        "Optimizer: Adam (lr=0.001, weight_decay=1e-4)",
        "Epochs: 10",
        "Loss: Cross-entropy (policy) + MSE (value)",
    ])

# Pipeline card
card_with_bullets(sl, Inches(7.0), Inches(3.6), Inches(5.2), Inches(3.0),
    "Data Pipeline", [
        "Streaming .zst filter \u2014 never decompresses full 200GB",
        "Pausable downloads with HTTP Range headers",
        "Parallel PGN parsing across 16 CPU cores",
        "Numpy caching for instant reload on restart",
        "Atomic checkpoint every training epoch",
    ])


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 9: SELF-PLAY RL
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "TRAINING PHASE 2")
title_text(sl, Inches(0.8), Inches(0.85), "Self-Play Reinforcement Learning")
subtitle_text(sl, Inches(0.8), Inches(1.4),
              "The model plays itself, learns from outcomes, and continuously improves")

sp_flow = [
    ("Self-Play", "8 CPU workers\nparallel games", GREEN),
    ("Replay Buffer", "Store positions\n250K capacity", ACCENT),
    ("Train on GPU", "1,000 grad steps\nper iteration", ORANGE),
    ("Evaluate", "40 games vs best\n55% win \u2192 promote", BLUE),
]
for i, (t, d, c) in enumerate(sp_flow):
    x = Inches(0.6) + i * Inches(2.8)
    add_flow_box(sl, x, Inches(2.1), t, d, c)
    if i < 3:
        add_arrow(sl, x + Inches(1.85), Inches(2.1))

card_with_bullets(sl, Inches(0.8), Inches(3.6), Inches(5.8), Inches(3.0),
    "Self-Play Loop", [
        "Each iteration generates 100 games via MCTS (600 sims)",
        "Positions stored as (board, policy, value) tuples",
        "Thread-safe replay buffer with uniform sampling",
        "Experience replay for decorrelated training batches",
        "LR schedule: steps at 200K and 400K (\u03b3 = 0.1)",
    ])

card_with_bullets(sl, Inches(7.0), Inches(3.6), Inches(5.2), Inches(3.0),
    "Model Evaluation & Promotion", [
        "After each cycle, candidate plays 40 games vs current best",
        "Must win > 55% to become the new best model",
        "Prevents catastrophic forgetting",
        "Runs indefinitely \u2014 Ctrl+C saves checkpoint safely",
        "Atomic os.replace() protects against corruption",
    ])


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 10: ANALYSIS ENGINE
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "ANALYSIS")
title_text(sl, Inches(0.8), Inches(0.85), "Game Analysis Engine")
subtitle_text(sl, Inches(0.8), Inches(1.4), "Chess.com-style move classification using MCTS evaluation")

# Classification table
class_data = [
    ("!! Brilliant", "Exceptional", "Hard-to-find best move", TEAL),
    ("*  Best", "< 10 cp", "Engine's top choice", GREEN),
    ("ok Good", "10 \u2013 30 cp", "Strong alternative", GREEN),
    ("?! Inaccuracy", "30 \u2013 100 cp", "Slightly imprecise", YELLOW),
    ("?  Mistake", "100 \u2013 300 cp", "Significant error", ORANGE),
    ("?? Blunder", "> 300 cp", "Game-changing error", RED),
]

tbl_shape = sl.shapes.add_table(len(class_data) + 1, 3, Inches(0.8), Inches(2.0),
                                 Inches(5.8), Inches(3.8))
tbl = tbl_shape.table
for h_idx, h_text in enumerate(["CLASSIFICATION", "CPL RANGE", "MEANING"]):
    cell = tbl.cell(0, h_idx)
    cell.text = h_text
    cell.fill.solid()
    cell.fill.fore_color.rgb = BG
    for p in cell.text_frame.paragraphs:
        p.font.size = Pt(10); p.font.bold = True; p.font.color.rgb = MUTED

for r, (cls_, cpl, meaning, clr) in enumerate(class_data):
    for c, val in enumerate([cls_, cpl, meaning]):
        cell = tbl.cell(r + 1, c)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = BG_CARD
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(13)
            p.font.color.rgb = clr if c == 0 else DIM
            p.font.bold = (c == 0)

# How it works card
card_with_bullets(sl, Inches(7.0), Inches(2.0), Inches(5.2), Inches(2.4),
    "How It Works", [
        "MCTS evaluates position before and after each move",
        "CPL = best eval minus played-move eval",
        "CPL thresholds determine the classification",
        "Overall accuracy score for White and Black",
    ])

card_with_bullets(sl, Inches(7.0), Inches(4.7), Inches(5.2), Inches(1.7),
    "Features", [
        "Analyze the game you just played",
        "Import any .pgn file for analysis",
        "Cancel mid-analysis, colour-coded output",
    ])


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 11: GUI
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "INTERFACE")
title_text(sl, Inches(0.8), Inches(0.85), "Graphical User Interface")
subtitle_text(sl, Inches(0.8), Inches(1.4), "Dark-themed PyQt6 desktop application")

card_with_bullets(sl, Inches(0.8), Inches(2.0), Inches(5.8), Inches(4.5),
    "Play Tab", [
        "Wooden-themed chessboard with drag-and-drop",
        "Play as White or Black \u2014 board auto-flips",
        "AI uses 1,600 MCTS simulations (max strength)",
        "Legal move indicators \u2014 dots show available squares",
        "Coordinate labels (a\u2013h, 1\u20138) on board",
        "Move history in algebraic notation",
        "Game-over popup with result announcement",
        "PGN export \u2014 enabled only after game completes",
    ])

card_with_bullets(sl, Inches(7.0), Inches(2.0), Inches(5.2), Inches(2.5),
    "Analyze Tab", [
        "Analyze Last Game \u2014 review what you just played",
        "Import PGN \u2014 load any game file",
        "Colour-coded move classifications in real-time",
        "Progress bar with Cancel button",
        "Final accuracy percentages for both sides",
    ])

card_with_bullets(sl, Inches(7.0), Inches(4.8), Inches(5.2), Inches(1.7),
    "Design Principles", [
        "All-black dark theme \u2014 multiple charcoal accents",
        "Monospace move list for clean readability",
        "Minimal, distraction-free layout",
    ])


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 12: HARDWARE
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(0.8), Inches(0.4), "INFRASTRUCTURE")
title_text(sl, Inches(0.8), Inches(0.85), "Hardware Utilisation & Crash Resilience")

# Stats
hw_stats = [
    ("RTX 5070 TI", "16GB VRAM", ACCENT),
    ("Ryzen 9 9950X", "16C / 32T", GREEN),
    ("64 GB DDR5", "6000 MHz", BLUE),
    ("FP16 AMP", "Mixed Precision", ORANGE),
]
for i, (val, lbl, clr) in enumerate(hw_stats):
    x = Inches(0.5) + i * Inches(3.1)
    add_stat_box(sl, x, Inches(1.6), val, lbl, clr)

card_with_bullets(sl, Inches(0.8), Inches(3.0), Inches(5.8), Inches(3.5),
    "GPU Optimisation", [
        "Automatic Mixed Precision (AMP) \u2014 FP16 forward, FP32 gradients",
        "Batch size 2,048 \u2014 maximizes VRAM utilisation",
        "Pinned memory \u2014 faster CPU-to-GPU transfers",
        "CUDA streams \u2014 overlapped data loading",
        "GradScaler prevents underflow in FP16",
    ], border_color=ACCENT)

card_with_bullets(sl, Inches(7.0), Inches(3.0), Inches(5.2), Inches(3.5),
    "Atomic Checkpointing", [
        "Every save uses tmp file \u2192 os.replace() pattern",
        "If power fails mid-write, old checkpoint intact",
        "Supervised: model + optimizer + epoch + scaler",
        "Self-play: model + buffer + iteration counter",
        "Downloads: .part files with HTTP Range resume",
        "Re-run any script \u2014 picks up where it stopped",
    ], border_color=GREEN)


# ═════════════════════════════════════════════════════════════════════════════
# SLIDE 13: THANK YOU
# ═════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
dark_bg(sl)
add_slide_transition(sl)

label_text(sl, Inches(4.5), Inches(1.0), "THANK YOU")
# center title
tb = add_textbox(sl, Inches(2), Inches(1.8), Inches(9), Inches(1))
set_text(tb.text_frame, "Questions?", size=48, color=WHITE, bold=True, align=PP_ALIGN.CENTER)

tb = add_textbox(sl, Inches(2), Inches(2.8), Inches(9), Inches(0.5))
set_text(tb.text_frame, "ChessWala  \u2014  Budget AlphaZero Chess Engine",
         size=18, color=DIM, align=PP_ALIGN.CENTER)

# Presenter cards again
y = Inches(4.0)
for i, (name, pid) in enumerate(presenters):
    x = Inches(0.8) + i * (card_w + gap)
    add_rounded_rect(sl, x, y, card_w, card_h, BG_CARD, BORDER_C)
    tb = add_textbox(sl, x + Inches(0.15), y + Inches(0.12), card_w - Inches(0.3), card_h)
    tf = tb.text_frame; tf.word_wrap = True
    set_text(tf, name, size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_para(tf, pid, size=11, color=MUTED, align=PP_ALIGN.CENTER, space_before=2,
             font_name="Consolas")

# footer
tb = add_textbox(sl, Inches(2), Inches(5.5), Inches(9), Inches(0.5))
set_text(tb.text_frame, "Built with PyTorch  \u2022  python-chess  \u2022  PyQt6  \u2022  Inspired by DeepMind's AlphaZero",
         size=12, color=MUTED, align=PP_ALIGN.CENTER)

# decorative line
line = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(5.5), Inches(3.5), Inches(2), Pt(2))
line.fill.solid()
line.fill.fore_color.rgb = ACCENT
line.line.fill.background()


# ═════════════════════════════════════════════════════════════════════════════
# SAVE
# ═════════════════════════════════════════════════════════════════════════════
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "presentation", "ChessWala_Presentation.pptx")
os.makedirs(os.path.dirname(output_path), exist_ok=True)
prs.save(output_path)
print(f"Saved: {output_path}")
print(f"Slides: {len(prs.slides)}")
