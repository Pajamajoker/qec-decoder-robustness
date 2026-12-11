"""Build the final-project slide deck (PowerPoint) from the figures in ./fig and the metrics.

    .venv/Scripts/python deliverables/pptx/make_figures.py
    .venv/Scripts/python deliverables/pptx/build_deck.py      -> deliverables/pptx/QEC_learned_decoders.pptx
"""
import json
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(HERE, "fig")
OUT = os.path.join(HERE, "QEC_learned_decoders.pptx")
CLS = json.load(open(os.path.join(ROOT, "results", "final", "metrics", "classification.json")))

# palette: navy dominant, violet accent; decoder colours match the figures
NAVY, INK, MUTED, LINE = "1B2540", "1F2430", "5E6475", "D9DCE3"
ACCENT, SOFT, CARD, WHITE = "6C4AB6", "EEE9F8", "F4F5F8", "FFFFFF"
MW, MLP, CNN, GRAY = "2A78D6", "EB6834", "1BAF7A", "8E8E95"
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, line=1.1, name=None, italic=False):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line
        bullet = False
        if isinstance(para, dict):          # {"bullet": True, "runs": ...}
            bullet, para = para.get("bullet", False), para["runs"]
        if isinstance(para, str):
            para = [(para, {})]
        for t, o in para:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.28))))
            pPr.set("indent", str(-Emu(Inches(0.22))))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
        p.space_after = Pt(o.get("after", 6) if para else 6)
    return tb


def box(slide, x, y, w, h, fill=CARD, line=None, radius=0.08, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1.5)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def arrow(slide, x1, y1, x2, y2, color=ACCENT, width=2.5):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def picture(slide, name, x, y, w, h, align="center"):
    """Fit an image inside the box (x, y, w, h), keeping its aspect ratio."""
    path = os.path.join(FIG, name + ".png")
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    pw, ph = iw * k, ih * k
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2
    pic = slide.shapes.add_picture(path, Inches(px), Inches(py), Inches(pw), Inches(ph))
    pic.name = f"Figure {name}"
    return pic


def content(section, title, notes):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.38, 12, 0.3, section.upper(), size=12, color=ACCENT, bold=True, name="Section label")
    text(s, 0.6, 0.62, 12.1, 0.9, title, size=30 if len(title) <= 60 else 26, color=NAVY, font=HEAD, bold=True, name="Title")
    s.notes_slide.notes_text_frame.text = notes
    return s


def footer(s, txt):
    text(s, 0.6, 7.05, 12.1, 0.3, txt, size=10.5, color=MUTED, name="Source")


def number_badge(s, x, y, n, fill=ACCENT):
    c = box(s, x, y, 0.42, 0.42, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(n)
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(15), True, BODY, rgb(WHITE)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE


def table(s, x, y, w, rows, col_w, header_fill=NAVY, font=13, row_h=0.42, highlight=None, best=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.text = ""
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            r.font.name, r.font.size = BODY, Pt(font)
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = rgb(header_fill)
                r.font.bold, r.font.color.rgb = True, rgb(WHITE)
            else:
                c.fill.fore_color.rgb = rgb(highlight.get(i, WHITE) if highlight else WHITE)
                r.font.color.rgb = rgb(INK)
                if best and (i, j) in best:
                    r.font.bold, r.font.color.rgb = True, rgb("13824F")
                if j == 0:
                    r.font.bold = True
    return t


# ============================================================ 1. title
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, SW, SH, fill=NAVY, shape=MSO_SHAPE.RECTANGLE, name="Background")
text(s, 0.9, 2.0, 11.5, 0.4, "CISC 5800 MACHINE LEARNING · FINAL PROJECT", size=14, color="B9A7E6", bold=True)
text(s, 0.9, 2.5, 11.5, 1.8, "Robustness of Learned Decoders for Quantum Error Correction", size=44, color=WHITE, font=HEAD, bold=True, line=1.0)
text(s, 0.9, 4.35, 11.5, 0.6, "Can a neural network spot a quantum computer’s errors better than the standard algorithm — and how easily does it break?",
     size=19, color="D5D9E6", italic=False)
text(s, 0.9, 5.7, 11.5, 0.8, [[("Prathamesh Joshi", {"bold": True, "color": WHITE})], "Fordham University · December 2026"], size=15, color="AEB4C6")
s.notes_slide.notes_text_frame.text = ("This project trains classifiers to detect errors in a simulated quantum computer, compares them with the standard "
                                       "hand-built algorithm, and stress-tests how robust they are.")

# ============================================================ 2. the loop
s = content("Background", "Quantum chips make errors; a normal computer catches them",
            "Quantum bits are fragile, so errors happen all the time. The chip cannot be read directly without destroying the data, but it can "
            "measure 'error clues' (the syndrome) every round. Those bits are sent to an ordinary computer, the decoder, which decides whether "
            "the stored data has been flipped and what fix to apply. The fix goes back to the chip. Our project replaces the decoder box with "
            "a trained ML model.")
Y = 2.15
for i, (ttl, sub, fill, tc) in enumerate([
        ("Quantum chip", "stores data in fragile qubits;\nerrors happen constantly", NAVY, WHITE),
        ("Error clues (syndrome)", "a vector of 0/1 'alarm' bits,\nmeasured every round", SOFT, INK),
        ("Normal computer", "decides: was the stored data\nflipped?  →  ML model here", ACCENT, WHITE)]):
    x = 0.6 + i * 4.25
    b = box(s, x, Y, 3.55, 2.0, fill=fill, name=f"Step {i+1}")
    text(s, x + 0.25, Y + 0.3, 3.05, 0.5, ttl, size=20, color=tc, bold=True, font=HEAD)
    text(s, x + 0.25, Y + 0.95, 3.05, 0.9, sub.split("\n"), size=15, color=tc if tc == WHITE else MUTED, line=1.05)
    if i < 2:
        arrow(s, x + 3.6, Y + 1.0, x + 4.2, Y + 1.0)
# return arrow (fix sent back)
arrow(s, 10.375, Y + 2.05, 10.375, 4.85, color=ACCENT)
c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(10.375), Inches(4.85), Inches(2.375), Inches(4.85))
c.line.color.rgb, c.line.width = rgb(ACCENT), Pt(2.5)
arrow(s, 2.375, 4.85, 2.375, Y + 2.05, color=ACCENT)
text(s, 3.2, 4.95, 7, 0.4, "the fix is sent back to the chip — every round, in microseconds", size=15, color=ACCENT, bold=True, align=PP_ALIGN.CENTER)
box(s, 0.6, 5.75, 12.13, 0.95, fill=CARD, name="Takeaway")
text(s, 0.9, 5.88, 11.6, 0.7, [[("Our job: ", {"bold": True, "color": ACCENT}),
                                ("build that decoder with machine learning — read the alarm bits, output one yes/no answer — and test whether it is "
                                 "more accurate and as robust as the standard algorithm.", {})]], size=16, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================ 3. the data / binary classification
s = content("Problem", "In ML terms: one shot is one row, and the label is a single bit",
            "Each simulated shot gives a row of detector bits: 24 for the small code, 120 for the larger one. Dark cells are alarms. "
            "The label y says whether the stored logical bit was flipped. So this is supervised binary classification. Labels are free "
            "and exact because the simulator knows the true errors. The positive class is the minority, so accuracy is misleading; the "
            "headline metric is the logical error rate, the fraction of shots classified wrongly.")
picture(s, "examples", 0.5, 1.55, 7.3, 5.2)
cards = [("Input x", "binary vector of detector bits\n24 (code distance d = 3) or 120 (d = 5)"),
         ("Label y", "1 = the stored bit was flipped (logical error)\n0 = it was not"),
         ("Labels are free", "a physics simulator (Stim) generates unlimited\nshots and knows the true answer for each"),
         ("Metric", "logical error rate = share of shots predicted\nwrongly (= 1 − accuracy), lower is better")]
for i, (h, b) in enumerate(cards):
    y = 1.65 + i * 1.28
    box(s, 8.15, y, 4.6, 1.12, fill=CARD)
    text(s, 8.38, y + 0.13, 4.2, 0.35, h, size=16, bold=True, color=ACCENT)
    text(s, 8.38, y + 0.47, 4.2, 0.6, b.split("\n"), size=13.5, color=INK, line=1.0)

# ============================================================ 4. models + intuition
s = content("Method", "Three learners, each tests a different idea about the problem",
            "Logistic regression is the sanity check: the label behaves like a parity, an XOR, of the faults, and a linear boundary cannot "
            "represent XOR, so we expect it to fail. The MLP is the generic non-linear learner. The CNN builds in the physics: a fault lights up "
            "alarms that are close together in space and time, so we place the alarms on a time-by-row-by-column grid and use 3-D "
            "convolutions, which reuse one local detector everywhere. Why could learning beat the standard algorithm at all? The standard "
            "algorithm keeps only the single most likely explanation and assumes independent faults; a classifier trained with cross-entropy "
            "estimates the probability of a flip directly from data.")
mods = [("Logistic regression", GRAY, "Linear sanity check",
         ["The label is a parity (XOR-like) function of where faults happened",
          "A single linear boundary cannot represent XOR"], "Expect: fails — proves non-linearity is needed"),
        ("MLP", MLP, "Generic non-linear learner",
         ["3 hidden ReLU layers, 256 (d=3) / 512 (d=5) units, dropout",
          "Inputs are small (24–120 bits): it can learn the whole mapping"], "Expect: works; fastest to run"),
        ("3-D CNN", CNN, "Built-in locality prior",
         ["A fault fires nearby alarms in space and time",
          "Alarms placed on a time × row × column grid; 2 Conv3d layers + dense head"], "Expect: right prior → better with the same data")]
for i, (nm, col, role, pts, exp) in enumerate(mods):
    x = 0.6 + i * 4.1
    box(s, x, 1.65, 3.85, 3.55, fill=CARD)
    dot = box(s, x + 0.25, 1.88, 0.3, 0.3, fill=col, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.68, 1.83, 3.0, 0.4, nm, size=20, bold=True, font=HEAD, color=NAVY)
    text(s, x + 0.25, 2.33, 3.4, 0.3, role, size=13, color=MUTED, italic=True)
    text(s, x + 0.25, 2.72, 3.4, 1.6, [{"bullet": True, "runs": p} for p in pts], size=14, line=1.05)
    box(s, x + 0.2, 4.45, 3.45, 0.58, fill=WHITE, line=LINE)
    text(s, x + 0.35, 4.45, 3.2, 0.58, exp, size=13, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
box(s, 0.6, 5.45, 12.13, 1.35, fill=SOFT)
text(s, 0.9, 5.57, 2.6, 1.1, "Why could learning beat the standard algorithm?", size=16, bold=True, color=ACCENT, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
text(s, 3.7, 5.57, 8.8, 1.15, [
    {"bullet": True, "runs": [("It keeps only the single most likely explanation; ", {"bold": True}), ("the right answer sums over all explanations.", {})]},
    {"bullet": True, "runs": [("It assumes independent faults; ", {"bold": True}), ("a classifier trained with cross-entropy learns P(flip | alarms) from data, correlations included.", {})]}],
     size=14.5, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================ 5. data
s = content("Data", "Simulated data: two code sizes × three noise levels",
            "All data comes from the Stim simulator: rotated surface code memory experiments with circuit-level noise. Two input sizes, three "
            "noise levels. Train, validation and test sets use different random seeds, and the test set is never used for any choice. "
            "The positive class is 7 to 31 percent of shots depending on the setting, which is why plain accuracy is misleading.")
rows = [["", "d = 3 (small code)", "d = 5 (larger code)"],
        ["Input features", "24 bits", "120 bits"],
        ["Training set", "1,000,000 shots", "2,000,000 shots"],
        ["Validation set", "100,000 shots", "100,000 shots"],
        ["Test set (held out)", "1,000,000 shots", "1,000,000 shots"],
        ["Noise levels p", "0.3%, 0.5%, 0.8%", "0.3%, 0.5%, 0.8%"],
        ["Datasets", "3 (one per p)", "3 (one per p)"]]
table(s, 0.6, 1.75, 6.4, rows, [2.2, 2.1, 2.1], font=14, row_h=0.5)
text(s, 0.6, 5.45, 6.4, 1.3, [
    {"bullet": True, "runs": "Generator: Stim, rotated surface code, rounds = d, circuit-level depolarizing noise"},
    {"bullet": True, "runs": "Separate random seeds per split; no hyperparameter is chosen on test data"},
    {"bullet": True, "runs": "1M test shots → standard error about 1–2% of each error rate"}], size=13.5)
picture(s, "balance", 7.3, 1.65, 5.5, 4.4)
text(s, 7.5, 6.15, 5.2, 0.6, "Always predicting 0 is already 69–93% accurate, so we report error rate, precision, recall, F1 and AUC.",
     size=13.5, color=MUTED, italic=True)

# ============================================================ 6. baselines
s = content("Baselines", "Three reference points, from trivial to the industry standard",
            "Always-0 is the class prior: it shows how good accuracy looks when you predict nothing. Logistic regression is the linear model. "
            "The real opponent is minimum-weight perfect matching, run with PyMatching. It is a graph algorithm, needs no training, and is "
            "even given the true noise model, so it is a strong baseline.")
bl = [("Always-0", "Trivial classifier", GRAY,
       ["Predicts “no flip” for every shot", "Shows the accuracy trap: 89.6% accurate at d=3, p=0.5%, but useless"],
       "error 10.4% (d=3) · 22.9% (d=5)"),
      ("Logistic regression", "Linear model", GRAY,
       ["scikit-learn, C = 1, 200k training shots", "Tests whether a linear boundary is enough"],
       "error 11.7% (d=3) · 23.5% (d=5)"),
      ("MWPM (matching)", "Industry-standard decoder", MW,
       ["Minimum-weight perfect matching on the error graph (PyMatching)", "No training; given the true noise model", "Assumes independent faults; keeps the single best explanation"],
       "error 1.75% (d=3) · 1.42% (d=5)")]
for i, (nm, role, col, pts, res) in enumerate(bl):
    x = 0.6 + i * 4.1
    box(s, x, 1.7, 3.85, 4.15, fill=CARD, line=col if nm.startswith("MWPM") else None)
    box(s, x + 0.25, 1.95, 0.3, 0.3, fill=col, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.68, 1.9, 3.1, 0.4, nm, size=20, bold=True, font=HEAD, color=NAVY)
    text(s, x + 0.25, 2.42, 3.4, 0.3, role, size=13, color=MUTED, italic=True)
    text(s, x + 0.25, 2.85, 3.4, 2.0, [{"bullet": True, "runs": p} for p in pts], size=14, line=1.05)
    box(s, x + 0.2, 5.1, 3.45, 0.55, fill=WHITE, line=LINE)
    text(s, x + 0.35, 5.1, 3.2, 0.55, [[("Test: ", {"bold": True}), (res, {})]], size=13, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.2, 12.1, 0.5, [[("The bar to clear: ", {"bold": True, "color": ACCENT}),
                              ("beat MWPM’s logical error rate on the same 1M held-out shots.", {})]], size=16)
footer(s, "p = 0.5% shown; all three noise levels on the results slides")

# ============================================================ 7. training protocol
s = content("Training", "Standard supervised training, early-stopped on validation loss",
            "Adam with binary cross-entropy. The learning rate halves whenever validation loss plateaus, and early stopping keeps the weights from "
            "the best validation epoch. On the right are the loss curves for all four networks at p = 0.5%. Validation loss flattens and training "
            "stops on its own; the gap between training and validation loss at the end is where early stopping prevents overfitting.")
text(s, 0.6, 1.75, 4.2, 4.9, [
    [("Loss: ", {"bold": True}), ("binary cross-entropy (unweighted → calibrated probabilities; minimises error at threshold 0.5)", {})],
    [("Optimiser: ", {"bold": True}), ("Adam, batch 1024, weight decay 1e-5", {})],
    [("Schedule: ", {"bold": True}), ("learning rate × 0.5 when validation loss plateaus", {})],
    [("Stopping: ", {"bold": True}), ("early stopping, patience 4; keep best-validation weights", {})],
    [("Regularisation: ", {"bold": True}), ("dropout (tuned), weight decay", {})],
    [("Repeats: ", {"bold": True}), ("3 random seeds for error bars", {})],
    [("Compute: ", {"bold": True}), ("one RTX 3060; bf16 mixed precision for d = 5", {})]], size=14.5, line=1.05)
picture(s, "loss_curves", 5.0, 1.6, 7.9, 5.3)

# ============================================================ 8. tuning
s = content("Model selection", "Hyperparameters picked on validation loss, never on test",
            "Each cell is one full training run; the number is the best validation loss. The red box is the chosen setting. For the d = 5 CNN we "
            "used a smaller 2-by-2 grid on 500k shots to save compute. Some picks sit on the edge of the grid, so the true optimum may lie "
            "slightly beyond it — a limitation we state.")
picture(s, "tuning", 0.5, 1.75, 12.3, 3.7)
for i, (h, b) in enumerate([("Grid", "learning rate {3e-4, 1e-3, 3e-3} × dropout {0, 0.1, 0.2}"),
                            ("Selection", "lowest validation BCE loss; test set untouched"),
                            ("Chosen", "MLP: lr 1e-3 / 3e-3, dropout 0.2 · CNN: lr 3e-3, dropout 0")]):
    x = 0.6 + i * 4.1
    box(s, x, 5.65, 3.85, 1.05, fill=CARD)
    text(s, x + 0.22, 5.75, 3.45, 0.3, h, size=14, bold=True, color=ACCENT)
    text(s, x + 0.22, 6.07, 3.45, 0.6, b, size=13.5, line=1.0)

# ============================================================ 9. capacity
s = content("Model selection", "Under- and overfitting: a bigger MLP stops helping at d = 5",
            "Width sweep of the MLP at p = 0.5%. At d = 3, test error falls with width and every model is below matching. At d = 5, a tiny "
            "network underfits; from width 512 on, training error keeps falling to the level of matching while test error stays near 2.8%. "
            "That gap is overfitting: the model memorises the training set. It tells us the larger code is limited by data, not by model size.")
picture(s, "capacity", 0.5, 1.6, 8.6, 4.6)
box(s, 9.4, 1.8, 3.35, 4.2, fill=SOFT)
text(s, 9.65, 2.0, 2.9, 3.9, [
    [("What it shows", {"bold": True, "color": ACCENT, "size": 16})],
    [("d = 3: ", {"bold": True}), ("more width keeps helping; all widths ≥ 128 beat matching", {})],
    [("d = 5: ", {"bold": True}), ("width 32 underfits; width ≥ 512 overfits (train ≈ 1.4%, test ≈ 2.8%)", {})],
    [("So: ", {"bold": True}), ("the larger code needs more data or a better prior (the CNN), not a bigger MLP", {})]], size=14.5, line=1.05)
footer(s, "MLP width sweep, 3 hidden layers, no dropout, 15-epoch cap (earlier run) · results/small/metrics/capacity.json")

# ============================================================ 10. error vs noise
s = content("Results", "d = 3: networks beat MWPM;  d = 5: close, MWPM still wins",
            "The headline plot: logical error rate on 1M held-out shots, log scale. At d = 3 the MLP and CNN sit below matching at all three "
            "noise levels. At d = 5 they are above it; the CNN is closest. Logistic regression is at the always-0 level: it learned essentially "
            "nothing, exactly as the XOR argument predicted.")
picture(s, "ler_vs_noise", 0.5, 1.55, 9.0, 4.4)
for i, (big, small, col) in enumerate([("−10%", "errors vs MWPM at d = 3\n(MLP and CNN, all noise levels)", "13824F"),
                                       ("+14%", "CNN vs MWPM at d = 5, p = 0.5%\n(1.62% vs 1.42%)", MW),
                                       ("≈ always-0", "logistic regression: the\nlinear model learns nothing", GRAY)]):
    y = 1.7 + i * 1.45
    box(s, 9.75, y, 3.0, 1.28, fill=CARD)
    text(s, 9.95, y + 0.1, 2.7, 0.55, big, size=28, bold=True, color=col, font=HEAD)
    text(s, 9.95, y + 0.68, 2.7, 0.6, small.split("\n"), size=12.5, color=MUTED, line=1.0)
footer(s, "1M held-out test shots per point · d = 5 models at p = 0.3% from the earlier full-precision run")

# ============================================================ 11. metrics table
s = content("Results", "Classification report at p = 0.5%: same story on every metric",
            "The standard table. Accuracy alone is useless here: always-0 gets 89.6 and 77 percent. At d = 3 the networks beat matching on "
            "accuracy, precision, recall and F1. At d = 5 matching wins every column, but the CNN is within half a point of F1. "
            "ROC-AUC is very high for both networks; matching outputs hard labels, so it has no AUC.")


def row(d, k):
    c = CLS[d][k]
    auc = f"{c['roc_auc']:.3f}" if "roc_auc" in c else "—"
    name = {"Always-0": "Always-0", "LogReg": "Logistic reg.", "MWPM": "MWPM", "MLP": "MLP", "CNN": "CNN"}[k]
    return [name, f"{c['accuracy']*100:.1f}%", f"{c['error']*100:.2f}%", f"{c['precision']:.3f}", f"{c['recall']:.3f}", f"{c['f1']:.3f}", auc]


hdr = ["Decoder", "Acc.", "Error ↓", "Prec.", "Recall", "F1", "AUC"]
order = ["Always-0", "LogReg", "MWPM", "MLP", "CNN"]
for j, d in enumerate(("3", "5")):
    rows = [hdr] + [row(d, k) for k in order]
    best = set()
    for col, key, fn in [(1, "accuracy", max), (2, "error", min), (3, "precision", max), (4, "recall", max), (5, "f1", max)]:
        vals = {i: CLS[d][k][key] for i, k in enumerate(order, start=1)}
        bv = fn(vals.values())
        best |= {(i, col) for i, v in vals.items() if abs(v - bv) < 1e-12}
    x = 0.6 + j * 6.2
    text(s, x, 1.65, 5.9, 0.4, f"d = {d}  ({'24' if d == '3' else '120'} inputs, {CLS[d]['MLP']['positives']/1e4:.1f}% positives)",
         size=17, bold=True, color=NAVY, font=HEAD)
    table(s, x, 2.15, 5.95, rows, [1.35, 0.78, 0.82, 0.78, 0.78, 0.66, 0.78], font=12.5, row_h=0.5,
          highlight={4: "FDF1EA", 5: "EAF7F1"}, best=best)
box(s, 0.6, 5.4, 12.13, 1.3, fill=SOFT)
text(s, 0.9, 5.5, 11.6, 1.1, [
    {"bullet": True, "runs": [("Accuracy trap: ", {"bold": True}), ("always-0 scores 89.6% / 77.1% accuracy with zero recall.", {})]},
    {"bullet": True, "runs": [("d = 3: ", {"bold": True}), ("networks win accuracy, precision, recall and F1 — a real improvement, not a threshold trade-off.", {})]},
    {"bullet": True, "runs": [("d = 5: ", {"bold": True}), ("MWPM wins every column; CNN F1 0.965 vs 0.969.", {})]}], size=14.5, anchor=MSO_ANCHOR.MIDDLE)
footer(s, "1,000,000 held-out test shots per code size · green bold = best in column · results/final/metrics/classification.json")

# ============================================================ 12. ROC / PR
s = content("Results", "Threshold-free view: ROC and precision–recall curves",
            "The networks output a probability, so they trace a whole curve; matching gives hard labels, so it is a single point. At d = 3, "
            "matching’s point sits below the network ROC curves: at the same false-alarm rate the networks catch more real flips. At d = 5 the "
            "point sits just above the curves, consistent with matching still winning there. Logistic regression is far below both.")
picture(s, "roc_pr", 0.5, 1.5, 7.6, 5.45)
box(s, 8.5, 1.8, 4.25, 4.6, fill=CARD)
text(s, 8.75, 2.0, 3.8, 4.3, [
    [("How to read it", {"bold": True, "color": ACCENT, "size": 16})],
    [("ROC (zoomed): ", {"bold": True}), ("top-left is better. Networks: AUC ≈ 0.995–0.998; logistic 0.76–0.88.", {})],
    [("PR: ", {"bold": True}), ("top-right is better; more informative under class imbalance. Networks: AP 0.97–0.99 vs 0.38–0.41.", {})],
    [("MWPM point: ", {"bold": True}), ("below the network curves at d = 3, just above them at d = 5.", {})]], size=14.5, line=1.05)

# ============================================================ 13. confusion
s = content("Results", "Where the mistakes are: confusion matrices on 1M test shots",
            "Top row d = 3, bottom row d = 5, at p = 0.5%. The off-diagonal cells are the mistakes: false alarms top-right, missed flips "
            "bottom-left. At d = 3 the CNN cuts false alarms from 7,436 to 5,761 and missed flips from 10,086 to 9,901 compared with matching. "
            "At d = 5 matching makes fewer of both, but the CNN is close.")
picture(s, "confusion", 0.5, 1.5, 8.8, 5.45)
cm3m, cm3c = CLS["3"]["MWPM"]["confusion"], CLS["3"]["CNN"]["confusion"]
cm5m, cm5c = CLS["5"]["MWPM"]["confusion"], CLS["5"]["CNN"]["confusion"]
box(s, 9.6, 1.8, 3.15, 4.6, fill=CARD)
text(s, 9.85, 2.0, 2.7, 4.3, [
    [("d = 3, CNN vs MWPM", {"bold": True, "color": ACCENT, "size": 16})],
    [(f"{cm3m['fp'] - cm3c['fp']:,} fewer false alarms", {})],
    [(f"{cm3m['fn'] - cm3c['fn']:,} fewer missed flips", {})],
    [("", {"size": 6})],
    [("d = 5, CNN vs MWPM", {"bold": True, "color": ACCENT, "size": 16})],
    [(f"{cm5c['fp'] - cm5m['fp']:,} more false alarms", {})],
    [(f"{cm5c['fn'] - cm5m['fn']:,} more missed flips", {})]], size=15, line=1.1)

# ============================================================ 14. gap + learning curve
s = content("Results", "Is the gap real? Yes at d = 3; d = 5 is data-limited",
            "Left: error relative to matching. At d = 3 every bar is 8 to 11 percent below, and the three training seeds barely differ. At d = 5 "
            "the networks are above matching, with real seed-to-seed spread for the CNN. Right: the learning curve at d = 5. Error is still falling "
            "steeply at 2 million samples, and training to convergence (stars) moved both models much closer to matching. More data is the "
            "obvious next step.")
picture(s, "gap_vs_mwpm", 0.4, 1.55, 6.5, 4.9)
picture(s, "learning_curve", 7.0, 1.55, 5.9, 4.1)
text(s, 7.1, 5.75, 5.7, 0.9, [
    {"bullet": True, "runs": "d = 3 gain ≈ 10× the seed-to-seed spread"},
    {"bullet": True, "runs": "d = 5 error still falling at 2M shots: data, not model size, is the bottleneck"}], size=13.5, color=INK)
footer(s, "seeds: mean ± std over 3 training runs (dots = individual seeds) · learning-curve circles from an earlier 15-epoch run")

# ============================================================ 15. robustness: drift
s = content("Robustness", "Test 1 — distribution shift: train at one p, test at another",
            "Each cell is the error relative to matching built for the test noise level, so every cell uses the same yardstick. Boxed cells are "
            "decoders tested on the noise they were trained for. Matching hardly cares which noise it was tuned for. The MLP trained at 0.3% "
            "gets much worse when the noise changes. Training on a mix of noise levels gives one model that is about as good as each specialist, "
            "and for the CNN it is the best model in every column.")
picture(s, "drift", 0.5, 1.55, 12.3, 4.1)
for i, (h, b) in enumerate([("MWPM", "insensitive: wrong noise weights cost at most 7%"),
                            ("Learned decoders", "MLP trained at 0.3% then tested at 0.8%: 34% more errors than an MLP trained at 0.8%"),
                            ("Defense: mixed-noise training", "one model for all noise levels — close to or better than the specialists")]):
    x = 0.6 + i * 4.1
    box(s, x, 5.75, 3.85, 1.05, fill=CARD)
    text(s, x + 0.22, 5.83, 3.45, 0.3, h, size=14, bold=True, color=ACCENT)
    text(s, x + 0.22, 6.15, 3.45, 0.62, b, size=13, line=1.0)

# ============================================================ 16. robustness: adversarial
s = content("Robustness", "Test 2 — adversarial: one well-chosen fault fools the networks",
            "We insert extra physical faults that a real chip could produce, so every input stays physically valid. Worst-case means we try every "
            "possible single fault and keep the one that most increases the decoder’s loss. One such fault pushes the networks to about 61 percent "
            "error at d = 5, versus 44 percent for matching’s own worst fault. Random faults do little. Mixed-noise training does not help here.")
picture(s, "attack", 0.4, 1.55, 9.4, 4.4)
box(s, 9.95, 1.75, 2.8, 4.1, fill=CARD)
text(s, 10.15, 1.92, 2.45, 3.9, [
    [("d = 5, one extra fault", {"bold": True, "color": ACCENT, "size": 15})],
    [("random: ", {"bold": True}), ("MWPM 3.5% · MLP 5.1% · CNN 4.5%", {})],
    [("worst-case: ", {"bold": True}), ("MWPM 44% · MLP 62% · CNN 61%", {})],
    [("two worst-case faults: ", {"bold": True}), ("networks ≥ 99%", {})],
    [("mixed-noise models: ", {"bold": True}), ("60–62% — no protection", {})]], size=13.5, line=1.05)
box(s, 0.6, 6.15, 12.13, 0.6, fill=SOFT)
text(s, 0.85, 6.15, 11.7, 0.6, [[("Why physical faults, not raw bit flips: ", {"bold": True, "color": ACCENT}),
                                 ("flipping arbitrary input bits creates alarm patterns no real error can produce; inserting a fault keeps inputs on the data manifold.", {})]],
     size=13.5, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================ 17. findings
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, SW, SH, fill=NAVY, shape=MSO_SHAPE.RECTANGLE, name="Background")
text(s, 0.8, 0.55, 11.5, 0.35, "FINDINGS", size=13, color="B9A7E6", bold=True)
text(s, 0.8, 0.85, 11.8, 0.8, "What we learned", size=34, color=WHITE, font=HEAD, bold=True)
F = [("Small code: learning beats the standard algorithm",
      "MLP and CNN make 8–11% fewer errors than MWPM at every noise level, with better precision, recall and F1; stable across seeds."),
     ("Larger code: close, and data-limited",
      "CNN within 14% of MWPM (1.62% vs 1.42%); the learning curve is still falling at 2M shots and bigger MLPs overfit."),
     ("Linear models fail, as predicted",
      "Logistic regression is no better than always-0: the target is XOR-like and needs non-linearity."),
     ("Learned decoders are brittle",
      "Noise drift hurts them (up to +34%) while MWPM barely notices; one worst-case fault fools them ~61% of the time vs 44% for MWPM."),
     ("Noise-augmented training: partial defense",
      "Fixes distribution shift (one model for all noise levels), but gives no protection against adversarial faults.")]
for i, (h, b) in enumerate(F):
    y = 1.85 + i * 1.0
    number_badge(s, 0.8, y + 0.08, i + 1)
    text(s, 1.45, y, 11.2, 0.4, h, size=19, bold=True, color=WHITE)
    text(s, 1.45, y + 0.42, 11.2, 0.5, b, size=14.5, color="C9CEDC")
text(s, 0.8, 6.95, 11.8, 0.4, "Limits: simulated noise only · codes up to d = 5 · 4 of 13 d = 5 models stopped by a time cap while still improving slightly",
     size=12, color="9AA1B5")
s.notes_slide.notes_text_frame.text = ("Five findings. On the small code a plain neural network beats the standard algorithm. On the larger code it gets close "
                                       "and is limited by data. The linear model fails exactly as the XOR argument predicts. The learned decoders are brittle. "
                                       "And noise-augmented training fixes distribution shift but not adversarial faults.")

# ============================================================ backup
s = content("Backup", "Exact settings and limitations",
            "Backup: exact settings and the limitations to state.")
text(s, 0.6, 1.7, 6.0, 5.2, [
    [("Settings", {"bold": True, "color": ACCENT, "size": 16})],
    [("Code: ", {"bold": True}), ("rotated surface code, memory-Z, rounds = d, Stim", {})],
    [("Noise: ", {"bold": True}), ("uniform circuit-level depolarizing", {})],
    [("MWPM: ", {"bold": True}), ("PyMatching on the circuit’s detector error model", {})],
    [("Training: ", {"bold": True}), ("Adam, batch 1024, BCE, LR × 0.5 on plateau, early stop (patience 4), max 60 epochs; d = 5 in bf16 with a 4.5 / 6.5-min cap per MLP / CNN", {})],
    [("Collapse guard: ", {"bold": True}), ("a run no better than always-0 is retrained with 3× lower LR (triggered once, CNN d=5 p=0.8%)", {})],
    [("Attack: ", {"bold": True}), ("faults from the detector error model; exhaustive over single faults, greedy for 2–3; 1,000 shots", {})]], size=13.5, line=1.05)
text(s, 7.0, 1.7, 5.75, 5.2, [
    [("Limitations", {"bold": True, "color": ACCENT, "size": 16})],
    {"bullet": True, "runs": "Simulated, uniform noise only; codes up to d = 5"},
    {"bullet": True, "runs": "4 of 13 d = 5 models hit the time cap while still improving slightly (CNN p=0.8%, both mixed-noise models, one MLP seed)"},
    {"bullet": True, "runs": "d = 5 models at p = 0.3% from an earlier full-precision run"},
    {"bullet": True, "runs": "Some tuned values sit on the grid edge"},
    {"bullet": True, "runs": "MWPM attacked with one fault only (2-fault search too slow)"},
    {"bullet": True, "runs": "Capacity and learning-curve sweeps from an earlier 15-epoch run"}], size=13.5, line=1.05)

s = content("Backup", "Decoding speed",
            "Backup: decoding time per shot. The MLP is the fastest; the CNN is slower than matching.")
picture(s, "latency", 2.2, 1.6, 8.9, 4.9)
footer(s, "batched inference · MWPM on CPU, networks on an RTX 3060")

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
