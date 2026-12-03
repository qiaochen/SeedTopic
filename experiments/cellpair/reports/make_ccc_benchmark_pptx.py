"""Build the CCC contact benchmark slide deck (ccc_benchmark_report.pptx) from the numbers in
results_bench_ccc (partial, 7 runs) and results_niche_contact_v3 (stage 1, seeds 10-14).
Same content as ccc_benchmark_report.html.

Worked-example slides read reports/examples_sim_contact_16_s10.json (extract_examples.py) and
results_ccc/edges/xenium_pf/seeds_F1.json.

Usage: python experiments/cellpair/reports/make_ccc_benchmark_pptx.py   (needs python-pptx)
"""
import json
import math
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "ccc_benchmark_report.pptx"
EX = json.loads((HERE / "examples_sim_contact_16_s10.json").read_text())
REAL_SEEDS = json.loads((HERE.parent / "results_ccc/edges/xenium_pf/seeds_F1.json").read_text())

INK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x66, 0x66, 0x66)
BLUE = RGBColor(0x3A, 0x6E, 0xA5)
LIGHT_BLUE = RGBColor(0xEE, 0xF3, 0xF9)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
AMBER = RGBColor(0xA1, 0x5C, 0x00)
RED = RGBColor(0xB3, 0x26, 0x1E)
OURS = RGBColor(0xEE, 0xF7, 0xEE)
HEAD = RGBColor(0xF0, 0xF0, 0xF0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, paras, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP):
    """paras: str or list of str / (str, dict) where dict may set size, color, bold, bullet."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        s, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(o.get("after", 8))
        run = para.add_run()
        run.text = ("•  " + s) if o.get("bullet") else s
        run.font.size = Pt(o.get("size", size))
        run.font.bold = o.get("bold", bold)
        run.font.color.rgb = o.get("color", color)
    return tb


def title(slide, t, sub=None):
    text(slide, 0.6, 0.35, 12.1, 0.8, t, size=32, bold=True)
    if sub:
        text(slide, 0.6, 1.1, 12.1, 0.5, sub, size=16, color=GREY)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def table(slide, x, y, w, rows, widths, size=14, row_h=0.42, fills=None, colors=None,
          bold_cells=None, align_right=()):
    """rows[0] is the header. fills[r] row fill; colors[(r, c)] font colour."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * len(rows)))
    tbl = shape.table
    for c, wd in enumerate(widths):
        tbl.columns[c].width = Inches(wd)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = str(val)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (c in align_right and r > 0) else PP_ALIGN.LEFT
            f = (p.runs[0] if p.runs else p.add_run()).font
            f.size = Pt(size)
            f.color.rgb = INK
            f.bold = r == 0 or bool(bold_cells and (r, c) in bold_cells)
            if colors and (r, c) in colors:
                f.color.rgb = colors[(r, c)]
                f.bold = True
            cell.fill.solid()
            cell.fill.fore_color.rgb = HEAD if r == 0 else (fills[r] if fills and fills.get(r) else WHITE)
    return tbl


def box(slide, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    s.adjustments[0] = 0.08
    return s


def count_colour(v: str):
    nums = [int(t.replace(",", "")) for t in v.replace("/", " ").split()]
    m = max(nums)
    return GREEN if m == 0 else (RED if m >= 100 else AMBER)


# --------------------------------------------------------------------------- 1 title
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 1.6, 11.7, 1.6, "Can we tell when cell-to-cell contact signalling really changes?",
     size=40, bold=True)
text(s, 0.8, 3.1, 11.7, 0.6, "SeedTopic compared with six published cell-communication tools on "
     "simulated tissue where the right answer is known", size=20, color=GREY)
box(s, 0.8, 4.3, 11.7, 1.7, LIGHT_BLUE)
text(s, 1.1, 4.45, 11.2, 1.5, [
    ("Bottom line", {"bold": True, "color": BLUE, "size": 18}),
    ("When nothing about cell contact had changed, every published tool still raised alarms, often more "
     "than a thousand per dataset. SeedTopic raised none, and it found a real planted change every time.",
     {"size": 20}),
])
text(s, 0.8, 6.6, 11.7, 0.4, "December 2026", size=14, color=GREY)
notes(s, "One-sentence story: published CCC tools cannot tell a real change in contact signalling from "
         "ordinary changes in expression, cell mix or sequencing depth; SeedTopic can.")

# --------------------------------------------------------------------------- 2 question
s = prs.slides.add_slide(BLANK)
title(s, "The question")
text(s, 0.6, 1.4, 6.0, 5.5, [
    "Cells talk to touching neighbours: one cell releases a signal molecule (ligand), the touching cell "
    "senses it with a matching receptor.",
    "In disease, some tissue regions (niches) may have more or less of this contact signalling.",
    ("For every pair of cell types and every signal group, we ask:", {"after": 4}),
    ("Is contact signalling higher or lower in the disease niche than elsewhere in the same patient?",
     {"bold": True, "color": BLUE}),
], size=20)
text(s, 7.0, 1.4, 5.7, 0.5, "Why it is hard: three things look like \"more signalling\" but are not",
     size=18, bold=True)
traps = [("More signal molecule made", "A cell type simply makes more ligand; who touches whom is unchanged."),
         ("Different cell mix", "The niche just has more of some cell type."),
         ("Deeper sequencing", "More molecules are measured everywhere: a technical effect.")]
for i, (h, d) in enumerate(traps):
    y = 2.2 + i * 1.5
    box(s, 7.0, y, 5.7, 1.3, HEAD)
    text(s, 7.2, y + 0.1, 5.3, 1.1, [(h, {"bold": True, "size": 18}), (d, {"size": 16, "color": GREY})])
notes(s, "A good method must ignore all three traps and react only to a genuine change in contact signalling.")

# --------------------------------------------------------------------------- 3 how
s = prs.slides.add_slide(BLANK)
title(s, "How SeedTopic separates real contact signalling from the traps")
# diagram: touching pair vs look-alike pair
def cell(x, y, label, fill):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(1.1), Inches(1.1))
    c.fill.solid(); c.fill.fore_color.rgb = fill; c.line.fill.background(); c.shadow.inherit = False
    tf = c.text_frame; tf.text = label
    r = tf.paragraphs[0].runs[0]; r.font.size = Pt(14); r.font.color.rgb = WHITE; r.font.bold = True
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

text(s, 0.6, 1.5, 5.6, 0.4, "Touching pair", size=18, bold=True)
cell(0.9, 2.0, "sender", BLUE); cell(1.95, 2.0, "receiver", GREEN)
text(s, 3.3, 2.15, 3.0, 0.8, "signal passes by contact", size=15, color=GREY)
text(s, 0.6, 3.5, 5.6, 0.4, "Look-alike pair", size=18, bold=True)
cell(0.9, 4.0, "sender", BLUE); cell(3.0, 4.0, "receiver", GREEN)
text(s, 0.6, 5.25, 5.6, 1.2, "Same sender, a receiver of the same type from the same neighbourhood, "
     "but not touching", size=15, color=GREY)
text(s, 6.6, 1.5, 6.2, 5.5, [
    ("1.  Score how strongly each signal group passes between every touching pair of cells.", {}),
    ("2.  Score the matching look-alike pair the same way.", {}),
    ("3.  The traps raise touching and look-alike pairs equally. Only real contact signalling makes "
     "touching pairs score higher than look-alikes.", {}),
    ("4.  Compare that gap between the niche and the rest of the tissue in each of 26 patients; report only "
     "changes consistent across patients.", {}),
], size=19)
notes(s, "Contact score = log(mean score of touching pairs) - log(mean score of look-alike pairs). Niche effect = "
         "contact score in niche minus elsewhere, one-sample t-test over patients, Benjamini-Hochberg 5%.")

# --------------------------------------------------------------------------- examples: helpers
def bar_chart(slide, x, y, w, h, cats, series, ytitle, fmt="0.00", legend=True, colors=None, labels=True,
              horizontal=False, font=12):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(font + 1)
    ch.category_axis.tick_labels.font.size = Pt(font)
    ch.value_axis.tick_labels.font.size = Pt(font - 1)
    ch.value_axis.has_major_gridlines = False
    ch.value_axis.has_title = True
    ch.value_axis.axis_title.text_frame.text = ytitle
    ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(font)
    cols = colors or (BLUE, RGBColor(0xB8, 0xB8, 0xB8))
    for ser, col in zip(ch.plots[0].series, cols):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
    pl = ch.plots[0]
    pl.gap_width = 60
    if labels:
        pl.has_data_labels = True
        pl.data_labels.font.size = Pt(font - 1)
        pl.data_labels.number_format = fmt
        pl.data_labels.number_format_is_linked = False
        pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    return ch


def gene(g):
    return g.split(".", 1)[1]


def pct_above(c):
    return round((math.exp(c) - 1) * 100, 1)


edge = EX["example_edge"]

# --------------------------------------------------------------------------- examples: topics
s = prs.slides.add_slide(BLANK)
title(s, "What the topics are",
      "Each topic is one signalling pathway, seeded with its ligand genes (sender) and receptor genes (receiver)")
text(s, 0.6, 1.75, 4.6, 0.4, "In the simulation", size=19, bold=True)
text(s, 0.6, 2.2, 4.6, 4.8, [
    ("8 topics = 8 signalling programs (P0-P7)", {"bullet": True}),
    ("Each seeded with 12 ligand-receptor pairs: 6 real and 6 deliberately wrong, as in a curated database",
     {"bullet": True}),
    ("P0-P2 active everywhere; the planted change is in P3, fibroblast to plasma cell", {"bullet": True}),
    ("120 more pairs belong to no program (background noise)", {"bullet": True}),
], size=16)
text(s, 5.6, 1.75, 7.1, 0.4, "In real data (Xenium lung fibrosis): 8 CellChat pathways on the panel", size=19, bold=True)
rows = [["Topic", "Ligands (sender)", "Receptors (receiver)"]]
for nm, r in sorted(REAL_SEEDS.items(), key=lambda kv: kv[1]["topic_index"]):
    L = [f[2:] for f in r["features"] if f.startswith("L:")]
    R = [f[2:].replace("_", "-") for f in r["features"] if f.startswith("R:")]
    rows.append([nm, ", ".join(L), ", ".join(R)])
table(s, 5.6, 2.2, 7.1, rows, [1.4, 2.8, 2.9], size=12, row_h=0.46)
notes(s, "Real-data topics: pathways from CellChatDB with at least one ligand and one receptor on the Xenium panel "
         "and at least 3 genes, top 8 by expression. Only MHC-II, CD86 and CEACAM are strictly contact pathways; "
         "the others are matrix proteins or chemokines, where 'contact' means short-range enrichment.")

# --------------------------------------------------------------------------- examples: document
s = prs.slides.add_slide(BLANK)
title(s, "Worked example, step 1: one touching pair is one document",
      f"Simulated dataset with a medium-strength planted change · patient {edge['patient']} · inside the niche")
seedset = {gene(l) for l, _ in EX["seed_pairs"]} | {gene(r) for _, r in EX["seed_pairs"]}


def count_table(slide, x, y, w, head, items, col_w):
    rows = [[head, "Count", "P3 seed?"]] + [[gene(g), str(c), "yes" if sd else ""] for g, c, sd in items]
    colors = {(i + 1, 2): GREEN for i, (_, _, sd) in enumerate(items) if sd}
    fills = {i + 1: OURS for i, (_, _, sd) in enumerate(items) if sd}
    table(slide, x, y, w, rows, col_w, size=12, row_h=0.29, colors=colors, fills=fills, align_right=(1,))


count_table(s, 0.6, 1.75, 3.6, f"Sender {edge['sender_type']}: ligands", edge["sender_ligands"], [1.8, 0.8, 1.0])
count_table(s, 4.5, 1.75, 3.6, f"Touching {edge['receiver_type']}: receptors", edge["receiver_receptors"], [1.8, 0.8, 1.0])
count_table(s, 4.5, 3.6, 3.6, f"Look-alike {edge['lookalike_type']}: receptors", edge["lookalike_receptors"], [1.8, 0.8, 1.0])
text(s, 8.5, 1.75, 4.3, 5.4, [
    ("The document", {"bold": True, "size": 18, "color": BLUE}),
    ("= the sender's ligand counts + the touching receiver's receptor counts (60 + 60 genes; only non-zero shown).",
     {"size": 16}),
    (f"Touching receiver: {edge['distance_um_touch']:.0f} µm away. Look-alike: same cell type, same neighbourhood, "
     f"{edge['distance_um_look']:.0f} µm away, not touching.", {"size": 16}),
    ("Green rows are genes the model is told belong to program P3 (some of these seeds are deliberately wrong).",
     {"size": 16}),
    (f"The touching plasma cell carries {sum(sd for _, _, sd in edge['receiver_receptors'])} P3 receptors "
     f"({sum(c for _, c, sd in edge['receiver_receptors'] if sd)} counts); the look-alike carries "
     f"{sum(sd for _, _, sd in edge['lookalike_receptors'])} "
     f"({sum(c for _, c, sd in edge['lookalike_receptors'] if sd)} counts).", {"size": 16, "bold": True}),
], size=16)
notes(s, "Gene names are anonymous in the simulation (l = ligand unit, r = receptor unit). Counts are raw; the "
         f"sender has {edge['sender_lib']:.0f} and the receiver {edge['receiver_lib']:.0f} counts in total.")

# --------------------------------------------------------------------------- examples: topic mix
s = prs.slides.add_slide(BLANK)
title(s, "Step 2: SeedTopic turns each document into a topic mix",
      "The topic shares of a document add up to 1 (100%); with no information every topic would get 12.5%")
progs = [f"P{i}" for i in range(8)]
ch = bar_chart(s, 0.5, 1.7, 6.2, 4.9, progs, [("This touching pair", [round(v * 100, 1) for v in edge["theta"]])],
               "Topic share (%)", fmt="0.0", legend=False, font=13)
pts = ch.plots[0].series[0].points
for i in range(8):
    pts[i].format.fill.solid()
    pts[i].format.fill.fore_color.rgb = BLUE if i == 3 else RGBColor(0xB8, 0xB8, 0xB8)
text(s, 0.6, 6.6, 6.0, 0.5, "The example pair from step 1: P3 gets 21%, all others 10-12%", size=14, color=GREY)
th = {(r["pair"], r["group"]): r for r in EX["seedtopic_mean_theta"]}
rows = [["Cell-type pair", "Where", "Pairs", "P3 share"]]
for pr in ("fibroblast->plasmablast", "macrophage->neutrophil"):
    for g in ("niche", "rest"):
        r = th[(pr, g)]
        rows.append([pr.replace("->", " → ").replace("plasmablast", "plasma cell"),
                     "niche" if g == "niche" else "elsewhere", f"{r['n_edges']:,}", f"{r['theta'][3] * 100:.1f}%"])
colors = {(1, 3): BLUE}
table(s, 7.1, 1.9, 5.7, rows, [2.6, 1.1, 1.0, 1.0], size=14, row_h=0.48, colors=colors, align_right=(2, 3))
text(s, 7.1, 4.6, 5.7, 2.3, [
    "Averaged over all touching pairs of the planted type pair, P3 is higher in the niche (15.1%) than elsewhere "
    "(12.0%).",
    ("A control pair with no planted change is flat (12.6% vs 12.5%).", {"color": GREY}),
], size=16)
notes(s, "Topic shares from the SeedTopic fit on this dataset's training documents (1 million touching pairs).")

# --------------------------------------------------------------------------- examples: contrast per patient
s = prs.slides.add_slide(BLANK)
title(s, "Step 3: touching vs look-alike, niche vs elsewhere, in every patient",
      "Simple score shown (its numbers are easy to read); SeedTopic does the same with its topic shares")
pat = [p for p in EX["model_free_patients"] if p["delta"] is not None]
bar_chart(s, 0.4, 1.65, 8.6, 4.7, [str(p["patient"]) for p in pat],
          [("Inside the niche", [pct_above(p["niche_C"]) for p in pat]),
           ("Elsewhere", [pct_above(p["rest_C"]) for p in pat])],
          "Touching pairs score above look-alikes (%)", fmt="0", labels=False, font=11)
text(s, 0.6, 6.35, 8.4, 0.9, "x-axis: patient (3 of 26 patients have too few niche pairs and are skipped) · "
     "fibroblast → plasma cell, program P3", size=12, color=GREY)
mf = EX["model_free_summary"]
p1 = EX["model_free_patients"][0]
text(s, 9.3, 1.7, 3.6, 5.4, [
    ("How to read it", {"bold": True, "color": BLUE, "size": 18}),
    (f"Patient 1: in the niche, touching pairs score {pct_above(p1['niche_C']):.0f}% above look-alikes; elsewhere "
     f"only {pct_above(p1['rest_C']):.0f}%.", {"size": 15}),
    ("The test asks whether the niche bar is consistently taller across patients.", {"size": 15}),
    (f"It is taller in {sum(p['delta'] > 0 for p in pat)} of {len(pat)} patients → t = {mf['t']:.1f}, "
     f"reported as a change.", {"size": 15, "bold": True}),
    ("Making more ligand, changing the cell mix or deeper sequencing lift both bars of a patient equally, so "
     "they cancel.", {"size": 15, "color": GREY}),
], size=15)
notes(s, "Contact score per patient = log(mean score of touching pairs) - log(mean score of look-alike pairs); "
         "% above = exp(score) - 1. Niche effect = niche score - elsewhere score; one-sample t-test over patients.")

# --------------------------------------------------------------------------- examples: test results
s = prs.slides.add_slide(BLANK)
title(s, "Step 4: the result for the planted pair and two controls",
      "Same dataset · a change is reported when the multiple-testing-corrected p-value (q) is below 0.05")
lab = {"planted: fibroblast->plasmablast, P3": "Planted: fibroblast → plasma cell, P3",
       "same pair, other program (P5)": "Control: same pair, program P5",
       "other pair (macrophage->neutrophil), P3": "Control: macrophage → neutrophil, P3"}
estn = {"seedtopic": "SeedTopic", "model_free": "Simple score"}
rows = [["Cell pair and program", "Method", "Patients", "Niche effect", "t", "q", "Reported?"]]
colors, fills = {}, {}
for i, r in enumerate(EX["v3_tests"], start=1):
    rows.append([lab[r["cell"]], estn[r["estimator"]], str(r["n_patients"]), f"{r['effect']:+.3f}",
                 f"{r['t']:.2f}", f"{r['q']:.2g}", "Yes" if r["call"] else "No"])
    colors[(i, 6)] = GREEN if (r["call"] == r["cell"].startswith("planted")) else RED
    if r["estimator"] == "seedtopic":
        fills[i] = OURS
table(s, 0.6, 1.75, 12.1, rows, [4.2, 1.7, 1.1, 1.5, 1.1, 1.3, 1.2], size=15, row_h=0.5, colors=colors,
      fills=fills, align_right=(2, 3, 4, 5))
text(s, 0.6, 5.5, 12.1, 1.6, [
    "Both find the planted change and leave the controls alone. SeedTopic's effect is smaller in size (topic shares "
    "move a little) but far more consistent across patients (t = 11.4 vs 5.2), which is why it also catches weak changes.",
], size=17)
notes(s, "Niche effect is on the log scale of the contact score. In this dataset SeedTopic reported 5 changes in "
         "total (planted one plus 4 on related pairs sharing its sender or receiver type), the simple score 1.")

# --------------------------------------------------------------------------- 4 data
s = prs.slides.add_slide(BLANK)
title(s, "The test data: simulated tissue with a known answer",
      "Real cell positions and types from a lung cancer sample (CosMx); gene counts simulated by us")
text(s, 0.6, 1.8, 4.3, 4.8, [
    ("26 simulated patients, ~30,000 cells each, 18 cell types", {"bullet": True}),
    ("120 signalling genes in 8 signal groups", {"bullet": True}),
    ("Methods are told the groups, with deliberate mistakes, as in real gene databases", {"bullet": True}),
    ("Each scenario simulated 5 times (replicates)", {"bullet": True}),
], size=18)
rows = [["Scenario", "What we changed in the niche", "A good method reports"],
        ["Nothing", "Nothing at all", "No changes"],
        ["More ligand made", "One cell type makes up to 2x more signal molecule", "No changes"],
        ["Different cell mix", "Some tumor cells replaced by monocytes", "No changes"],
        ["Deeper sequencing", "Twice as many molecules measured per cell", "No changes"],
        ["Real contact change\n(weak / medium / strong)", "Fibroblasts signal more strongly to touching plasma cells",
         "Exactly that change"]]
table(s, 5.1, 1.8, 7.6, rows, [2.2, 3.4, 2.0], size=14, row_h=0.62, fills={5: LIGHT_BLUE})
notes(s, "Four trap scenarios where the correct answer is no change, and three strengths of a real planted "
         "contact change (fibroblast to plasmablast, signal group 3).")

# --------------------------------------------------------------------------- 5 rules
s = prs.slides.add_slide(BLANK)
title(s, "Rules for passing, written down before any method was run")
for i, (h, d) in enumerate([
        ("No false alarms", "In each \"no change\" scenario, alarms in at most 1 of the 5 replicates."),
        ("Mostly right", "When there is a real change, at most 10% of the method's alarms may be wrong."),
        ("Finds the change", "Finds the medium-strength change in at least 3 of 5 replicates.")]):
    x = 0.6 + i * 4.15
    box(s, x, 1.8, 3.9, 2.6, HEAD)
    text(s, x + 0.25, 1.95, 3.4, 2.4, [(h, {"bold": True, "size": 22, "color": BLUE}), (d, {"size": 18})])
text(s, 0.6, 4.9, 12.1, 1.6, [
    "Early-stop rule (also fixed in advance): stop the benchmark as soon as no published tool can still pass, "
    "to save computing time. Never stop early because a method is doing well.",
], size=18, color=GREY)
notes(s, "Changes on cell pairs sharing the planted sender or receiver type are counted as neither right nor wrong.")

# --------------------------------------------------------------------------- 6 methods
s = prs.slides.add_slide(BLANK)
title(s, "The methods", "Same data for all; published tools at their authors' default settings, nothing tuned")
rows = [["Method", "What it looks at"],
        ["SeedTopic (ours)", "Learns which signal groups pass between touching cells, then the look-alike comparison"],
        ["Simple score (ours, no model)", "Ligand x receptor on each touching pair, then the same look-alike comparison"],
        ["CellPhoneDB", "Average ligand and receptor levels between two cell types; ignores positions"],
        ["LIANA+ consensus ranking", "Combines the rankings of six popular tools; ignores positions"],
        ["LIANA+ spatial", "Whether ligand and receptor are found close together around each cell"],
        ["COMMOT", "How signal flows from each cell to nearby cells, summed per pair of cell types"],
        ["CellChat v2", "Probability that two cell types communicate through contact, using positions"],
        ["Harmonics", "Whether two cell types sit next to each other more than expected; positions only, no genes"],
        ["COMMOT inside SeedTopic's test", "COMMOT's cell-to-cell score put through the look-alike comparison"]]
table(s, 0.6, 1.75, 12.1, rows, [3.4, 8.7], size=14, row_h=0.48, fills={1: OURS, 2: OURS},
      bold_cells={(1, 0), (2, 0)})
notes(s, "Each published tool's own cell-type-pair score was compared between niche and elsewhere with the same "
         "patient-by-patient test as SeedTopic. COMMOT is the only tool with a cell-to-cell score, so it was also "
         "run inside SeedTopic's look-alike comparison.")

# --------------------------------------------------------------------------- examples: other methods
TOOLN = {"cpdb_native": "CellPhoneDB", "liana_native": "LIANA+ consensus ranking", "commot_native": "COMMOT",
         "cellchat_native": "CellChat v2", "liana_biv_native_recv": "LIANA+ spatial"}
SCORE = {"cpdb_native": "mean L x R expression (0 if not significant)", "liana_native": "-log10 consensus rank",
         "commot_native": "signal transported per cell pair", "cellchat_native": "communication probability",
         "liana_biv_native_recv": "local L-R co-expression around receiver"}


def g(v):
    return f"{v:.3g}"


def nice(c):
    return c.replace("->", " → ").replace("plasmablast", "plasma cell")


tools = {t["estimator"]: t for t in EX["tools"]}
s = prs.slides.add_slide(BLANK)
title(s, "The same dataset through each published tool",
      "Each tool's own score per pair of cell types, averaged over patients · niche vs elsewhere")
rows = [["Tool (its score)", "Planted pair: niche / elsewhere", "Reported?", "Strongest wrong alarm", "Niche / elsewhere",
         "Wrong alarms"]]
colors = {}
for i, est in enumerate(TOOLN, start=1):
    t = tools[est]
    pl, wf = t["planted"], t.get("worst_false")
    rows.append([f"{TOOLN[est]}\n({SCORE[est]})", f"{g(pl['niche'])} / {g(pl['rest'])}",
                 "Yes" if pl["call"] else "No", nice(wf["cell"]) if wf else "",
                 f"{g(wf['niche'])} / {g(wf['rest'])}" if wf else "", f"{t['n_false']:,} of {t['n_tests']:,}"])
    colors[(i, 2)] = GREEN if pl["call"] else RED
    colors[(i, 5)] = count_colour(f"{t['n_false']}")
table(s, 0.5, 1.7, 12.3, rows, [3.5, 2.1, 1.1, 2.6, 1.7, 1.3], size=13, row_h=0.78, colors=colors)
text(s, 0.5, 6.55, 12.3, 0.8, "Planted pair = fibroblast → plasma cell, program P3 (LIANA+ spatial scores receiving "
     "cell types only, so: receiver plasma cell). Nothing was changed for the wrong-alarm pairs.", size=12, color=GREY)
notes(s, "Every tool sees the planted change, but the same before/after comparison of its score also moves for pairs "
         "where nothing changed: cell counts in the niche differ, which changes significance filters (CellPhoneDB, "
         "CellChat set scores to 0 when not significant) and transport competition (COMMOT).")

s = prs.slides.add_slide(BLANK)
title(s, "Why the published tools raise wrong alarms: three examples from this dataset")
cp, cc, lb = tools["cpdb_native"]["worst_false"], tools["cellchat_native"]["worst_false"], tools["liana_biv_native_recv"]
cm = tools["commot_native"]["worst_false"]
items = [
    ("CellPhoneDB and CellChat: significance filters",
     f"Scores are set to 0 when not significant, and significance depends on how many cells are present. "
     f"CellChat: {nice(cc['cell'])} = {g(cc['niche'])} in the niche vs {g(cc['rest'])} elsewhere, a 'loss' of "
     f"communication although nothing changed; likely because the significance test behaves differently with the niche's "
     f"smaller cell numbers."),
    ("COMMOT: competition for the signal",
     f"Transport depends on which other cells nearby compete for the same ligand, which differs in the niche. {nice(cm['cell'])}: "
     f"{g(cm['niche'])} vs {g(cm['rest'])} (x{cm['niche'] / cm['rest']:.0f}), almost as large as the real change "
     f"(x{tools['commot_native']['planted']['niche'] / tools['commot_native']['planted']['rest']:.0f})."),
    ("LIANA+ spatial: the real change spills into neighbours",
     f"Scores receivers by co-expression in their surroundings. Receiver plasma cell, P3: {g(lb['planted']['niche'])} vs "
     f"{g(lb['planted']['rest'])}; receiver pDC, P3 (nothing changed): {g(lb['worst_false']['niche'])} vs "
     f"{g(lb['worst_false']['rest'])}: the same size of change, most likely from sitting near the real one."),
]
for i, (h, d) in enumerate(items):
    y = 1.4 + i * 1.85
    box(s, 0.6, y, 0.12, 1.6, BLUE)
    text(s, 0.95, y - 0.05, 11.8, 1.8, [(h, {"bold": True, "size": 19}), (d, {"size": 15, "color": GREY})])
notes(s, "Examples are each tool's strongest wrong alarm in this dataset (largest |t| among calls on pairs not sharing "
         "the planted sender or receiver type).")

s = prs.slides.add_slide(BLANK)
title(s, "Why two tools missed the planted change")
cpl = tools["commot_plugin"]["planted"]
hp = EX["harmonics_planted"][0]
for i, (h, d) in enumerate([
        ("COMMOT inside SeedTopic's test",
         f"Through the look-alike comparison, its per-pair transport score barely separates touching pairs from "
         f"look-alikes in this dataset. Planted pair: niche effect {cpl['effect']:+.3f}, t = {cpl['t']:.2f}, q = {cpl['q']:.2f}: "
         f"not reported (SeedTopic: t = 11.4)."),
        ("Harmonics",
         f"Looks only at which cell types sit next to each other. Fibroblast-plasma cell contacts are "
         f"{hp['test_edge_prop'] * 100:.1f}% of niche neighbour pairs vs {hp['bg_edge_prop'] * 100:.1f}% elsewhere "
         f"(log2 fold change {hp['log2fc']:.2f}, below its 1.0 cut-off). It cannot see the planted change, which alters "
         f"signalling, not positions.")]):
    y = 1.5 + i * 2.6
    box(s, 0.6, y, 0.12, 2.1, BLUE)
    text(s, 0.95, y, 11.8, 2.3, [(h, {"bold": True, "size": 21}), (d, {"size": 17, "color": GREY})])
notes(s, "Harmonics's niche here is defined around fibroblast-plasma cell contacts, so this adjacency is enriched in "
         "every scenario, including the ones with no change.")

# --------------------------------------------------------------------------- 7 traps table
s = prs.slides.add_slide(BLANK)
title(s, "Result: alarms raised when nothing had changed",
      "Number of reported changes per dataset; every one is wrong, so the right answer is 0 · two replicates shown as first / second")
trap_rows = [
    ("SeedTopic", "0 / 0", "0 / 0", "0 / 0", "0"),
    ("Simple score", "0 / 0", "0 / 0", "0 / 0", "0"),
    ("COMMOT inside SeedTopic's test", "0 / 3", "0 / 6", "9 / 8", "2"),
    ("CellPhoneDB", "1,834 / 1,787", "1,818 / 1,772", "1,746 / 1,840", "1,544"),
    ("LIANA+ consensus ranking", "2 / 0", "6 / 12", "0 / 0", "1,954"),
    ("LIANA+ spatial", "0 / 1", "0 / 1", "10 / 9", "128"),
    ("COMMOT", "1,814 / 1,935", "1,808 / 1,935", "1,768 / 1,900", "1,971"),
    ("CellChat v2", "1,053 / 1,082", "1,043 / 1,105", "1,008 / 1,072", "1,064"),
    ("Harmonics", "0 / 0", "0 / 0", "2 / 2", "0"),
]
rows = [["Method", "Nothing changed", "More ligand made", "Different cell mix", "Deeper sequencing*"]] + \
       [list(r) for r in trap_rows]
colors = {(r, c): count_colour(rows[r][c]) for r in range(1, len(rows)) for c in range(1, 5)}
table(s, 0.6, 1.75, 12.1, rows, [3.7, 2.1, 2.1, 2.1, 2.1], size=16, row_h=0.47,
      fills={1: OURS, 2: OURS}, colors=colors, bold_cells={(1, 0), (2, 0)}, align_right=(1, 2, 3, 4))
text(s, 0.6, 6.55, 12.1, 0.8, "*one replicate: the benchmark stopped early. Possible changes per dataset: ~700-800 "
     "(SeedTopic, simple score, COMMOT inside SeedTopic's test), ~2,000-2,300 (CellPhoneDB, LIANA+ consensus, COMMOT, "
     "CellChat), ~130 (LIANA+ spatial: every one flagged under deeper sequencing), 171 (Harmonics).", size=12, color=GREY)
notes(s, "Over all 5 replicates of the four no-change scenarios (20 datasets), SeedTopic raised no alarms at all.")

# --------------------------------------------------------------------------- 8 chart
s = prs.slides.add_slide(BLANK)
title(s, "Wrong alarms when nothing changed at all", "\"Nothing changed\" scenario, two replicates")
names = [r[0] for r in trap_rows][::-1]
first = [int(r[1].split(" / ")[0].replace(",", "")) for r in trap_rows][::-1]
second = [int(r[1].split(" / ")[1].replace(",", "")) for r in trap_rows][::-1]
cd = CategoryChartData()
cd.categories = names
cd.add_series("Replicate 1", first)
cd.add_series("Replicate 2", second)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.6), Inches(12.1), Inches(5.6), cd)
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(14)
ch.category_axis.tick_labels.font.size = Pt(14)
ch.value_axis.tick_labels.font.size = Pt(12)
ch.value_axis.has_major_gridlines = False
ch.value_axis.has_title = True
ch.value_axis.axis_title.text_frame.text = "Number of wrong alarms per dataset"
ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
for ser, col in zip(ch.plots[0].series, (BLUE, RGBColor(0x9D, 0xB9, 0xD8))):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
pl = ch.plots[0]
pl.has_data_labels = True
pl.data_labels.font.size = Pt(11)
pl.data_labels.number_format = "#,##0"
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.gap_width = 60
notes(s, "Same numbers as the previous table, nothing-changed column only.")

# --------------------------------------------------------------------------- 9 power v3
s = prs.slides.add_slide(BLANK)
title(s, "Result: finding a real change (SeedTopic and simple score, 5 replicates each)")
rows = [["Method", "Strength of change", "Found in", "Average changes reported", "Average wrong ones"],
        ["SeedTopic", "Weak", "5 of 5", "1.4", "0.2"],
        ["SeedTopic", "Medium", "5 of 5", "6.6", "0.4"],
        ["SeedTopic", "Strong", "5 of 5", "9.6", "0.4"],
        ["Simple score", "Weak", "1 of 5", "0.2", "0.0"],
        ["Simple score", "Medium", "5 of 5", "1.0", "0.0"],
        ["Simple score", "Strong", "5 of 5", "1.4", "0.0"]]
colors = {(r, 2): (GREEN if rows[r][2] == "5 of 5" else AMBER) for r in range(1, 7)}
table(s, 0.6, 1.6, 12.1, rows, [2.8, 2.4, 1.9, 2.6, 2.4], size=17, row_h=0.55,
      fills={1: OURS, 2: OURS, 3: OURS}, colors=colors, align_right=(2, 3, 4))
text(s, 0.6, 5.7, 12.1, 1.2, [
    "SeedTopic is more sensitive: it finds the weak change in every replicate, the simple score in 1 of 5.",
    ("A few extra changes on related cell pairs (same sender or receiver type as the planted one) count as neither "
     "right nor wrong.", {"size": 14, "color": GREY}),
], size=18)
notes(s, "Mean share of wrong alarms for SeedTopic: 6.7% weak, 5.3% medium, 2.7% strong (bar: 10%).")

# --------------------------------------------------------------------------- 10 smoke
s = prs.slides.add_slide(BLANK)
title(s, "All methods on one dataset with a medium-strength change",
      "Single check run before the full benchmark: an illustration, not a replicated result")
rows = [["Method", "Found the planted change?", "Changes reported", "Of which wrong"],
        ["SeedTopic", "Yes", "5", "0"],
        ["Simple score", "Yes", "1", "0"],
        ["COMMOT inside SeedTopic's test", "No", "0", "0"],
        ["CellPhoneDB", "Yes", "1,828", "1,606"],
        ["LIANA+ consensus ranking", "Yes", "58", "10"],
        ["LIANA+ spatial", "Yes", "13", "11"],
        ["COMMOT", "Yes", "1,806", "1,559"],
        ["CellChat v2", "Yes", "1,175", "1,063"],
        ["Harmonics", "No", "0", "0"]]
colors = {}
for r in range(1, len(rows)):
    colors[(r, 1)] = GREEN if rows[r][1] == "Yes" else RED
    colors[(r, 3)] = count_colour(rows[r][3])
table(s, 0.6, 1.75, 8.2, rows, [3.6, 1.9, 1.4, 1.3], size=16, row_h=0.47, fills={1: OURS, 2: OURS},
      colors=colors, bold_cells={(1, 0), (2, 0)}, align_right=(2, 3))
text(s, 9.2, 2.2, 3.6, 4, [
    "Most published tools do find the planted change...",
    ("...but it is buried among hundreds or thousands of wrong ones, so a researcher could not tell which "
     "one is real.", {"bold": True}),
], size=19)
notes(s, "Share of wrong alarms: CellPhoneDB 88%, LIANA+ consensus 17%, LIANA+ spatial 85%, COMMOT 86%, CellChat 91%.")

# --------------------------------------------------------------------------- 11 verdict
s = prs.slides.add_slide(BLANK)
title(s, "Verdict against the pre-set rules")
rows = [["Method", "Result", "Why"],
        ["SeedTopic", "Pass", "No alarms when nothing changed; found the real change in every replicate"],
        ["Simple score", "Pass", "Also clean, but misses weak changes (found in 1 of 5)"],
        ["COMMOT inside SeedTopic's test", "Fail", "Wrong alarms in both replicates when the cell mix changed; missed the real change"],
        ["CellPhoneDB", "Fail", "Over 1,700 wrong alarms even when nothing changed"],
        ["LIANA+ consensus ranking", "Fail", "Wrong alarms when cells made more ligand; ~2,000 under deeper sequencing"],
        ["LIANA+ spatial", "Fail", "Wrong alarms when the cell mix changed; flagged everything under deeper sequencing"],
        ["COMMOT", "Fail", "Over 1,700 wrong alarms even when nothing changed"],
        ["CellChat v2", "Fail", "Over 1,000 wrong alarms even when nothing changed"],
        ["Harmonics", "Fail", "Wrong alarms when the cell mix changed; uses positions only, so cannot see signalling"]]
colors = {(r, 1): (GREEN if rows[r][1] == "Pass" else RED) for r in range(1, len(rows))}
table(s, 0.6, 1.4, 12.1, rows, [3.3, 1.0, 7.8], size=14, row_h=0.5, fills={1: OURS, 2: OURS},
      colors=colors, bold_cells={(1, 0), (2, 0)})
notes(s, "The benchmark stopped after 7 of 35 datasets because every published tool had already failed a rule "
         "that the remaining replicates could not rescue.")

# --------------------------------------------------------------------------- 12 meaning
s = prs.slides.add_slide(BLANK)
title(s, "What this means")
for i, (h, d) in enumerate([
        ("Published scores cannot answer this question",
         "They are built to say which cell types communicate. Their scores also move with cell mix, amount of signal "
         "made and sequencing depth, so they cannot say \"contact signalling changed in this niche\"."),
        ("The look-alike comparison removes most false alarms",
         "Putting COMMOT's score through it drops wrong alarms from about 1,800 to under 10 per dataset."),
        ("The score matters too",
         "SeedTopic's score gave zero wrong alarms and found weak changes that the simple score missed.")]):
    y = 1.5 + i * 1.8
    box(s, 0.6, y, 0.12, 1.5, BLUE)
    text(s, 0.95, y, 11.7, 1.6, [(h, {"bold": True, "size": 22}), (d, {"size": 18, "color": GREY})])
notes(s, "The published tools are not wrong for their intended use; they cannot be repurposed for a "
         "niche-versus-reference contact test.")

# --------------------------------------------------------------------------- 13 limitations
s = prs.slides.add_slide(BLANK)
title(s, "Limitations")
text(s, 0.6, 1.5, 12.1, 5, [
    ("The benchmark stopped early, after 7 of 35 planned datasets, under the rule fixed in advance. The published tools' "
     "ability to find real changes comes from one dataset each.", {"bullet": True, "after": 18}),
    ("Simulated data: built on real tissue layouts, but real signalling may be messier.", {"bullet": True, "after": 18}),
    ("The published tools were not designed for this exact question. The result says they cannot be repurposed for it, "
     "not that they are wrong for their intended use.", {"bullet": True, "after": 18}),
], size=20)
text(s, 0.6, 6.3, 12.1, 0.9, "Details: 5% false discovery rate (Benjamini-Hochberg); replicates = simulation seeds 10-14; "
     "code experiments/cellpair/bench_ccc*.py, bench_ccc_cellchat.R, niche_contact_v3.py; results results_bench_ccc, "
     "results_niche_contact_v3; commit 68b66bd.", size=12, color=GREY)

titles = [next(sh.text_frame.text for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.strip())
          for sl in prs.slides]
first_example = titles.index("What the topics are")
data_slide = next(i for i, t in enumerate(titles) if t.startswith("The test data"))
order = list(range(len(titles)))
moved = [data_slide, data_slide + 1]
order = [i for i in order if i not in moved]
order[first_example:first_example] = moved
ids = prs.slides._sldIdLst
items = list(ids)
for el in items:
    ids.remove(el)
for i in order:
    ids.append(items[i])

prs.save(OUT)
print(f"wrote {OUT} ({len(prs.slides)} slides)")
