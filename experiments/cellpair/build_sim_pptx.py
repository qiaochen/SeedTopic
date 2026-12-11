#!/usr/bin/env python3
"""Build a clean, minimalist, human-readable 16:9 PowerPoint deck for the Ground-Truth
Spatial CCC Simulation Study (large fonts, high-DPI flowcharts, big KPI callouts, zero clutter).

Output:
  experiments/cellpair/results_sim_gt/SeedTopic_CCC_Simulation_Study.pptx
"""
from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
RES = HERE / "results_sim_gt"
OUT_PPTX = RES / "SeedTopic_CCC_Simulation_Study.pptx"

NAVY = RGBColor(20, 42, 76)
BLUE = RGBColor(37, 99, 235)
TEAL = RGBColor(15, 118, 110)
AMBER = RGBColor(180, 83, 9)
RED = RGBColor(220, 38, 38)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(248, 250, 252)
BORDER = RGBColor(203, 213, 225)
WHITE = RGBColor(255, 255, 255)
GREEN_BG = RGBColor(236, 253, 245)


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_header(slide, title: str, subtitle: str = "") -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.12), Inches(12.2), Inches(0.46))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.58), Inches(12.2), Inches(0.30))
        p2 = tb2.text_frame.paragraphs[0]
        p2.text = subtitle
        p2.font.size = Pt(13)
        p2.font.color.rgb = RGBColor(203, 213, 225)


def add_footer(slide, num: int, total: int) -> None:
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.28))
    p = tb.text_frame.paragraphs[0]
    p.text = f"SeedTopic Spatial CCC  •  Simulation Study   |   {num} / {total}"
    p.font.size = Pt(10)
    p.font.color.rgb = MUTED


def add_kpi(slide, left, top, width, height, big_num: str, label: str, sub: str, accent=BLUE) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = BORDER
    box.line.width = Pt(1.2)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.12), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.28), Inches(top + 0.14), Inches(width - 0.42), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = big_num
    p0.font.size = Pt(28)
    p0.font.bold = True
    p0.font.color.rgb = accent

    p1 = tf.add_paragraph()
    p1.text = label
    p1.font.size = Pt(14)
    p1.font.bold = True
    p1.font.color.rgb = NAVY
    p1.space_before = Pt(2)

    p2 = tf.add_paragraph()
    p2.text = sub
    p2.font.size = Pt(12)
    p2.font.color.rgb = SLATE
    p2.space_before = Pt(3)


def add_clean_card(slide, left, top, width, height, title: str, body: str, accent=BLUE) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = BORDER
    box.line.width = Pt(1.2)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.12), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.30), Inches(top + 0.20), Inches(width - 0.48), Inches(height - 0.32))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(16)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(8)

    p1 = tf.add_paragraph()
    p1.text = body
    p1.font.size = Pt(13.5)
    p1.font.color.rgb = SLATE


def add_table(slide, left, top, width, height, headers, rows, col_widths, font_size=13.0, highlight_rows=()):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = Inches(w)

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER

    for r_idx, row in enumerate(rows):
        hi = r_idx in highlight_rows
        bg = GREEN_BG if hi else (LIGHT_BG if r_idx % 2 == 1 else WHITE)
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.bold = hi and c in (0, 3)
            p.font.color.rgb = NAVY if hi else SLATE
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER


def main() -> None:
    prs = new_prs()
    blank = prs.slide_layouts[6]
    TOTAL = 8

    # --- Slide 1: Title ---
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    tb = s.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.3), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Spatial Cell–Cell Communication\nGround-Truth Simulation Study"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "\n3 Pillars  •  13 Scenarios  •  144,000 Edge Documents per Replicate"
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(191, 219, 254)

    p3 = tf.add_paragraph()
    p3.text = "\nSeedTopic vs. CellChat v2, COMMOT, CellPhoneDB, LIANA+, and Model-Free Oracle"
    p3.font.size = Pt(15)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    # --- Slide 2: Full-Width Generative & Modeling Flowchart ---
    s = prs.slides.add_slide(blank)
    add_header(s, "1. How the Simulation Dataset Is Generated & Modeled",
               "From 6-patient Voronoi tissues to 144,000 directed edge documents, Differential CCC, and Spatial Niches")
    s.shapes.add_picture(str(RES / "fig_sim_generative_flow.png"), Inches(0.28), Inches(1.30), width=Inches(12.77))
    add_footer(s, 2, TOTAL)

    # --- Slide 3: Full-Width Three-Pillar Flowchart ---
    s = prs.slides.add_slide(blank)
    add_header(s, "2. Experimental Design: Three Benchmark Pillars",
               "All methods run on identical raw counts, k = 6 spatial graphs, and 16 pathway gene sets")
    s.shapes.add_picture(str(RES / "fig_sim_pillars_flow.png"), Inches(0.35), Inches(1.35), width=Inches(12.63))
    add_footer(s, 3, TOTAL)

    # --- Slide 4: Edge-as-Document Scale (E = N x 6) ---
    s = prs.slides.add_slide(blank)
    add_header(s, "3. Edge-as-Document Scale Across Simulation & Real Cohorts",
               "Each cell contributes k = 6 outgoing directed edges (E = N × 6) and a continuous 2P cell profile")

    add_table(
        s, 0.55, 1.30, 12.20, 3.85,
        headers=["Dataset", "Platform", "Cells / Spots (N)", "Edge Documents (E = 6N)", "Pathways (P)"],
        rows=[
            ["Ground-Truth Simulation (per seed)", "Synthetic NB (6 paired pts)", "24,000", "144,000", "16"],
            ["Paired CRC (full 19 samples)", "CosMx WTX (7 pts)", "554,633", "3,327,798", "20"],
            ["Paired CRC (matched 12 samples)", "CosMx WTX (6 paired pts)", "306,478", "1,824,338", "20"],
            ["Pulmonary Fibrosis (xenium_pf)", "10x Xenium (35 donors)", "1,109,944", "6,665,970", "8"],
            ["HCC Anti-PD-1 (hcc_pd1)", "10x Visium (7 pts)", "16,128", "96,768", "20"],
            ["Visium HD Super-Res (finest_P2CRC)", "Visium HD / FineST", "100,000", "600,000", "13"],
        ],
        col_widths=[3.70, 2.75, 1.85, 2.40, 1.50],
        font_size=13.0,
        highlight_rows=(0,),
    )

    add_clean_card(s, 0.55, 5.40, 5.95, 1.50, "Directed Edge = One Document",
                   "Each edge e = (i → j) combines sender ligands and receiver receptors; mutual neighbors naturally keep both directions.", BLUE)
    add_clean_card(s, 6.80, 5.40, 5.95, 1.50, "Cell Profile = Continuous 2P Signature",
                   "Cells are not hard-labeled from one edge; outgoing + incoming edge mixtures form a continuous 2P profile for Harmonics.", TEAL)
    add_footer(s, 4, TOTAL)

    # --- Slide 5: Pillar 3 Sparsity & Gene Dropout ---
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Pillar 3: SeedTopic Stays Powerful Under Sparsity & 50% Dropout",
               "5 seeds per scenario (planted_2pw_med truth) — high pathway power & top edge localization")
    s.shapes.add_picture(str(RES / "fig_sim_p3_sparsity.png"), Inches(0.45), Inches(1.22), width=Inches(7.70))

    add_kpi(s, 8.40, 1.25, 4.45, 1.72, "1.000 Power",
            "At 30% & 50% LR Gene Dropout",
            "1.000 AUROC/AUPRC vs. 0.00–0.40 power for CellChat, LIANA+, and COMMOT.", BLUE)
    add_kpi(s, 8.40, 3.18, 4.45, 1.72, "0.900 Power",
            "At Extreme 0.1× Sequencing Depth",
            "0.993 AUROC; outpaces CellPhoneDB (0.60), CellChat (0.70), and LIANA+ (0.00).", TEAL)
    add_kpi(s, 8.40, 5.11, 4.45, 1.72, "0.703 Edge AUROC",
            "Best Contact-Level Localization (0.1×)",
            "Beats both COMMOT (0.622) and raw L×R oracle (0.626) via NB denoising.", AMBER)
    add_footer(s, 5, TOTAL)

    # --- Slide 6: Pillar 2 Communication-Defined Spatial Niches ---
    s = prs.slides.add_slide(blank)
    add_header(s, "5. Pillar 2: Discovering Purely Communication-Defined Niches",
               "Control and Case share identical cell-type layouts (5 seeds) — only signaling changes inside the 25% disk")
    s.shapes.add_picture(str(RES / "fig_sim_p2_niches.png"), Inches(0.45), Inches(1.22), width=Inches(7.70))

    add_kpi(s, 8.40, 1.25, 4.45, 1.72, "F1 = 0.924",
            "SeedTopic + Harmonics (Pure Comm)",
            "Replicates in 6 / 6 patients (Recall 0.995, AMI 0.426) with 0.000 false niches on null.", TEAL)
    add_kpi(s, 8.40, 3.18, 4.45, 1.72, "F1 = 0.000",
            "COMMOT + Harmonics & Cell-Type Only",
            "COMMOT (0.000) and cell-type composition alone (0.008) completely miss the niche.", RED)
    add_kpi(s, 8.40, 5.11, 4.45, 1.72, "F1 = 0.545",
            "Robust Under 0.3× Depth + 20% Spillover",
            "Replicates in 4.8 / 6 patients with fewer false niches than the model-free oracle.", BLUE)
    add_footer(s, 6, TOTAL)

    # --- Slide 7: Why SeedTopic Retains High Power ---
    s = prs.slides.add_slide(blank)
    add_header(s, "6. Why SeedTopic Keeps High Power (Not a Hypothesis-Count Artifact)",
               "Verified on identical 16-pathway BH denominators in simulation and Matched-860 contacting pairs in real CRC")

    banner = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.18), Inches(12.20), Inches(0.95))
    banner.fill.solid()
    banner.fill.fore_color.rgb = GREEN_BG
    banner.line.color.rgb = TEAL
    banner.line.width = Pt(1.3)
    btb = s.shapes.add_textbox(Inches(0.80), Inches(1.28), Inches(11.70), Inches(0.75))
    btf = btb.text_frame
    btf.word_wrap = True
    bp = btf.paragraphs[0]
    bp.text = "Direct Controls:  Same 16 pathways + threshold-free AUROC in simulation;  on Matched-860 real CRC pairs, SeedTopic leads 4–9× (101/860 vs. CPDB 24, LIANA+ 4, Raw L×R 1, COMMOT/CellChat 0)."
    bp.font.size = Pt(13.5)
    bp.font.bold = True
    bp.font.color.rgb = NAVY

    add_clean_card(s, 0.55, 2.38, 5.95, 2.10, "1. Multi-Gene NB Pathway Pooling",
                   "Pairwise L×R products collapse to zero when either gene drops out. SeedTopic pools all pathway genes jointly under a Negative Binomial model.", BLUE)
    add_clean_card(s, 6.80, 2.38, 5.95, 2.10, "2. No Hard Expression-Proportion Cutoffs",
                   "CellChat (<25%) and LIANA+ (<10%) discard sparse genes. SeedTopic continuously denoises low-count spatial transcripts without hard thresholds.", TEAL)
    add_clean_card(s, 0.55, 4.72, 5.95, 2.10, "3. Physical-Contact Conditioning",
                   "Non-spatial tools average across all cells slide-wide, diluting localized signaling. Directed k = 6 edges focus power on physically adjacent pairs.", AMBER)
    add_clean_card(s, 6.80, 4.72, 5.95, 2.10, "4. Low Slice-to-Slice Variance",
                   "Smooth posterior simplex mixtures averaged over thousands of edges reduce patient-to-patient noise, helping true shifts clear BH and LOPO.", BLUE)
    add_footer(s, 7, TOTAL)

    # --- Slide 8: Pillar 1 Calibration & Supplementary Summary ---
    s = prs.slides.add_slide(blank)
    add_header(s, "7. Pillar 1: Clean Calibration Under Null & Cell-Type Composition Shift",
               "seedtopic_mclr avoids cell-type abundance confounding and cleanly recovers planted pathways")
    s.shapes.add_picture(str(RES / "fig_sim_p1_mclr.png"), Inches(0.45), Inches(1.22), width=Inches(7.70))

    add_kpi(s, 8.40, 1.25, 4.45, 1.72, "0.000 FDP",
            "On Null & 2× Composition Shift",
            "Zero false calls when Epi doubles, while native COMMOT (9) & CPDB (5) fail.", TEAL)
    add_kpi(s, 8.40, 3.18, 4.45, 1.72, "1.000 AUROC",
            "On Planted 2-Pathway Shift (0.000 FDP)",
            "Also highest AUROC (0.917, 0.000 FDP) on bidirectional 4-pathway mixed shifts.", BLUE)
    add_clean_card(s, 8.40, 5.11, 4.45, 1.72, "Supplementary Stress Note",
                   "Extreme 8× tissue-wide surges keep 1.000 AUROC; mandatory logFC ranking separates true surges (+1.3 to +2.3) from tiny shifts.", AMBER)
    add_footer(s, 8, TOTAL)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PPTX)
    print(f"Saved {OUT_PPTX} ({TOTAL} slides)")


if __name__ == "__main__":
    main()
