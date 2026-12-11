#!/usr/bin/env python3
"""Build a clean widescreen (16:9) PowerPoint presentation for the Ground-Truth Spatial CCC
Simulation Study directly from the verified simulation study results & figures.

Output:
  experiments/cellpair/results_sim_gt/SeedTopic_CCC_Simulation_Study.pptx
"""
from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
RES = HERE / "results_sim_gt"
OUT_PPTX = RES / "SeedTopic_CCC_Simulation_Study.pptx"

NAVY = RGBColor(20, 42, 76)
BLUE = RGBColor(37, 99, 175)
TEAL = RGBColor(15, 118, 110)
AMBER = RGBColor(180, 83, 9)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(244, 247, 251)
BORDER = RGBColor(203, 213, 225)
WHITE = RGBColor(255, 255, 255)
GREEN_BG = RGBColor(236, 253, 245)


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_header(slide, title: str, subtitle: str = "", badge: str = "") -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(10.5), Inches(0.45))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.56), Inches(11.0), Inches(0.32))
        p2 = tb2.text_frame.paragraphs[0]
        p2.text = subtitle
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(203, 213, 225)

    if badge:
        pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.35), Inches(0.24), Inches(1.55), Inches(0.42))
        pill.fill.solid()
        pill.fill.fore_color.rgb = BLUE
        pill.line.fill.background()
        ptf = pill.text_frame
        ptf.paragraphs[0].text = badge
        ptf.paragraphs[0].alignment = PP_ALIGN.CENTER
        ptf.paragraphs[0].font.size = Pt(11)
        ptf.paragraphs[0].font.bold = True
        ptf.paragraphs[0].font.color.rgb = WHITE


def add_footer(slide, page_num: int, total: int) -> None:
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.28))
    p = tb.text_frame.paragraphs[0]
    p.text = f"SeedTopic Spatial CCC — Ground-Truth Simulation Study   |   Slide {page_num} / {total}"
    p.font.size = Pt(9.5)
    p.font.color.rgb = MUTED


def add_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=10.0, highlight_rows=()):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER

    for r_idx, row in enumerate(rows):
        is_hi = r_idx in highlight_rows
        bg = GREEN_BG if is_hi else (LIGHT_BG if r_idx % 2 == 1 else WHITE)
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.bold = is_hi and (c in (0, 1, 2))
            p.font.color.rgb = NAVY if is_hi else SLATE
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER


def add_card(slide, left, top, width, height, title, bullets, accent=BLUE):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.10), Inches(height))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(5)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(10.8)
        p.font.color.rgb = SLATE
        p.space_after = Pt(3)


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

    tb = s.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Ground-Truth Spatial Cell–Cell Communication\nSimulation Benchmark"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "\nMulti-Patient Negative Binomial Tissue Simulator  •  3 Pillars × 13 Scenarios  •  144,000 Edge Documents / Replicate"
    p2.font.size = Pt(16)
    p2.font.color.rgb = RGBColor(191, 219, 254)

    p3 = tf.add_paragraph()
    p3.text = "\nSeedTopic (NB Edge-Topic Model) vs. CellChat v2, COMMOT, CellPhoneDB, LIANA+, and Model-Free Oracle"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    # --- Slide 2: Visual Walkthrough of the Simulator ---
    s = prs.slides.add_slide(blank)
    add_header(s, "1. Visual Walkthrough: Multi-Patient Spatial NB Simulator",
               "6 paired patients × 2 slices × 2,000 cells = 24,000 cells  →  E = N × 6 = 144,000 directed edge documents", "DESIGN")
    s.shapes.add_picture(str(RES / "fig_sim_schematic.png"), Inches(0.45), Inches(1.12), width=Inches(12.4))

    add_card(s, 0.45, 5.05, 6.05, 1.90, "Tissue & Pathway Ground Truth", [
        "K = 6 cell types in 30 Voronoi patches/slice + 15% local mixing; directed k = 6 spatial graph.",
        "300 background genes (25 markers/type, mean 1,500 UMIs/cell) + P = 16 pathways (4–6 LR pairs).",
        "~10% shared receptors across adjacent pathways; NB(r = 5) + patient, slice, and depth random effects.",
    ], accent=BLUE)
    add_card(s, 6.75, 5.05, 6.10, 1.90, "Planted Case Signals (Control = Baseline)", [
        "Pillar 1 & 3 (Contact): 4×–2.5× LR boost on contacting sender→receiver pairs (70% active).",
        "Pillar 2 (Territory): 25% Case disk with 6× boost on 2 pathways; identical Control/Case cell-type layout.",
        "Pillar 3 (Stress): 0.3× & 0.1× sequencing depth; 30% & 50% panel-wide LR gene dropout.",
    ], accent=TEAL)
    add_footer(s, 2, TOTAL)

    # --- Slide 3: Edge-as-Document & Directional Cell Aggregation ---
    s = prs.slides.add_slide(blank)
    add_header(s, "2. Edge-as-Document Representation & Scale Across Cohorts",
               "Each cell has k = 6 outgoing directed edges (E = N × 6); continuous 2P cell profiles feed Harmonics niches", "MODEL")

    add_card(s, 0.45, 1.15, 5.85, 2.75, "Edge-Level Modeling (E = N × 6 Documents)", [
        "Every directed neighbor edge e = (i → j) is one document: [Sender i ligands | Receiver j receptors].",
        "Mutual neighbors naturally yield both (i → j) and (j → i) within each cell's 6 outgoing edges.",
        "Canonical SeedTopic (use_nb_obs=True, idf_lev_seed_spec) infers continuous θ_e ∈ Δ^(P−1).",
    ], accent=BLUE)
    add_card(s, 0.45, 4.10, 5.85, 2.80, "Directional Cell Profiles (Not Hard Labels)", [
        "We do NOT assign each cell a single discrete pathway from one edge.",
        "Each cell aggregates outgoing (sender) + incoming (receiver) posteriors: p_c = normalize([Σ_out θ_e, Σ_in θ_e]) ∈ Δ^(2P−1).",
        "Continuous [N, 2P] profiles enter Harmonics for Case-Specific Niche (CSN) discovery on (x, y).",
    ], accent=TEAL)

    add_table(
        s, 6.55, 1.25, 6.30, 4.65,
        headers=["Dataset", "Platform", "Cells (N)", "Edge Docs (E=6N)", "P"],
        rows=[
            ["GT Simulation (per seed)", "Synthetic NB (12 slices)", "24,000", "144,000", "16"],
            ["Paired CRC (full 19)", "CosMx WTX (7 pts)", "554,633", "3,327,798", "20"],
            ["Paired CRC (matched 12)", "CosMx WTX (6 paired)", "306,478", "1,824,338", "20"],
            ["Pulmonary Fibrosis", "10x Xenium (35 donors)", "1,109,944", "6,665,970", "8"],
            ["HCC Anti-PD-1", "10x Visium (7 pts)", "16,128", "96,768", "20"],
            ["Visium HD FineST", "Visium HD 8/16 µm", "100,000", "600,000", "13"],
        ],
        col_widths=[2.05, 1.65, 0.95, 1.20, 0.45],
        font_size=10.0,
        highlight_rows=(0,),
    )
    add_footer(s, 3, TOTAL)

    # --- Slide 4: Pillar 3 Sparsity & Gene Dropout ---
    s = prs.slides.add_slide(blank)
    add_header(s, "3. Pillar 3: Robustness Under Sparsity & 50% Panel Dropout",
               "5 seeds each (planted_2pw_med truth) — SeedTopic retains 0.90–1.00 power & top edge AUROC", "PILLAR 3")
    s.shapes.add_picture(str(RES / "fig_sim_p3_sparsity.png"), Inches(0.45), Inches(1.12), width=Inches(6.35))

    add_table(
        s, 6.95, 1.18, 5.95, 5.75,
        headers=["Scenario", "Estimator", "Power", "FDP", "AUROC", "Edge AUC"],
        rows=[
            ["sparse_03x", "seedtopic_mclr", "1.000", "0.067", "1.000", "0.788"],
            ["sparse_03x", "cpdb / cellchat", "0.90 / 0.70", "0.07 / 0.17", "1.00 / 0.95", "—"],
            ["sparse_03x", "commot / liana", "0.50 / 0.60", "0.00 / 0.27", "0.98 / 0.88", "0.741 / —"],
            ["sparse_01x", "seedtopic_mclr", "0.900", "0.233", "0.993", "0.703"],
            ["sparse_01x", "model_free", "1.000", "0.000", "1.000", "0.626"],
            ["sparse_01x", "commot / cellchat", "0.80 / 0.70", "0.00 / 0.07", "1.00 / 0.99", "0.622 / —"],
            ["sparse_01x", "cpdb / liana", "0.60 / 0.00", "0.12 / 0.00", "0.99 / 0.97", "—"],
            ["gene_drop_30", "seedtopic_mclr", "1.000", "0.000", "1.000", "0.834"],
            ["gene_drop_30", "cpdb / cellchat", "1.00 / 0.20", "0.00 / 0.57", "1.00 / 0.41", "—"],
            ["gene_drop_30", "commot / liana", "0.20 / 0.00", "0.00 / 0.00", "0.88 / 0.80", "0.725 / —"],
            ["gene_drop_50", "seedtopic_mclr", "1.000", "0.133", "1.000", "0.822"],
            ["gene_drop_50", "cpdb / commot", "1.00 / 0.40", "0.07 / 0.00", "1.00 / 0.79", "— / 0.732"],
            ["gene_drop_50", "cellchat / liana", "0.00 / 0.00", "0.60 / 0.00", "0.39 / 0.84", "—"],
        ],
        col_widths=[1.15, 1.40, 0.90, 0.85, 0.85, 0.80],
        font_size=9.2,
        highlight_rows=(0, 3, 7, 10),
    )
    add_footer(s, 4, TOTAL)

    # --- Slide 5: Pillar 2 Communication-Defined Spatial Niches ---
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Pillar 2: Communication-Defined Spatial Niche Discovery",
               "Identical Control & Case cell-type layouts (5 seeds) — SeedTopic + Harmonics recovers F1 = 0.924 vs 0.000 for COMMOT", "PILLAR 2")
    s.shapes.add_picture(str(RES / "fig_sim_p2_niches.png"), Inches(0.45), Inches(1.12), width=Inches(6.25))

    add_table(
        s, 6.85, 1.18, 6.05, 4.30,
        headers=["Scenario", "Estimator", "F1", "AMI", "Repl. Pts", "False CSN"],
        rows=[
            ["niche_null", "harmonics_seedtopic", "—", "—", "—", "0.000"],
            ["niche_null", "harmonics_commot", "—", "—", "—", "0.000"],
            ["niche_null", "harmonics_celltype", "—", "—", "—", "0.000"],
            ["niche_pure_comm", "harmonics_seedtopic", "0.924 ± 0.029", "0.426", "6.0 / 6", "0.800"],
            ["niche_pure_comm", "harmonics_model_free", "0.933 ± 0.023", "0.377", "6.0 / 6", "0.400"],
            ["niche_pure_comm", "harmonics_commot", "0.000 ± 0.000", "0.008", "0.0 / 6", "0.000"],
            ["niche_pure_comm", "harmonics_celltype", "0.008 ± 0.018", "0.014", "0.0 / 6", "0.200"],
            ["niche_plus_noise", "harmonics_seedtopic", "0.545 ± 0.308", "0.187", "4.8 / 6", "0.400"],
            ["niche_plus_noise", "harmonics_model_free", "0.622 ± 0.058", "0.207", "6.0 / 6", "1.200"],
            ["niche_plus_noise", "harmonics_commot", "0.000 ± 0.000", "0.030", "0.0 / 6", "0.000"],
            ["niche_plus_noise", "harmonics_celltype", "0.000 ± 0.000", "0.013", "0.0 / 6", "0.000"],
        ],
        col_widths=[1.25, 1.65, 1.15, 0.65, 0.70, 0.65],
        font_size=9.2,
        highlight_rows=(0, 3, 7),
    )

    add_card(s, 6.85, 5.62, 6.05, 1.32, "Key Takeaway", [
        "Cell-type composition alone (F1 = 0.008) and COMMOT + Harmonics (F1 = 0.000) miss pure-communication niches completely.",
        "SeedTopic + Harmonics achieves 6/6 patient replication (F1 = 0.924) with zero false niches under niche_null.",
    ], accent=TEAL)
    add_footer(s, 5, TOTAL)

    # --- Slide 6: Why SeedTopic Retains High Power ---
    s = prs.slides.add_slide(blank)
    add_header(s, "5. Why SeedTopic Retains High Power (Not a Hypothesis-Count Artifact)",
               "Controlled by identical 16-pathway BH denominators in simulation and Matched-860 contacting pairs on real CRC", "MECHANISM")

    add_card(s, 0.45, 1.15, 12.40, 1.38, "Two Direct Controls Ruling Out Hypothesis-Count Artifacts", [
        "Equal-denominator simulation: all methods share the exact same 16 pathways + threshold-free AUROC/AUPRC & edge AUROC (0.703 vs 0.622 COMMOT at 0.1× depth).",
        "Matched-860 real CRC control: restricted to the exact same 43 contacting pairs (860 triples), SeedTopic leads 4–9× (101/860 vs CPDB 24, LIANA+ 4, Raw L×R 1, COMMOT/CellChat 0).",
    ], accent=NAVY)

    add_card(s, 0.45, 2.75, 6.05, 1.98, "1. Multi-Gene NB Pathway Pooling", [
        "Pairwise L×R products collapse to 0 if either ligand or receptor drops out.",
        "SeedTopic pools the entire pathway gene set jointly under a Negative Binomial count model + IDF specificity weighting, retaining signal at 50% gene dropout.",
    ], accent=BLUE)
    add_card(s, 6.80, 2.75, 6.05, 1.98, "2. No Hard Expression-Proportion Cutoffs", [
        "CellChat trimean zeroes genes expressed in <25% of cells; LIANA+ drops <10%.",
        "SeedTopic retains and denoises low-count spatial transcripts continuously without discarding sparse signaling genes.",
    ], accent=TEAL)
    add_card(s, 0.45, 4.95, 6.05, 1.98, "3. Physical-Contact Conditioning", [
        "Non-spatial tools (CPDB, LIANA+) average across all cells of a type slide-wide, diluting localized interface signaling.",
        "Directed k = 6 spatial edges concentrate statistical power strictly on physically adjacent cells.",
    ], accent=AMBER)
    add_card(s, 6.80, 4.95, 6.05, 1.98, "4. Low Slice-to-Slice Variance", [
        "Permutation/OT methods produce zero-inflated, high-variance slice summaries across patients.",
        "Smooth posterior simplex mixtures θ_e averaged across thousands of edges yield low-variance paired patient tests.",
    ], accent=BLUE)
    add_footer(s, 6, TOTAL)

    # --- Slide 7: Pillar 1 Calibration ---
    s = prs.slides.add_slide(blank)
    add_header(s, "6. Pillar 1: Calibration Under Null, Composition Shift & Planted Signals",
               "Zero false calls under null and 2× cell-type expansion (comp_shift); 1.000 power & AUROC on planted_2pw_med", "PILLAR 1")
    s.shapes.add_picture(str(RES / "fig_sim_p1_mclr.png"), Inches(0.45), Inches(1.12), width=Inches(6.35))

    add_table(
        s, 6.95, 1.25, 5.95, 4.25,
        headers=["Estimator", "null FDP", "comp_shift FDP", "2pw_med Pow/FDP/AUC", "4pw_mix Pow/FDP/AUC"],
        rows=[
            ["seedtopic_mclr", "0.000", "0.000 (0)", "1.00 / 0.00 / 1.000", "0.50 / 0.00 / 0.917"],
            ["model_free", "0.000", "0.000 (0)", "1.00 / 0.33 / 1.000", "0.75 / 0.00 / 0.771"],
            ["cellchat (nat)", "0.000", "0.000 (0)", "0.00 / 1.00 / 0.036", "0.75 / 0.57 / 0.583"],
            ["cellchat_mclr", "0.000", "0.000 (0)", "0.50 / 0.50 / 0.857", "0.50 / 0.00 / 0.792"],
            ["commot (nat)", "0.000", "1.000 (9)", "0.50 / 0.00 / 1.000", "0.25 / 0.50 / 0.375"],
            ["commot_mclr", "0.000", "1.000 (1)", "0.00 / 0.00 / 0.857", "0.25 / 0.00 / 0.354"],
            ["cpdb (nat)", "0.000", "1.000 (5)", "0.50 / 0.00 / 1.000", "0.25 / 0.00 / 0.792"],
            ["cpdb_mclr", "0.000", "1.000 (4)", "1.00 / 0.50 / 0.964", "0.25 / 0.00 / 0.771"],
            ["liana / _mclr", "0.000", "0.000 (0)", "0.00 / 0.00 / 0.82–.96", "0.00 / 0.00 / 0.63–.67"],
        ],
        col_widths=[1.25, 0.70, 1.05, 1.48, 1.47],
        font_size=9.2,
        highlight_rows=(0,),
    )

    add_card(s, 6.95, 5.65, 5.95, 1.30, "Calibration Summary", [
        "Native COMMOT (9/16 false calls) and CellPhoneDB (5/16) confound cell-type abundance with CCC.",
        "seedtopic_mclr stays at 0.000 FDP across null, comp_shift, planted_2pw_med, and planted_4pw_mixed.",
    ], accent=BLUE)
    add_footer(s, 7, TOTAL)

    # --- Slide 8: Supplementary Stress Tests ---
    s = prs.slides.add_slide(blank)
    add_header(s, "Supplementary: Adversarial Stress Tests & Universal Default Choice",
               "Diagnostic boundary characterization (depth_shift, extreme closure_trap) and estimator ablation", "SUPPL.")

    add_table(
        s, 0.45, 1.25, 12.40, 2.75,
        headers=["Estimator", "depth_shift (2.5× Case) FDP (calls)", "closure_trap (2 PWs ×8) Pow / FDP / AUROC", "planted_2pw_med FDP", "Real Paired CRC LOPO"],
        rows=[
            ["seedtopic_mclr (Default)", "1.000 (4)", "1.000 / 0.800 / 1.000", "0.000", "101 / 860 (0/31 null)"],
            ["seedtopic_mclr_z", "0.000 (0)", "1.000 / 0.800 / 1.000", "0.000", "0 / 860 (over-conservative)"],
            ["seedtopic_prop (no mCLR)", "1.000 (6)", "1.000 / 0.875 / 1.000", "0.818", "Uncalibrated"],
            ["cellchat / commot / liana (nat)", "1.000 (16 / 16 / 16)", "1.00 / 0.50–0.88 / 1.00", "0.00–1.00", "0–4 / 860"],
        ],
        col_widths=[2.50, 2.35, 3.05, 1.80, 2.70],
        font_size=10.0,
        highlight_rows=(0,),
    )

    add_card(s, 0.45, 4.25, 12.40, 2.65, "Why We Retain seedtopic_mclr + BH q < 0.05 + LOPO + Mandatory logFC Ranking", [
        "In extreme closure_trap (8× tissue-wide surge), seedtopic_mclr achieves perfect ranking (AUROC = 1.000, AUPRC = 1.000): the 2 surged pathways have logFC = +1.29 to +2.30 while the 14 unchanged pathways have tiny re-centering shifts (−0.17 to +0.08).",
        "Depth-adjusted seedtopic_mclr_z fixes the synthetic 2.5× depth_shift stress test, but collapses real paired CRC LOPO calls (101 → 0) and lowers sparse_03x power (1.00 → 0.80).",
        "Universal standard across all real cohorts and simulations: keep canonical seedtopic_mclr + BH q < 0.05 + LOPO without hard |logFC| test cutoffs, and always report & rank calls by logFC effect size.",
    ], accent=AMBER)
    add_footer(s, 8, TOTAL)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PPTX)
    print(f"Saved {OUT_PPTX} ({TOTAL} slides)")


if __name__ == "__main__":
    main()
