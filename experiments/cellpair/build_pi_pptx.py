#!/usr/bin/env python3
"""Build a clean, visual, PI-ready PowerPoint deck (.pptx) for SeedTopic Cell-Pair CCC.

Output:
    experiments/cellpair/results_cellpair_harmonics/SeedTopic_CellPair_CCC_PI_Deck.pptx
"""
from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent / "results_cellpair_harmonics"
FIGS = ROOT / "pi_figures"
OUT_PPTX = ROOT / "SeedTopic_CellPair_CCC_PI_Deck.pptx"

# Cohesive academic palette
NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
BLUE = RGBColor(0x25, 0x63, 0xEB)
CORAL = RGBColor(0xD9, 0x4F, 0x3D)
AMBER = RGBColor(0xD9, 0x77, 0x06)
INK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
BG_NAVY_TINT = RGBColor(0xEF, 0xF4, 0xFA)
BG_TEAL_TINT = RGBColor(0xED, 0xF7, 0xF6)
BG_AMBER_TINT = RGBColor(0xFE, 0xF7, 0xEC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Calibri"


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_blank_slide(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def add_header(slide, kicker: str, title: str, page_num: int) -> None:
    # Subtle top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Kicker
    tb_k = slide.shapes.add_textbox(Inches(0.6), Inches(0.24), Inches(10.0), Inches(0.28))
    p = tb_k.text_frame.paragraphs[0]
    p.text = kicker.upper()
    p.font.name = FONT
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = TEAL

    # Action title
    tb_t = slide.shapes.add_textbox(Inches(0.6), Inches(0.48), Inches(11.9), Inches(0.55))
    tf = tb_t.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # Thin divider
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.08), Inches(12.13), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer
    tb_f = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(10.5), Inches(0.26))
    pf = tb_f.text_frame.paragraphs[0]
    pf.text = "SeedTopic Cell–Cell Communication  |  Spatial Transcriptomics"
    pf.font.name = FONT
    pf.font.size = Pt(9.5)
    pf.font.color.rgb = MUTED

    tb_p = slide.shapes.add_textbox(Inches(12.0), Inches(7.12), Inches(0.73), Inches(0.26))
    pp = tb_p.text_frame.paragraphs[0]
    pp.text = str(page_num)
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.name = FONT
    pp.font.size = Pt(9.5)
    pp.font.bold = True
    pp.font.color.rgb = MUTED


def add_rounded_box(
    slide, left, top, width, height, fill_rgb, border_rgb=BORDER,
    title: str = "", body_lines: list[str] | None = None,
    title_rgb=NAVY, title_size=14, body_size=12, align=PP_ALIGN.LEFT
):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    if border_rgb is not None:
        box.line.color.rgb = border_rgb
        box.line.width = Pt(1.0)
    else:
        box.line.fill.background()

    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.18)
    tf.margin_top = Inches(0.14)
    tf.margin_bottom = Inches(0.12)
    tf.vertical_anchor = MSO_ANCHOR.TOP

    first = True
    if title:
        p = tf.paragraphs[0]
        p.text = title
        p.alignment = align
        p.font.name = FONT
        p.font.size = Pt(title_size)
        p.font.bold = True
        p.font.color.rgb = title_rgb
        p.space_after = Pt(6)
        first = False

    for line in (body_lines or []):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = line
        p.alignment = align
        p.font.name = FONT
        p.font.size = Pt(body_size)
        p.font.color.rgb = INK
        p.space_after = Pt(4)
    return box


def add_arrow(slide, left, top, width, height, color=NAVY):
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, left, top, width, height)
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()
    return arr


def add_takeaway_strip(slide, bullets: list[str], top=5.78) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(top), Inches(12.13), Inches(1.18)
    )
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = BG_LIGHT
    box.line.color.rgb = BORDER
    box.line.width = Pt(0.8)

    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.22)
    tf.margin_right = Inches(0.22)
    tf.margin_top = Inches(0.12)
    tf.margin_bottom = Inches(0.10)

    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.name = FONT
        p.font.size = Pt(12.5)
        p.font.color.rgb = INK
        p.space_after = Pt(4)


# ---------------------------------------------------------------------------
# Slide 1: Title
# ---------------------------------------------------------------------------
def slide_01_title(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    # Navy hero band
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(4.65))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()

    # Teal accent line
    acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(1.15), Inches(1.1), Inches(0.08))
    acc.fill.solid()
    acc.fill.fore_color.rgb = TEAL
    acc.line.fill.background()

    # Title
    tb = s.shapes.add_textbox(Inches(0.85), Inches(1.42), Inches(11.6), Inches(1.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Spatial Cell–Cell Communication via\nSeedTopic on Directional Cell Pairs"
    p.font.name = FONT
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Subtitle
    tb2 = s.shapes.add_textbox(Inches(0.85), Inches(3.25), Inches(11.0), Inches(0.95))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = "Patient-replicated differential signaling, condition-specific communication niches,\nand Visium HD super-resolution validation"
    p2.font.name = FONT
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # 4 KPI cards at bottom
    kpis = [
        ("1.78M Cells", "10.6M directed spatial cell pairs"),
        ("49 Patients", "Paired & unpaired multi-patient cohorts"),
        ("3 Platforms", "CosMx WTX · Xenium · Visium HD"),
        ("1 Core Model", "Canonical SeedTopic, zero changes"),
    ]
    for i, (big, sub) in enumerate(kpis):
        left = Inches(0.85 + i * 2.98)
        add_rounded_box(
            s, left, Inches(5.15), Inches(2.74), Inches(1.45),
            fill_rgb=BG_LIGHT, border_rgb=BORDER,
            title=big, body_lines=[sub],
            title_rgb=NAVY, title_size=22, body_size=12, align=PP_ALIGN.CENTER
        )


# ---------------------------------------------------------------------------
# Slide 2: Motivation
# ---------------------------------------------------------------------------
def slide_02_motivation(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Motivation", "Why spatial cell–cell communication needs a pair-level topic model", 2)

    cards = [
        (
            "1. Raw L×R scores are sparse & noisy",
            BG_NAVY_TINT, NAVY,
            [
                "Individual ligand or receptor genes suffer severe dropout in spatial assays.",
                "Pairwise L×R products amplify technical noise across sparse spots and edges.",
                "Result: low power for patient-replicated sender → receiver testing.",
            ],
        ),
        (
            "2. Cell-type niches miss signaling states",
            BG_TEAL_TINT, TEAL,
            [
                "Spatial clustering by cell type alone groups structurally similar regions.",
                "Identical cell types can run distinct signaling programs (e.g., MIF vs CEACAM vs FN1).",
                "Result: communication-driven tumor–stroma interfaces are missed.",
            ],
        ),
        (
            "3. Our solution: SeedTopic on cell pairs",
            BG_AMBER_TINT, AMBER,
            [
                "Treat each directed spatial edge (i → j) as a document of [L_i ; R_j] counts.",
                "Canonical SeedTopic pools evidence across all genes in each pathway.",
                "Produces denoised edge topics θ for both differential CCC and Harmonics niches.",
            ],
        ),
    ]
    for i, (title, bg, col, lines) in enumerate(cards):
        add_rounded_box(
            s, Inches(0.6 + i * 4.15), Inches(1.55), Inches(3.85), Inches(4.55),
            fill_rgb=bg, border_rgb=col,
            title=title, body_lines=[f"•  {x}" for x in lines],
            title_rgb=col, title_size=16, body_size=13.5
        )

    add_takeaway_strip(s, [
        "Core idea: reuse canonical SeedTopic unchanged — only the input document changes from a single cell to a directed spatial cell pair [L_i ; R_j].",
    ], top=6.32)


# ---------------------------------------------------------------------------
# Slide 3: Method Architecture Diagram (Native Vector Shapes)
# ---------------------------------------------------------------------------
def slide_03_architecture(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Framework", "End-to-end pipeline: Spatial Graph → SeedTopic → Differential CCC & Harmonics", 3)

    # Row of 3 main blocks + split into 2 outputs
    add_rounded_box(
        s, Inches(0.55), Inches(1.75), Inches(2.55), Inches(3.25),
        fill_rgb=BG_LIGHT, border_rgb=NAVY,
        title="1. Directed Spatial Pairs",
        body_lines=[
            "Build k = 6 spatial kNN graph per tissue slice.",
            "",
            "For each edge (i → j), construct a raw-count document:",
            "  x_ij = [ L_i ; R_j ]",
            "",
            "Sender ligands + receiver receptors.",
        ],
        title_rgb=NAVY, title_size=14.5, body_size=12
    )
    add_arrow(s, Inches(3.20), Inches(3.15), Inches(0.45), Inches(0.45), NAVY)

    add_rounded_box(
        s, Inches(3.75), Inches(1.75), Inches(3.25), Inches(3.25),
        fill_rgb=BG_NAVY_TINT, border_rgb=NAVY,
        title="2. Canonical SeedTopic",
        body_lines=[
            "Unchanged Negative Binomial topic model.",
            "",
            "Pathway priors from CellChatDB (L_p for sender, R_p for receiver) + 2 background topics.",
            "",
            "Outputs per-edge topic probabilities:",
            "  θ_ij ∈ Δ^(P+1)",
        ],
        title_rgb=NAVY, title_size=14.5, body_size=12
    )
    add_arrow(s, Inches(7.10), Inches(2.45), Inches(0.45), Inches(0.45), TEAL)
    add_arrow(s, Inches(7.10), Inches(3.85), Inches(0.45), Inches(0.45), AMBER)

    # Output A: Differential CCC
    add_rounded_box(
        s, Inches(7.65), Inches(1.50), Inches(5.10), Inches(1.75),
        fill_rgb=BG_TEAL_TINT, border_rgb=TEAL,
        title="3A. Differential Signaling (seedtopic_mclr)",
        body_lines=[
            "•  Median-centered log-ratio (mCLR) on patient-level θ.",
            "•  Empirical Bayes moderated t-test across patients.",
            "•  Strict BH q < 0.05 + Leave-One-Patient-Out (LOPO).",
        ],
        title_rgb=TEAL, title_size=14.5, body_size=12
    )

    # Output B: Harmonics Niches
    add_rounded_box(
        s, Inches(7.65), Inches(3.50), Inches(5.10), Inches(1.75),
        fill_rgb=BG_AMBER_TINT, border_rgb=AMBER,
        title="3B. Condition-Specific Niches (Harmonics)",
        body_lines=[
            "•  Pool incident edges → per-cell signaling profile (send + recv).",
            "•  Power-sharpen (p = 3) & run Harmonics (control vs case).",
            "•  Validate niches with strictly non-LR NicheNet v2 targets.",
        ],
        title_rgb=AMBER, title_size=14.5, body_size=12
    )

    add_takeaway_strip(s, [
        "One universal differential estimator (seedtopic_mclr) across all cohorts — no per-dataset tuning or switching.",
        "Independent validation: NicheNet v2 downstream target genes strictly exclude all ligand and receptor genes used by SeedTopic.",
    ], top=5.65)


# ---------------------------------------------------------------------------
# Slide 4: Why SeedTopic + mCLR Works (Visual Schematic)
# ---------------------------------------------------------------------------
def slide_04_modeling(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Statistical Design", "Two properties make cell-pair topic modeling robust across patients", 4)

    add_rounded_box(
        s, Inches(0.6), Inches(1.55), Inches(5.85), Inches(3.85),
        fill_rgb=BG_NAVY_TINT, border_rgb=NAVY,
        title="A. Pathway-level denoising via NB topic inference",
        body_lines=[
            "Raw L×R tests each ligand–receptor pair independently on sparse counts.",
            "",
            "SeedTopic models the full [L_i ; R_j] count vector jointly with Negative Binomial likelihood and pathway seed priors:",
            "•  Shares strength across correlated L/R genes within a pathway",
            "•  Absorbs non-specific ambient signal into background topics",
            "•  Preserves spatial continuity (2.1–2.9× higher Moran's I)",
        ],
        title_rgb=NAVY, title_size=15.5, body_size=13
    )

    add_rounded_box(
        s, Inches(6.88), Inches(1.55), Inches(5.85), Inches(3.85),
        fill_rgb=BG_TEAL_TINT, border_rgb=TEAL,
        title="B. Compositional invariance via median-CLR (mCLR)",
        body_lines=[
            "Topic probabilities θ sum to 1, and total L+R counts vary across patients and platforms.",
            "",
            "For each patient/cell-type pair, we center log(θ_p) by the median across pathways:",
            "   mCLR(p) = log(θ_p + ε) − median_q log(θ_q + ε)",
            "•  Removes both simplex closure bias and sequencing-depth shift",
            "•  Identifies true pathway enrichment consistently across all 3 cohorts",
        ],
        title_rgb=TEAL, title_size=15.5, body_size=13
    )

    add_takeaway_strip(s, [
        "Patient-level inference: all p-values, BH q-values, and LOPO checks treat patients (not cells) as the unit of replication.",
    ], top=5.75)


# ---------------------------------------------------------------------------
# Slide 5: Cohorts & Benchmarks Table
# ---------------------------------------------------------------------------
def slide_05_cohorts(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Validation Suite", "Evaluated across 4 real-tissue cohorts (1.78M cells, 49 patients, 3 platforms)", 5)

    rows, cols = 5, 5
    tbl_shape = s.shapes.add_table(rows, cols, Inches(0.6), Inches(1.50), Inches(12.13), Inches(3.85))
    tbl = tbl_shape.table

    col_widths = [Inches(2.05), Inches(2.25), Inches(2.15), Inches(2.68), Inches(3.00)]
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = w

    headers = ["Cohort", "Platform & Panel", "Scale", "Design", "Primary Validation"]
    data = [
        ["Paired CRC\n(crc_wtx)", "CosMx WTX\n(Whole Transcriptome)", "554,633 cells\n3.33M edges",
         "7 patients (6 paired)\nCRC / TVA vs REF", "Patient-paired LOPO + independent\nNicheNet v2 downstream targets"],
        ["Pulmonary Fibrosis\n(xenium_pf)", "10x Xenium\n(Targeted panel)", "1,109,944 cells\n6.67M edges",
         "35 patients (unpaired)\n26 Disease vs 9 Control", "Cross-patient LOPO + Harmonics\n26/26 patient CSN replication"],
        ["HCC Anti-PD-1\n(hcc_pd1)", "Visium / WTX\n(Whole Transcriptome)", "16,128 spots\n96.8k edges",
         "7 patients (unpaired)\n4 Responder vs 3 NR", "Responder pathway enrichment +\n4/4 Responder CSN discovery"],
        ["CRC Super-Res\n(finest_P2CRC)", "Visium HD\n(16 µm, FineST 8 µm, GT)", "100,000 spots\n600k edges",
         "Paired resolution benchmark\n(13 shared pathways)", "Recovery of measured 8 µm GT\n(pair matrix, spatial map, Moran's I)"],
    ]

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(data, start=1):
        bg = WHITE if r_idx % 2 == 1 else BG_LIGHT
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT
            p.font.size = Pt(11.8)
            p.font.bold = (c_idx == 0)
            p.font.color.rgb = NAVY if c_idx == 0 else INK

    add_takeaway_strip(s, [
        "All 4 cohorts use identical canonical SeedTopic hyperparameters (NB likelihood, 64 hidden dims, 800 epochs, k = 6 spatial graph).",
        "No dataset-specific tuning: same seedtopic_mclr estimator for differential CCC and same Harmonics sharp-p3 pipeline for niche discovery.",
    ], top=5.68)


# ---------------------------------------------------------------------------
# Slide 6: Paired CRC — Differential Sender -> Receiver CCC
# ---------------------------------------------------------------------------
def slide_06_crc_pairs(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Paired CRC (n = 6 patients, WTX)", "SeedTopic recovers 53× more patient-replicated cell-pair interactions than raw L×R", 6)

    s.shapes.add_picture(str(FIGS / "pi_fig1_crc_pairs.png"), Inches(0.65), Inches(1.22), width=Inches(12.0))

    add_takeaway_strip(s, [
        "CRC vs REF: 53/53 (100%) LOPO-validated sender→receiver calls (34 up, 19 down) vs only 1 for raw L×R.",
        "TVA vs REF (precancerous adenoma): 30/30 (100%) LOPO-validated calls vs 0 for raw L×R.",
        "Top biology: proliferating tumor MIF/MK/PTN signaling + CAF→plasma/fibroblast COLLAGEN & ADGRG remodeling (6/6 patients consistent).",
    ], top=5.78)


# ---------------------------------------------------------------------------
# Slide 7: Paired CRC — Harmonics Niches + NicheNet Validation
# ---------------------------------------------------------------------------
def slide_07_crc_harmonics(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Paired CRC · Communication Niches", "All 5 SeedTopic + Harmonics niches are independently validated by NicheNet targets", 7)

    s.shapes.add_picture(str(FIGS / "pi_fig2_crc_harmonics.png"), Inches(0.65), Inches(1.22), width=Inches(12.0))

    add_takeaway_strip(s, [
        "SeedTopic + Harmonics identifies 5 patient-replicated CRC niches (R0–R4, 4–6/6 patients): MIF tumor, MIF-high core, CEACAM epithelial, FN1 interface, COLLAGEN CAF stroma.",
        "5/5 (100%) niches pass independent NicheNet v2 downstream target enrichment at p < 0.005 (strictly non-LR target genes).",
        "Outperforms cell-type-only clustering (2/6 at p < 0.01; misses the FN1 interface and fails on CEACAM/COLLAGEN) and raw L×R (1/2, 0/8).",
    ], top=5.78)


# ---------------------------------------------------------------------------
# Slide 8: Paired CRC — Spatial Tissue Organization
# ---------------------------------------------------------------------------
def slide_08_crc_spatial(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Paired CRC · Spatial Architecture", "Communication niches resolve coherent tumor core, FN1 interface, and CAF stroma", 8)

    s.shapes.add_picture(str(FIGS / "pi_fig3_crc_spatial.png"), Inches(0.80), Inches(1.20), width=Inches(11.7))

    add_takeaway_strip(s, [
        "Paired normal mucosa (REF) maps cleanly to shared baseline niches (B0/B1) with minimal false CRC niche calls.",
        "Tumor tissue (CRC) self-organizes into spatially contiguous MIF tumor core (R1), CEACAM epithelium (R2), COLLAGEN CAF stroma (R4), and an FN1 interface (R3) at the tumor–stroma border.",
    ], top=5.82)


# ---------------------------------------------------------------------------
# Slide 9: Cross-Cohort Generalization (Xenium PF + HCC PD-1)
# ---------------------------------------------------------------------------
def slide_09_multicohort(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Cross-Cohort Generalization", "Same pipeline generalizes to Xenium pulmonary fibrosis (1.11M cells) and HCC anti-PD-1", 9)

    s.shapes.add_picture(str(FIGS / "pi_fig4_multicohort.png"), Inches(0.65), Inches(1.22), width=Inches(12.0))

    add_takeaway_strip(s, [
        "Xenium Pulmonary Fibrosis (35 pts): COLLAGEN, MHC-II, CCL, CXCL are LOPO-validated UP; 600 LOPO-validated cell-type pairs; Harmonics recovers a 26/26 patient-replicated fibrotic COLLAGEN niche.",
        "HCC Anti-PD-1 (4 R vs 3 NR): MHC-I, MHC-II, and COLLAGEN are the top upregulated pathways in Responders; Harmonics discovers a 4/4 Responder-replicated MHC-I/MK/APP niche (cell-type-only finds 0).",
    ], top=5.82)


# ---------------------------------------------------------------------------
# Slide 10: FineST Visium HD Super-Resolution Benchmark
# ---------------------------------------------------------------------------
def slide_10_finest(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Visium HD Super-Resolution (FineST)", "SeedTopic leverages FineST 8 µm imputation (r = 0.919) while raw L×R degrades", 10)

    s.shapes.add_picture(str(FIGS / "pi_fig5_finest.png"), Inches(0.65), Inches(1.22), width=Inches(12.0))

    add_takeaway_strip(s, [
        "Sender → Receiver recovery vs measured 8 µm GT (1,898 entries): FineST boosts SeedTopic from r = 0.687 → 0.919, whereas raw L×R drops from 0.827 → 0.769.",
        "Spot-level spatial maps (100k spots): SeedTopic preserves r = 0.444 across 13 pathways (COLLAGEN r = 0.815), while raw L×R collapses to r = 0.020.",
        "Spatial coherence (Moran's I): SeedTopic is 2.1–2.9× more spatially coherent than raw L×R across all 3 resolutions.",
    ], top=5.78)


# ---------------------------------------------------------------------------
# Slide 11: Publishability & Next Steps for PI
# ---------------------------------------------------------------------------
def slide_11_summary(prs: Presentation) -> None:
    s = add_blank_slide(prs)
    add_header(s, "Publishability & Next Steps", "Submission readiness: strong for main SeedTopic paper; targeted checks for reviewers", 11)

    # Left column: Ready for Publication
    add_rounded_box(
        s, Inches(0.6), Inches(1.38), Inches(5.95), Inches(4.55),
        fill_rgb=BG_NAVY_TINT, border_rgb=NAVY,
        title="Publication-Grade Strengths (Ready Now)",
        body_lines=[
            "•  Zero core model changes: canonical SeedTopic on [L_i ; R_j] pairs + one universal estimator (seedtopic_mclr).",
            "",
            "•  Patient-level statistics (no pseudoreplication): 53/53 (CRC) & 30/30 (TVA) LOPO pairs vs 1 & 0 for raw L×R.",
            "",
            "•  Independent validation: 5/5 CRC Harmonics niches pass non-LR NicheNet v2 targets (p < 0.005) vs 2/6 cell-type only.",
            "",
            "•  Scale & super-res synergy: 1.78M cells, 49 patients, 3 platforms; FineST boosts SeedTopic to r = 0.919 (raw L×R drops).",
        ],
        title_rgb=NAVY, title_size=14.5, body_size=12.2
    )

    # Right column: Reviewer Pushback & Actionable Closures
    add_rounded_box(
        s, Inches(6.78), Inches(1.38), Inches(5.95), Inches(4.55),
        fill_rgb=BG_TEAL_TINT, border_rgb=TEAL,
        title="Reviewer-Readiness Checks & Decisions",
        body_lines=[
            "•  Null-permutation FDR calibration (low effort): permute patient labels on cached tables to verify ~0 false calls.",
            "",
            "•  External CCC baselines (high priority): compare against 1–2 standard tools (COMMOT / CellChat v2) on CRC & FineST.",
            "",
            "•  Transparent caveats: note small-panel median shift on Xenium (P = 8) and small-n power on HCC (4 R vs 3 NR; raw L×R has 0 NicheNet support).",
            "",
            "•  Positioning decision: ship as final application section of main SeedTopic paper (ready now) vs expand for standalone CCC paper.",
        ],
        title_rgb=TEAL, title_size=14.5, body_size=12.2
    )

    add_takeaway_strip(s, [
        "Recommendation: include as the flagship CCC application section in the main SeedTopic manuscript after running the fast null-permutation check and 1–2 external baselines.",
    ], top=6.12)


def main() -> None:
    prs = new_prs()
    slide_01_title(prs)
    slide_02_motivation(prs)
    slide_03_architecture(prs)
    slide_04_modeling(prs)
    slide_05_cohorts(prs)
    slide_06_crc_pairs(prs)
    slide_07_crc_harmonics(prs)
    slide_08_crc_spatial(prs)
    slide_09_multicohort(prs)
    slide_10_finest(prs)
    slide_11_summary(prs)
    prs.save(str(OUT_PPTX))
    print(f"Saved PI PowerPoint deck ({len(prs.slides)} slides) -> {OUT_PPTX}")


if __name__ == "__main__":
    main()
