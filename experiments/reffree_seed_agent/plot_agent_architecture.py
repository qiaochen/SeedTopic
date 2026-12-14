#!/usr/bin/env python
"""Generate publication-quality architecture diagram for Autonomous Seed Agent v4.1.

Outputs:
  - experiments/reffree_seed_agent/fig_agent_v41_architecture.pdf  (vector, LaTeX-ready)
  - experiments/reffree_seed_agent/fig_agent_v41_architecture.png  (300 DPI preview)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

OUT_DIR = Path(__file__).resolve().parent


def draw_box(
    ax, x: float, y: float, w: float, h: float,
    title: str, body: str = "",
    fc: str = "#FFFFFF", ec: str = "#1E3A5F", lw: float = 1.4,
    title_color: str = "#0F172A", body_color: str = "#334155",
    title_size: float = 9.0, body_size: float = 7.7,
    badge: str | None = None, badge_fc: str = "#0F766E",
    rounding: float = 0.012,
) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)

    if badge:
        bw = 0.036
        bh = 0.028
        bpatch = FancyBboxPatch(
            (x + 0.006, y + h - bh - 0.006), bw, bh,
            boxstyle="round,pad=0.002,rounding_size=0.006",
            facecolor=badge_fc, edgecolor="none", zorder=4,
        )
        ax.add_patch(bpatch)
        ax.text(
            x + 0.006 + bw / 2, y + h - bh / 2 - 0.006, badge,
            ha="center", va="center", fontsize=7.5, fontweight="bold",
            color="white", zorder=5, family="DejaVu Sans",
        )
        tx = x + 0.006 + bw + 0.009
        ax.text(
            tx, y + h - 0.020, title,
            ha="left", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=5, family="DejaVu Sans",
        )
    else:
        ty = y + h - 0.020 if body else y + h / 2
        ax.text(
            x + w / 2, ty, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=5, family="DejaVu Sans",
        )

    if body:
        ax.text(
            x + 0.012, y + h - 0.041, body,
            ha="left", va="top", fontsize=body_size, color=body_color,
            linespacing=1.32, zorder=5, family="DejaVu Sans",
        )


def draw_arrow(
    ax, x1: float, y1: float, x2: float, y2: float,
    color: str = "#475569", lw: float = 1.5, ls: str = "-",
    rad: float = 0.0, label: str = "", lx: float = 0.0, ly: float = 0.0,
    label_color: str = "#334155",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=4,
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            lx, ly, label, ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=label_color,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=color, lw=0.8),
            zorder=6, family="DejaVu Sans",
        )


def build_diagram() -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(14.5, 8.6), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Palette (academic, colorblind-safe)
    NAVY = "#1B365D"
    TEAL = "#0F766E"
    BLUE = "#1D4ED8"
    AMBER = "#B45309"
    PURPLE = "#6D28D9"
    SLATE = "#475569"
    RED = "#B91C1C"

    # Title banner
    ax.text(
        0.50, 0.978,
        "Autonomous Reference-Free Seed-Derivation Agent (v4.1) for Spatial Topic Modeling",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY, family="DejaVu Sans",
    )
    ax.text(
        0.50, 0.953,
        "Zero scRNA-seq Reference  •  Zero Ground-Truth Labels  •  Strict Vocabulary Grounding ($S_k \\subset \\mathcal{V}$)  •  Guaranteed Anti-Collapse Across All $K$ Types",
        ha="center", va="center", fontsize=8.8, color=SLATE, family="DejaVu Sans",
    )

    # =========================================================================
    # ROW 1: QUERIED SOURCES & INPUTS (y = 0.835 .. 0.925)
    # =========================================================================
    draw_box(
        ax, 0.025, 0.835, 0.29, 0.090,
        title="Input 1: Raw Spatial Transcriptomics",
        body="• Count matrix $X \\in \\mathbb{N}^{N \\times G}$ (raw UMI counts)\n• Observed gene vocabulary $\\mathcal{V}$ ($|\\mathcal{V}| = G$)\n• Normalized $\\log(1 + \\mathrm{CP10k})$ working view",
        fc="#F0F9FF", ec=BLUE, lw=1.5, title_color=NAVY,
    )
    draw_box(
        ax, 0.355, 0.835, 0.29, 0.090,
        title="Input 2: Task Ontology & Context",
        body="• Target cell-type names $\\mathcal{T} = \\{t_1, \\dots, t_K\\}$\n• High-level tissue/organ description\n• No scRNA-seq reference or ground truth",
        fc="#F8FAFC", ec=NAVY, lw=1.5, title_color=NAVY,
    )
    draw_box(
        ax, 0.685, 0.835, 0.29, 0.090,
        title="Queried Source: LLM Biological Prior",
        body="• GPT-4o Responses API ($T = 0.0$, strict JSON)\n• Queries: cluster annotation, split re-audit,\n  lineage anchors, fallback markers, Critic QC",
        fc="#F5F3FF", ec=PURPLE, lw=1.5, title_color="#4C1D95",
    )

    # Router diamond (center y = 0.775)
    cx, cy, dx, dy = 0.50, 0.775, 0.105, 0.036
    diamond = Polygon(
        [(cx, cy + dy), (cx + dx, cy), (cx, cy - dy), (cx - dx, cy)],
        closed=True, facecolor="#FEF3C7", edgecolor=AMBER, linewidth=1.6, zorder=4,
    )
    ax.add_patch(diamond)
    ax.text(
        cx, cy, "Auto Regime Router\nPanel size $G = |\\mathcal{V}|$?",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#78350F", zorder=5,
    )

    # Arrows from Inputs -> Router
    draw_arrow(ax, 0.170, 0.835, 0.430, 0.790, color=BLUE, lw=1.3)
    draw_arrow(ax, 0.500, 0.835, 0.500, 0.812, color=NAVY, lw=1.3)
    draw_arrow(ax, 0.830, 0.835, 0.570, 0.790, color=PURPLE, lw=1.3, ls="--")

    # =========================================================================
    # LEFT CONTAINER: REGIME A (Targeted Panels, G <= 600)
    # =========================================================================
    regA = FancyBboxPatch(
        (0.020, 0.155), 0.465, 0.575,
        boxstyle="round,pad=0.005,rounding_size=0.015",
        facecolor="#F8FAFC", edgecolor=BLUE, linewidth=1.5, linestyle="-", zorder=1,
    )
    ax.add_patch(regA)
    ax.text(
        0.252, 0.713,
        "Regime A: Targeted Single-Cell Panels ($G \\leq 600$, e.g., Xenium / CosMx)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLUE, zorder=3,
    )

    # A1
    draw_box(
        ax, 0.038, 0.600, 0.430, 0.092,
        title="Auto-Tuned Leiden Over-Clustering & DE",
        body="• Sweep Leiden resolution (igraph) until $C \\geq 1.8K$ valid clusters\n• One-vs-rest Wilcoxon DE $\\rightarrow$ top-15 positive markers per cluster\n• Filter housekeeping, ribosomal (RP[LS]), and mitochondrial (MT-) genes",
        fc="#FFFFFF", ec=BLUE, lw=1.2, badge="A1", badge_fc=BLUE,
    )
    # A2
    draw_box(
        ax, 0.038, 0.455, 0.430, 0.118,
        title="Two-Pass LLM Cluster-to-Type Map & Merge",
        body="• Pass 1 (Map & Merge): LLM maps each cluster $c$ to $t_k \\in \\mathcal{T}$ using\n  cluster DE markers; merges multiple sub-clusters into shared lineage $t_k$.\n• Pass 2 (Split Re-Audit): If any $t_k$ has 0 clusters, LLM audits over-merged\n  multi-cluster types to peel off rare/sibling subtypes (retains $\\geq 1$ cluster/type).",
        fc="#F5F3FF", ec=PURPLE, lw=1.3, badge="A2", badge_fc=PURPLE,
    )
    # A3 Left: Mapped types
    draw_box(
        ax, 0.038, 0.175, 0.200, 0.232,
        title="Mapped Types ($\\geq 1$ cl.)",
        body="• Pool all merged clusters\n  assigned to each $t_k$\n• Grouped 1-vs-rest\n  Wilcoxon DE across\n  mapped cell types\n• Select top-20 positively\n  enriched markers\n  ($\\log\\mathrm{FC} > 0.1$)\n• Mirrors scRNA-seq DE",
        fc="#ECFDF5", ec=TEAL, lw=1.3, badge="A3a", badge_fc=TEAL, title_size=8.4, body_size=7.7,
    )
    # A3 Right: Unmapped / Rare / Hybrid types
    draw_box(
        ax, 0.258, 0.175, 0.210, 0.232,
        title="Unmapped / Rare / Hybrid",
        body="• Query LLM for 8–12\n  verbatim panel anchors\n  $A_k \\subset \\mathcal{V}$\n• Hybrid types (e.g. A&B):\n  50/50 parent-lineage\n  anchor assembly\n• Z-score anchor expression\n  $\\rightarrow$ top-1% purified cells\n• Rank by $\\Delta\\mu/\\sigma +$ anchor\n  bonus $\\rightarrow$ top-20 seeds",
        fc="#FFFBEB", ec=AMBER, lw=1.3, badge="A3b", badge_fc=AMBER, title_size=8.4, body_size=7.7,
    )

    # Arrows inside Regime A
    draw_arrow(ax, 0.395, 0.775, 0.252, 0.733, color=BLUE, lw=1.6, label="$G \\leq 600$", lx=0.310, ly=0.768, label_color=BLUE)
    draw_arrow(ax, 0.253, 0.600, 0.253, 0.576, color=SLATE, lw=1.4)
    draw_arrow(ax, 0.170, 0.455, 0.138, 0.411, color=TEAL, lw=1.4, label="Mapped", lx=0.118, ly=0.433, label_color=TEAL)
    draw_arrow(ax, 0.335, 0.455, 0.363, 0.411, color=AMBER, lw=1.4, label="0 clusters", lx=0.395, ly=0.433, label_color=AMBER)

    # =========================================================================
    # RIGHT CONTAINER: REGIME B (Whole-Transcriptome, G > 600)
    # =========================================================================
    regB = FancyBboxPatch(
        (0.515, 0.155), 0.465, 0.575,
        boxstyle="round,pad=0.005,rounding_size=0.015",
        facecolor="#F8FAFC", edgecolor=TEAL, linewidth=1.5, linestyle="-", zorder=1,
    )
    ax.add_patch(regB)
    ax.text(
        0.747, 0.713,
        "Regime B: Whole-Transcriptome Spatial Data ($G > 600$, e.g., Visium / Visium HD)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=TEAL, zorder=3,
    )

    # B1
    draw_box(
        ax, 0.533, 0.605, 0.430, 0.087,
        title="Multi-Resolution Leiden Context Exploration",
        body="• Run Leiden at coarse ($r=0.6$) and fine ($r=1.5$) resolutions\n• Extract top-12 Wilcoxon DE genes per cluster to summarize tissue programs\n• Grounds LLM in the dataset's actual expressed transcriptional landscape",
        fc="#FFFFFF", ec=TEAL, lw=1.2, badge="B1", badge_fc=TEAL,
    )
    # B2
    draw_box(
        ax, 0.533, 0.483, 0.430, 0.095,
        title="Organ-Agnostic LLM Canonical Anchor Proposal",
        body="• LLM proposes 5–10 verbatim canonical lineage anchors $A_k \\subset \\mathcal{V}$\n  and explicit exclusion genes per cell type $t_k \\in \\mathcal{T}$\n• Strict grounding check: drops any hallucinated gene not in $\\mathcal{V}$",
        fc="#F5F3FF", ec=PURPLE, lw=1.3, badge="B2", badge_fc=PURPLE,
    )
    # B3
    draw_box(
        ax, 0.533, 0.340, 0.430, 0.115,
        title="Margin-Purified Spot Expansion & De-Contamination",
        body="• Score spots by z-normalized anchor expression $z_{i,k}$; isolate purified spot\n  set $P_k$ where $z_{i,k} - \\max_{j \\neq k} z_{i,j}$ is highest (extracts rare niches in mixed spots)\n• Cross-lineage de-contamination: require strict expression margin $\\Delta\\mu_{g,k}$\n  over all competing lineages to eliminate bystander tumor/stromal bleed",
        fc="#ECFDF5", ec=TEAL, lw=1.3, badge="B3", badge_fc=TEAL,
    )
    # B4
    draw_box(
        ax, 0.533, 0.175, 0.430, 0.135,
        title="Unsupervised $K \\times K$ Diagnostic Audit & LLM Critic QC",
        body="• Build $K \\times K$ mean-expression matrix $M_{k,j}$ (seed set $S_k$ on purified spots $P_j$)\n• Flag off-diagonal bleed ($M_{k,j} \\geq M_{k,k}$) or weak diagonal margin\n• LLM Critic performs surgical gene swaps strictly from vetted high-margin\n  candidate tables $\\mathcal{C}_k$ (never introduces ungrounded genes)",
        fc="#F5F3FF", ec=PURPLE, lw=1.3, badge="B4", badge_fc=PURPLE,
    )

    # Arrows inside Regime B
    draw_arrow(ax, 0.605, 0.775, 0.747, 0.733, color=TEAL, lw=1.6, label="$G > 600$", lx=0.690, ly=0.768, label_color=TEAL)
    draw_arrow(ax, 0.748, 0.605, 0.748, 0.581, color=SLATE, lw=1.4)
    draw_arrow(ax, 0.748, 0.483, 0.748, 0.458, color=SLATE, lw=1.4)
    draw_arrow(ax, 0.748, 0.340, 0.748, 0.313, color=SLATE, lw=1.4)

    # =========================================================================
    # BOTTOM CONVERGENCE: VALIDATION GATE -> SEEDTOPIC (y = 0.032 .. 0.125)
    # =========================================================================
    draw_box(
        ax, 0.025, 0.032, 0.460, 0.093,
        title="Deterministic Validation & Anti-Collapse Gate",
        body="• Asserts all $K$ target types present (0 collapse), $|S_k| = 20$ genes/type\n• Asserts 100% gene membership $S_k \\subset \\mathcal{V}$ and unique topic_index $0 \\dots K-1$\n• Exports canonical seed dictionary (JSON) + full provenance audit trace",
        fc="#FEF2F2", ec=RED, lw=1.4, title_color="#991B1B",
    )
    draw_box(
        ax, 0.525, 0.032, 0.450, 0.093,
        title="Downstream: Canonical SeedTopic (Ref-Free Mode)",
        body="• Unmodified Negative Binomial SVI (log1p_mean prior, idf_lev_seed_spec)\n• Direct named cell-type proportions $\\hat{P} \\in \\Delta^{K-1}$ (no Hungarian matching)\n• Beats legacy Leiden-ChatGPT on 4/4 benchmarks (+0.013 to +0.070 F1)",
        fc="#EFF6FF", ec=NAVY, lw=1.6, title_color=NAVY,
    )

    # Convergence arrows
    draw_arrow(ax, 0.138, 0.175, 0.195, 0.128, color=TEAL, lw=1.4)
    draw_arrow(ax, 0.363, 0.175, 0.315, 0.128, color=AMBER, lw=1.4)
    draw_arrow(ax, 0.748, 0.175, 0.435, 0.128, color=PURPLE, lw=1.4, rad=-0.05)
    draw_arrow(ax, 0.485, 0.078, 0.523, 0.078, color=NAVY, lw=1.8)

    # Subtle legend footer distinguishing LLM-queried vs deterministic statistical steps
    legend_items = [
        ("#F5F3FF", PURPLE, "LLM-queried reasoning (GPT-4o, JSON)"),
        ("#ECFDF5", TEAL, "Deterministic statistical / DE grounding"),
        ("#FFFBEB", AMBER, "Unmapped / rare / hybrid recovery"),
        ("#FEF2F2", RED, "Hard anti-collapse & vocabulary gate"),
    ]
    lx0 = 0.065
    for idx, (lfc, lec, ltxt) in enumerate(legend_items):
        bx = lx0 + idx * 0.228
        rect = FancyBboxPatch(
            (bx, 0.004), 0.016, 0.013,
            boxstyle="round,pad=0.001,rounding_size=0.003",
            facecolor=lfc, edgecolor=lec, linewidth=1.2, zorder=4,
        )
        ax.add_patch(rect)
        ax.text(
            bx + 0.022, 0.0105, ltxt, ha="left", va="center",
            fontsize=7.4, color=SLATE, family="DejaVu Sans", zorder=5,
        )

    # Legend strip (tiny, bottom-right above border or clean inline caption)
    plt.tight_layout(pad=0.2)
    out_png = OUT_DIR / "fig_agent_v41_architecture.png"
    out_pdf = OUT_DIR / "fig_agent_v41_architecture.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved:\n  - {out_png}\n  - {out_pdf}")
    return out_png, out_pdf


if __name__ == "__main__":
    build_diagram()
