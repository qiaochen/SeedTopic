#!/usr/bin/env python
"""Generate a clean, visual-first, icon-driven NLP paper figure for Seed Agent v4.1.

Zero walls of text: every stage is communicated through custom vector mini-graphics
(spatial tissue grid, Leiden UMAP clusters, LLM node, cluster map/merge graph,
hybrid/unmapped anchor recovery, margin-purified spots, KxK heatmap Critic QC,
and SeedTopic spatial output).

Outputs:
  - experiments/reffree_seed_agent/fig_agent_v41_architecture.pdf  (vector, LaTeX-ready)
  - experiments/reffree_seed_agent/fig_agent_v41_architecture.png  (300 DPI)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

OUT_DIR = Path(__file__).resolve().parent
FIG_W, FIG_H = 13.6, 7.6
ASPECT = FIG_H / FIG_W  # multiply x-radii by ASPECT so circles/squares are geometrically exact


def true_circle(cx, cy, r, **kw):
    return Ellipse((cx, cy), width=2 * r * ASPECT, height=2 * r, **kw)


# ---------------------------------------------------------------------------
# Palette (Academic, colorblind-safe, clean white cards)
# ---------------------------------------------------------------------------
NAVY = "#1B365D"
BLUE = "#2563EB"
TEAL = "#0D9488"
PURPLE = "#7C3AED"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#475569"
LIGHT_BORDER = "#CBD5E1"


def card(ax, x, y, w, h, title="", subtitle="", fc="#FFFFFF", ec=LIGHT_BORDER,
         lw=1.4, title_color=NAVY, title_y_off=0.022, r=0.014, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.003,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)
    if title:
        ax.text(
            x + w / 2, y + h - title_y_off, title,
            ha="center", va="center", fontsize=8.8, fontweight="bold",
            color=title_color, zorder=z + 2, family="DejaVu Sans",
        )
    if subtitle:
        ax.text(
            x + w / 2, y + 0.014, subtitle,
            ha="center", va="center", fontsize=7.2, color=SLATE,
            zorder=z + 2, family="DejaVu Sans",
        )


def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.6, ls="-", rad=0.0,
          label="", lx=0.0, ly=0.0, lcolor=None, z=5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            lx, ly, label, ha="center", va="center", fontsize=7.4,
            fontweight="bold", color=lcolor or color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=color, lw=0.9),
            zorder=z + 2, family="DejaVu Sans",
        )


# ---------------------------------------------------------------------------
# Custom Vector Mini-Graphics (Logos / Icons)
# ---------------------------------------------------------------------------

def draw_tissue_hex(ax, cx, cy, r_hex=0.011, colored=False, z=4):
    """Mini hexagonal spatial transcriptomics tissue grid (true regular hexagons)."""
    rng = np.random.default_rng(42)
    cols = ["#E11D48", "#2563EB", "#0D9488", "#D97706", "#7C3AED"]
    dx = r_hex * 1.85 * ASPECT
    dy = r_hex * 1.62
    for row in range(-2, 3):
        for col in range(-2, 3):
            if abs(row) + abs(col) > 3:
                continue
            hx = cx + col * dx + (0.5 * dx if row % 2 else 0.0)
            hy = cy + row * dy
            if colored:
                if row >= 1:
                    c = cols[0]
                elif col <= -1:
                    c = cols[1]
                elif col >= 1 and row <= 0:
                    c = cols[2]
                else:
                    c = cols[3]
            else:
                gray = rng.uniform(0.68, 0.90)
                c = (gray * 0.85, gray * 0.93, 1.0)
            angles = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
            pts = np.column_stack([
                hx + r_hex * ASPECT * np.cos(angles),
                hy + r_hex * np.sin(angles),
            ])
            ax.add_patch(Polygon(pts, closed=True, facecolor=c, edgecolor="white", lw=0.6, zorder=z))


def draw_llm_logo(ax, cx, cy, r=0.030, color=PURPLE, z=4):
    """Clean 4-point sparkle + circular neural ring LLM icon."""
    ax.add_patch(true_circle(cx, cy, r, facecolor="#F5F3FF", edgecolor=color, lw=1.7, zorder=z))
    s1 = r * 0.66
    s2 = r * 0.20
    pts = [
        (cx, cy + s1), (cx + s2 * ASPECT, cy + s2),
        (cx + s1 * ASPECT, cy), (cx + s2 * ASPECT, cy - s2),
        (cx, cy - s1), (cx - s2 * ASPECT, cy - s2),
        (cx - s1 * ASPECT, cy), (cx - s2 * ASPECT, cy + s2),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=z + 1))
    ax.add_patch(true_circle(cx + r * 0.54 * ASPECT, cy + r * 0.54, r * 0.14, facecolor=color, edgecolor="none", zorder=z + 1))


def draw_ontology_tags(ax, cx, cy, z=4):
    """Mini colored cell-type ontology pills (T, B, Mac, CAF...)."""
    tags = [("T", "#2563EB"), ("B", "#0D9488"), ("Mac", "#D97706"), ("Tumor", "#E11D48"), ("CAF", "#7C3AED")]
    positions = [
        (cx - 0.044, cy + 0.015), (cx, cy + 0.015), (cx + 0.044, cy + 0.015),
        (cx - 0.025, cy - 0.016), (cx + 0.027, cy - 0.016),
    ]
    for (lbl, col), (px, py) in zip(tags, positions):
        ax.text(
            px, py, lbl, ha="center", va="center", fontsize=6.7, fontweight="bold",
            color="white", zorder=z + 1, family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="none"),
        )


def draw_leiden_clusters(ax, cx, cy, rx=0.055, ry=0.032, n_blobs=6, z=4):
    """Mini UMAP / Leiden cluster scatter graphic."""
    rng = np.random.default_rng(7)
    palette = ["#2563EB", "#0D9488", "#E11D48", "#D97706", "#7C3AED", "#0284C7"]
    centers = [
        (-0.68, 0.35), (-0.15, 0.55), (0.55, 0.42),
        (-0.55, -0.45), (0.10, -0.35), (0.68, -0.42),
    ]
    for i in range(n_blobs):
        bx, by = centers[i % len(centers)]
        px = cx + bx * rx + rng.normal(0, 0.0045, 9)
        py = cy + by * ry + rng.normal(0, 0.0045, 9)
        ax.scatter(px, py, s=11, color=palette[i % len(palette)], alpha=0.88, edgecolors="none", zorder=z)


def draw_map_merge_icon(ax, cx, cy, z=4):
    """Visual bipartite graph: 5 Leiden clusters -> merged into 3 cell types + 1 unmapped (dashed)."""
    lx = cx - 0.068
    rx = cx + 0.048
    cl_y = [cy + 0.028, cy + 0.014, cy, cy - 0.014, cy - 0.028]
    cl_c = ["#2563EB", "#3B82F6", "#0D9488", "#E11D48", "#F43F5E"]
    for y, c in zip(cl_y, cl_c):
        ax.add_patch(true_circle(lx, y, 0.0068, facecolor=c, edgecolor="white", lw=0.7, zorder=z + 1))

    ct_y = [cy + 0.024, cy + 0.007, cy - 0.010, cy - 0.027]
    ct_lbls = ["$t_1$", "$t_2$", "$t_3$", "$t_u$"]
    ct_cols = ["#2563EB", "#0D9488", "#E11D48", "#FEF3C7"]
    ct_ecs = ["#2563EB", "#0D9488", "#E11D48", AMBER]
    for y, lbl, fc, ec in zip(ct_y, ct_lbls, ct_cols, ct_ecs):
        box = FancyBboxPatch(
            (rx - 0.015, y - 0.0065), 0.034, 0.013,
            boxstyle="round,pad=0.001,rounding_size=0.004",
            facecolor=fc, edgecolor=ec, lw=1.1, ls="--" if lbl == "$t_u$" else "-", zorder=z + 1,
        )
        ax.add_patch(box)
        ax.text(
            rx + 0.002, y, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold",
            color=AMBER if lbl == "$t_u$" else "white", zorder=z + 2,
        )

    edges = [(0, 0), (1, 0), (2, 1), (3, 2), (4, 2)]
    for ci, ti in edges:
        ax.plot([lx + 0.005, rx - 0.016], [cl_y[ci], ct_y[ti]], color=SLATE, lw=0.95, alpha=0.8, zorder=z)

    arr = FancyArrowPatch(
        (rx + 0.022, ct_y[2]), (rx + 0.022, ct_y[3]),
        arrowstyle="-|>,head_length=4,head_width=2.6",
        connectionstyle="arc3,rad=-0.6", color=PURPLE, lw=1.2, ls="--", zorder=z + 2,
    )
    ax.add_patch(arr)
    ax.text(rx + 0.040, (ct_y[2] + ct_y[3]) / 2, "Pass 2\nsplit", ha="left", va="center",
            fontsize=6.2, fontweight="bold", color=PURPLE, zorder=z + 2)


def draw_hybrid_anchor_icon(ax, cx, cy, z=4):
    """Visual icon: Parent A + Parent B -> Hybrid/Rare purified cells -> 20 seeds."""
    # Two parent pills
    ax.text(cx - 0.036, cy + 0.018, "A", ha="center", va="center", fontsize=7.0, fontweight="bold",
            color="white", bbox=dict(boxstyle="circle,pad=0.22", facecolor=BLUE, edgecolor="none"), zorder=z + 1)
    ax.text(cx - 0.015, cy + 0.018, "+", ha="center", va="center", fontsize=7.5, fontweight="bold", color=SLATE, zorder=z + 1)
    ax.text(cx + 0.006, cy + 0.018, "B", ha="center", va="center", fontsize=7.0, fontweight="bold",
            color="white", bbox=dict(boxstyle="circle,pad=0.22", facecolor="#E11D48", edgecolor="none"), zorder=z + 1)
    # Mini top-1% purified dots
    rng = np.random.default_rng(11)
    bg_x = cx + rng.uniform(-0.045, 0.045, 22)
    bg_y = cy - 0.014 + rng.uniform(-0.016, 0.016, 22)
    ax.scatter(bg_x, bg_y, s=8, color="#CBD5E1", zorder=z)
    ax.scatter([cx - 0.01, cx + 0.012, cx + 0.025, cx - 0.024],
               [cy - 0.012, cy - 0.018, cy - 0.008, cy - 0.020],
               s=20, color=AMBER, edgecolors="#78350F", linewidths=0.6, zorder=z + 1)
    ax.text(cx + 0.048, cy + 0.018, "Top 1%", ha="center", va="center", fontsize=6.4,
            fontweight="bold", color=AMBER, zorder=z + 1)


def draw_de_bars_icon(ax, cx, cy, color=TEAL, z=4):
    """Mini ranked gene DE barplot icon."""
    widths = [0.056, 0.048, 0.040, 0.033, 0.026]
    ys = np.linspace(cy + 0.022, cy - 0.022, len(widths))
    for w, y in zip(widths, ys):
        ax.add_patch(Rectangle((cx - 0.030, y - 0.0038), w, 0.0076, facecolor=color, edgecolor="none", alpha=0.88, zorder=z))
    ax.plot([cx - 0.030, cx - 0.030], [cy - 0.028, cy + 0.028], color=NAVY, lw=1.0, zorder=z + 1)


def draw_purified_spots_icon(ax, cx, cy, z=4):
    """Mini spatial spots where only high-margin purified spots light up."""
    rng = np.random.default_rng(19)
    xs = cx + rng.uniform(-0.060, 0.060, 34)
    ys = cy + rng.uniform(-0.022, 0.022, 34)
    ax.scatter(xs, ys, s=11, color="#CBD5E1", alpha=0.8, zorder=z)
    # Purified target niche spots
    px = [cx - 0.035, cx - 0.025, cx - 0.030, cx + 0.028, cx + 0.038, cx + 0.033]
    py = [cy + 0.006, cy - 0.004, cy + 0.012, cy - 0.008, cy + 0.005, cy - 0.014]
    ax.scatter(px, py, s=26, color=TEAL, edgecolors=NAVY, linewidths=0.7, zorder=z + 1)
    # Highlight ring (true circles)
    ax.add_patch(true_circle(cx - 0.030, cy + 0.005, 0.020, facecolor="none", edgecolor=TEAL, lw=1.2, ls="--", zorder=z + 1))
    ax.add_patch(true_circle(cx + 0.033, cy - 0.005, 0.020, facecolor="none", edgecolor=TEAL, lw=1.2, ls="--", zorder=z + 1))


def draw_kxk_critic_icon(ax, cx, cy, z=4):
    """Before -> After KxK diagonal dominance matrix icon with LLM Critic (true squares)."""
    ch = 0.0145
    cw = ch * ASPECT
    # Left matrix (bleed)
    lx0 = cx - 0.068
    y0 = cy - 2 * ch
    for r in range(4):
        for c in range(4):
            if r == c:
                fc = "#0D9488"
            elif (r, c) in [(1, 2), (2, 0)]:
                fc = "#FCA5A5"
            else:
                fc = "#E2E8F0"
            ax.add_patch(Rectangle((lx0 + c * cw, y0 + (3 - r) * ch), cw * 0.9, ch * 0.9,
                                   facecolor=fc, edgecolor="white", lw=0.4, zorder=z))
    # Middle LLM Critic sparkle
    draw_llm_logo(ax, cx, cy, r=0.024, color=PURPLE, z=z + 1)
    arrow(ax, lx0 + 4 * cw + 0.004, cy, cx - 0.017, cy, color=PURPLE, lw=1.2, z=z + 1)
    arrow(ax, cx + 0.017, cy, cx + 0.035, cy, color=TEAL, lw=1.2, z=z + 1)
    # Right matrix (clean diagonal)
    rx0 = cx + 0.038
    for r in range(4):
        for c in range(4):
            fc = "#0D9488" if r == c else "#F1F5F9"
            ax.add_patch(Rectangle((rx0 + c * cw, y0 + (3 - r) * ch), cw * 0.9, ch * 0.9,
                                   facecolor=fc, edgecolor="white", lw=0.4, zorder=z))


def draw_check_gate_icon(ax, cx, cy, z=4):
    """Clean green shield checkmark icon (true circle)."""
    ax.add_patch(true_circle(cx, cy, 0.026, facecolor="#DCFCE7", edgecolor="#16A34A", lw=1.7, zorder=z))
    ax.plot([cx - 0.010 * ASPECT, cx - 0.002 * ASPECT, cx + 0.012 * ASPECT],
            [cy, cy - 0.009, cy + 0.010],
            color="#15803D", lw=2.3, solid_capstyle="round", zorder=z + 1)


# ---------------------------------------------------------------------------
# Main Figure Assembly
# ---------------------------------------------------------------------------

def build_diagram() -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(13.6, 7.6), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Minimal clean header
    ax.text(
        0.50, 0.972,
        "Seed Agent v4.1: Autonomous Reference-Free Seed Derivation for Spatial Topic Modeling",
        ha="center", va="center", fontsize=12.8, fontweight="bold", color=NAVY, family="DejaVu Sans",
    )

    # =========================================================================
    # TOP ROW: 3 QUERIED SOURCES (visual icons, minimal labels)
    # =========================================================================
    # Source 1: Spatial Data
    card(ax, 0.04, 0.815, 0.25, 0.125, title="Raw Spatial Counts", subtitle="$X \\in \\mathbb{N}^{N \\times G}$, gene vocab $\\mathcal{V}$",
         fc="#F0F9FF", ec=BLUE, lw=1.5)
    draw_tissue_hex(ax, 0.165, 0.872, r_hex=0.0075, colored=False)

    # Source 2: Cell-Type Ontology
    card(ax, 0.375, 0.815, 0.25, 0.125, title="Target Cell Types & Tissue", subtitle="$\\mathcal{T} = \\{t_1, \\dots, t_K\\}$ (zero scRNA ref)",
         fc="#F8FAFC", ec=NAVY, lw=1.5)
    draw_ontology_tags(ax, 0.500, 0.872)

    # Source 3: LLM Prior
    card(ax, 0.71, 0.815, 0.25, 0.125, title="LLM Biological Prior", subtitle="GPT-4o (JSON, grounded to $\\mathcal{V}$)",
         fc="#F5F3FF", ec=PURPLE, lw=1.5, title_color="#5B21B6")
    draw_llm_logo(ax, 0.835, 0.872, r=0.025, color=PURPLE)

    # Router Diamond
    cx, cy, dx, dy = 0.50, 0.748, 0.095, 0.032
    ax.add_patch(Polygon(
        [(cx, cy + dy), (cx + dx, cy), (cx, cy - dy), (cx - dx, cy)],
        closed=True, facecolor="#FEF3C7", edgecolor=AMBER, lw=1.6, zorder=4,
    ))
    ax.text(cx, cy, "Panel Size $G$?", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#78350F", zorder=5)

    arrow(ax, 0.165, 0.815, 0.435, 0.762, color=BLUE, lw=1.4)
    arrow(ax, 0.500, 0.815, 0.500, 0.781, color=NAVY, lw=1.4)
    arrow(ax, 0.835, 0.815, 0.565, 0.762, color=PURPLE, lw=1.4, ls="--")

    # =========================================================================
    # LEFT TRACK: REGIME A (Targeted Panels, G <= 600)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.025, 0.175), 0.455, 0.525,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#F8FAFC", edgecolor=BLUE, lw=1.4, zorder=1,
    ))
    ax.text(0.252, 0.684, "Regime A: Targeted Panels ($G \\leq 600$, Xenium / CosMx)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=BLUE, zorder=3)

    # A1: Over-Clustering
    card(ax, 0.045, 0.555, 0.415, 0.110, title="1. Over-Cluster & Per-Cluster DE",
         subtitle="Leiden ($C \\geq 1.8K$) + top-15 markers/cluster", fc="#FFFFFF", ec=BLUE, lw=1.2, title_y_off=0.018)
    draw_leiden_clusters(ax, 0.165, 0.606, rx=0.048, ry=0.024)
    arrow(ax, 0.235, 0.606, 0.290, 0.606, color=BLUE, lw=1.3)
    draw_de_bars_icon(ax, 0.345, 0.606, color=BLUE)

    # A2: Two-Pass LLM Map & Merge
    card(ax, 0.045, 0.405, 0.415, 0.125, title="2. Two-Pass LLM Map, Merge & Split Audit",
         subtitle="Pass 1: Map & merge clusters  •  Pass 2: Split over-merged types",
         fc="#F5F3FF", ec=PURPLE, lw=1.3, title_color="#5B21B6", title_y_off=0.018)
    draw_llm_logo(ax, 0.115, 0.468, r=0.025, color=PURPLE)
    arrow(ax, 0.135, 0.468, 0.195, 0.468, color=PURPLE, lw=1.2)
    draw_map_merge_icon(ax, 0.295, 0.470)

    # A3a: Mapped Types
    card(ax, 0.045, 0.195, 0.192, 0.158, title="3a. Mapped Types",
         subtitle="Grouped Wilcoxon DE\n$\\rightarrow$ top-20 seeds", fc="#ECFDF5", ec=TEAL, lw=1.3, title_color=TEAL, title_y_off=0.018)
    draw_de_bars_icon(ax, 0.141, 0.280, color=TEAL)

    # A3b: Unmapped / Rare / Hybrid
    card(ax, 0.268, 0.195, 0.192, 0.158, title="3b. Unmapped / Hybrid",
         subtitle="LLM anchors + Top-1% cells\n$\\rightarrow$ top-20 seeds", fc="#FFFBEB", ec=AMBER, lw=1.3, title_color=AMBER, title_y_off=0.018)
    draw_hybrid_anchor_icon(ax, 0.364, 0.282)

    arrow(ax, 0.405, 0.748, 0.252, 0.703, color=BLUE, lw=1.6, label="$G \\leq 600$", lx=0.315, ly=0.738)
    arrow(ax, 0.252, 0.555, 0.252, 0.533, color=SLATE, lw=1.4)
    arrow(ax, 0.175, 0.405, 0.141, 0.356, color=TEAL, lw=1.4, label="$\\geq 1$ cl.", lx=0.115, ly=0.382)
    arrow(ax, 0.330, 0.405, 0.364, 0.356, color=AMBER, lw=1.4, label="0 cl.", lx=0.392, ly=0.382)

    # =========================================================================
    # RIGHT TRACK: REGIME B (Whole-Transcriptome, G > 600)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.520, 0.175), 0.455, 0.525,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#F8FAFC", edgecolor=TEAL, lw=1.4, zorder=1,
    ))
    ax.text(0.748, 0.684, "Regime B: Whole-Transcriptome ($G > 600$, Visium / Visium HD)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEAL, zorder=3)

    # B1: Multi-res Leiden + LLM Anchors (side-by-side inside step 1)
    card(ax, 0.540, 0.555, 0.415, 0.110, title="1. Multi-Res Leiden Context $\\rightarrow$ LLM Anchors",
         subtitle="Leiden ($r=0.6, 1.5$) grounds verbatim anchors $A_k \\subset \\mathcal{V}$",
         fc="#F5F3FF", ec=PURPLE, lw=1.3, title_color="#5B21B6", title_y_off=0.018)
    draw_leiden_clusters(ax, 0.620, 0.608, rx=0.045, ry=0.024)
    arrow(ax, 0.680, 0.608, 0.728, 0.608, color=PURPLE, lw=1.3)
    draw_llm_logo(ax, 0.758, 0.608, r=0.025, color=PURPLE)
    arrow(ax, 0.782, 0.608, 0.822, 0.608, color=TEAL, lw=1.3)
    draw_ontology_tags(ax, 0.884, 0.608)

    # B2: Margin-Purified Spot Expansion & De-Contamination
    card(ax, 0.540, 0.395, 0.415, 0.132, title="2. Margin-Purified Spots & De-Contamination",
         subtitle="Isolate pure niches $P_k$  •  Enforce cross-lineage margin $\\Delta\\mu_{g,k}$",
         fc="#ECFDF5", ec=TEAL, lw=1.3, title_color=TEAL, title_y_off=0.018)
    draw_purified_spots_icon(ax, 0.665, 0.458)
    arrow(ax, 0.750, 0.458, 0.802, 0.458, color=TEAL, lw=1.3)
    draw_de_bars_icon(ax, 0.865, 0.458, color=TEAL)

    # B3: KxK Audit & LLM Critic QC
    card(ax, 0.540, 0.195, 0.415, 0.168, title="3. Unsupervised $K \\times K$ Audit & LLM Critic QC",
         subtitle="Flag off-diagonal bleed  •  Surgical swaps from vetted candidates",
         fc="#F5F3FF", ec=PURPLE, lw=1.3, title_color="#5B21B6", title_y_off=0.018)
    draw_kxk_critic_icon(ax, 0.748, 0.278)

    arrow(ax, 0.595, 0.748, 0.748, 0.703, color=TEAL, lw=1.6, label="$G > 600$", lx=0.685, ly=0.738)
    arrow(ax, 0.748, 0.555, 0.748, 0.530, color=SLATE, lw=1.4)
    arrow(ax, 0.748, 0.395, 0.748, 0.366, color=SLATE, lw=1.4)

    # =========================================================================
    # BOTTOM ROW: VALIDATION GATE -> SEEDTOPIC -> OUTPUT MAP
    # =========================================================================
    card(ax, 0.04, 0.025, 0.36, 0.115, title="Anti-Collapse & Grounding Gate",
         subtitle="All $K$ types  •  20 genes/type  •  100% in $\\mathcal{V}$",
         fc="#F0FDF4", ec="#16A34A", lw=1.5, title_color="#166534", title_y_off=0.018)
    draw_check_gate_icon(ax, 0.115, 0.078)
    ax.text(0.255, 0.078, "$S_1, \\dots, S_K \\subset \\mathcal{V}$\n0 missing • 0 collapse",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#166534", zorder=4)

    card(ax, 0.45, 0.025, 0.51, 0.115, title="Canonical SeedTopic (Ref-Free Mode)",
         subtitle="Direct named cell types (beats legacy Leiden-LLM on 4/4 datasets)",
         fc="#EFF6FF", ec=NAVY, lw=1.6, title_color=NAVY, title_y_off=0.018)
    ax.text(0.585, 0.078, "NB Topic Model\n(Unmodified SVI)",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=NAVY, lw=1.1), zorder=4)
    arrow(ax, 0.680, 0.078, 0.745, 0.078, color=NAVY, lw=1.6)
    draw_tissue_hex(ax, 0.835, 0.078, r_hex=0.0075, colored=True)

    # Convergence arrows
    arrow(ax, 0.141, 0.195, 0.175, 0.143, color=TEAL, lw=1.4)
    arrow(ax, 0.364, 0.195, 0.275, 0.143, color=AMBER, lw=1.4)
    arrow(ax, 0.748, 0.195, 0.355, 0.143, color=PURPLE, lw=1.4, rad=-0.04)
    arrow(ax, 0.402, 0.082, 0.447, 0.082, color=NAVY, lw=1.8)

    plt.tight_layout(pad=0.15)
    out_png = OUT_DIR / "fig_agent_v41_architecture.png"
    out_pdf = OUT_DIR / "fig_agent_v41_architecture.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved:\n  - {out_png}\n  - {out_pdf}")
    return out_png, out_pdf


if __name__ == "__main__":
    build_diagram()
