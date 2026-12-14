#!/usr/bin/env python
"""Generate a clean, self-contained, visual-first paper figure for Seed Agent v4.1.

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
FIG_W, FIG_H = 13.0, 7.4
ASPECT = FIG_H / FIG_W

# Clean academic palette
NAVY = "#1B365D"
BLUE = "#2563EB"
TEAL = "#0D9488"
PURPLE = "#7C3AED"
AMBER = "#D97706"
SLATE = "#475569"
BORDER = "#CBD5E1"


def true_circle(cx, cy, r, **kw):
    return Ellipse((cx, cy), width=2 * r * ASPECT, height=2 * r, **kw)


def card(ax, x, y, w, h, title="", subtitle="", fc="#FFFFFF", ec=BORDER,
         lw=1.4, title_color=NAVY, title_y_off=0.020, r=0.014, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.003,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    ))
    if title:
        ax.text(
            x + w / 2, y + h - title_y_off, title,
            ha="center", va="center", fontsize=8.8, fontweight="bold",
            color=title_color, zorder=z + 2, family="DejaVu Sans",
        )
    if subtitle:
        ax.text(
            x + w / 2, y + 0.014, subtitle,
            ha="center", va="center", fontsize=7.3, color=SLATE,
            zorder=z + 2, family="DejaVu Sans",
        )


def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.6, ls="-", rad=0.0,
          label="", lx=0.0, ly=0.0, lcolor=None, z=5):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
    ))
    if label:
        ax.text(
            lx, ly, label, ha="center", va="center", fontsize=7.5,
            fontweight="bold", color=lcolor or color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=color, lw=0.9),
            zorder=z + 2, family="DejaVu Sans",
        )


# ---------------------------------------------------------------------------
# Vector Mini-Graphics
# ---------------------------------------------------------------------------

def draw_tissue_hex(ax, cx, cy, r_hex=0.0105, colored=False, z=4):
    rng = np.random.default_rng(42)
    cols = ["#E11D48", "#2563EB", "#0D9488", "#D97706"]
    dx = r_hex * 1.85 * ASPECT
    dy = r_hex * 1.62
    for row in range(-2, 3):
        for col in range(-2, 3):
            if abs(row) + abs(col) > 3:
                continue
            hx = cx + col * dx + (0.5 * dx if row % 2 else 0.0)
            hy = cy + row * dy
            if colored:
                c = cols[0] if row >= 1 else (cols[1] if col <= -1 else (cols[2] if col >= 1 else cols[3]))
            else:
                g = rng.uniform(0.68, 0.90)
                c = (g * 0.85, g * 0.93, 1.0)
            ang = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
            pts = np.column_stack([hx + r_hex * ASPECT * np.cos(ang), hy + r_hex * np.sin(ang)])
            ax.add_patch(Polygon(pts, closed=True, facecolor=c, edgecolor="white", lw=0.6, zorder=z))


def draw_llm_logo(ax, cx, cy, r=0.025, color=PURPLE, z=4):
    ax.add_patch(true_circle(cx, cy, r, facecolor="#F5F3FF", edgecolor=color, lw=1.6, zorder=z))
    s1, s2 = r * 0.65, r * 0.20
    pts = [
        (cx, cy + s1), (cx + s2 * ASPECT, cy + s2),
        (cx + s1 * ASPECT, cy), (cx + s2 * ASPECT, cy - s2),
        (cx, cy - s1), (cx - s2 * ASPECT, cy - s2),
        (cx - s1 * ASPECT, cy), (cx - s2 * ASPECT, cy + s2),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=z + 1))
    ax.add_patch(true_circle(cx + r * 0.54 * ASPECT, cy + r * 0.54, r * 0.13, facecolor=color, edgecolor="none", zorder=z + 1))


def draw_type_pills(ax, cx, cy, z=4):
    tags = [("T", "#2563EB"), ("B", "#0D9488"), ("Mac", "#D97706"), ("Tumor", "#E11D48"), ("CAF", "#7C3AED")]
    pos = [
        (cx - 0.046, cy + 0.015), (cx, cy + 0.015), (cx + 0.046, cy + 0.015),
        (cx - 0.026, cy - 0.016), (cx + 0.028, cy - 0.016),
    ]
    for (lbl, col), (px, py) in zip(tags, pos):
        ax.text(
            px, py, lbl, ha="center", va="center", fontsize=6.7, fontweight="bold",
            color="white", zorder=z + 1, family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="none"),
        )


def draw_leiden_clusters(ax, cx, cy, rx=0.046, ry=0.024, z=4):
    rng = np.random.default_rng(7)
    pal = ["#2563EB", "#0D9488", "#E11D48", "#D97706", "#7C3AED", "#0284C7"]
    centers = [(-0.68, 0.35), (-0.15, 0.55), (0.55, 0.42), (-0.55, -0.45), (0.10, -0.35), (0.68, -0.42)]
    for i, (bx, by) in enumerate(centers):
        px = cx + bx * rx + rng.normal(0, 0.0042, 9)
        py = cy + by * ry + rng.normal(0, 0.0042, 9)
        ax.scatter(px, py, s=11, color=pal[i], alpha=0.88, edgecolors="none", zorder=z)


def draw_de_bars(ax, cx, cy, color=TEAL, z=4):
    widths = [0.056, 0.048, 0.040, 0.032, 0.024]
    ys = np.linspace(cy + 0.021, cy - 0.021, len(widths))
    for w, y in zip(widths, ys):
        ax.add_patch(Rectangle((cx - 0.028, y - 0.0038), w, 0.0076, facecolor=color, edgecolor="none", alpha=0.88, zorder=z))
    ax.plot([cx - 0.028, cx - 0.028], [cy - 0.027, cy + 0.027], color=NAVY, lw=1.0, zorder=z + 1)


def draw_map_merge(ax, cx, cy, z=4):
    lx, rx = cx - 0.068, cx + 0.048
    cl_y = [cy + 0.026, cy + 0.013, cy, cy - 0.013, cy - 0.026]
    cl_c = ["#2563EB", "#3B82F6", "#0D9488", "#E11D48", "#F43F5E"]
    for y, c in zip(cl_y, cl_c):
        ax.add_patch(true_circle(lx, y, 0.0065, facecolor=c, edgecolor="white", lw=0.7, zorder=z + 1))

    ct_y = [cy + 0.022, cy + 0.006, cy - 0.010, cy - 0.026]
    ct_lbls = ["$t_1$", "$t_2$", "$t_3$", "$t_u$"]
    ct_fcs = ["#2563EB", "#0D9488", "#E11D48", "#FEF3C7"]
    ct_ecs = ["#2563EB", "#0D9488", "#E11D48", AMBER]
    for y, lbl, fc, ec in zip(ct_y, ct_lbls, ct_fcs, ct_ecs):
        ax.add_patch(FancyBboxPatch(
            (rx - 0.015, y - 0.0062), 0.034, 0.0124,
            boxstyle="round,pad=0.001,rounding_size=0.004",
            facecolor=fc, edgecolor=ec, lw=1.1, ls="--" if lbl == "$t_u$" else "-", zorder=z + 1,
        ))
        ax.text(rx + 0.002, y, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold",
                color=AMBER if lbl == "$t_u$" else "white", zorder=z + 2)

    for ci, ti in [(0, 0), (1, 0), (2, 1), (3, 2), (4, 2)]:
        ax.plot([lx + 0.005, rx - 0.016], [cl_y[ci], ct_y[ti]], color=SLATE, lw=0.95, alpha=0.8, zorder=z)

    ax.add_patch(FancyArrowPatch(
        (rx + 0.022, ct_y[2]), (rx + 0.022, ct_y[3]),
        arrowstyle="-|>,head_length=4,head_width=2.6",
        connectionstyle="arc3,rad=-0.6", color=PURPLE, lw=1.2, ls="--", zorder=z + 2,
    ))
    ax.text(rx + 0.039, (ct_y[2] + ct_y[3]) / 2, "Pass 2\nsplit", ha="left", va="center",
            fontsize=6.2, fontweight="bold", color=PURPLE, zorder=z + 2)


def draw_unmapped_recovery(ax, cx, cy, z=4):
    ax.text(cx - 0.036, cy + 0.018, "A", ha="center", va="center", fontsize=7.0, fontweight="bold",
            color="white", bbox=dict(boxstyle="circle,pad=0.22", facecolor=BLUE, edgecolor="none"), zorder=z + 1)
    ax.text(cx - 0.015, cy + 0.018, "+", ha="center", va="center", fontsize=7.5, fontweight="bold", color=SLATE, zorder=z + 1)
    ax.text(cx + 0.006, cy + 0.018, "B", ha="center", va="center", fontsize=7.0, fontweight="bold",
            color="white", bbox=dict(boxstyle="circle,pad=0.22", facecolor="#E11D48", edgecolor="none"), zorder=z + 1)
    ax.text(cx + 0.046, cy + 0.018, "Top 1%", ha="center", va="center", fontsize=6.4, fontweight="bold", color=AMBER, zorder=z + 1)
    rng = np.random.default_rng(11)
    ax.scatter(cx + rng.uniform(-0.045, 0.045, 22), cy - 0.014 + rng.uniform(-0.015, 0.015, 22),
               s=8, color="#CBD5E1", zorder=z)
    ax.scatter([cx - 0.010, cx + 0.012, cx + 0.025, cx - 0.024],
               [cy - 0.012, cy - 0.018, cy - 0.008, cy - 0.020],
               s=20, color=AMBER, edgecolors="#78350F", linewidths=0.6, zorder=z + 1)


def draw_purified_spots(ax, cx, cy, z=4):
    rng = np.random.default_rng(19)
    ax.scatter(cx + rng.uniform(-0.058, 0.058, 34), cy + rng.uniform(-0.021, 0.021, 34),
               s=11, color="#CBD5E1", alpha=0.8, zorder=z)
    ax.scatter([cx - 0.035, cx - 0.025, cx - 0.030, cx + 0.028, cx + 0.038, cx + 0.033],
               [cy + 0.006, cy - 0.004, cy + 0.012, cy - 0.008, cy + 0.005, cy - 0.014],
               s=25, color=TEAL, edgecolors=NAVY, linewidths=0.7, zorder=z + 1)
    ax.add_patch(true_circle(cx - 0.030, cy + 0.005, 0.020, facecolor="none", edgecolor=TEAL, lw=1.2, ls="--", zorder=z + 1))
    ax.add_patch(true_circle(cx + 0.033, cy - 0.005, 0.020, facecolor="none", edgecolor=TEAL, lw=1.2, ls="--", zorder=z + 1))


def draw_kxk_critic(ax, cx, cy, z=4):
    ch = 0.0145
    cw = ch * ASPECT
    lx0, y0 = cx - 0.068, cy - 2 * ch
    for r in range(4):
        for c in range(4):
            fc = "#0D9488" if r == c else ("#FCA5A5" if (r, c) in [(1, 2), (2, 0)] else "#E2E8F0")
            ax.add_patch(Rectangle((lx0 + c * cw, y0 + (3 - r) * ch), cw * 0.9, ch * 0.9,
                                   facecolor=fc, edgecolor="white", lw=0.4, zorder=z))
    draw_llm_logo(ax, cx, cy, r=0.024, color=PURPLE, z=z + 1)
    arrow(ax, lx0 + 4 * cw + 0.004, cy, cx - 0.017, cy, color=PURPLE, lw=1.2, z=z + 1)
    arrow(ax, cx + 0.017, cy, cx + 0.035, cy, color=TEAL, lw=1.2, z=z + 1)
    rx0 = cx + 0.038
    for r in range(4):
        for c in range(4):
            fc = "#0D9488" if r == c else "#F1F5F9"
            ax.add_patch(Rectangle((rx0 + c * cw, y0 + (3 - r) * ch), cw * 0.9, ch * 0.9,
                                   facecolor=fc, edgecolor="white", lw=0.4, zorder=z))


def draw_check(ax, cx, cy, z=4):
    ax.add_patch(true_circle(cx, cy, 0.025, facecolor="#DCFCE7", edgecolor="#16A34A", lw=1.7, zorder=z))
    ax.plot([cx - 0.010 * ASPECT, cx - 0.002 * ASPECT, cx + 0.012 * ASPECT],
            [cy, cy - 0.009, cy + 0.010],
            color="#15803D", lw=2.3, solid_capstyle="round", zorder=z + 1)


def build_diagram() -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # TOP ROW: ONLY THE TWO TRUE USER INPUTS -> PANEL-SIZE ROUTER
    # =========================================================================
    card(ax, 0.14, 0.835, 0.28, 0.125, title="Spatial Expression",
         subtitle="$X \\in \\mathbb{N}^{N \\times G}$, gene vocab $\\mathcal{V}$", fc="#F0F9FF", ec=BLUE, lw=1.5)
    draw_tissue_hex(ax, 0.28, 0.898, r_hex=0.0072, colored=False)

    card(ax, 0.58, 0.835, 0.28, 0.125, title="Cell Types & Tissue Context",
         subtitle="$\\mathcal{T} = \\{t_1, \\dots, t_K\\}$, tissue description", fc="#F8FAFC", ec=NAVY, lw=1.5)
    draw_type_pills(ax, 0.72, 0.892)

    # Decision diamond
    cx, cy, dx, dy = 0.50, 0.760, 0.095, 0.033
    ax.add_patch(Polygon(
        [(cx, cy + dy), (cx + dx, cy), (cx, cy - dy), (cx - dx, cy)],
        closed=True, facecolor="#FEF3C7", edgecolor=AMBER, lw=1.6, zorder=4,
    ))
    ax.text(cx, cy, "Panel Size $G$?", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#78350F", zorder=5)

    arrow(ax, 0.28, 0.835, 0.440, 0.778, color=BLUE, lw=1.5)
    arrow(ax, 0.72, 0.835, 0.560, 0.778, color=NAVY, lw=1.5)

    # =========================================================================
    # LEFT TRACK: TARGETED PANEL (G <= 600)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.025, 0.185), 0.455, 0.525,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#F8FAFC", edgecolor=BLUE, lw=1.4, zorder=1,
    ))
    ax.text(0.252, 0.694, "Path A: Targeted Panel ($G \\leq 600$)",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLUE, zorder=3)

    card(ax, 0.045, 0.565, 0.415, 0.110, title="1. Over-Cluster & Cluster DE",
         subtitle="Leiden ($C \\geq 1.8K$) + top-15 DE genes/cluster",
         fc="#FFFFFF", ec=BLUE, lw=1.2, title_y_off=0.018)
    draw_leiden_clusters(ax, 0.165, 0.618)
    arrow(ax, 0.235, 0.618, 0.290, 0.618, color=BLUE, lw=1.3)
    draw_de_bars(ax, 0.345, 0.618, color=BLUE)

    card(ax, 0.045, 0.415, 0.415, 0.125, title="2. Two-Pass LLM Map & Merge",
         subtitle="Pass 1: Map & merge  •  Pass 2: Split over-merged types",
         fc="#F5F3FF", ec=PURPLE, lw=1.3, title_color="#5B21B6", title_y_off=0.018)
    draw_llm_logo(ax, 0.115, 0.478, r=0.025, color=PURPLE)
    arrow(ax, 0.135, 0.478, 0.195, 0.478, color=PURPLE, lw=1.2)
    draw_map_merge(ax, 0.295, 0.480)

    card(ax, 0.045, 0.205, 0.192, 0.158, title="3a. Mapped Types",
         subtitle="Grouped DE $\\rightarrow$ 20 seeds",
         fc="#ECFDF5", ec=TEAL, lw=1.3, title_color=TEAL, title_y_off=0.018)
    draw_de_bars(ax, 0.141, 0.288, color=TEAL)

    card(ax, 0.268, 0.205, 0.192, 0.158, title="3b. Unmapped Types",
         subtitle="LLM anchors + Top-1% cells",
         fc="#FFFBEB", ec=AMBER, lw=1.3, title_color=AMBER, title_y_off=0.018)
    draw_unmapped_recovery(ax, 0.364, 0.290)

    arrow(ax, 0.405, 0.760, 0.252, 0.713, color=BLUE, lw=1.6, label="$G \\leq 600$", lx=0.315, ly=0.750)
    arrow(ax, 0.252, 0.565, 0.252, 0.543, color=SLATE, lw=1.4)
    arrow(ax, 0.175, 0.415, 0.141, 0.366, color=TEAL, lw=1.4, label="$\\geq 1$ cl.", lx=0.115, ly=0.392)
    arrow(ax, 0.330, 0.415, 0.364, 0.366, color=AMBER, lw=1.4, label="0 cl.", lx=0.392, ly=0.392)

    # =========================================================================
    # RIGHT TRACK: WHOLE TRANSCRIPTOME (G > 600)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.520, 0.185), 0.455, 0.525,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#F8FAFC", edgecolor=TEAL, lw=1.4, zorder=1,
    ))
    ax.text(0.748, 0.694, "Path B: Whole Transcriptome ($G > 600$)",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEAL, zorder=3)

    card(ax, 0.540, 0.565, 0.415, 0.110, title="1. Multi-Res Leiden $\\rightarrow$ LLM Anchors",
         subtitle="Leiden ($r=0.6, 1.5$) + canonical anchors $A_k \\subset \\mathcal{V}$",
         fc="#F5F3FF", ec=PURPLE, lw=1.3, title_color="#5B21B6", title_y_off=0.018)
    draw_leiden_clusters(ax, 0.620, 0.618)
    arrow(ax, 0.680, 0.618, 0.728, 0.618, color=PURPLE, lw=1.3)
    draw_llm_logo(ax, 0.758, 0.618, r=0.025, color=PURPLE)
    arrow(ax, 0.782, 0.618, 0.822, 0.618, color=TEAL, lw=1.3)
    draw_type_pills(ax, 0.884, 0.618)

    card(ax, 0.540, 0.405, 0.415, 0.132, title="2. Margin-Purified Spots & De-Contamination",
         subtitle="Pure spots $P_k$  •  Cross-lineage margin $\\Delta\\mu_{g,k}$",
         fc="#ECFDF5", ec=TEAL, lw=1.3, title_color=TEAL, title_y_off=0.018)
    draw_purified_spots(ax, 0.665, 0.468)
    arrow(ax, 0.750, 0.468, 0.802, 0.468, color=TEAL, lw=1.3)
    draw_de_bars(ax, 0.865, 0.468, color=TEAL)

    card(ax, 0.540, 0.205, 0.415, 0.168, title="3. $K \\times K$ Audit & LLM Critic Refinement",
         subtitle="Flag off-diagonal bleed  •  Swap from vetted candidates",
         fc="#F5F3FF", ec=PURPLE, lw=1.3, title_color="#5B21B6", title_y_off=0.018)
    draw_kxk_critic(ax, 0.748, 0.288)

    arrow(ax, 0.595, 0.760, 0.748, 0.713, color=TEAL, lw=1.6, label="$G > 600$", lx=0.685, ly=0.750)
    arrow(ax, 0.748, 0.565, 0.748, 0.540, color=SLATE, lw=1.4)
    arrow(ax, 0.748, 0.405, 0.748, 0.376, color=SLATE, lw=1.4)

    # =========================================================================
    # BOTTOM ROW: VALIDATION GATE -> SEEDTOPIC OUTPUT
    # =========================================================================
    card(ax, 0.06, 0.030, 0.36, 0.115, title="Seed Validation",
         subtitle="All $K$ types  •  20 genes/type  •  $S_k \\subset \\mathcal{V}$",
         fc="#F0FDF4", ec="#16A34A", lw=1.5, title_color="#166534", title_y_off=0.018)
    draw_check(ax, 0.135, 0.084)
    ax.text(0.280, 0.084, "$\\{S_1, \\dots, S_K\\}$\nValidated Seeds",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#166534", zorder=4)

    card(ax, 0.48, 0.030, 0.46, 0.115, title="SeedTopic",
         subtitle="Named spatial cell-type proportions $\\hat{P} \\in \\Delta^{K-1}$",
         fc="#EFF6FF", ec=NAVY, lw=1.6, title_color=NAVY, title_y_off=0.018)
    ax.text(0.605, 0.084, "Topic Model",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor=NAVY, lw=1.2), zorder=4)
    arrow(ax, 0.680, 0.084, 0.740, 0.084, color=NAVY, lw=1.6)
    draw_tissue_hex(ax, 0.825, 0.088, r_hex=0.0075, colored=True)

    arrow(ax, 0.141, 0.205, 0.185, 0.148, color=TEAL, lw=1.4)
    arrow(ax, 0.364, 0.205, 0.285, 0.148, color=AMBER, lw=1.4)
    arrow(ax, 0.748, 0.205, 0.365, 0.148, color=PURPLE, lw=1.4, rad=-0.04)
    arrow(ax, 0.422, 0.087, 0.477, 0.087, color=NAVY, lw=1.8)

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
