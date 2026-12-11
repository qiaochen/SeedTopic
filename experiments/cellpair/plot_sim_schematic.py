#!/usr/bin/env python3
"""Generate two clean, publication-grade visual flowcharts (300 DPI) for the Ground-Truth
Spatial CCC Simulation Study (embedded in both SIMULATION_STUDY.md and the PPTX deck):

  1. results_sim_gt/fig_sim_generative_flow.png
     Clean 5-stage visual walkthrough of how the multi-patient NB dataset is generated,
     converted into E = 144,000 directed edge documents, modeled by SeedTopic, and mapped
     to both Differential CCC and continuous 2P Harmonics cell profiles.

  2. results_sim_gt/fig_sim_pillars_flow.png
     Clean 3-pillar × 13-scenario experimental design flowchart showing exact ground-truth
     perturbations and evaluation metrics for Pillars 1, 2, and 3.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sim_gt_generator as gen

RES = HERE / "results_sim_gt"
OUT_GEN = RES / "fig_sim_generative_flow.png"
OUT_PIL = RES / "fig_sim_pillars_flow.png"

plt.rcParams["font.family"] = "DejaVu Sans"

# Clean Nature-style palette
NAVY = "#142A4C"
BLUE = "#2563EB"
BLUE_LT = "#EFF6FF"
TEAL = "#0F766E"
TEAL_LT = "#F0FDFA"
AMBER = "#B45309"
AMBER_LT = "#FFFBEB"
RED = "#DC2626"
RED_LT = "#FEF2F2"
PURPLE = "#6D28D9"
PURPLE_LT = "#F5F3FF"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"
TYPE_COLS = ["#3B82F6", "#F97316", "#10B981", "#EF4444", "#06B6D4", "#8B5CF6"]


def _card(ax, x, y, w, h, fc="white", ec=BORDER, lw=1.3, r=0.18):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.04,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=1)
    ax.add_patch(p)
    return p


def _header_band(ax, x, y, w, h, title, color, fs=10.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.14",
                       facecolor=color, edgecolor="none", zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
            color="white", fontsize=fs, fontweight="bold", zorder=3)


def _arrow(ax, x1, y1, x2, y2, color=NAVY, lw=2.0, rad=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=7,head_width=4.5",
                        color=color, linewidth=lw, zorder=5)
    ax.add_patch(a)


def build_generative_flow() -> None:
    sim_p2 = gen.simulate("niche_pure_comm", seed=0)

    fig = plt.figure(figsize=(16.0, 6.4), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # Top title banner
    ax.text(0.35, 6.08, "How the Multi-Patient Spatial CCC Simulation Is Generated & Modeled",
            fontsize=15.0, fontweight="bold", color=NAVY, va="center")
    ax.text(0.35, 5.75, "Deterministic Negative Binomial generative pipeline  •  6 paired patients (12 slices, 24,000 cells)  •  E = N × 6 = 144,000 directed edge documents",
            fontsize=9.6, color=MUTED, va="center")

    # --- 5 Stage Cards across the top/middle ---
    y0, H = 0.35, 5.10
    # Card 1: Cohort & Tissue
    _card(ax, 0.30, y0, 2.80, H, fc="#F8FAFC", ec=BLUE, lw=1.5)
    _header_band(ax, 0.38, y0 + H - 0.56, 2.64, 0.48, "1. Multi-Patient Tissue", BLUE, fs=9.8)

    # Embedded real Voronoi tissue mini-plot inside Card 1
    ax_t = fig.add_axes([0.036, 0.39, 0.140, 0.33])
    m0 = (sim_p2.unit == 0) & (sim_p2.group == 0)
    xy = sim_p2.coords[m0]
    ct = sim_p2.ct[m0]
    for k in range(6):
        mk = ct == k
        ax_t.scatter(xy[mk, 0], xy[mk, 1], s=4.5, c=TYPE_COLS[k], alpha=0.88, linewidths=0)
    # Highlight zoomed k=6 neighborhood box
    rect = mpatches.Rectangle((380, 380), 240, 240, fill=False, edgecolor=NAVY, lw=1.2)
    ax_t.add_patch(rect)
    ax_t.set_xlim(0, 1000); ax_t.set_ylim(0, 1000); ax_t.set_aspect("equal")
    ax_t.set_xticks([]); ax_t.set_yticks([])
    for sp in ax_t.spines.values():
        sp.set_edgecolor(BORDER); sp.set_linewidth(1.0)
    ax_t.set_title("1 × 1 mm slice (2,000 cells)", fontsize=7.8, color=SLATE, pad=3)

    ax.text(0.46, 2.25, "• 6 paired patients (Ctrl & Case)", fontsize=8.4, color=SLATE)
    ax.text(0.46, 1.93, "• 30 Voronoi patches + 15% mix", fontsize=8.4, color=SLATE)
    ax.text(0.46, 1.61, "• K = 6 cell types (Epi–Bcell)", fontsize=8.4, color=SLATE)
    ax.text(0.46, 1.29, "• 300 bg genes (1,500 UMIs/cell)", fontsize=8.4, color=SLATE)
    ax.text(0.46, 0.97, "• NB(r = 5) + patient, slice &", fontsize=8.4, color=SLATE)
    ax.text(0.58, 0.70, "cell-depth random effects", fontsize=8.4, color=SLATE)

    _arrow(ax, 3.12, 2.90, 3.44, 2.90, color=NAVY)

    # Card 2: Planted Case Signal
    _card(ax, 3.48, y0, 2.85, H, fc="#F8FAFC", ec=RED, lw=1.5)
    _header_band(ax, 3.56, y0 + H - 0.56, 2.69, 0.48, "2. Planted Case Signal", RED, fs=9.8)

    # Mini-plot A: Contact LR boost illustration
    ax_c = fig.add_axes([0.230, 0.48, 0.155, 0.24])
    ax_c.set_xlim(0, 10); ax_c.set_ylim(0, 6); ax_c.axis("off")
    ax_c.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 5.5, boxstyle="round,pad=0.1,rounding_size=0.4",
                                  fc="#FFF5F5", ec="#FECACA", lw=1.0))
    ax_c.text(5.0, 5.1, "Pillar 1 & 3: Contact LR Boost", ha="center", va="center", fontsize=7.6, fontweight="bold", color=RED)
    # Draw sender -> receiver contacting cells
    ax_c.add_patch(Circle((2.6, 2.5), 0.72, fc="#3B82F6", ec=NAVY, lw=1.0))
    ax_c.text(2.6, 2.5, "S", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax_c.add_patch(Circle((7.2, 2.5), 0.72, fc="#F97316", ec=NAVY, lw=1.0))
    ax_c.text(7.2, 2.5, "R", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax_c.annotate("", xy=(6.35, 2.5), xytext=(3.45, 2.5), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.0))
    ax_c.text(4.9, 3.35, "Lig × e, Rec × e", ha="center", fontsize=7.3, fontweight="bold", color=RED)
    ax_c.text(5.0, 0.95, "70% active contacting S→R pairs", ha="center", fontsize=7.1, color=SLATE)

    # Mini-plot B: Real 25% Territory disk from sim_p2
    ax_n = fig.add_axes([0.248, 0.16, 0.120, 0.26])
    m_case = (sim_p2.unit == 0) & (sim_p2.group == 1)
    xy_c = sim_p2.coords[m_case]
    in_n = sim_p2.truth["y_niche"][m_case].astype(bool)
    ax_n.scatter(xy_c[~in_n, 0], xy_c[~in_n, 1], s=3.2, c="#CBD5E1", alpha=0.85, linewidths=0)
    ax_n.scatter(xy_c[in_n, 0], xy_c[in_n, 1], s=4.0, c=RED, alpha=0.90, linewidths=0)
    ax_n.set_xlim(0, 1000); ax_n.set_ylim(0, 1000); ax_n.set_aspect("equal")
    ax_n.set_xticks([]); ax_n.set_yticks([])
    for sp in ax_n.spines.values():
        sp.set_edgecolor("#FECACA"); sp.set_linewidth(1.1)
    ax_n.set_title("Pillar 2: 25% Case Territory", fontsize=7.5, fontweight="bold", color=RED, pad=3)

    ax.text(3.62, 0.62, "P=16 pathways (~10% shared R)", fontsize=8.2, color=SLATE, fontweight="bold")

    _arrow(ax, 6.35, 2.90, 6.67, 2.90, color=NAVY)

    # Card 3: Directed k=6 Edge Documents
    _card(ax, 6.71, y0, 2.85, H, fc="#F8FAFC", ec=AMBER, lw=1.5)
    _header_band(ax, 6.79, y0 + H - 0.56, 2.69, 0.48, "3. Edge-as-Document", AMBER, fs=9.8)

    # Star graph showing 1 cell -> k=6 neighbors
    ax_k = fig.add_axes([0.432, 0.47, 0.155, 0.25])
    ax_k.set_xlim(-1.6, 1.6); ax_k.set_ylim(-1.35, 1.35); ax_k.axis("off")
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.3
    for a in ang:
        nx, ny = 1.05 * np.cos(a), 0.92 * np.sin(a)
        ax_k.annotate("", xy=(nx * 0.80, ny * 0.80), xytext=(0, 0),
                      arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.4))
        ax_k.add_patch(Circle((nx, ny), 0.22, fc="#FEF3C7", ec=AMBER, lw=1.1))
        ax_k.text(nx, ny, "j", ha="center", va="center", fontsize=7.5, color=NAVY, fontweight="bold")
    ax_k.add_patch(Circle((0, 0), 0.28, fc=AMBER, ec=NAVY, lw=1.2, zorder=4))
    ax_k.text(0, 0, "i", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold", zorder=5)
    ax_k.set_title("k = 6 outgoing edges / cell", fontsize=7.8, fontweight="bold", color=AMBER, pad=0)

    # Visual document matrix bar
    _card(ax, 6.90, 1.72, 2.46, 1.05, fc=AMBER_LT, ec=AMBER, lw=1.1, r=0.10)
    ax.text(8.13, 2.50, "Document e = (i → j)", ha="center", fontsize=8.4, fontweight="bold", color=NAVY)
    _card(ax, 7.05, 1.88, 1.05, 0.42, fc="#DBEAFE", ec=BLUE, lw=0.9, r=0.06)
    ax.text(7.575, 2.09, "Lig(i)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE)
    _card(ax, 8.16, 1.88, 1.05, 0.42, fc="#FFEDD5", ec=AMBER, lw=0.9, r=0.06)
    ax.text(8.685, 2.09, "Rec(j)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=AMBER)

    ax.text(6.87, 1.32, "• Total docs: E = N × 6", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.text(6.87, 1.00, "  = 144,000 directed edges", fontsize=8.3, color=SLATE)
    ax.text(6.87, 0.68, "• Mutual neighbors keep both", fontsize=8.3, color=SLATE)

    _arrow(ax, 9.58, 2.90, 9.90, 2.90, color=NAVY)

    # Card 4: Canonical SeedTopic NB Model
    _card(ax, 9.94, y0, 2.68, H, fc="#F8FAFC", ec=TEAL, lw=1.5)
    _header_band(ax, 10.02, y0 + H - 0.56, 2.52, 0.48, "4. SeedTopic Model", TEAL, fs=9.8)

    _card(ax, 10.12, 3.45, 2.32, 1.25, fc=TEAL_LT, ec=TEAL, lw=1.1, r=0.10)
    ax.text(11.28, 4.42, "Negative Binomial NTM", ha="center", fontsize=8.5, fontweight="bold", color=TEAL)
    ax.text(11.28, 4.10, "use_nb_obs = True", ha="center", fontsize=8.0, color=SLATE)
    ax.text(11.28, 3.82, "idf_lev_seed_spec + prior", ha="center", fontsize=8.0, color=SLATE)
    ax.text(11.28, 3.57, "base_alpha = 199, floor = 0.8", ha="center", fontsize=7.8, color=MUTED)

    _arrow(ax, 11.28, 3.40, 11.28, 2.88, color=TEAL, lw=1.8)

    _card(ax, 10.12, 1.62, 2.32, 1.20, fc="#ECFDF5", ec=TEAL, lw=1.2, r=0.10)
    ax.text(11.28, 2.52, "Edge Posterior  θ_e", ha="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(11.28, 2.20, "144,000 × 16 simplex", ha="center", fontsize=8.2, color=TEAL, fontweight="bold")
    ax.text(11.28, 1.85, "Continuous mixture over\nall 16 seeded pathways", ha="center", fontsize=7.8, color=SLATE)

    ax.text(10.10, 1.18, "• Pools all pathway LR genes", fontsize=8.1, color=SLATE)
    ax.text(10.10, 0.88, "• No hard expr% cutoff", fontsize=8.1, color=SLATE)
    ax.text(10.10, 0.58, "• Identical params everywhere", fontsize=8.1, color=SLATE)

    # Split arrows from Card 4 -> Card 5 (top & bottom branches)
    _arrow(ax, 12.64, 3.70, 12.96, 4.15, color=PURPLE, lw=2.0)
    _arrow(ax, 12.64, 2.10, 12.96, 1.65, color=TEAL, lw=2.0)

    # Card 5: Two Downstream Evaluation Branches
    # Top branch: Differential CCC
    _card(ax, 13.00, 3.05, 2.72, 2.40, fc=PURPLE_LT, ec=PURPLE, lw=1.5)
    _header_band(ax, 13.08, 4.92, 2.56, 0.45, "5A. Differential CCC", PURPLE, fs=9.4)
    ax.text(13.14, 4.55, "Pillars 1 & 3:", fontsize=8.4, fontweight="bold", color=PURPLE)
    ax.text(13.14, 4.24, "• Slice-level mCLR (6 pts)", fontsize=8.2, color=SLATE)
    ax.text(13.14, 3.94, "• Paired EB t-test + BH q<0.05", fontsize=8.2, color=SLATE)
    ax.text(13.14, 3.64, "• LOPO stability + logFC rank", fontsize=8.2, color=SLATE)
    ax.text(13.14, 3.26, "→ Power, FDP, AUROC, Edge AUC", fontsize=8.0, fontweight="bold", color=NAVY)

    # Bottom branch: Directional Cell Profiles -> Harmonics Niches
    _card(ax, 13.00, 0.35, 2.72, 2.45, fc=TEAL_LT, ec=TEAL, lw=1.5)
    _header_band(ax, 13.08, 2.27, 2.56, 0.45, "5B. Spatial Niches", TEAL, fs=9.4)
    ax.text(13.14, 1.90, "Pillar 2 (Directional Cells):", fontsize=8.4, fontweight="bold", color=TEAL)
    ax.text(13.14, 1.56, "p_c = [Σ_out θ_e , Σ_in θ_e] ∈ Δ³¹", fontsize=8.1, fontweight="bold", color=NAVY)
    ax.text(13.14, 1.24, "• Continuous 2P cell profile", fontsize=8.2, color=SLATE)
    ax.text(13.14, 0.94, "• Harmonics CSN on (x, y)", fontsize=8.2, color=SLATE)
    ax.text(13.14, 0.56, "→ Niche F1, AMI, ARI, Pat. Repl.", fontsize=8.0, fontweight="bold", color=NAVY)

    RES.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_GEN, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_GEN}")


def build_pillars_flow() -> None:
    fig = plt.figure(figsize=(14.5, 5.6), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # Root banner
    _card(ax, 2.25, 4.55, 10.0, 0.82, fc=NAVY, ec=NAVY, lw=1.0, r=0.16)
    ax.text(7.25, 5.08, "Ground-Truth Spatial CCC Benchmark: 3 Pillars × 13 Scenarios",
            ha="center", va="center", color="white", fontsize=13.5, fontweight="bold")
    ax.text(7.25, 4.76, "Identical raw-count AnnData, spatial k=6 graph, and 16 pathway seeds across SeedTopic, CellChat v2, COMMOT, CellPhoneDB, LIANA+, and Model-Free",
            ha="center", va="center", color="#CBD5E1", fontsize=8.8)

    # Arrows from root to 3 pillars
    _arrow(ax, 4.5, 4.53, 2.45, 3.92, color=BLUE, lw=2.0)
    _arrow(ax, 7.25, 4.53, 7.25, 3.92, color=TEAL, lw=2.0)
    _arrow(ax, 10.0, 4.53, 12.05, 3.92, color=AMBER, lw=2.0)

    pillars = [
        (0.35, BLUE, BLUE_LT, "Pillar 1: Calibration & Recovery", "6 scenarios (seed-major)",
         [("null", "0 true change (FDP check)"),
          ("comp_shift", "2× Epi abundance in Case"),
          ("planted_2pw_med", "2 pathways ×4 on S→R (f=0.7)"),
          ("planted_4pw_mixed", "2 up (×4, ×2.5) + 2 down"),
          ("Suppl: depth_shift", "2.5× Case sequencing depth"),
          ("Suppl: closure_trap", "2 PWs ×8 tissue-wide surge")],
         "Metrics: Pathway Power, FDP, LOPO,\nAUROC, AUPRC, Edge AUROC"),
        (5.15, TEAL, TEAL_LT, "Pillar 2: Communication Niches", "3 scenarios × 5 seeds",
         [("Identical Layout", "Case & Ctrl share exact cell-type map"),
          ("niche_null", "No communication territory (0 CSN)"),
          ("niche_pure_comm", "25% Case disk: 2 PWs ×6"),
          ("niche_comm_plus_noise", "0.3× depth + 20% spillover")],
         "Methods: Harmonics on SeedTopic,\nModel-Free, COMMOT, Cell-Type\nMetrics: F1, AMI, ARI, Patient Repl."),
        (9.95, AMBER, AMBER_LT, "Pillar 3: Sparsity & Gene Dropout", "4 scenarios × 5 seeds",
         [("Ground Truth", "planted_2pw_med (2 PWs ×4)"),
          ("sparse_03x", "0.3× sequencing depth (all slices)"),
          ("sparse_01x", "0.1× sequencing depth (extreme)"),
          ("gene_drop_30", "30% LR genes dropped panel-wide"),
          ("gene_drop_50", "50% LR genes dropped panel-wide")],
         "Tests targeted panels (Xenium/CosMx)\n& low-UMI spatial platforms\nMetrics: Power, FDP, AUROC, Edge AUC"),
    ]

    for x, col, bg, title, sub, items, foot in pillars:
        W = 4.20
        _card(ax, x, 0.30, W, 3.58, fc=bg, ec=col, lw=1.6, r=0.16)
        _header_band(ax, x + 0.08, 3.30, W - 0.16, 0.50, title, col, fs=10.2)
        ax.text(x + W / 2, 3.12, sub, ha="center", va="center", fontsize=8.4, fontweight="bold", color=col)

        yy = 2.88
        step = 0.305 if len(items) >= 6 else 0.38
        for tag, desc in items:
            _card(ax, x + 0.14, yy - 0.125, 1.48, 0.24, fc="white", ec=col, lw=0.8, r=0.06)
            ax.text(x + 0.88, yy - 0.005, tag, ha="center", va="center", fontsize=7.5, fontweight="bold", color=NAVY)
            ax.text(x + 1.72, yy - 0.005, desc, ha="left", va="center", fontsize=7.7, color=SLATE)
            yy -= step

        _card(ax, x + 0.14, 0.40, W - 0.28, 0.58, fc="white", ec=BORDER, lw=0.9, r=0.08)
        ax.text(x + W / 2, 0.69, foot, ha="center", va="center", fontsize=7.7, fontweight="bold", color=NAVY)

    fig.savefig(OUT_PIL, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PIL}")


if __name__ == "__main__":
    build_generative_flow()
    build_pillars_flow()
