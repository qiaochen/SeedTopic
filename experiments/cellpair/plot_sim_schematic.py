#!/usr/bin/env python3
"""Generate a clean 4-panel visual walkthrough schematic of the multi-patient spatial CCC
simulation generator and edge-document modeling pipeline.

Output:
  experiments/cellpair/results_sim_gt/fig_sim_schematic.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sim_gt_generator as gen

OUT_PNG = HERE / "results_sim_gt" / "fig_sim_schematic.png"

TYPE_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]


def main() -> None:
    sim_contact = gen.simulate("planted_2pw_med", seed=0)
    sim_niche = gen.simulate("niche_pure_comm", seed=0)

    fig = plt.figure(figsize=(15.5, 4.3), dpi=220, facecolor="white")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 1.15, 1.15], wspace=0.28)

    # --- Panel A: Voronoi tissue + directed k=6 spatial graph (Control slice, patient 0) ---
    ax = fig.add_subplot(gs[0, 0])
    m0 = (sim_contact.unit == 0) & (sim_contact.group == 0)
    xy = sim_contact.coords[m0]
    ct = sim_contact.ct[m0]
    for k, name in enumerate(gen.TYPE_NAMES):
        mk = ct == k
        ax.scatter(xy[mk, 0], xy[mk, 1], s=7, c=TYPE_COLORS[k], alpha=0.85, linewidths=0, label=name)
    # Draw zoomed inset edges for a small local neighborhood
    center = np.array([500.0, 500.0])
    d2 = np.sum((xy - center) ** 2, axis=1)
    idx_sub = np.argsort(d2)[:14]
    idx_global = np.flatnonzero(m0)[idx_sub]
    gset = set(idx_global.tolist())
    for s, d in zip(sim_contact.src, sim_contact.dst):
        if int(s) in gset and int(d) in gset:
            p1, p2 = sim_contact.coords[s], sim_contact.coords[d]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#111111", lw=0.6, alpha=0.55)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)
    ax.set_aspect("equal")
    ax.set_xticks([0, 500, 1000])
    ax.set_yticks([0, 500, 1000])
    ax.set_xlabel("x (µm)", fontsize=8.5)
    ax.set_ylabel("y (µm)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.set_title("A. Voronoi Tissue & k=6 Graph\n(6 pts × 2 slices × 2k cells = 24k)", fontsize=9.5, fontweight="bold", pad=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=False, fontsize=7.5, markerscale=1.8, handletextpad=0.2, columnspacing=0.7)

    # --- Panel B: Pillar 1 & 3 Contact-Dependent Planting vs Pillar 2 Territory Disk ---
    ax = fig.add_subplot(gs[0, 1])
    m_case = (sim_niche.unit == 0) & (sim_niche.group == 1)
    xy_c = sim_niche.coords[m_case]
    in_niche = sim_niche.truth["y_niche"][m_case].astype(bool)
    ax.scatter(xy_c[~in_niche, 0], xy_c[~in_niche, 1], s=6, c="#D3D7DC", alpha=0.8, linewidths=0, label="Outside territory")
    ax.scatter(xy_c[in_niche, 0], xy_c[in_niche, 1], s=8, c="#D62728", alpha=0.88, linewidths=0, label="Planted Case territory (25%)")
    # Overlay circle boundary estimate
    cx, cy = xy_c[in_niche, 0].mean(), xy_c[in_niche, 1].mean()
    rad = np.sqrt(0.25 / np.pi) * 1000.0
    circ = mpatches.Circle((cx, cy), rad, fill=False, edgecolor="#8B0000", lw=1.6, ls="--")
    ax.add_patch(circ)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)
    ax.set_aspect("equal")
    ax.set_xticks([0, 500, 1000])
    ax.set_yticks([0, 500, 1000])
    ax.set_xlabel("x (µm)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.set_title("B. Planted Case Signal\n(Contact LR boost or 25% Territory)", fontsize=9.5, fontweight="bold", pad=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=1, frameon=False, fontsize=7.5, markerscale=1.8)

    # --- Panel C: Edge-as-Document Representation (144,000 docs) ---
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("C. Edge-as-Document Model\n(E = 144,000 directed edges)", fontsize=9.5, fontweight="bold", pad=8)

    def box(x, y, w, h, text, fc="#EEF4FB", ec="#3B6EA5", fs=8.0, bold=False):
        r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22", facecolor=fc, edgecolor=ec, lw=1.2)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#1A1A1A")

    box(0.5, 7.5, 9.0, 1.7, "Directed edge  e = (i → j)\n[Sender i ligands  |  Receiver j receptors]", fc="#EBF3FA", ec="#2B5C8F", fs=8.0, bold=True)
    ax.annotate("", xy=(5.0, 5.85), xytext=(5.0, 7.25), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    box(0.5, 4.0, 9.0, 1.7, "SeedTopic NB Topic Model\n16 seeded pathways (~10% shared R)\nCanonical params (use_nb_obs=True)", fc="#FFF4E6", ec="#D97706", fs=7.8)
    ax.annotate("", xy=(5.0, 2.35), xytext=(5.0, 3.75), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    box(0.5, 0.5, 9.0, 1.7, "Edge Posterior  θ_e ∈ Δ¹⁵\n(144,000 × 16 pathway mixture)", fc="#EAF7EE", ec="#2E7D32", fs=8.0, bold=True)

    # --- Panel D: Downstream Outputs (Diff CCC + Cell-Level Harmonics Niches) ---
    ax = fig.add_subplot(gs[0, 3])
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("D. Downstream Evaluation\n(3 Pillars × 13 Scenarios)", fontsize=9.5, fontweight="bold", pad=8)

    def box_d(x, y, w, h, text, fc, ec, fs=7.8, bold=False):
        r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22", facecolor=fc, edgecolor=ec, lw=1.2)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#1A1A1A")

    box_d(0.4, 7.0, 9.2, 2.2, "Pillar 1 & 3: Differential CCC\nSlice-level mCLR across 6 patients\nPaired EB t-test + BH q<0.05 + LOPO\n→ Power, FDP, AUROC, Edge AUROC", fc="#F3EEFA", ec="#6B46C1", fs=7.5)
    box_d(0.4, 3.8, 9.2, 2.4, "Directional Cell Aggregation\np_c = [∑ out θ_e , ∑ in θ_e] ∈ Δ³¹\n(24,000 × 32 continuous profiles)", fc="#EBF8FF", ec="#0284C7", fs=7.6, bold=True)
    ax.annotate("", xy=(5.0, 2.55), xytext=(5.0, 3.55), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    box_d(0.4, 0.4, 9.2, 2.0, "Pillar 2: Harmonics Spatial Niches\nBasic vs Case-Specific Niches (CSN)\n→ Territory F1, AMI, ARI, Pat. Repl.", fc="#FEF2F2", ec="#DC2626", fs=7.5)

    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.22)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
