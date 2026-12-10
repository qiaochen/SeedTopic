"""Generate a 4-panel toy-example workflow figure illustrating how simulated spatial CCC datasets
are constructed in sim_gt_generator.py (saved to pi_figures/pi_fig9_sim_workflow.png and
results_sim_gt/fig_sim_workflow_toy.png).

Usage:
  python experiments/cellpair/plot_sim_toy_workflow.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_gt_generator as gen  # noqa: E402

CT_COLORS = ["#4E79A7", "#F28E2B", "#2A9D8F", "#E15759", "#B07AA1", "#9C755F"]
plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
})


def make_figure(out_paths: list[Path]) -> None:
    sim_p1 = gen.simulate("planted_2pw_med", 0)
    sim_p2 = gen.simulate("niche_pure_comm", 0)
    sim_s03 = gen.simulate("sparse_03x", 0)
    sim_s01 = gen.simulate("sparse_01x", 0)

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3))

    # --- Panel A: Step 1 — Spatial Voronoi domains + 15% infiltration + k=6 graph zoom ---
    ax = axes[0]
    m0 = (sim_p1.unit == 0) & (sim_p1.group == 0)
    xy0, ct0 = sim_p1.coords[m0], sim_p1.ct[m0]
    for k, name in enumerate(gen.TYPE_NAMES):
        mk = ct0 == k
        ax.scatter(xy0[mk, 0], xy0[mk, 1], s=5, color=CT_COLORS[k], alpha=0.85,
                   linewidths=0, label=name)
    zx0, zx1, zy0, zy1 = 360, 560, 360, 560
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="#1B2A4A", lw=1.2))
    ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_aspect("equal")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title("A. Step 1: Tissue Domains + k=6 Graph\n(6 types, Voronoi patches + 15% mixing)")
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.34),
              markerscale=2.0)

    # Zoom inset showing k=6 edges
    axins = inset_axes(ax, width="42%", height="42%", loc="upper right", borderpad=0.5)
    idx0 = np.flatnonzero(m0)
    in_box = (sim_p1.coords[idx0, 0] >= zx0) & (sim_p1.coords[idx0, 0] <= zx1) & \
             (sim_p1.coords[idx0, 1] >= zy0) & (sim_p1.coords[idx0, 1] <= zy1)
    box_cells = set(idx0[in_box].tolist())
    e_box = np.array([(s in box_cells) and (d in box_cells) for s, d in zip(sim_p1.src, sim_p1.dst)])
    for s, d in zip(sim_p1.src[e_box], sim_p1.dst[e_box]):
        axins.plot([sim_p1.coords[s, 0], sim_p1.coords[d, 0]],
                   [sim_p1.coords[s, 1], sim_p1.coords[d, 1]], color="#888888", lw=0.35, alpha=0.6)
    bx = idx0[in_box]
    axins.scatter(sim_p1.coords[bx, 0], sim_p1.coords[bx, 1], s=9,
                  c=[CT_COLORS[c] for c in sim_p1.ct[bx]], zorder=3, linewidths=0)
    axins.set_xlim(zx0, zx1); axins.set_ylim(zy0, zy1)
    axins.set_xticks([]); axins.set_yticks([])
    for sp in axins.spines.values():
        sp.set_edgecolor("#1B2A4A"); sp.set_linewidth(1.0)

    # --- Panel B: Step 2 — Contact-dependent planting (PW02, 4x on contacting pairs) ---
    ax = axes[1]
    m1 = (sim_p1.unit == 0) & (sim_p1.group == 1)
    xy1 = sim_p1.coords[m1]
    act_s = sim_p1.truth["act_send"][m1, 2]
    act_r = sim_p1.truth["act_recv"][m1, 2]
    bg = ~(act_s | act_r)
    ax.scatter(xy1[bg, 0], xy1[bg, 1], s=4, color="#DCDCDC", linewidths=0, label="Inactive cells")
    e_act = (sim_p1.unit[sim_p1.src] == 0) & (sim_p1.group[sim_p1.src] == 1) & (sim_p1.truth["y_edge"][:, 2] != 0)
    for s, d in zip(sim_p1.src[e_act], sim_p1.dst[e_act]):
        ax.plot([sim_p1.coords[s, 0], sim_p1.coords[d, 0]],
                [sim_p1.coords[s, 1], sim_p1.coords[d, 1]], color="#1B2A4A", lw=0.7, alpha=0.65)
    ax.scatter(xy1[act_s, 0], xy1[act_s, 1], s=12, color="#E15759", linewidths=0, zorder=3,
               label="Active sender (L ×4)")
    ax.scatter(xy1[act_r, 0], xy1[act_r, 1], s=12, color="#2A9D8F", linewidths=0, zorder=3,
               label="Active receiver (R ×4)")
    ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_aspect("equal")
    ax.set_xlabel("x (µm)"); ax.set_yticks([])
    ax.set_title("B. Step 2: Contact Planting (Pillar 1 & 3)\n(PW02 active edges y_edge=1, 70% active)")
    ax.legend(ncol=1, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.44),
              markerscale=1.4)

    # --- Panel C: Step 3 — Identical-layout communication niche (Pillar 2) ---
    ax = axes[2]
    m2 = (sim_p2.unit == 0) & (sim_p2.group == 1)
    xy2, ct2 = sim_p2.coords[m2], sim_p2.ct[m2]
    niche = sim_p2.truth["y_niche"][m2]
    ax.scatter(xy2[~niche, 0], xy2[~niche, 1], s=4, c=[CT_COLORS[c] for c in ct2[~niche]],
               alpha=0.25, linewidths=0, label="Outside niche (1×)")
    ax.scatter(xy2[niche, 0], xy2[niche, 1], s=9, c=[CT_COLORS[c] for c in ct2[niche]],
               alpha=0.95, linewidths=0, label="Planted niche (PW05/12 ×6)")
    # Outline approximate disk boundary from niche centroid & max radius
    cx, cy = xy2[niche, 0].mean(), xy2[niche, 1].mean()
    rad = np.linalg.norm(xy2[niche] - np.array([cx, cy]), axis=1).max()
    ax.add_patch(Circle((cx, cy), rad, fill=False, ec="#E15759", lw=1.6, ls="--",
                        label="25% disk (y_niche=1)"))
    ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_aspect("equal")
    ax.set_xlabel("x (µm)"); ax.set_yticks([])
    ax.set_title("C. Step 3: Pure Comm Niche (Pillar 2)\n(Ctrl & Case cell layout identical)")
    ax.legend(ncol=1, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.44),
              markerscale=1.4)

    # --- Panel D: Step 4 — NB counts & sparsity regimes (1x -> 0.3x -> 0.1x) ---
    ax = axes[3]
    for sim, lbl, col in [(sim_p1, "1× depth (baseline)", "#4E79A7"),
                          (sim_s03, "0.3× depth (~85% 0s)", "#F28E2B"),
                          (sim_s01, "0.1× depth (Visium HD/Xenium)", "#E15759")]:
        lr_e = sim.L.sum(1)[sim.src] + sim.R.sum(1)[sim.dst]
        bins = np.linspace(0, 60, 31)
        ax.hist(np.clip(lr_e, 0, 60), bins=bins, density=True, histtype="stepfilled",
                alpha=0.35, color=col, edgecolor=col, lw=1.3, label=lbl)
    ax.set_xlabel("LR UMI counts per directed edge [L_i ; R_j]")
    ax.set_ylabel("Density")
    ax.set_title("D. Step 4: NB Counts & Sparsity Stress\n(NB size=5, shared patient effects)")
    ax.legend(fontsize=7.2, frameon=False, loc="upper right")
    ax.text(0.97, 0.50,
            "16 pathways (4–6 LR pairs)\n8 shared receptors (~10%)\n300 background genes\n+ 30% / 50% gene dropout",
            transform=ax.transAxes, ha="right", va="center", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="#F5F7FA", ec="#CBD5E1"))

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.38, wspace=0.22)
    fig.text(
        0.5, 0.01,
        "How to read the numbers (representative examples):  "
        "A: 15% mixing = 300/2,000 cells reassigned across patches; k=6 = 6 nearest neighbors/cell (12k edges/slice).  "
        "B: L×4 / R×4 = 4× expected count in 70% of contacting sender–receiver cells (y_edge=1).\n"
        "C: 25% disk = ~500/2,000 Case cells in planted niche (y_niche=1, 6× PW05/12, identical cell layout to Control).  "
        "D: 0.1× depth = 10% baseline UMIs (~150 UMIs/cell, ~3 LR UMIs/edge); NB size=5 = overdispersion.",
        ha="center", va="bottom", fontsize=8.0, color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"),
    )
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Wrote:", [str(p) for p in out_paths])


if __name__ == "__main__":
    make_figure([
        HERE / "results_cellpair_harmonics" / "pi_figures" / "pi_fig9_sim_workflow.png",
        HERE / "results_sim_gt" / "fig_sim_workflow_toy.png",
    ])
