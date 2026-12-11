"""Figures for the ground-truth simulation benchmark (reads results_sim_gt/sim_gt_rows.csv).

  fig_sim_p1_mclr.png      Pillar 1: pathway FDP per scenario, power where changes are planted,
                           SRP AUROC; every estimator, seeds as points, mean as bar
  fig_sim_p2_niches.png    Pillar 2: F1 / precision / recall / AMI / ARI per Harmonics mode,
                           CSN cell fraction in the null; example Case slice (truth vs labels)
  fig_sim_p3_sparsity.png  Pillar 3: power, FDP, pathway AUROC and edge AUROC from the 1x
                           reference (planted_2pw_med) through depth and gene-panel stresses

Usage: python experiments/cellpair/plot_sim_gt_figures.py [--res DIR] [--example_seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_gt_generator as gen  # noqa: E402
import summarize_sim_gt as ssg  # noqa: E402

RES = HERE / "results_sim_gt"
PALETTE = ["#1B4965", "#4E79A7", "#E15759", "#2A9D8F", "#F28E2B", "#9C755F", "#B07AA1",
           "#76B7B2", "#EDC948", "#59A14F", "#FF9DA7", "#BAB0AC", "#1F3A5F", "#8C564B"]
EST_COLOR = dict(zip(ssg.P1_EST, PALETTE))
H_COLOR = {"harmonics_seedtopic": "#4E79A7", "harmonics_model_free": "#F28E2B",
           "harmonics_commot": "#2A9D8F", "harmonics_celltype": "#BAB0AC"}
P1_FDP_SCEN = gen.PILLARS[1]
P1_POW_SCEN = ["closure_trap", "planted_2pw_med", "planted_4pw_mixed"]
P3_ORDER = ["planted_2pw_med", "sparse_03x", "sparse_01x", "gene_drop_30", "gene_drop_50"]
P3_LABEL = {"planted_2pw_med": "1x", "sparse_03x": "depth 0.3x", "sparse_01x": "depth 0.1x",
            "gene_drop_30": "drop 30%", "gene_drop_50": "drop 50%"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _grouped(ax, df, scenarios, estimators, metric, colors, ylabel, ref=None):
    n = len(estimators)
    w = 0.8 / n
    for i, est in enumerate(estimators):
        labelled = False
        for j, sc in enumerate(scenarios):
            v = pd.to_numeric(df[(df.scenario == sc) & (df.estimator == est)][metric],
                              errors="coerce").dropna()
            x = j - 0.4 + w * (i + 0.5)
            if len(v):
                ax.bar(x, v.mean(), w, color=colors[est], alpha=0.85,
                       label=None if labelled else est)
                labelled = True
                ax.scatter(np.full(len(v), x), v, s=5, color="k", zorder=3, linewidths=0)
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(scenarios, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    if ref is not None:
        ax.axhline(ref, color="k", ls="--", lw=0.8)


def fig_p1(df: pd.DataFrame, out: Path):
    d = df[df.pillar == 1]
    est = [e for e in ssg.P1_EST if e in set(d.estimator)]
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    _grouped(axes[0], d, P1_FDP_SCEN, est, "pw_fdp", EST_COLOR, "pathway FDP (BH q<0.05)", 0.10)
    axes[0].set_title("Pillar 1: calibration under depth, composition and closure shifts")
    _grouped(axes[1], d, P1_POW_SCEN, est, "pw_power", EST_COLOR, "pathway power", 0.5)
    _grouped(axes[2], d, P1_POW_SCEN, est, "srp_auroc", EST_COLOR,
             "sender-receiver-pathway AUROC", 0.5)
    axes[0].legend(ncol=7, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.32))
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.14)
    fig.text(
        0.5, 0.01,
        "Reading the numbers (mean bar + seed dots, dashed line = threshold):  "
        "FDP = false-discovery proportion at BH q<0.05 (e.g., 0.10 = 10% of called pathways are false; target <=0.10);  "
        "power = fraction of planted pathways called with correct sign (e.g., 1.0 = all planted detected);  "
        "SRP AUROC = sender-receiver-pathway ranking accuracy (0.5 = random, 1.0 = perfect).",
        ha="center", va="bottom", fontsize=7.5, color="#334155",
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)


def _example_panel(axes, res: Path, scen: str, seed: int):
    rd = res / "runs" / f"{scen}_s{seed}"
    if not (rd / "harmonics_labels.npz").exists():
        for a in axes:
            a.axis("off")
        return
    prm = json.loads((rd / "sim_params.json").read_text())
    sim = gen.simulate(scen, seed, prm["n_patients"], prm["cells_per_slice"])
    lab = np.load(rd / "harmonics_labels.npz")
    m = (sim.unit == 0) & (sim.group == 1)
    xy = sim.coords[m]
    axes[0].scatter(xy[:, 0], xy[:, 1], s=2, c=np.where(sim.truth["y_niche"][m], "#E15759",
                                                         "#D9D9D9"), linewidths=0)
    axes[0].set_title("truth: planted niche")
    for a, mode in zip(axes[1:], ssg.P2_EST):
        L = lab[mode][m].astype(str)
        csn = np.char.startswith(L, "R")
        a.scatter(xy[:, 0], xy[:, 1], s=2, c=np.where(csn, H_COLOR[mode], "#D9D9D9"),
                  linewidths=0)
        a.set_title(f"{mode.replace('harmonics_', '')}: CSN cells")
    for a in axes:
        a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])


def fig_p2(df: pd.DataFrame, out: Path, res: Path, seed: int):
    d = df[df.pillar == 2]
    est = [e for e in ssg.P2_EST if e in set(d.estimator)]
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, :3])
    long = []
    for sc, tag in (("niche_pure_comm", "pure"), ("niche_comm_plus_noise", "noisy")):
        for m in ("f1", "precision", "recall", "ami", "ari"):
            long.append((f"{tag}\n{m}", sc, m))
    w = 0.8 / max(len(est), 1)
    for i, e in enumerate(est):
        for j, (lbl, sc, m) in enumerate(long):
            v = pd.to_numeric(d[(d.scenario == sc) & (d.estimator == e)][m], errors="coerce").dropna()
            x = j - 0.4 + w * (i + 0.5)
            if len(v):
                ax.bar(x, v.mean(), w, color=H_COLOR[e], label=e if j == 0 else None)
                ax.scatter(np.full(len(v), x), v, s=5, color="k", zorder=3, linewidths=0)
    ax.set_xticks(range(len(long)))
    ax.set_xticklabels([x[0] for x in long], fontsize=7)
    ax.set_title("Pillar 2: communication niches with identical cell-type layout")
    ax.legend(frameon=False, fontsize=7)
    ax2 = fig.add_subplot(gs[0, 3])
    _grouped(ax2, d, ["niche_null"], est, "csn_cell_frac", H_COLOR, "CSN cell fraction (null)", 0.10)
    axes = [fig.add_subplot(gs[1, k]) for k in range(4)]
    _example_panel(axes, res, "niche_pure_comm", seed)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.09)
    fig.text(
        0.5, 0.01,
        "Reading the numbers (bars = 5-seed mean, dots = seeds):  "
        "e.g., F1 = 0.92 means 92% harmonic precision/recall overlap between discovered CSN cells and the true 25% planted niche disk (y_niche);  "
        "CSN cell fraction (null) = fraction of Case cells miscalled when no niche exists (dashed line = 0.10 limit).",
        ha="center", va="bottom", fontsize=7.5, color="#334155",
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_p3(df: pd.DataFrame, out: Path):
    d = df[df.scenario.isin(P3_ORDER)]
    est = [e for e in ssg.P1_EST if e in set(d.estimator)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for a, (m, lbl, ref) in zip(axes, [("pw_power", "pathway power", 0.5),
                                       ("pw_fdp", "pathway FDP", 0.1),
                                       ("pw_auroc", "pathway AUROC", 0.5),
                                       ("edge_auroc", "edge AUROC (planted pairs)", 0.5)]):
        for e in est:
            ys, sds = [], []
            for sc in P3_ORDER:
                v = pd.to_numeric(d[(d.scenario == sc) & (d.estimator == e)][m], errors="coerce").dropna()
                ys.append(v.mean() if len(v) else np.nan)
                sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
            if np.isfinite(ys).any():
                a.errorbar(range(len(P3_ORDER)), ys, yerr=sds, color=EST_COLOR[e], marker="o",
                           ms=3, lw=1.2, capsize=2, label=e)
        a.axhline(ref, color="k", ls="--", lw=0.8)
        a.set_xticks(range(len(P3_ORDER)))
        a.set_xticklabels([P3_LABEL[s] for s in P3_ORDER], rotation=30, ha="right")
        a.set_title(lbl)
    axes[0].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle("Pillar 3: robustness to sequencing depth and gene-panel dropout")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    fig.text(
        0.5, 0.01,
        "Reading the numbers (mean ± sd over 5 seeds):  "
        "depth 0.1x = 10% baseline UMIs (~150 UMIs/cell); drop 50% = ~44% LR genes removed;  "
        "power 1.0 = 2/2 planted pathways called (BH q<0.05); FDP 0.10 = 10% false calls; "
        "edge AUROC 0.70 = 70% prob. a true active edge scores above an inactive edge of the same type pair.",
        ha="center", va="bottom", fontsize=7.3, color="#334155",
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=Path, default=RES)
    ap.add_argument("--example_seed", type=int, default=0)
    args = ap.parse_args(argv)
    df = pd.read_csv(args.res / "sim_gt_rows.csv")
    fig_p1(df, args.res / "fig_sim_p1_mclr.png")
    fig_p2(df, args.res / "fig_sim_p2_niches.png", args.res, args.example_seed)
    fig_p3(df, args.res / "fig_sim_p3_sparsity.png")
    print(f"wrote figures to {args.res}")


if __name__ == "__main__":
    main()
