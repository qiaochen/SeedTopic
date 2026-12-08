"""Generate publication-ready figures summarising all 4 SeedTopic Cell-Pair + Harmonics tracks:
  - Fig 1: crc_wtx Harmonics CSN NicheNet v2 validation + top LOPO-validated sender -> receiver calls
  - Fig 2: xenium_pf (1.11M cells, 35 patients) pathway & sender -> receiver replication
  - Fig 3: FineST Visium HD (P2CRC) 16um vs FineST-imputed 8um vs measured 8um benchmark

Usage:
  python experiments/cellpair/plot_cellpair_harmonics_figures.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results_cellpair_harmonics"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def make_fig1_crc():
    csn = pd.read_csv(RES / "crc_wtx" / "harmonics_csn_summary.csv")
    pairs = pd.read_csv(RES / "crc_wtx" / "diff_pairs.csv.gz")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Harmonics CSN NicheNet v2 target validation t-statistic across all 5 modes
    mode_order = ["seedtopic_rate_sharp3", "seedtopic_rate_thr0025", "celltype_only",
                  "model_free_sharp3", "model_free_thr0025"]
    mode_labels = {
        "seedtopic_rate_sharp3": "SeedTopic (sharp3)\n5/5 p<0.005",
        "seedtopic_rate_thr0025": "SeedTopic (thr0.025)\n3/4 p<0.05",
        "celltype_only": "Celltype-only\n2/7 p<0.01",
        "model_free_sharp3": "model_free (sharp3)\n1/2 p<0.01",
        "model_free_thr0025": "model_free (thr0.025)\n0/8 p<0.01",
    }
    colors = {
        "seedtopic_rate_sharp3": "#1f77b4",
        "seedtopic_rate_thr0025": "#5fa2ce",
        "celltype_only": "#7f7f7f",
        "model_free_sharp3": "#ff7f0e",
        "model_free_thr0025": "#ffbb78",
    }
    sub = csn.dropna(subset=["top_prog_nichenet_t"]).copy()
    y_pos = np.arange(len(mode_order))
    ax1.axvline(0, color="#aaaaaa", lw=0.8, ls="--")
    # p=0.01 one-sided t threshold for df=5 (~3.36)
    ax1.axvline(3.36, color="#d62728", lw=1.0, ls=":", label="p = 0.01 (df=5)")
    for i, m in enumerate(mode_order):
        g = sub[sub["mode"] == m].sort_values("top_prog_nichenet_t")
        if g.empty:
            continue
        offsets = np.linspace(-0.22, 0.22, len(g)) if len(g) > 1 else [0.0]
        for off, row in zip(offsets, g.itertuples()):
            sig = row.top_prog_nichenet_p < 0.01
            ax1.scatter(row.top_prog_nichenet_t, i + off, s=75 if sig else 45,
                        color=colors[m], edgecolor="black" if sig else "none", linewidth=0.9, zorder=3)
            if m == "seedtopic_rate_sharp3":
                prog = str(row.top_seedtopic_programs).split(" ")[0]
                ax1.text(row.top_prog_nichenet_t + 0.22, i + off, f"{row.csn}: {prog} (p={row.top_prog_nichenet_p:.4f})",
                         va="center", fontsize=7.8, color="#103b5c")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([mode_labels[m] for m in mode_order], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-10.5, 11.5)
    ax1.set_xlabel("Independent NicheNet v2 target activation t-stat (CSN vs Basic, paired across CRC pts)")
    ax1.set_title("A. Harmonics CRC-Specific Niches: NicheNet Validation")
    ax1.legend(loc="lower left", frameon=False, fontsize=8.5)

    # Panel B: Top 15 positive LOPO-validated seedtopic_rate CRC_vs_REF sender -> receiver calls
    top = pairs[(pairs.estimator == "seedtopic_rate") & (pairs.contrast == "CRC_vs_REF")
                & pairs.call & pairs.lopo_holds & (pairs.logFC > 0)].sort_values("t_mod", ascending=False).head(15)
    labels = [f"{r.sender} -> {r.receiver} ({r.program})" for r in top.itertuples()]
    y = np.arange(len(top))
    prog_col = {"MIF": "#d62728", "COLLAGEN": "#1f77b4", "ADGRG": "#2ca02c", "APP": "#9467bd", "THBS": "#8c564b"}
    c_bars = [prog_col.get(p, "#17becf") for p in top["program"]]
    ax2.barh(y, top["t_mod"], color=c_bars, alpha=0.88, height=0.68)
    for yi, r in zip(y, top.itertuples()):
        ax2.text(r.t_mod + 0.1, yi, f"+{r.logFC:.2f} ({r.n_same_sign}/6)", va="center", fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, top["t_mod"].max() * 1.25)
    ax2.set_xlabel("Moderated paired t-statistic (CRC vs REF, within sender->receiver pair)")
    ax2.set_title("B. Top LOPO-Validated CRC Pairs (seedtopic_rate: 105 pos vs model_free: 1)")

    fig.tight_layout()
    out = FIG / "fig1_crc_harmonics_csn_validation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig2_xenium_pf():
    pw = pd.read_csv(RES / "xenium_pf" / "diff_pathways.csv")
    pairs = pd.read_csv(RES / "xenium_pf" / "diff_pairs.csv.gz")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Pathway-level t_mod across 8 pathways comparing 3 estimators
    progs = pw[pw.estimator == "seedtopic_rate"].sort_values("t_mod", ascending=False)["program"].tolist()
    x = np.arange(len(progs))
    w = 0.26
    est_meta = [
        ("seedtopic_rate", "SeedTopic (NB-rate)", "#1f77b4", -w),
        ("model_free", "model_free", "#ff7f0e", 0.0),
        ("seedtopic_prop", "SeedTopic (simplex)", "#aec7e8", w),
    ]
    ax1.axhline(0, color="#666666", lw=0.8)
    for est, lbl, col, dx in est_meta:
        g = pw[pw.estimator == est].set_index("program").loc[progs]
        ax1.bar(x + dx, g["t_mod"], width=w, label=lbl, color=col, edgecolor="none")
    ax1.set_xticks(x)
    ax1.set_xticklabels(progs, rotation=30, ha="right", fontsize=8.8)
    ax1.set_ylabel("Moderated two-sample t-stat (26 Disease vs 9 Control pts)")
    ax1.set_title("A. xenium_pf (1.11M cells): Simplex Closure Fixed by NB-Rate")
    ax1.legend(frameon=False, fontsize=8.5)

    # Panel B: Sender -> Receiver LOPO calls breakdown + top 12 fibrotic pairs
    top = pairs[(pairs.estimator == "seedtopic_rate") & pairs.call & pairs.lopo_holds & (pairs.logFC > 0)]
    top12 = top.sort_values("t_mod", ascending=False).head(12)
    labels = [f"{r.sender} -> {r.receiver} ({r.program})" for r in top12.itertuples()]
    y = np.arange(len(top12))
    pcol = {"MHC-II": "#1f77b4", "CXCL": "#2ca02c", "CCL": "#ff7f0e", "SPP1": "#d62728", "CD86": "#9467bd", "COLLAGEN": "#8c564b"}
    ax2.barh(y, top12["t_mod"], color=[pcol.get(p, "#17becf") for p in top12["program"]], alpha=0.88, height=0.68)
    for yi, r in zip(y, top12.itertuples()):
        ax2.text(r.t_mod + 0.12, yi, f"+{r.logFC:.2f}", va="center", fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, top12["t_mod"].max() * 1.18)
    ax2.set_xlabel("Moderated t-statistic (Disease vs Control, within pair)")
    ax2.set_title("B. Top LOPO-Validated PF Pairs (seedtopic_rate: 710 pos vs model_free: 355)")

    fig.tight_layout()
    out = FIG / "fig2_xenium_pf_replication.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig3_finest():
    pm = pd.read_csv(RES / "finest_P2CRC" / "pair_matrix_recovery.csv")
    sp = pd.read_csv(RES / "finest_P2CRC" / "spatial_recovery.csv")
    mi = pd.read_csv(RES / "finest_P2CRC" / "morans_i.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    ests = ["seedtopic_prop", "seedtopic_rate", "model_free"]
    est_lbl = {"seedtopic_prop": "SeedTopic\n(prop)", "seedtopic_rate": "SeedTopic\n(NB-rate)", "model_free": "model_free"}
    x = np.arange(len(ests))
    w = 0.34

    # Panel A: Sender -> Receiver matrix recovery (Pearson vs 8um GT)
    ax = axes[0]
    for dx, inp, lbl, col in [(-w / 2, "finest_P2_016um", "16 um raw", "#aec7e8"),
                              (w / 2, "finest_P2_imputed", "FineST 8 um imputed", "#1f77b4")]:
        vals = [float(pm[(pm.input == inp) & (pm.estimator == e)]["pearson"].iloc[0]) for e in ests]
        bars = ax.bar(x + dx, vals, width=w, label=lbl, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([est_lbl[e] for e in ests], fontsize=8.8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Pearson r vs measured 8 um GT")
    ax.set_title("A. Sender->Receiver Matrix Recovery")
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")

    # Panel B: Spatial communication map recovery (Pearson across 100k spots)
    ax = axes[1]
    sp_m = sp.groupby(["input", "estimator"], as_index=False)["pearson"].mean()
    for dx, inp, lbl, col in [(-w / 2, "finest_P2_016um", "16 um raw", "#ffbb78"),
                              (w / 2, "finest_P2_imputed", "FineST 8 um imputed", "#ff7f0e")]:
        vals = [float(sp_m[(sp_m.input == inp) & (sp_m.estimator == e)]["pearson"].iloc[0]) for e in ests]
        bars = ax.bar(x + dx, vals, width=w, label=lbl, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([est_lbl[e] for e in ests], fontsize=8.8)
    ax.set_ylim(0, 0.58); ax.set_ylabel("Mean Pearson r across 13 pathways (100k spots)")
    ax.set_title("B. Spatial Map Recovery vs 8 um GT")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Panel C: Spatial autocorrelation (Moran's I)
    ax = axes[2]
    mi_m = mi.groupby(["dataset", "estimator"], as_index=False)["morans_i"].mean()
    w3 = 0.25
    for dx, ds, lbl, col in [(-w3, "finest_P2_016um", "16 um", "#98df8a"),
                             (0.0, "finest_P2_imputed", "FineST 8 um", "#2ca02c"),
                             (w3, "finest_P2_008um", "Measured 8 um", "#145a14")]:
        vals = [float(mi_m[(mi_m.dataset == ds) & (mi_m.estimator == e)]["morans_i"].iloc[0]) for e in ests]
        bars = ax.bar(x + dx, vals, width=w3, label=lbl, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([est_lbl[e] for e in ests], fontsize=8.8)
    ax.set_ylim(0, 0.92); ax.set_ylabel("Mean Moran's I (k=6 spatial graph)")
    ax.set_title("C. Spatial Coherence Across Resolutions")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.tight_layout()
    out = FIG / "fig3_finest_visium_hd.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4_crc_spatial_maps(patient_id: str = "B-1970164-01-04"):
    z = np.load(RES / "crc_wtx" / "profiles.npz", allow_pickle=True)
    labs = pd.read_csv(RES / "crc_wtx" / "harmonics_labels.csv.gz")
    pat = z["patient"].astype(str)
    niche = z["niche"].astype(str)
    coords = z["coords"]
    Y_nn = z["Y_nn"]
    nn_pws = [str(x) for x in z["nn_pws"]]

    m = (pat == patient_id) & (niche == "CRC")
    xy = coords[m]
    st_lab = labs.loc[m, "seedtopic_rate_sharp3"].astype(str).to_numpy(dtype=str)
    ct_lab = labs.loc[m, "celltype_only"].astype(str).to_numpy(dtype=str)

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 10.6))

    # Panel A: SeedTopic (sharp3) Harmonics CSNs
    ax = axes[0, 0]
    st_palette = {
        "B0": ("#e0e0e0", "Basic (B0/B1)"), "B1": ("#e0e0e0", None),
        "R0": ("#ff9896", "R0: MIF tumor (p=0.0014)"),
        "R1": ("#d62728", "R1: MIF-high core (p=0.0012)"),
        "R2": ("#9467bd", "R2: CEACAM epi (p=0.0009)"),
        "R3": ("#ff7f0e", "R3: FN1 interface (p=0.0048)"),
        "R4": ("#1f77b4", "R4: COLLAGEN CAF (p=0.0022)"),
    }
    for k in ["B0", "B1", "R0", "R1", "R2", "R3", "R4"]:
        mk = st_lab == k
        if not mk.any():
            continue
        col, lbl = st_palette[k]
        ax.scatter(xy[mk, 0], xy[mk, 1], s=1.4, c=col, label=lbl, rasterized=True, linewidths=0)
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"A. SeedTopic (sharp3) + Harmonics CSNs ({patient_id} CRC)")
    ax.legend(loc="upper right", markerscale=5.5, frameon=True, framealpha=0.88, fontsize=7.8)

    # Panel B: Celltype-only Harmonics CSNs
    ax = axes[0, 1]
    ct_cols = {"R0": "#d62728", "R1": "#aec7e8", "R2": "#2ca02c", "R3": "#ff7f0e",
               "R4": "#8c564b", "R5": "#1f77b4", "R6": "#9467bd"}
    is_basic = np.char.startswith(ct_lab, "B")
    ax.scatter(xy[is_basic, 0], xy[is_basic, 1], s=1.4, c="#e0e0e0", label="Basic (B*)", rasterized=True, linewidths=0)
    for k in sorted(ct_cols):
        mk = ct_lab == k
        if mk.any():
            ax.scatter(xy[mk, 0], xy[mk, 1], s=1.4, c=ct_cols[k], label=k, rasterized=True, linewidths=0)
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"B. Celltype-Only Harmonics CSNs ({patient_id} CRC)")
    ax.legend(loc="upper right", markerscale=5.5, frameon=True, framealpha=0.88, fontsize=7.8, ncol=2)

    # Panel C & D: Independent NicheNet v2 downstream target activation (non-LR genes)
    for ax, pw, panel_lbl in [
        (axes[1, 0], "COLLAGEN", "C. Independent NicheNet COLLAGEN Targets (matches R4)"),
        (axes[1, 1], "CEACAM", "D. Independent NicheNet CEACAM Targets (matches R2)"),
    ]:
        vals = Y_nn[m, nn_pws.index(pw)]
        lo, hi = np.quantile(vals, [0.05, 0.98])
        sc = ax.scatter(xy[:, 0], xy[:, 1], s=1.4, c=np.clip(vals, lo, hi), cmap="magma",
                        rasterized=True, linewidths=0)
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(panel_lbl)
        cb = fig.colorbar(sc, ax=ax, fraction=0.036, pad=0.02)
        cb.ax.tick_params(labelsize=7.5)

    fig.tight_layout()
    out = FIG / "fig4_crc_spatial_csn_maps.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_fig1_crc()
    make_fig2_xenium_pf()
    make_fig3_finest()
    make_fig4_crc_spatial_maps()
