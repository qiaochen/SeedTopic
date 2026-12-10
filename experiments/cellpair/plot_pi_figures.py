#!/usr/bin/env python3
"""Generate clean, focused, single-message figures for the PI PowerPoint deck.

Every figure uses ONE universal differential estimator (`seedtopic_mclr`) across
all cohorts and emphasizes visual clarity, large readable typography, and zero
clutter.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results_cellpair_harmonics"
OUT = ROOT / "pi_figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean academic typography & palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

C_NAVY = "#1B365D"
C_TEAL = "#0F766E"
C_CORAL = "#D94F3D"
C_AMBER = "#D97706"
C_SLATE = "#64748B"
C_LIGHT = "#CBD5E1"
C_BLUE = "#2563EB"
C_PURPLE = "#7C3AED"


def fig1_crc_pairs() -> None:
    """Paired CRC (n=6): LOPO-validated Sender->Receiver calls + top 10 pairs."""
    pairs = pd.read_csv(ROOT / "crc_wtx" / "diff_pairs.csv.gz")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.0, 1.55]}
    )

    # Panel A: Count of LOPO-validated Sender -> Receiver x Pathway calls
    contrasts = ["CRC_vs_REF", "TVA_vs_REF"]
    labels = ["CRC vs REF\n(920 tests)", "TVA vs REF\n(2,260 tests)"]
    st_counts, mf_counts = [], []
    for c in contrasts:
        sub_st = pairs[(pairs["contrast"] == c) & (pairs["estimator"] == "seedtopic_mclr")]
        sub_mf = pairs[(pairs["contrast"] == c) & (pairs["estimator"] == "model_free")]
        st_counts.append(int((sub_st["call"] & sub_st["lopo_holds"]).sum()))
        mf_counts.append(int((sub_mf["call"] & sub_mf["lopo_holds"]).sum()))

    x = np.arange(len(contrasts))
    w = 0.34
    b1 = ax1.bar(x - w / 2, st_counts, w, color=C_NAVY, label="SeedTopic (mCLR)", zorder=3)
    b2 = ax1.bar(x + w / 2, mf_counts, w, color=C_LIGHT, edgecolor=C_SLATE,
                 linewidth=0.8, label="Raw L×R (model-free)", zorder=3)
    for rect, val in zip(b1, st_counts):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val}",
                 ha="center", va="bottom", fontweight="bold", fontsize=12, color=C_NAVY)
    for rect, val in zip(b2, mf_counts):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val}",
                 ha="center", va="bottom", fontweight="bold", fontsize=11, color=C_SLATE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.set_ylabel("LOPO-validated calls (BH q < 0.05)")
    ax1.set_ylim(0, max(st_counts) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(frameon=False, loc="upper right")
    ax1.set_title("A. Patient-replicated cell-pair discoveries", pad=10, loc="left")

    # Panel B: Top 10 positive LOPO-validated CRC_vs_REF pairs
    crc_st = pairs[
        (pairs["contrast"] == "CRC_vs_REF")
        & (pairs["estimator"] == "seedtopic_mclr")
        & (pairs["call"])
        & (pairs["lopo_holds"])
        & (pairs["logFC"] > 0)
    ].sort_values("logFC", ascending=False).head(10)

    pw_colors = {
        "MIF": C_CORAL,
        "MK": C_AMBER,
        "PTN": C_PURPLE,
        "COLLAGEN": C_TEAL,
        "ADGRG": C_BLUE,
        "THBS": "#059669",
    }
    crc_st = crc_st.iloc[::-1]
    y_pos = np.arange(len(crc_st))
    y_labels = [
        f"{r.sender} → {r.receiver}  [{r.program}]" for r in crc_st.itertuples()
    ]
    colors = [pw_colors.get(r.program, C_NAVY) for r in crc_st.itertuples()]

    ax2.barh(y_pos, crc_st["logFC"], height=0.66, color=colors, zorder=3)
    for yi, r in zip(y_pos, crc_st.itertuples()):
        ax2.text(r.logFC + 0.025, yi, f"+{r.logFC:.2f}", va="center",
                 fontsize=9.5, color="#1E293B", fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontsize=9.8)
    ax2.set_xlabel("logFC in CRC vs REF (SeedTopic mCLR, 6/6 patients consistent)")
    ax2.set_xlim(0, crc_st["logFC"].max() * 1.18)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_title("B. Top 10 CRC-enriched sender → receiver interactions", pad=10, loc="left")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "pi_fig1_crc_pairs.png", bbox_inches="tight")
    plt.close(fig)


def fig2_crc_harmonics() -> None:
    """Paired CRC: 5 Harmonics CSNs & independent NicheNet v2 downstream validation."""
    csn = pd.read_csv(ROOT / "crc_wtx" / "harmonics_csn_summary.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # Panel A: The 5 SeedTopic + Harmonics niches (share of CRC cells & patient replication)
    st = csn[csn["mode"] == "seedtopic_rate_sharp3"].copy().sort_values("csn")
    niche_desc = {
        "R0": "R0: MIF tumor",
        "R1": "R1: MIF-high core",
        "R2": "R2: CEACAM epithelial",
        "R3": "R3: FN1 interface",
        "R4": "R4: COLLAGEN CAF stroma",
    }
    niche_cols = {
        "R0": "#E11D48",
        "R1": "#9F1239",
        "R2": "#2563EB",
        "R3": "#D97706",
        "R4": "#0F766E",
    }
    st = st.iloc[::-1]
    y = np.arange(len(st))
    shares = st["crc_share"].values * 100.0
    cols = [niche_cols.get(c, C_NAVY) for c in st["csn"]]

    ax1.barh(y, shares, height=0.62, color=cols, zorder=3)
    for yi, r in zip(y, st.itertuples()):
        pct = r.crc_share * 100.0
        ax1.text(pct + 0.6, yi, f"{pct:.1f}%  ({r.patients_ge1pct} pts)",
                 va="center", fontsize=10, fontweight="bold", color="#1E293B")
    ax1.set_yticks(y)
    ax1.set_yticklabels([niche_desc.get(c, c) for c in st["csn"]], fontsize=10.5)
    ax1.set_xlabel("Share of CRC cells (%)")
    ax1.set_xlim(0, 31)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_title("A. 5 CRC-specific niches", pad=10, loc="left")

    # Panel B: Independent NicheNet v2 downstream target validation (-log10 p)
    methods = [
        ("seedtopic_rate_sharp3", "SeedTopic\n(sharp p=3)", C_NAVY),
        ("celltype_only", "Cell-type only\n(no CCC)", C_SLATE),
        ("model_free_sharp3", "Raw L×R\n(sharp p=3)", C_AMBER),
        ("model_free_thr0025", "Raw L×R\n(thr=0.025)", C_LIGHT),
    ]
    x_pos = np.arange(len(methods))
    for xi, (mode, label, color) in enumerate(methods):
        sub = csn[csn["mode"] == mode].dropna(subset=["top_prog_nichenet_p"])
        pvals = sub["top_prog_nichenet_p"].astype(float).values
        neglogp = -np.log10(np.clip(pvals, 1e-10, 1.0))
        n_sig = int((pvals < 0.01).sum())
        n_tot = len(pvals)
        jitter = np.linspace(-0.14, 0.14, max(n_tot, 1)) if n_tot > 1 else [0.0]
        ax2.scatter(
            xi + jitter[:n_tot], neglogp,
            s=85, color=color, edgecolor="#0F172A", linewidth=0.9, zorder=4
        )
        # Annotate fraction validated at p < 0.01
        ax2.text(
            xi, 3.38, f"{n_sig}/{n_tot}\n(p < 0.01)",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
            color=C_NAVY if mode == "seedtopic_rate_sharp3" else "#475569"
        )

    ax2.axhline(-np.log10(0.01), color=C_CORAL, linestyle="--", linewidth=1.2, zorder=2)
    ax2.text(3.45, -np.log10(0.01) + 0.06, "p = 0.01", color=C_CORAL,
             fontsize=9.5, ha="right", fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([m[1] for m in methods], fontsize=10.5)
    ax2.set_ylabel("NicheNet v2 downstream validation\n(-log10 p, strictly non-LR targets)")
    ax2.set_ylim(0, 3.95)
    ax2.set_xlim(-0.5, 3.55)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_title("B. NicheNet v2 downstream validation", pad=10, loc="left")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "pi_fig2_crc_harmonics.png", bbox_inches="tight")
    plt.close(fig)


def fig3_crc_spatial() -> None:
    """Paired CRC patient B-1970164-01-04: REF vs CRC spatial niche organization."""
    z = np.load(ROOT / "crc_wtx" / "profiles.npz", allow_pickle=True)
    coords = z["coords"]
    patient = z["patient"]
    niche = z["niche"]
    lab = pd.read_csv(ROOT / "crc_wtx" / "harmonics_labels.csv.gz")["seedtopic_rate_sharp3"].values

    pat = "B-1970164-01-04"
    palette = {
        "B0": "#E2E8F0",
        "B1": "#CBD5E1",
        "R0": "#E11D48",
        "R1": "#9F1239",
        "R2": "#2563EB",
        "R3": "#D97706",
        "R4": "#0F766E",
    }
    legend_items = [
        ("B0/B1", "#CBD5E1", "Shared baseline (B0/B1)"),
        ("R0", "#E11D48", "R0: MIF tumor"),
        ("R1", "#9F1239", "R1: MIF-high core"),
        ("R2", "#2563EB", "R2: CEACAM epithelial"),
        ("R3", "#D97706", "R3: FN1 tumor–stroma interface"),
        ("R4", "#0F766E", "R4: COLLAGEN CAF stroma"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7))
    boxes = [
        (axes[0], "REF", (10750, 11600, 2500, 3620), "Paired Normal Reference (REF, zoomed FOV)"),
        (axes[1], "CRC", (6080, 7220, 2000, 3140), "Colorectal Tumor (CRC, zoomed FOV)"),
    ]
    for ax, cond, (x0, x1, y0, y1), title in boxes:
        mask = (
            (patient == pat)
            & (niche == cond)
            & (coords[:, 0] >= x0) & (coords[:, 0] <= x1)
            & (coords[:, 1] >= y0) & (coords[:, 1] <= y1)
        )
        xy = coords[mask]
        lb = lab[mask]
        order = ["B0", "B1", "R4", "R2", "R0", "R1", "R3"]
        for key in order:
            m = lb == key
            if not np.any(m):
                continue
            ax.scatter(
                xy[m, 0], xy[m, 1],
                s=14 if key.startswith("R") else 12,
                c=palette[key], alpha=0.92 if key.startswith("R") else 0.78,
                linewidths=0, rasterized=True
            )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.9)
        ax.set_title(f"{title}\n(Patient {pat}, n = {mask.sum():,} cells)", pad=8, fontsize=11.5)

    handles = [
        mpatches.Patch(color=col, label=txt) for _, col, txt in legend_items
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, -0.05), fontsize=10.2
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1], w_pad=1.5)
    fig.savefig(OUT / "pi_fig3_crc_spatial.png", bbox_inches="tight")
    plt.close(fig)


def fig4_multicohort() -> None:
    """Cross-cohort generalization: xenium_pf (35 pts) & hcc_pd1 (7 pts) with seedtopic_mclr."""
    pf_pw = pd.read_csv(ROOT / "xenium_pf" / "diff_pathways.csv")
    hcc_pw = pd.read_csv(ROOT / "hcc_pd1" / "diff_pathways.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Panel A: xenium_pf Disease vs Control (seedtopic_mclr)
    pf = pf_pw[pf_pw["estimator"] == "seedtopic_mclr"].sort_values("logFC")
    y1 = np.arange(len(pf))
    c1 = [
        C_TEAL if (r.call and r.lopo_holds and r.logFC > 0)
        else (C_CORAL if (r.call and r.lopo_holds and r.logFC < 0) else C_LIGHT)
        for r in pf.itertuples()
    ]
    ax1.barh(y1, pf["logFC"], height=0.62, color=c1, zorder=3)
    ax1.axvline(0, color="#334155", linewidth=0.9)
    for yi, r in zip(y1, pf.itertuples()):
        star = " ★" if (r.call and r.lopo_holds) else ""
        offset = 0.012 if r.logFC >= 0 else -0.012
        ha = "left" if r.logFC >= 0 else "right"
        ax1.text(r.logFC + offset, yi, f"{r.logFC:+.2f}{star}", va="center",
                 ha=ha, fontsize=9.5, fontweight="bold" if star else "normal",
                 color="#1E293B")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(pf["program"], fontsize=10.5)
    ax1.set_xlim(-0.16, 0.58)
    ax1.set_xlabel("logFC in Pulmonary Fibrosis vs Control (SeedTopic mCLR)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_title("A. Xenium Pulmonary Fibrosis (35 pts, 1.11M cells)\n"
                  "★ = q < 0.05 & LOPO; Harmonics: 26/26 pts COLLAGEN niche",
                  pad=10, loc="left", fontsize=11.5)

    # Panel B: hcc_pd1 Responder vs Non-Responder (seedtopic_mclr, top 10 by |t_mod|)
    hcc = hcc_pw[hcc_pw["estimator"] == "seedtopic_mclr"].copy()
    hcc["abs_t"] = hcc["t_mod"].abs()
    hcc = hcc.sort_values("abs_t", ascending=False).head(10).sort_values("logFC")
    y2 = np.arange(len(hcc))
    c2 = [
        C_BLUE if (r.p < 0.05 and r.logFC > 0)
        else (C_CORAL if (r.p < 0.05 and r.logFC < 0) else C_LIGHT)
        for r in hcc.itertuples()
    ]
    ax2.barh(y2, hcc["logFC"], height=0.62, color=c2, zorder=3)
    ax2.axvline(0, color="#334155", linewidth=0.9)
    for yi, r in zip(y2, hcc.itertuples()):
        tag = f" (p={r.p:.3f})" if r.p < 0.05 else ""
        offset = 0.02 if r.logFC >= 0 else -0.02
        ha = "left" if r.logFC >= 0 else "right"
        ax2.text(r.logFC + offset, yi, f"{r.logFC:+.2f}{tag}", va="center",
                 ha=ha, fontsize=9.2, fontweight="bold" if tag else "normal",
                 color="#1E293B")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(hcc["program"], fontsize=10.5)
    ax2.set_xlim(-1.12, 0.52)
    ax2.set_xlabel("logFC in Responder vs Non-Responder (SeedTopic mCLR)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_title("B. HCC Anti-PD-1 Cohort (4 R vs 3 NR, WTX)\n"
                  "Harmonics: 4/4 Responder MHC-I/MK/APP niche (celltype: 0)",
                  pad=10, loc="left", fontsize=11.5)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT / "pi_fig4_multicohort.png", bbox_inches="tight")
    plt.close(fig)


def fig5_finest() -> None:
    """FineST Visium HD super-resolution benchmark (all 6 methods on pair matrix + spot-level recovery & Moran's I)."""
    ext_fn = pd.read_csv(ROOT / "external_ccc_multicohort" / "finest_P2CRC" / "finest_external_summary.csv").set_index("method")
    sr = pd.read_csv(ROOT / "finest_P2CRC" / "spatial_recovery.csv")
    mi = pd.read_csv(ROOT / "finest_P2CRC" / "morans_i.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.55), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: All 6 CCC methods (16 um -> FineST 8 um vs each method's own measured 8 um GT)
    res_labels = ["16 µm Visium HD\n(measured)", "FineST 8 µm\n(super-resolved)"]
    method_specs = [
        ("SeedTopic (theta)", "SeedTopic (θ)", C_NAVY, "o", 3.0, 9.0),
        ("commot_native", "COMMOT", C_TEAL, "s", 2.1, 7.0),
        ("Raw LxR (model_free)", "Raw L×R", C_CORAL, "^", 2.1, 7.2),
        ("cellchat_native", "CellChat v2", "#6366F1", "D", 1.9, 6.5),
        ("cpdb_native", "CellPhoneDB", C_SLATE, "v", 1.9, 6.8),
        ("liana_native", "LIANA+", C_AMBER, "P", 1.9, 7.2),
    ]
    x = np.array([0.0, 1.0])
    # Careful vertical label offsets at x=1 to avoid any overlap
    right_y_nudge = {
        "SeedTopic (theta)": +0.005,
        "commot_native": +0.014,
        "Raw LxR (model_free)": -0.008,
        "cellchat_native": -0.012,
        "cpdb_native": -0.016,
        "liana_native": +0.000,
    }
    left_y_nudge = {
        "SeedTopic (theta)": -0.025,
        "commot_native": +0.022,
        "Raw LxR (model_free)": +0.022,
        "cellchat_native": -0.024,
        "cpdb_native": -0.024,
        "liana_native": +0.024,
    }
    for key, label, col, mk, lw, ms in method_specs:
        r16 = float(ext_fn.loc[key, "pearson_16um_vs_8umGT"])
        rfn = float(ext_fn.loc[key, "pearson_finest_vs_8umGT"])
        sfn = float(ext_fn.loc[key, "spearman_finest_vs_8umGT"])
        ax1.plot(x, [r16, rfn], marker=mk, markersize=ms, linewidth=lw, color=col,
                 zorder=5 if key == "SeedTopic (theta)" else 4)
        ax1.text(-0.04, r16 + left_y_nudge[key], f"{r16:.2f}", ha="right", va="center",
                 fontsize=8.6, fontweight="bold" if key == "SeedTopic (theta)" else "normal", color=col)
        ax1.text(1.04, rfn + right_y_nudge[key], f"{label}: {rfn:.3f} (ρ={sfn:.2f})",
                 ha="left", va="center", fontsize=8.8,
                 fontweight="bold" if key == "SeedTopic (theta)" else "normal", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(res_labels, fontsize=10.5)
    ax1.set_xlim(-0.24, 1.88)
    ax1.set_ylim(0.28, 1.00)
    ax1.set_ylabel("Pearson r vs own measured 8 µm GT\n(sender→receiver×pathway matrix)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_title("A. All 6 CCC methods: 16 µm → FineST 8 µm recovery", pad=10, loc="left")

    # Panel B: Spatial communication map recovery (FineST 8 um vs 8 um GT) & Moran's I
    sr_f = sr[sr["input"] == "finest_P2_imputed"]
    st_r = float(sr_f[sr_f["estimator"] == "seedtopic_prop"]["pearson"].mean())
    mf_r = float(sr_f[sr_f["estimator"] == "model_free"]["pearson"].mean())

    mi_8 = mi[mi["dataset"] == "finest_P2_008um"]
    st_m = float(mi_8[mi_8["estimator"] == "seedtopic_prop"]["morans_i"].mean())
    mf_m = float(mi_8[mi_8["estimator"] == "model_free"]["morans_i"].mean())

    metrics = ["Spatial Map Recovery\n(FineST 8 µm vs GT,\nmean Pearson r)", "Spatial Coherence\n(Measured 8 µm GT,\nmean Moran's I)"]
    st_vals = [st_r, st_m]
    mf_vals = [mf_r, mf_m]
    xm = np.arange(len(metrics))
    w = 0.34
    b1 = ax2.bar(xm - w / 2, st_vals, w, color=C_NAVY, label="SeedTopic (θ)", zorder=3)
    b2 = ax2.bar(xm + w / 2, mf_vals, w, color=C_CORAL, alpha=0.85, label="Raw L×R (model-free)", zorder=3)
    for rect, v in zip(b1, st_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.02, f"{v:.3f}",
                 ha="center", va="bottom", fontweight="bold", fontsize=11, color=C_NAVY)
    for rect, v in zip(b2, mf_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.02, f"{v:.3f}",
                 ha="center", va="bottom", fontweight="bold", fontsize=11, color=C_CORAL)

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=10.2)
    ax2.set_ylim(0, 0.92)
    ax2.set_ylabel("Mean score across 13 shared pathways")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax2.set_title("B. Spot-level map recovery & coherence (100k spots)", pad=10, loc="left")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "pi_fig5_finest.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig1_crc_pairs()
    fig2_crc_harmonics()
    fig3_crc_spatial()
    fig4_multicohort()
    fig5_finest()
    print(f"Saved 5 clean PI figures to {OUT}")


if __name__ == "__main__":
    main()
