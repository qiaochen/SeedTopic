#!/usr/bin/env python3
"""Generate a clean 3-panel UMAP of SeedTopic per-cell communication profiles on crc_wtx.

Panels:
  A. Ground-Truth Tissue Condition (REF vs CRC)
  B. Ground-Truth Major Cell Lineage (Epithelial, CAF/Fibroblast, Immune, Vascular)
  C. SeedTopic + Harmonics Inferred Program Regions (B0/B1 baseline, R0-R4 CRC niches)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import umap

ROOT = Path(__file__).resolve().parent / "results_cellpair_harmonics"
OUT = ROOT / "pi_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})


def map_lineage(ct_name: str) -> str:
    if ct_name.startswith("epi_"):
        return "Epithelial"
    if ct_name in ("CAF", "fibroblast", "SMC_myofib"):
        return "CAF / Fibroblast"
    if ct_name in ("endothelial", "lymphatic", "pericyte"):
        return "Vascular / Pericyte"
    return "Immune"


def main() -> None:
    z = np.load(ROOT / "crc_wtx" / "profiles.npz", allow_pickle=True)
    prof = z["prof_st_rate"].astype(np.float32)
    niche = z["niche"]
    ct_idx = z["ct"]
    type_names = [str(t) for t in z["type_names"]]
    lab_df = pd.read_csv(ROOT / "crc_wtx" / "harmonics_labels.csv.gz")
    harm_lab = lab_df["seedtopic_rate_sharp3"].astype(str).values

    # Keep valid REF and CRC cells with Harmonics labels
    valid = np.isin(niche, ["REF", "CRC"]) & np.isin(
        harm_lab, ["B0", "B1", "R0", "R1", "R2", "R3", "R4"]
    )
    idx_all = np.where(valid)[0]

    # Stratified subsample: 10,000 REF + 14,000 CRC = 24,000 cells
    rng = np.random.default_rng(42)
    idx_ref = idx_all[niche[idx_all] == "REF"]
    idx_crc = idx_all[niche[idx_all] == "CRC"]
    sel_ref = rng.choice(idx_ref, size=min(10000, len(idx_ref)), replace=False)
    sel_crc = rng.choice(idx_crc, size=min(14000, len(idx_crc)), replace=False)
    sel = np.concatenate([sel_ref, sel_crc])
    rng.shuffle(sel)

    X = prof[sel]
    # Power-sharpened (p=3) row-normalized SeedTopic communication profile (same input as Harmonics)
    row_sum = X.sum(axis=1, keepdims=True)
    X_norm = X / np.clip(row_sum, 1e-8, None)
    X_sharp = np.power(X_norm, 3.0)
    X_sharp = X_sharp / np.clip(X_sharp.sum(axis=1, keepdims=True), 1e-8, None)

    reducer = umap.UMAP(
        n_neighbors=30, min_dist=0.35, metric="cosine",
        random_state=42, low_memory=True
    )
    emb = reducer.fit_transform(X_sharp)

    cond_s = niche[sel]
    lin_s = np.array([map_lineage(type_names[i]) for i in ct_idx[sel]])
    lab_s = harm_lab[sel]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))

    # --- Panel A: Ground-Truth Tissue Condition ---
    ax = axes[0]
    for key, col, lbl in [
        ("REF", "#94A3B8", "Normal Reference (REF)"),
        ("CRC", "#D94F3D", "Colorectal Tumor (CRC)"),
    ]:
        m = cond_s == key
        ax.scatter(emb[m, 0], emb[m, 1], s=1.4, c=col, alpha=0.65, linewidths=0, rasterized=True)
    ax.set_title("A. Ground-Truth Condition", pad=8)
    ax.legend(
        handles=[
            mpatches.Patch(color="#94A3B8", label="Normal (REF)"),
            mpatches.Patch(color="#D94F3D", label="Tumor (CRC)"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=9.5
    )

    # --- Panel B: Ground-Truth Major Cell Lineage ---
    ax = axes[1]
    lin_specs = [
        ("Epithelial", "#2563EB"),
        ("CAF / Fibroblast", "#0F766E"),
        ("Immune", "#D97706"),
        ("Vascular / Pericyte", "#7C3AED"),
    ]
    for key, col in lin_specs:
        m = lin_s == key
        ax.scatter(emb[m, 0], emb[m, 1], s=1.4, c=col, alpha=0.65, linewidths=0, rasterized=True)
    ax.set_title("B. Ground-Truth Cell Lineage", pad=8)
    ax.legend(
        handles=[mpatches.Patch(color=c, label=k) for k, c in lin_specs],
        loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=9.2
    )

    # --- Panel C: SeedTopic + Harmonics Inferred Program Regions ---
    ax = axes[2]
    reg_specs = [
        ("B0", "#CBD5E1", "Baseline (B0/B1)"),
        ("B1", "#CBD5E1", None),
        ("R0", "#E11D48", "R0: MIF tumor"),
        ("R1", "#9F1239", "R1: MIF-high core"),
        ("R2", "#2563EB", "R2: CEACAM epi"),
        ("R3", "#D97706", "R3: FN1 interface"),
        ("R4", "#0F766E", "R4: COLLAGEN CAF"),
    ]
    for key, col, _ in reg_specs:
        m = lab_s == key
        if not np.any(m):
            continue
        ax.scatter(
            emb[m, 0], emb[m, 1],
            s=1.6 if key.startswith("R") else 1.1,
            c=col, alpha=0.78 if key.startswith("R") else 0.55,
            linewidths=0, rasterized=True
        )
    ax.set_title("C. SeedTopic Inferred Program Regions", pad=8)
    ax.legend(
        handles=[mpatches.Patch(color=c, label=lbl) for _, c, lbl in reg_specs if lbl],
        loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False, fontsize=8.8
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1", fontsize=9.5, color="#475569")
        ax.set_ylabel("UMAP 2", fontsize=9.5, color="#475569")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.8)

    fig.tight_layout(rect=[0, 0.12, 1, 1], w_pad=1.4)
    out_path = OUT / "pi_fig6_crc_umap.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved UMAP figure -> {out_path}")


if __name__ == "__main__":
    main()
