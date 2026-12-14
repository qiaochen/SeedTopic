#!/usr/bin/env python3
"""Generate publication-grade per-program & per-pathway bar-chart figures and PowerPoint decks.

Outputs:
  1. experiments/gene_programs/figures_report/*.png
  2. experiments/gene_programs/SeedTopic_Gene_Programs_Report.pptx
  3. experiments/pathways/figures_report/*.png
  4. experiments/pathways/SeedTopic_Signaling_Pathways_Report.pptx
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
for p in (
    ROOT,
    ROOT / "experiments" / "gene_programs",
    ROOT / "experiments" / "pathways",
    ROOT / "experiments" / "shared_spatial",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_kb_universal as eku
import run_real_pathways as rpw
from auto_select_readout import compute_seedtopic_readout

# ---------------------------------------------------------------------------
# Styling & Palette
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x00, 0x7A, 0x7A)
SLATE = RGBColor(0x4A, 0x55, 0x68)
LIGHT_BG = RGBColor(0xF5, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xD8, 0xDF, 0xE8)

METHOD_COLORS = {
    "seedtopic": "#1B365D",
    "seedtopic_auto": "#008B8B",
    "score_genes": "#E69F00",
    "aucell": "#56B4E9",
    "ucell": "#CC79A7",
    "nmf": "#9E9E9E",
    "nichecompass": "#D55E00",
    "spectra": "#009E73",
    "progeny_ulm": "#8C564B",
    "progeny_mlm": "#B5A642",
    "ssgsea": "#7B68EE",
}

METHOD_LABELS = {
    "seedtopic": "SeedTopic (proportion)",
    "seedtopic_auto": "SeedTopic (auto)",
    "score_genes": "ScoreGenes",
    "aucell": "AUCell",
    "ucell": "UCell",
    "nmf": "NMF",
    "nichecompass": "NicheCompass",
    "spectra": "Spectra",
    "progeny_ulm": "PROGENy-ULM",
    "progeny_mlm": "PROGENy-MLM",
    "ssgsea": "ssGSEA",
}

GP_BASELINES = ["score_genes", "aucell", "ucell", "nmf", "nichecompass", "spectra"]
PW_BASELINES = ["progeny_ulm", "progeny_mlm", "ssgsea", "score_genes", "aucell", "ucell", "nichecompass", "spectra"]


# ---------------------------------------------------------------------------
# Data Loading & Exact Per-Program / Per-Pathway Auto Readout Evaluation
# ---------------------------------------------------------------------------
def _row_by_method(json_path: Path) -> dict[str, dict]:
    d = json.loads(json_path.read_text())
    return {r["method"]: r for r in d["rows"]}


def _gp_subset_mask(ds: str, adata) -> np.ndarray | None:
    if ds == "perturbmap":
        grp = adata.obs["ko_group"].astype(str).to_numpy()
        return grp != "Normal"
    return None


def _pw_subset_mask(ds: str, adata, contrast: str) -> np.ndarray | None:
    if ds == "perturbmap":
        grp = adata.obs["ko_group"].astype(str).to_numpy()
        if contrast == "ko":
            return grp != "Normal"
        if contrast == "tn":
            return np.isin(grp, ["WT_tumor", "Normal"])
    return None


def compute_gp_real_tables() -> dict:
    """Return nested dict[ds][task][method] -> full per-program metric row, plus auto decision."""
    ext_dirs = {
        "perturbmap": ROOT / "experiments/gene_programs/results_perturbmap",
        "gbm": ROOT / "experiments/gene_programs/results_gbm",
        "hcc_pd1": ROOT / "experiments/gene_programs/results_hcc_pd1",
        "vhd_crc": ROOT / "experiments/gene_programs/results_vhd_crc",
        "xenium_pf": ROOT / "experiments/gene_programs/results_xenium_pf",
    }
    st_dir = ROOT / "experiments/gene_programs/results_sgcn_auto_real"
    out = {}
    for ds, edir in ext_dirs.items():
        adata, hm, build_fn, eval_fn = eku._load_gp_bundle(ds)
        sub_mask = _gp_subset_mask(ds, adata)
        out[ds] = {}
        for task in ("full", "drop50"):
            ext_rows = _row_by_method(edir / f"metrics_{task}.json")
            st_rows = _row_by_method(st_dir / f"{ds}_{task}.json")
            prop_row = st_rows["fixed_b3_unseeded_simplex_sp6"]

            theta = np.load(st_dir / "thetas" / f"theta_fixed_b3_unseeded_{ds}_{task}.npy")
            seeds_obs, heldout = build_fn(hm, task=task, seed=0)
            prog_names = sorted(seeds_obs.keys())
            dec = compute_seedtopic_readout(
                theta, adata, n_seeded=len(prog_names), readout="auto", subset_mask=sub_mask,
            )
            if dec.readout == "proportion":
                auto_row = dict(prop_row)
            else:
                res = SimpleNamespace(
                    method="seedtopic_auto",
                    usage=dec.usage,
                    beta=None,
                    loadings=None,
                    runtime_s=prop_row.get("runtime_s", 0.0),
                    program_names=prog_names,
                )
                auto_row = eval_fn(res, adata, seeds_obs, heldout, task=task)

            merged = {"seedtopic": prop_row, "seedtopic_auto": auto_row}
            for m in GP_BASELINES:
                merged[m] = ext_rows[m]
            out[ds][task] = {
                "rows": merged,
                "auto_readout": dec.readout,
                "med_bg": dec.median_bg,
                "iqr_bg": dec.iqr_bg,
                "pc1_alr": dec.pc1_alr,
            }
    return out


def compute_pw_real_tables() -> dict:
    """Return nested dict[ds][task] -> rows + auto decisions (KO & TN separated for Perturb-map)."""
    ext_dir = ROOT / "experiments/pathways/results_real_pathways"
    st_dir = ROOT / "experiments/pathways/results_sgcn_auto_real"
    out = {}
    for ds in ("perturbmap", "hcc_pd1", "gbm"):
        adata, seeds_full, W_full, names = rpw.load_real_pathway_adata(ds, n_hvg=2000)
        out[ds] = {}
        for task in ("full", "drop50"):
            ext_rows = _row_by_method(ext_dir / f"{ds}_{task}.json")
            st_rows = _row_by_method(st_dir / f"{ds}_{task}.json")
            prop_row = st_rows["fixed_b3_unseeded_simplex_sp6"]

            theta = np.load(st_dir / "thetas" / f"theta_fixed_b3_unseeded_{ds}_{task}.npy")
            seeds_obs, _, heldout = rpw.apply_task_split(adata, seeds_full, W_full, names, task, seed=0)

            if ds == "perturbmap":
                dec_ko = compute_seedtopic_readout(
                    theta, adata, n_seeded=len(names), readout="auto",
                    subset_mask=_pw_subset_mask(ds, adata, "ko"),
                )
                dec_tn = compute_seedtopic_readout(
                    theta, adata, n_seeded=len(names), readout="auto",
                    subset_mask=_pw_subset_mask(ds, adata, "tn"),
                )
                # Build combined auto_row where KO keys use dec_ko and TN keys use dec_tn
                row_ko = dict(prop_row) if dec_ko.readout == "proportion" else rpw.evaluate_real_pathways(
                    ds, SimpleNamespace(method="seedtopic_auto", usage=dec_ko.usage, beta=None, loadings=None, runtime_s=0.0, program_names=names),
                    adata, seeds_obs, heldout, names, task,
                )
                row_tn = dict(prop_row) if dec_tn.readout == "proportion" else rpw.evaluate_real_pathways(
                    ds, SimpleNamespace(method="seedtopic_auto", usage=dec_tn.usage, beta=None, loadings=None, runtime_s=0.0, program_names=names),
                    adata, seeds_obs, heldout, names, task,
                )
                auto_row = dict(row_ko)
                for k, v in row_tn.items():
                    if k.startswith("Tumor_Normal__") or k == "mean_tn_auroc":
                        auto_row[k] = v
                auto_meta = {
                    "ko": (dec_ko.readout, dec_ko.median_bg, dec_ko.iqr_bg, dec_ko.pc1_alr),
                    "tn": (dec_tn.readout, dec_tn.median_bg, dec_tn.iqr_bg, dec_tn.pc1_alr),
                }
                auto_readout = f"KO:{dec_ko.readout}, TN:{dec_tn.readout}"
            else:
                dec = compute_seedtopic_readout(theta, adata, n_seeded=len(names), readout="auto")
                if dec.readout == "proportion":
                    auto_row = dict(prop_row)
                else:
                    res = SimpleNamespace(
                        method="seedtopic_auto", usage=dec.usage, beta=None, loadings=None,
                        runtime_s=prop_row.get("runtime_s", 0.0), program_names=names,
                    )
                    auto_row = rpw.evaluate_real_pathways(ds, res, adata, seeds_obs, heldout, names, task)
                auto_meta = {"all": (dec.readout, dec.median_bg, dec.iqr_bg, dec.pc1_alr)}
                auto_readout = dec.readout

            merged = {"seedtopic": prop_row, "seedtopic_auto": auto_row}
            for m in PW_BASELINES:
                merged[m] = ext_rows[m]
            out[ds][task] = {
                "rows": merged,
                "auto_readout": auto_readout,
                "auto_meta": auto_meta,
            }
    return out


# ---------------------------------------------------------------------------
# Generic Grouped Bar-Chart Helper
# ---------------------------------------------------------------------------
def plot_grouped_bars(
    ax: plt.Axes,
    items: list[tuple[str, str]],  # [(display_label, json_key), ...]
    rows: dict[str, dict],
    methods: list[str],
    title: str,
    ylabel: str = "AUROC",
    ylim: tuple[float, float] = (0.0, 1.05),
    chance_line: float | None = 0.50,
    auto_hatched: bool = False,
    highlight_mean_last: bool = True,
    show_values_on: tuple[str, ...] = ("seedtopic", "seedtopic_auto"),
):
    n_groups = len(items)
    n_methods = len(methods)
    x = np.arange(n_groups)
    total_w = 0.82
    bw = total_w / n_methods

    if highlight_mean_last and n_groups >= 2:
        ax.axvspan(n_groups - 1.5, n_groups - 0.5, color="#EEF2F7", zorder=0)
        ax.axvline(n_groups - 1.5, color="#9AA5B1", linestyle=":", linewidth=1.0, zorder=1)

    if chance_line is not None:
        ax.axhline(chance_line, color="#888888", linestyle="--", linewidth=0.9, zorder=1)

    for mi, m in enumerate(methods):
        vals = [float(rows[m].get(k, np.nan)) for _, k in items]
        offset = (mi - (n_methods - 1) / 2.0) * bw
        hatch = "///" if (m == "seedtopic_auto" and auto_hatched) else None
        ec = "#111111" if m in ("seedtopic", "seedtopic_auto") else "white"
        lw = 0.8 if m in ("seedtopic", "seedtopic_auto") else 0.4
        bars = ax.bar(
            x + offset, vals, width=bw * 0.92,
            color=METHOD_COLORS[m], label=METHOD_LABELS[m],
            edgecolor=ec, linewidth=lw, hatch=hatch, zorder=3,
        )
        if m in show_values_on:
            for gi, (b, v) in enumerate(zip(bars, vals)):
                if not np.isfinite(v):
                    continue
                # Avoid colliding identical labels when seedtopic_auto == seedtopic
                if m == "seedtopic_auto" and "seedtopic" in show_values_on:
                    v_prop = float(rows["seedtopic"].get(items[gi][1], np.nan))
                    if np.isfinite(v_prop) and abs(v - v_prop) < 0.005:
                        continue
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    min(v + 0.015, ylim[1] - 0.055),
                    f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                    color=METHOD_COLORS[m], rotation=90, zorder=5,
                )

    ax.set_xticks(x)
    rot = 26 if n_groups >= 8 else 16
    ax.set_xticklabels([lbl for lbl, _ in items], rotation=rot, ha="right", fontsize=(7.8 if n_groups >= 8 else 8.5))
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    ax.grid(axis="y", color="#E5E9F0", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# GP Figures
# ---------------------------------------------------------------------------
def make_gp_figures(gp_data: dict, fig_dir: Path) -> dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. GP Simulation Figure (Table 2.1, fair z-scored F1)
    methods_sim = ["seedtopic"] + GP_BASELINES
    sim_spot = {
        "Standard\n(1× depth)": {
            "F1": [0.637, 0.566, 0.514, 0.570, 0.475, 0.541, 0.495],
            "AUPRC": [0.657, 0.549, 0.479, 0.540, 0.467, 0.509, 0.470],
            "Pearson": [0.844, 0.721, 0.631, 0.720, 0.677, 0.724, 0.688],
        },
        "Low-depth\n(5× sparser)": {
            "F1": [0.537, 0.358, 0.364, 0.360, 0.273, 0.140, 0.381],
            "AUPRC": [0.534, 0.314, 0.310, 0.312, 0.258, 0.157, 0.334],
            "Pearson": [0.737, 0.471, 0.471, 0.472, 0.360, 0.224, 0.528],
        },
        "Incomplete\n(50% hidden)": {
            "F1": [0.601, 0.452, 0.397, 0.457, 0.457, 0.451, 0.511],
            "AUPRC": [0.614, 0.417, 0.344, 0.418, 0.453, 0.397, 0.469],
            "Pearson": [0.803, 0.593, 0.505, 0.597, 0.669, 0.620, 0.710],
        },
    }
    diff_power = [1.000, 1.000, 1.000, 1.000, 0.583, 1.000, 0.500]
    diff_fdp = [0.000, 0.321, 0.344, 0.300, 0.000, 0.376, 0.167]
    null_fpr = [0.000, 0.028, 0.000, 0.028, 0.056, 0.000, 0.000]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.1), gridspec_kw={"width_ratios": [1.1, 1.1, 1.1, 1.05]})
    sc_names = list(sim_spot.keys())
    x = np.arange(len(sc_names))
    bw = 0.80 / len(methods_sim)
    for ax, met in zip(axes[:3], ["F1", "AUPRC", "Pearson"]):
        for mi, m in enumerate(methods_sim):
            vals = [sim_spot[s][met][mi] for s in sc_names]
            off = (mi - (len(methods_sim) - 1) / 2.0) * bw
            bars = ax.bar(x + off, vals, width=bw * 0.9, color=METHOD_COLORS[m], label=METHOD_LABELS[m],
                          edgecolor=("#111111" if m == "seedtopic" else "white"), linewidth=(0.8 if m == "seedtopic" else 0.4), zorder=3)
            if m == "seedtopic":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=7.5, fontweight="bold", color=METHOD_COLORS[m])
        ax.set_xticks(x)
        ax.set_xticklabels(sc_names)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"Spot {met} (3 seeds)")
        ax.grid(axis="y", color="#E5E9F0", linewidth=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Score (higher is better)")

    # Panel 4: Differential Power vs FDP & Null FPR
    ax = axes[3]
    x4 = np.arange(3)
    for mi, m in enumerate(methods_sim):
        vals = [diff_power[mi], diff_fdp[mi], null_fpr[mi]]
        off = (mi - (len(methods_sim) - 1) / 2.0) * bw
        bars = ax.bar(x4 + off, vals, width=bw * 0.9, color=METHOD_COLORS[m],
                      edgecolor=("#111111" if m == "seedtopic" else "white"), linewidth=(0.8 if m == "seedtopic" else 0.4), zorder=3)
        if m == "seedtopic":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold", color=METHOD_COLORS[m])
    ax.axhline(0.10, color="#C0392B", linestyle="--", linewidth=0.9, label="FDR target (0.10)")
    ax.set_xticks(x4)
    ax.set_xticklabels(["Diff Power↑", "Diff FDP↓", "Null FPR↓"])
    ax.set_ylim(0, 1.12)
    ax.set_title("Patient Differential & Null")
    ax.grid(axis="y", color="#E5E9F0", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    p = fig_dir / "gp_sim_overview.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["sim"] = p

    # 2. GP Real Cross-Cohort Overview (5 cohorts x full/drop50)
    methods_real = ["seedtopic", "seedtopic_auto"] + GP_BASELINES
    cohorts = [
        ("Perturb-map\n(KO)", "perturbmap", "mean_ko_auroc"),
        ("Human GBM\n(Core)", "gbm", "mean_core_vs_inf_auroc"),
        ("HCC PD-1\n(Slide/Spot)", "hcc_pd1", "mean_r_vs_nr_slide_auroc"),
        ("Visium HD CRC\n(All Bins)", "vhd_crc", "mean_all_crc_vs_nat_auroc"),
        ("Xenium PF\n(Slide)", "xenium_pf", "mean_pf_slide_auroc"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), sharey=True)
    for ax, task, ttitle in zip(axes, ("full", "drop50"), ("Full Hallmark Seeds (100%)", "Incomplete-Prior Stress Test (drop50)")):
        items = []
        synth_rows = {m: {} for m in methods_real}
        for lbl, ds, key in cohorts:
            k_use = "mean_r_vs_nr_spot_auroc" if (ds == "hcc_pd1" and task == "drop50") else key
            auto_tag = "[BG]" if gp_data[ds][task]["auto_readout"] == "bg_normalized" else "[P]"
            items.append((f"{lbl}\n{auto_tag}", f"{ds}_{task}"))
            for m in methods_real:
                synth_rows[m][f"{ds}_{task}"] = gp_data[ds][task]["rows"][m][k_use]
        plot_grouped_bars(
            ax, items, synth_rows, methods_real, title=ttitle,
            ylabel=("Primary AUROC" if task == "full" else ""),
            ylim=(0.25, 1.05), chance_line=0.50, auto_hatched=True, highlight_mean_last=False,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    p = fig_dir / "gp_real_overview.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["real_overview"] = p

    # 3. Per-dataset Per-Hallmark bar charts (5 datasets, each 2 panels: full & drop50)
    ds_specs = {
        "perturbmap": (
            "Perturb-map Lung CRISPR KO — Per-Contrast AUROC",
            [
                ("Tgfbr2→TGFb", "Tgfbr2_KO_vs_WT__TGFb__auroc"),
                ("Tgfbr2→EMT*", "Tgfbr2_KO_vs_WT__EMT__auroc"),
                ("Ifngr2→IFNg", "Ifngr2_KO_vs_WT__IFNg__auroc"),
                ("Ifngr2→IFNa", "Ifngr2_KO_vs_WT__IFNa__auroc"),
                ("Jak2→IFNg", "Jak2_KO_vs_WT__IFNg__auroc"),
                ("Jak2→JAK/STAT3", "Jak2_KO_vs_WT__JAK_STAT3__auroc"),
                ("Mean KO", "mean_ko_auroc"),
            ],
            (0.0, 1.05),
        ),
        "gbm": (
            "Human GBM Atlas — Per-Hallmark Core vs. Infiltrating & Slide IDH AUROC",
            [
                ("Hypoxia", "Core_vs_Inf__Hypoxia__auroc"),
                ("Glycolysis", "Core_vs_Inf__Glycolysis__auroc"),
                ("Angiogenesis", "Core_vs_Inf__Angiogenesis__auroc"),
                ("EMT", "Core_vs_Inf__Epithelial__auroc"),
                ("G2-M", "Core_vs_Inf__G2M__auroc"),
                ("TNFα", "Core_vs_Inf__TNFalpha__auroc"),
                ("Mean Core", "mean_core_vs_inf_auroc"),
                ("Slide IDH", "mean_gbm_vs_idhm_slide_auroc"),
            ],
            (0.35, 1.06),
        ),
        "hcc_pd1": (
            "HCC anti-PD-1 Immunotherapy — Per-Hallmark R vs. NR AUROC (Spot + Slide Mean)",
            [
                ("IFNg (spot)", "R_vs_NR__IFNg__spot_auroc"),
                ("IFNa (spot)", "R_vs_NR__IFNa__spot_auroc"),
                ("Inflam (spot)", "R_vs_NR__Inflam__spot_auroc"),
                ("JAK/STAT3", "R_vs_NR__JAK_STAT3__spot_auroc"),
                ("TNFα (spot)", "R_vs_NR__TNFa__spot_auroc"),
                ("Mean Spot", "mean_r_vs_nr_spot_auroc"),
                ("Mean Slide", "mean_r_vs_nr_slide_auroc"),
            ],
            (0.20, 1.05),
        ),
        "vhd_crc": (
            "Visium HD CRC (8µm) — Per-Hallmark All CRC vs. NAT Bin AUROC",
            [
                ("Hypoxia", "All_CRC_vs_NAT__Hypoxia__auroc"),
                ("Glycolysis", "All_CRC_vs_NAT__Glycolysis__auroc"),
                ("Angiogenesis", "All_CRC_vs_NAT__Angiogenesis__auroc"),
                ("EMT", "All_CRC_vs_NAT__Epithelial__auroc"),
                ("G2-M", "All_CRC_vs_NAT__G2M__auroc"),
                ("TNFα", "All_CRC_vs_NAT__TNFalpha__auroc"),
                ("Mean All CRC", "mean_all_crc_vs_nat_auroc"),
            ],
            (0.25, 0.90),
        ),
        "xenium_pf": (
            "Xenium Pulmonary Fibrosis — Per-Hallmark Section-Level Disease vs. Control AUROC",
            [
                ("EMT", "PF__EMT__slide_auroc"),
                ("Inflam", "PF__Inflam__slide_auroc"),
                ("UPR", "PF__UPR__slide_auroc"),
                ("Apoptosis", "PF__Apoptosis__slide_auroc"),
                ("Hypoxia", "PF__Hypoxia__slide_auroc"),
                ("JAK/STAT3", "PF__JAK_STAT3__slide_auroc"),
                ("Mean Slide", "mean_pf_slide_auroc"),
            ],
            (0.15, 1.06),
        ),
    }

    for ds, (_, items, ylim) in ds_specs.items():
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.35), sharey=True)
        for ax, task in zip(axes, ("full", "drop50")):
            ar = gp_data[ds][task]["auto_readout"]
            # If auto == proportion, don't duplicate an identical bar — show 7 methods cleanly
            m_list = (["seedtopic"] + GP_BASELINES) if ar == "proportion" else (["seedtopic", "seedtopic_auto"] + GP_BASELINES)
            sub_t = f"Task: {task}  |  auto → [{ar}]"
            plot_grouped_bars(
                ax, items, gp_data[ds][task]["rows"], m_list,
                title=sub_t, ylabel=("AUROC" if task == "full" else ""),
                ylim=ylim, chance_line=0.50, auto_hatched=(ar == "bg_normalized"),
                highlight_mean_last=True,
                show_values_on=("seedtopic",) if ar == "proportion" else ("seedtopic", "seedtopic_auto"),
            )
        # Use legend from whichever axis has more methods
        h0, l0 = axes[0].get_legend_handles_labels()
        h1, l1 = axes[1].get_legend_handles_labels()
        handles, labels = (h0, l0) if len(h0) >= len(h1) else (h1, l1)
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        p = fig_dir / f"gp_{ds}_per_program.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths[ds] = p

    # 4. Regime Diagnostic Scatter (GP: 5 sims + 10 real)
    pts = [
        ("GP Sim (5×)", 0.210, 0.095, 0.585, "proportion"),
        ("Perturb-map full", gp_data["perturbmap"]["full"]["med_bg"], gp_data["perturbmap"]["full"]["iqr_bg"], gp_data["perturbmap"]["full"]["pc1_alr"], "proportion"),
        ("Perturb-map d50", gp_data["perturbmap"]["drop50"]["med_bg"], gp_data["perturbmap"]["drop50"]["iqr_bg"], gp_data["perturbmap"]["drop50"]["pc1_alr"], "proportion"),
        ("GBM full", gp_data["gbm"]["full"]["med_bg"], gp_data["gbm"]["full"]["iqr_bg"], gp_data["gbm"]["full"]["pc1_alr"], "bg_normalized"),
        ("GBM d50", gp_data["gbm"]["drop50"]["med_bg"], gp_data["gbm"]["drop50"]["iqr_bg"], gp_data["gbm"]["drop50"]["pc1_alr"], "bg_normalized"),
        ("HCC full", gp_data["hcc_pd1"]["full"]["med_bg"], gp_data["hcc_pd1"]["full"]["iqr_bg"], gp_data["hcc_pd1"]["full"]["pc1_alr"], "proportion"),
        ("HCC d50", gp_data["hcc_pd1"]["drop50"]["med_bg"], gp_data["hcc_pd1"]["drop50"]["iqr_bg"], gp_data["hcc_pd1"]["drop50"]["pc1_alr"], "proportion"),
        ("VHD CRC full", gp_data["vhd_crc"]["full"]["med_bg"], gp_data["vhd_crc"]["full"]["iqr_bg"], gp_data["vhd_crc"]["full"]["pc1_alr"], "bg_normalized"),
        ("VHD CRC d50", gp_data["vhd_crc"]["drop50"]["med_bg"], gp_data["vhd_crc"]["drop50"]["iqr_bg"], gp_data["vhd_crc"]["drop50"]["pc1_alr"], "bg_normalized"),
        ("Xenium PF full", gp_data["xenium_pf"]["full"]["med_bg"], gp_data["xenium_pf"]["full"]["iqr_bg"], gp_data["xenium_pf"]["full"]["pc1_alr"], "bg_normalized"),
        ("Xenium PF d50", gp_data["xenium_pf"]["drop50"]["med_bg"], gp_data["xenium_pf"]["drop50"]["iqr_bg"], gp_data["xenium_pf"]["drop50"]["pc1_alr"], "proportion"),
    ]
    paths["regime"] = _plot_regime_scatter(pts, fig_dir / "gp_regime_diagnostics.png", "Track 2 (Gene Programs): Label-Free Posterior Regime Separation")
    return paths


# ---------------------------------------------------------------------------
# PW Figures
# ---------------------------------------------------------------------------
def make_pw_figures(pw_data: dict, fig_dir: Path) -> dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. PW Simulation Figure (Section 2.1, all 9 methods)
    methods_sim = ["seedtopic"] + PW_BASELINES
    sim_spot = {
        "Standard\n(1× depth)": {
            "F1": [0.678, 0.495, 0.493, 0.437, 0.480, 0.430, 0.483, 0.246, 0.408],
            "AUPRC": [0.923, 0.692, 0.689, 0.598, 0.684, 0.575, 0.684, 0.484, 0.602],
            "Pearson": [0.865, 0.632, 0.630, 0.502, 0.625, 0.550, 0.625, 0.374, 0.510],
        },
        "Low-depth\n(5× sparser)": {
            "F1": [0.503, 0.284, 0.285, 0.230, 0.278, 0.283, 0.278, 0.122, 0.256],
            "AUPRC": [0.757, 0.469, 0.468, 0.409, 0.467, 0.448, 0.466, 0.363, 0.444],
            "Pearson": [0.699, 0.379, 0.378, 0.273, 0.379, 0.367, 0.378, 0.219, 0.341],
        },
        "Incomplete\n(50% hidden)": {
            "F1": [0.622, 0.383, 0.384, 0.343, 0.362, 0.316, 0.368, 0.259, 0.305],
            "AUPRC": [0.881, 0.580, 0.580, 0.520, 0.562, 0.460, 0.567, 0.501, 0.502],
            "Pearson": [0.820, 0.504, 0.505, 0.410, 0.487, 0.416, 0.492, 0.374, 0.386],
        },
    }
    diff_power = [1.000, 1.000, 1.000, 1.000, 1.000, 0.833, 1.000, 0.833, 0.833]
    diff_fdp = [0.067, 0.421, 0.178, 0.133, 0.376, 0.440, 0.395, 0.672, 0.267]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.15), gridspec_kw={"width_ratios": [1.15, 1.15, 1.15, 0.9]})
    sc_names = list(sim_spot.keys())
    x = np.arange(len(sc_names))
    bw = 0.84 / len(methods_sim)
    for ax, met in zip(axes[:3], ["F1", "AUPRC", "Pearson"]):
        for mi, m in enumerate(methods_sim):
            vals = [sim_spot[s][met][mi] for s in sc_names]
            off = (mi - (len(methods_sim) - 1) / 2.0) * bw
            bars = ax.bar(x + off, vals, width=bw * 0.9, color=METHOD_COLORS[m], label=METHOD_LABELS[m],
                          edgecolor=("#111111" if m == "seedtopic" else "white"), linewidth=(0.8 if m == "seedtopic" else 0.35), zorder=3)
            if m == "seedtopic":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=7.3, fontweight="bold", color=METHOD_COLORS[m])
        ax.set_xticks(x)
        ax.set_xticklabels(sc_names)
        ax.set_ylim(0, 1.04)
        ax.set_title(f"Spot {met} (3 seeds)")
        ax.grid(axis="y", color="#E5E9F0", linewidth=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Score (higher is better)")

    ax = axes[3]
    x4 = np.arange(2)
    for mi, m in enumerate(methods_sim):
        vals = [diff_power[mi], diff_fdp[mi]]
        off = (mi - (len(methods_sim) - 1) / 2.0) * bw
        bars = ax.bar(x4 + off, vals, width=bw * 0.9, color=METHOD_COLORS[m],
                      edgecolor=("#111111" if m == "seedtopic" else "white"), linewidth=(0.8 if m == "seedtopic" else 0.35), zorder=3)
        if m == "seedtopic":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.3, fontweight="bold", color=METHOD_COLORS[m])
    ax.axhline(0.10, color="#C0392B", linestyle="--", linewidth=0.9)
    ax.set_xticks(x4)
    ax.set_xticklabels(["Diff Power↑", "Diff FDP↓"])
    ax.set_ylim(0, 1.12)
    ax.set_title("Patient Differential")
    ax.grid(axis="y", color="#E5E9F0", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    p = fig_dir / "pw_sim_overview.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["sim"] = p

    # 2. PW Real Cross-Cohort Overview
    methods_real = ["seedtopic", "seedtopic_auto"] + PW_BASELINES
    contrasts = [
        ("Perturb-map\nKO [P]", "perturbmap", "mean_ko_auroc"),
        ("Perturb-map\nT vs N [BG]", "perturbmap", "mean_tn_auroc"),
        ("HCC PD-1\nSlide [BG]", "hcc_pd1", "mean_r_vs_nr_slide_auroc"),
        ("Human GBM\nCore [BG]", "gbm", "mean_core_vs_inf_auroc"),
        ("Human GBM\nIDH [BG]", "gbm", "mean_gbm_vs_idhm_slide_auroc"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), sharey=True)
    for ax, task, ttitle in zip(axes, ("full", "drop50"), ("Full PROGENy Footprints (100%)", "Incomplete-Prior Stress Test (drop50)")):
        items = []
        synth_rows = {m: {} for m in methods_real}
        for lbl, ds, key in contrasts:
            tag = f"{ds}_{key}"
            items.append((lbl, tag))
            for m in methods_real:
                synth_rows[m][tag] = pw_data[ds][task]["rows"][m][key]
        plot_grouped_bars(
            ax, items, synth_rows, methods_real, title=ttitle,
            ylabel=("AUROC" if task == "full" else ""),
            ylim=(0.0, 1.08), chance_line=0.50, auto_hatched=True, highlight_mean_last=False,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    p = fig_dir / "pw_real_overview.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["real_overview"] = p

    # 3. Perturb-map Per-Pathway (KO left, TN right — full on top? Cleaner: full & drop50 side-by-side for KO+TN combined!)
    pm_items = [
        ("Tgfbr2→TGFb*\n(KO)", "Tgfbr2_KO__TGFb__auroc"),
        ("Ifngr2→JAK\n(KO)", "Ifngr2_KO__JAKSTAT__auroc"),
        ("Jak2→JAK\n(KO)", "Jak2_KO__JAKSTAT__auroc"),
        ("Mean KO\n[P]", "mean_ko_auroc"),
        ("MAPK\n(T vs N)", "Tumor_Normal__MAPK__auroc"),
        ("EGFR\n(T vs N)", "Tumor_Normal__EGFR__auroc"),
        ("Hypoxia\n(T vs N)", "Tumor_Normal__Hypoxia__auroc"),
        ("VEGF\n(T vs N)", "Tumor_Normal__VEGF__auroc"),
        ("Mean TN\n[BG]", "mean_tn_auroc"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.35), sharey=True)
    for ax, task in zip(axes, ("full", "drop50")):
        plot_grouped_bars(
            ax, pm_items, pw_data["perturbmap"][task]["rows"], methods_real,
            title=f"Perturb-map ({task})  |  auto → KO:[proportion], TN:[bg_normalized]",
            ylabel=("Spot AUROC" if task == "full" else ""),
            ylim=(0.15, 1.08), chance_line=0.50, auto_hatched=True, highlight_mean_last=True,
        )
        ax.axvline(3.5, color="#333333", linestyle="-", linewidth=1.1, zorder=2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    p = fig_dir / "pw_perturbmap_per_pathway.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["perturbmap"] = p

    # 4. GBM Per-Pathway
    gbm_items = [
        ("Hypoxia", "Core_vs_Inf__Hypoxia__auroc"),
        ("VEGF", "Core_vs_Inf__VEGF__auroc"),
        ("NFkB", "Core_vs_Inf__NFkB__auroc"),
        ("TNFa", "Core_vs_Inf__TNFa__auroc"),
        ("EGFR", "Core_vs_Inf__EGFR__auroc"),
        ("MAPK", "Core_vs_Inf__MAPK__auroc"),
        ("Mean Core", "mean_core_vs_inf_auroc"),
        ("Slide IDH", "mean_gbm_vs_idhm_slide_auroc"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.35), sharey=True)
    for ax, task in zip(axes, ("full", "drop50")):
        plot_grouped_bars(
            ax, gbm_items, pw_data["gbm"][task]["rows"], methods_real,
            title=f"Human GBM ({task})  |  auto → [bg_normalized]",
            ylabel=("AUROC" if task == "full" else ""),
            ylim=(0.30, 1.08), chance_line=0.50, auto_hatched=True, highlight_mean_last=True,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    p = fig_dir / "pw_gbm_per_pathway.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["gbm"] = p

    # 5. HCC Per-Pathway
    hcc_items = [
        ("JAK-STAT\n(slide)", "R_vs_NR__JAK-STAT__slide_auroc"),
        ("NFkB\n(slide)", "R_vs_NR__NFkB__slide_auroc"),
        ("TNFa\n(slide)", "R_vs_NR__TNFa__slide_auroc"),
        ("Trail*\n(repressed)", "R_vs_NR__Trail__slide_auroc"),
        ("Mean Slide", "mean_r_vs_nr_slide_auroc"),
        ("Mean Spot", "mean_r_vs_nr_spot_auroc"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.35), sharey=True)
    for ax, task in zip(axes, ("full", "drop50")):
        plot_grouped_bars(
            ax, hcc_items, pw_data["hcc_pd1"][task]["rows"], methods_real,
            title=f"HCC anti-PD-1 ({task})  |  auto → [bg_normalized]",
            ylabel=("AUROC" if task == "full" else ""),
            ylim=(0.0, 1.08), chance_line=0.50, auto_hatched=True, highlight_mean_last=True,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    p = fig_dir / "pw_hcc_per_pathway.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["hcc_pd1"] = p

    # 6. PW Regime Diagnostic Scatter
    pts = [
        ("PW Sim (4×)", 0.180, 0.088, 0.530, "proportion"),
        ("Perturb-map KO full", *pw_data["perturbmap"]["full"]["auto_meta"]["ko"][1:], "proportion"),
        ("Perturb-map KO d50", *pw_data["perturbmap"]["drop50"]["auto_meta"]["ko"][1:], "proportion"),
        ("Perturb-map TN full", *pw_data["perturbmap"]["full"]["auto_meta"]["tn"][1:], "bg_normalized"),
        ("Perturb-map TN d50", *pw_data["perturbmap"]["drop50"]["auto_meta"]["tn"][1:], "bg_normalized"),
        ("HCC full", *pw_data["hcc_pd1"]["full"]["auto_meta"]["all"][1:], "bg_normalized"),
        ("HCC d50", *pw_data["hcc_pd1"]["drop50"]["auto_meta"]["all"][1:], "bg_normalized"),
        ("GBM full", *pw_data["gbm"]["full"]["auto_meta"]["all"][1:], "bg_normalized"),
        ("GBM d50", *pw_data["gbm"]["drop50"]["auto_meta"]["all"][1:], "bg_normalized"),
    ]
    paths["regime"] = _plot_regime_scatter(pts, fig_dir / "pw_regime_diagnostics.png", "Track 3 (Signaling Pathways): Label-Free Posterior Regime Separation")
    return paths


def _plot_regime_scatter(pts: list[tuple], out_path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    # Shaded co-activation crowding zone
    ax.axvspan(0.15, 0.37, ymin=(0.85 - 0.30) / (1.03 - 0.30), ymax=1.0, color="#E0F2F1", alpha=0.75, zorder=0)
    ax.axvline(0.15, color="#007A7A", linestyle="--", linewidth=1.1, zorder=1)
    ax.axhline(0.85, color="#007A7A", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(0.362, 0.858, "bg_normalized zone\n(med_bg ≥ 0.15, IQR ≥ 0.15, PC1 ≥ 0.85)",
            ha="right", va="bottom", fontsize=7.8, color="#005F5F", fontweight="bold")
    ax.text(0.025, 0.34, "proportion zone\n(within-compartment OR multi-niche)",
            ha="left", va="bottom", fontsize=7.8, color="#1B365D", fontweight="bold")

    # Custom non-overlapping label offsets keyed by label prefix
    custom_off = {
        "GP Sim": (8, -6),
        "PW Sim": (8, -6),
        "Perturb-map full": (8, -14),
        "Perturb-map d50": (8, 4),
        "Perturb-map KO full": (8, 5),
        "Perturb-map KO d50": (8, -16),
        "Perturb-map TN full": (-8, 8),
        "Perturb-map TN d50": (8, -4),
        "GBM full": (8, -12),
        "GBM d50": (8, -10),
        "HCC full": (-10, -18),
        "HCC d50": (-62, 10),
        "VHD CRC full": (8, 4),
        "VHD CRC d50": (-55, 8),
        "Xenium PF full": (8, 6),
        "Xenium PF d50": (-62, -16),
    }
    for i, (lbl, med, iqr, pc1, choice) in enumerate(pts):
        color = "#008B8B" if choice == "bg_normalized" else "#1B365D"
        marker = "s" if med < 0.15 else ("D" if choice == "bg_normalized" else "o")
        ax.scatter(iqr, pc1, s=75, c=color, marker=marker, edgecolors="white", linewidths=0.9, zorder=4)
        dx, dy = next((v for k, v in custom_off.items() if lbl.startswith(k)), (7, 4))
        ax.annotate(f"{lbl} ({med:.2f})", (iqr, pc1), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.1, color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.5) if abs(dx) > 15 else None,
                    zorder=5)

    # Custom legend
    from matplotlib.lines import Line2D
    leg_el = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#008B8B", markersize=8, label="auto → bg_normalized (co-activation)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#1B365D", markersize=8, label="auto → proportion (within-compartment, med_bg<0.15)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1B365D", markersize=8, label="auto → proportion (multi-niche / balanced)"),
    ]
    ax.legend(handles=leg_el, loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#D8DFE8")
    ax.set_xlim(0.02, 0.37)
    ax.set_ylim(0.30, 1.03)
    ax.set_xlabel("IQR(θ_bg) across analyzed spots")
    ax.set_ylabel("PC1 variance share of log(θ_k / θ_bg)")
    ax.set_title(title)
    ax.grid(color="#E5E9F0", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# PowerPoint Assembly Helpers
# ---------------------------------------------------------------------------
def _new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def _add_title_slide(prs: Presentation, title: str, subtitle: str, bullets: list[str], footer: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # Full top navy banner
    banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(3.25))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()

    # Accent teal bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(3.25), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.65), Inches(11.7), Inches(1.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.space_before = Pt(14)
    p2.font.size = Pt(16)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Key summary cards below
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(3.85), Inches(11.7), Inches(2.85))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = BORDER
    btf = box.text_frame
    btf.word_wrap = True
    btf.margin_left = Inches(0.35)
    btf.margin_top = Inches(0.25)
    for i, b in enumerate(bullets):
        bp = btf.paragraphs[0] if i == 0 else btf.add_paragraph()
        bp.text = f"•  {b}"
        bp.space_after = Pt(10)
        bp.font.size = Pt(14)
        bp.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    ft = slide.shapes.add_textbox(Inches(0.8), Inches(6.95), Inches(11.7), Inches(0.35))
    fp = ft.text_frame.paragraphs[0]
    fp.text = footer
    fp.font.size = Pt(10)
    fp.font.color.rgb = SLATE


def _add_figure_slide(
    prs: Presentation,
    title: str,
    takeaway: str,
    fig_path: Path,
    footnote: str,
    page_num: int,
):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # Header bar
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.82))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    htb = slide.shapes.add_textbox(Inches(0.5), Inches(0.14), Inches(12.3), Inches(0.55))
    hp = htb.text_frame.paragraphs[0]
    hp.text = title
    hp.font.size = Pt(20)
    hp.font.bold = True
    hp.font.color.rgb = WHITE

    # Takeaway strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.96), Inches(12.43), Inches(0.58))
    strip.fill.solid()
    strip.fill.fore_color.rgb = LIGHT_BG
    strip.line.color.rgb = BORDER
    stf = strip.text_frame
    stf.word_wrap = True
    stf.margin_left = Inches(0.18)
    stf.margin_top = Inches(0.08)
    sp = stf.paragraphs[0]
    sp.text = takeaway
    sp.font.size = Pt(11.5)
    sp.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Figure
    slide.shapes.add_picture(str(fig_path), Inches(0.35), Inches(1.66), width=Inches(12.63))

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.05), Inches(11.5), Inches(0.35))
    fp = ft.text_frame.paragraphs[0]
    fp.text = footnote
    fp.font.size = Pt(9.0)
    fp.font.color.rgb = SLATE

    pn = slide.shapes.add_textbox(Inches(12.2), Inches(7.05), Inches(0.7), Inches(0.35))
    pp = pn.text_frame.paragraphs[0]
    pp.text = str(page_num)
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.size = Pt(9.5)
    pp.font.color.rgb = SLATE


def _add_regime_slide(prs: Presentation, title: str, fig_path: Path, track_note: str, page_num: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.82))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    htb = slide.shapes.add_textbox(Inches(0.5), Inches(0.14), Inches(12.3), Inches(0.55))
    hp = htb.text_frame.paragraphs[0]
    hp.text = title
    hp.font.size = Pt(20)
    hp.font.bold = True
    hp.font.color.rgb = WHITE

    # Left: scatter figure
    slide.shapes.add_picture(str(fig_path), Inches(0.35), Inches(1.15), width=Inches(7.7))

    # Right: usage conditions card
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.25), Inches(1.15), Inches(4.75), Inches(5.6))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = BORDER
    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.22)
    tf.margin_right = Inches(0.20)
    tf.margin_top = Inches(0.20)

    blocks = [
        ("readout=\"proportion\" (Default)",
         "Posterior topic proportion θ_k (per-slide k=6 smoothed). Best for within-compartment perturbations (WT vs. KO tumor), homogeneous patient cohorts (HCC R vs. NR), and balanced multi-niche tissues (all simulations)."),
        ("readout=\"bg_normalized\"",
         "Bounded activation θ_k / (θ_k + θ_bg) ∈ (0, 1). Best for disease/tumor vs. intact normal parenchyma (GBM Core vs. Inf, CRC vs. NAT, PF vs. Control, Perturb-map Tumor vs. Normal) where dominant programs crowd moderate ones."),
        ("readout=\"auto\"",
         "Label-free posterior selector: chooses bg_normalized iff median(θ_bg) ≥ 0.15, IQR(θ_bg) ≥ 0.15, and PC1_alr ≥ 0.85 on the analyzed spots (pass subset_mask on mixed slides)."),
        ("Verification", track_note),
    ]
    for idx, (head, body) in enumerate(blocks):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = head
        p.space_before = Pt(0 if idx == 0 else 10)
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = TEAL if "bg_normalized" in head or "auto" in head else NAVY

        p2 = tf.add_paragraph()
        p2.text = body
        p2.space_before = Pt(2)
        p2.font.size = Pt(10.2)
        p2.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    pn = slide.shapes.add_textbox(Inches(12.2), Inches(7.05), Inches(0.7), Inches(0.35))
    pp = pn.text_frame.paragraphs[0]
    pp.text = str(page_num)
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.size = Pt(9.5)
    pp.font.color.rgb = SLATE


def build_gp_pptx(gp_figs: dict[str, Path], out_pptx: Path):
    prs = _new_prs()
    _add_title_slide(
        prs,
        "Spatial Gene Program Discovery with SeedTopic",
        "Track 2 — MSigDB Hallmarks: Simulation Parity & Fine-Grained Per-Program Comparisons Across 5 Real Cohorts",
        [
            "Universal single model (K+3 unseeded topics, 1-hop per-slide k=6 SGCN, parameter-free bg_logit=auto) with zero modifications to seededntm/.",
            "Simulation #1 across all 5 scenarios × 3 seeds (fair column z-scored F1, AUPRC, Pearson, 1.000 diff Power at 0.000 FDP, 0.000 null FPR).",
            "Real spatial benchmarks across 3 platforms (Visium 55µm, Visium HD 8µm, 10x Xenium) × full & drop50 incomplete-prior stress test.",
            "Exposure-ready readout API: default universal readout=\"proportion\" + optional label-free readout=\"auto\" (#1 on 7/10 real GP tasks, 0/15 degradations).",
        ],
        "Source report: experiments/gene_programs/GENE_PROGRAMS_STUDY.md  |  All 7 methods evaluated on identical raw-count inputs",
    )
    _add_figure_slide(
        prs,
        "1. Multi-Patient Spatial GP Simulation Benchmark (5 Scenarios × 3 Seeds)",
        "SeedTopic ranks #1 across all 7 methods on every spot metric (Standard +0.067 F1, 5× sparser +0.156 F1, 50% hidden +0.090 F1) with 1.000 Power, 0.000 FDP, and 0.000 Null FPR.",
        gp_figs["sim"],
        "Fair column z-scored F1 across all 7 methods (results_sgcn_auto_sim_fair/ & results_sim_gp_fair/). readout=\"auto\" selects [proportion] on all 5/5 scenarios.",
        2,
    )
    _add_figure_slide(
        prs,
        "2. Real-Data Cross-Cohort Overview (5 Datasets × full & drop50)",
        "Universal default proportion achieves top-3 on all 10 tasks with zero collapse; enabling readout=\"auto\" lifts mean primary AUROC from 0.691 → 0.744 (+0.053) and wins #1 on 7/10 tasks.",
        gp_figs["real_overview"],
        "[P] = readout=\"auto\" selected proportion; [BG] = readout=\"auto\" selected bg_normalized (hatched teal). Zero retraining or label access.",
        3,
    )
    _add_figure_slide(
        prs,
        "3. Perturb-map Lung CRISPR KO — Per-Contrast Breakdown (full & drop50)",
        "Within-tumor causal perturbation (med_bg = 0.090–0.107 < 0.15): readout=\"auto\" keeps [proportion]. SeedTopic ranks #2 on full (0.646) and #3 on drop50 (0.592), leading ScoreGenes, UCell, NMF, Spectra.",
        gp_figs["perturbmap"],
        "*Tgfbr2_KO→EMT is biologically inverted (~0.06–0.19) for all 7 methods due to stromal/fibroblast EMT remodeling in surrounding TME spots (Dhainaut et al., Cell 2022).",
        4,
    )
    _add_figure_slide(
        prs,
        "4. Human GBM Spatial Atlas — Per-Hallmark Core vs. Infiltrating Breakdown",
        "All 6 Hallmarks co-activate in Tumor Core vs. Infiltrating Cortex: bg_normalized removes simplex-closure crowding on Angiogenesis, TNFα, EMT, and G2-M, lifting Mean Core from 0.812 → 0.919¹ (full) and 0.851 → 0.938¹ (drop50).",
        gp_figs["gbm"],
        "19 slides (39,564 spots; Greenwald et al., Cell 2024). Slide IDH AUROC also improves from 0.846³ → 0.908² (full) and 0.868² → 0.902² (drop50).",
        5,
    )
    _add_figure_slide(
        prs,
        "5. HCC anti-PD-1 Immunotherapy — Per-Hallmark R vs. NR Breakdown",
        "Homogeneous patient cohort (IQR = 0.129–0.149 < 0.15): readout=\"auto\" keeps [proportion]. SeedTopic is clear #1 across all 5 immune Hallmarks (Slide 0.800¹, Spot 0.846¹ full; Spot 0.751¹ drop50).",
        gp_figs["hcc_pd1"],
        "7 patients (4 Responders vs. 3 Non-Responders, 16,128 spots; Liu et al., J. Hepatol. 2023). Single-fit evaluation on untouched raw counts.",
        6,
    )
    _add_figure_slide(
        prs,
        "6. Visium HD CRC (8µm Ultra-Sparse) — Per-Hallmark CRC vs. NAT Breakdown",
        "Co-activated CRC tumor vs. Normal Adjacent Tissue (median 223 UMI/bin): readout=\"auto\" triggers [bg_normalized], lifting All_CRC_vs_NAT from 0.546² → 0.653¹ (full) and 0.524³ → 0.636¹ (drop50).",
        gp_figs["vhd_crc"],
        "50,000 contiguous 8µm bins across 5 human CRC/NAT samples (10x Genomics). Strongest gains on Hypoxia, Glycolysis, Angiogenesis, and G2-M.",
        7,
    )
    _add_figure_slide(
        prs,
        "7. Xenium Pulmonary Fibrosis (Single-Cell Imaging) — Per-Hallmark Breakdown",
        "343-gene targeted Xenium panel (67,500 cells, median 75 UMI/cell): SeedTopic default is #1 on full (0.738¹), and bg_normalized lifts every fibrosis Hallmark (Slide 0.856¹, Cell 0.745¹).",
        gp_figs["xenium_pf"],
        "45 lung sections / 35 patients (35 Disease vs. 10 Control). On drop50 (IQR = 0.148 borderline), readout=\"auto\" stays on [proportion] (0.695³).",
        8,
    )
    _add_regime_slide(
        prs,
        "8. Biological Realities & Practical Usage Guide for SeedTopic Readout Modes",
        gp_figs["regime"],
        "Verified across all 15 GP evaluations (5 sims + 10 real tasks): 0/15 degradations, +0.053 mean real-cohort AUROC lift, #1 on 7/10 real tasks + 5/5 simulations.",
        9,
    )
    prs.save(str(out_pptx))


def build_pw_pptx(pw_figs: dict[str, Path], out_pptx: Path):
    prs = _new_prs()
    _add_title_slide(
        prs,
        "Spatial Signaling Pathway Activity with SeedTopic",
        "Track 3 — Official PROGENy 14 Signed Pathways: Simulation & Per-Pathway Real-Cohort Comparisons (9 Methods)",
        [
            "Exact same universal SeedTopic model (K+3 = 17 topics, SGCN, bg_logit=auto) — zero pathway-specific tuning or modifications to seededntm/.",
            "Simulation #1 across all 4 signed 14-pathway scenarios × 3 seeds (+0.183 to +0.238 F1 and +0.231 to +0.301 AUPRC over PROGENy-ULM/MLM; 1.000 Power at 0.067 FDP).",
            "Real Visium cohorts (Perturb-map, HCC anti-PD-1, Human GBM) × full & drop50 across all 9 methods (including PROGENy ULM/MLM, ssGSEA, NicheCompass, Spectra).",
            "Swapped Avg Rank↓ with readout=\"auto\": Perturb-map 3.50³ → 1.75¹ (#1 overall), Human GBM 2.50² → 1.50¹ (#1 overall), HCC 4.00⁴ → 3.50⁴.",
        ],
        "Source report: experiments/pathways/SIGNALING_PATHWAYS_STUDY.md  |  Single-fit multi-contrast evaluation",
    )
    _add_figure_slide(
        prs,
        "1. Signed 14-Pathway Spatial Simulation Benchmark (4 Scenarios × 3 Seeds)",
        "SeedTopic dominates all 8 external methods (including signed PROGENy ULM/MLM) across Standard, 5× sparser, 50%-hidden targets, and paired patient differential signaling (FDP = 0.067¹).",
        pw_figs["sim"],
        "18,000 spots (6 paired patients × 12 slides), 14 pathways with 20 activating + 10 repressing targets, 20% overlap. readout=\"auto\" selects [proportion] on all 4/4 scenarios.",
        2,
    )
    _add_figure_slide(
        prs,
        "2. Real-Data Cross-Cohort Overview (3 Visium Cohorts × full & drop50)",
        "readout=\"auto\" lifts mean primary AUROC from 0.694 → 0.743 (+0.049), becoming swapped #1 overall on Perturb-map (Avg Rank 1.75¹) and Human GBM (Avg Rank 1.50¹) with 0 primary degradations.",
        pw_figs["real_overview"],
        "[P] = proportion; [BG] = bg_normalized (hatched teal). Every method is trained once per cohort; KO and TN are read from the single Perturb-map fit.",
        3,
    )
    _add_figure_slide(
        prs,
        "3. Perturb-map Lung CRISPR KO — Per-Pathway Breakdown (KO + Tumor vs. Normal)",
        "On the exact same trained posterior: KO spots (med_bg = 0.060) stay on [proportion] (0.577 / 0.614²), while Tumor vs. Normal (med_bg = 0.263) triggers [bg_normalized], lifting MAPK/EGFR/Hypoxia/VEGF to 0.976¹ / 0.971¹!",
        pw_figs["perturbmap"],
        "*Tgfbr2_KO→TGFb is biologically inverted (0.24–0.46) across all 9 methods due to stromal TGF-β remodeling in Visium spots. Swapped Avg Rank: 3.50³ → 1.75¹.",
        4,
    )
    _add_figure_slide(
        prs,
        "4. Human GBM Spatial Atlas — Per-Pathway Core vs. Infiltrating & Slide IDH",
        "SeedTopic default is #1 on full Core (0.802¹); bg_normalized lifts every pathway (especially VEGF, NFkB, TNFa, EGFR, MAPK) to 0.880¹ (full) and 0.885¹ (drop50), achieving swapped #1 overall (Avg Rank 1.50¹).",
        pw_figs["gbm"],
        "19 glioma slides (39,564 spots; Greenwald et al., Cell 2024). Slide IDH improves from 0.831³ → 0.889² (full) and 0.799⁴ → 0.870² (drop50).",
        5,
    )
    _add_figure_slide(
        prs,
        "5. HCC anti-PD-1 Immunotherapy — Per-Pathway R vs. NR Breakdown",
        "SeedTopic matches or beats PROGENy-ULM on NFkB (0.833 vs. 0.750), JAK-STAT (0.417 vs. 0.333), and TNFa (0.667 vs. 0.500); the remaining gap is isolated to Trail (driven by negative-weight repressed targets).",
        pw_figs["hcc_pd1"],
        "*Ablation of PROGENy-ULM (positive targets only) collapses PROGENy-ULM itself on Trail from 0.750 → 0.000, confirming a signed-repression prior regime.",
        6,
    )
    _add_regime_slide(
        prs,
        "6. Biological Realities & Practical Usage Guide for SeedTopic Readout Modes",
        pw_figs["regime"],
        "Verified across all 12 PW evaluations (4 sims + 8 real primary contrasts): 0/12 primary degradations, +0.049 mean real AUROC lift, swapped #1 on Perturb-map & GBM.",
        7,
    )
    prs.save(str(out_pptx))


def main():
    print("Loading GP real tables & evaluating exact per-program auto readouts...")
    gp_data = compute_gp_real_tables()
    gp_fig_dir = ROOT / "experiments/gene_programs/figures_report"
    gp_figs = make_gp_figures(gp_data, gp_fig_dir)
    gp_pptx = ROOT / "experiments/gene_programs/SeedTopic_Gene_Programs_Report.pptx"
    build_gp_pptx(gp_figs, gp_pptx)
    print(f"Wrote {gp_pptx} ({gp_pptx.stat().st_size / 1024:.1f} KB)")

    print("Loading PW real tables & evaluating exact per-pathway auto readouts...")
    pw_data = compute_pw_real_tables()
    pw_fig_dir = ROOT / "experiments/pathways/figures_report"
    pw_figs = make_pw_figures(pw_data, pw_fig_dir)
    pw_pptx = ROOT / "experiments/pathways/SeedTopic_Signaling_Pathways_Report.pptx"
    build_pw_pptx(pw_figs, pw_pptx)
    print(f"Wrote {pw_pptx} ({pw_pptx.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
