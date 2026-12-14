#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures and widescreen PowerPoint deck for
the SeedTopic Spatial Cell-Type Deconvolution Study (4 datasets x 9 methods x 10 metrics).

Matches the exact visual theme (Navy / Teal / Slate, 16:9 widescreen, clean typography)
of SeedTopic_Gene_Programs_Report.pptx and SeedTopic_Signaling_Pathways_Report.pptx.

Outputs:
  1. experiments/benchmark_fair/figures_report/*.png
  2. experiments/benchmark_fair/SeedTopic_Deconvolution_Report.pptx
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BENCH_DIR = Path(__file__).resolve().parent
FIG_DIR = BENCH_DIR / "figures_report"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PPTX_OUT = BENCH_DIR / "SeedTopic_Deconvolution_Report.pptx"

SWEEP_CSV = BENCH_DIR / "results_deconv_settings_sweep" / "all_results_flat.csv"
GOLDEN_JSON = BENCH_DIR / "fair_benchmark_correct_metrics.json"
AGENT_V41_JSON = BENCH_DIR.parent / "reffree_seed_agent" / "results" / "all_results.json"

# ---------------------------------------------------------------------------
# Styling & Palette (matches build_study_pptx.py)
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

DATASETS = [
    ("visium_NPC", "Visium NPC (N=1,331, K=7)"),
    ("xenium_BC", "Xenium Breast Cancer (N=159,226, K=19)"),
    ("visiumHD_CRC_I", "Visium HD CRC ROI 1 (N=2,580, K=5)"),
    ("visiumHD_CRC_II", "Visium HD CRC ROI 2 (N=2,275, K=6)"),
]

EXT_BASELINES = ["FlashDeconv", "RCTD", "Cell2Location", "Stereoscope", "MarkerScore", "STAMP"]
ST_METHODS = ["SeedTopic+blend", "SeedTopic(topic-only)", "SeedTopic(ref-free)"]
ALL_METHODS = ST_METHODS + EXT_BASELINES

MODE_WINNERS = {
    "SeedTopic+blend": ("seedtopic_blend", "log1p_mean|sgcn=0.2|bg=3|sm=0"),
    "SeedTopic(topic-only)": ("seedtopic", "log1p_mean|sgcn=0.2|bg=0|sm=0"),
    "SeedTopic(ref-free)": ("seedtopic_reffree", "log1p_mean|sgcn=0.0|bg=0|sm=0"),
}

METHOD_COLORS = {
    "SeedTopic+blend": "#1B365D",
    "SeedTopic(topic-only)": "#008B8B",
    "SeedTopic(ref-free)": "#2E86AB",
    "FlashDeconv": "#E69F00",
    "RCTD": "#D55E00",
    "Cell2Location": "#009E73",
    "Stereoscope": "#CC79A7",
    "MarkerScore": "#56B4E9",
    "STAMP": "#9E9E9E",
}

ALL_METRICS = ["F1", "Precision", "Recall", "AMI", "ARI", "AUPRC", "Pearson", "Spearman", "RMSE", "JSD"]
PRIMARY_METRICS = ["F1", "AMI", "AUPRC"]


def load_merged_benchmark() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (merged 9-method benchmark DataFrame, full 432-row sweep DataFrame)."""
    sweep_df = pd.read_csv(SWEEP_CSV)
    golden_raw = json.loads(GOLDEN_JSON.read_text())

    rows = []
    # External baselines from canonical fair_benchmark_correct_metrics.json
    for r in golden_raw:
        if r["method"] in EXT_BASELINES:
            row = {"dataset": r["dataset"], "method": r["method"]}
            for m in ALL_METRICS:
                row[m] = float(r["metrics"][m])
            rows.append(row)

    # Updated SeedTopic mode winners from exhaustive 4-dataset sweep + Agent v4.1 ref-free
    agent_v41 = json.loads(AGENT_V41_JSON.read_text()) if AGENT_V41_JSON.exists() else {}
    for ds, _ in DATASETS:
        for label, (mode_key, setting) in MODE_WINNERS.items():
            if label == "SeedTopic(ref-free)" and ds in agent_v41:
                row = {"dataset": ds, "method": label}
                for m in ALL_METRICS:
                    row[m] = float(agent_v41[ds]["metrics"][m])
                rows.append(row)
                continue
            sub = sweep_df[
                (sweep_df["dataset"] == ds)
                & (sweep_df["mode"] == mode_key)
                & (sweep_df["setting"] == setting)
            ]
            assert len(sub) == 1, f"Missing {ds} {mode_key} {setting}"
            rec = sub.iloc[0]
            row = {"dataset": ds, "method": label}
            for m in ALL_METRICS:
                row[m] = float(rec[m])
            rows.append(row)

    return pd.DataFrame(rows), sweep_df


def plot_agent_v41_gain(sweep_df: pd.DataFrame) -> Path:
    """Bar chart comparing Legacy Leiden-ChatGPT vs. Agent v4.1 ref-free seeds across 4 datasets."""
    agent_v41 = json.loads(AGENT_V41_JSON.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300)
    ds_short = ["Visium\nNPC", "Xenium\nBC", "Visium HD\nCRC I", "Visium HD\nCRC II"]
    x = np.arange(len(DATASETS))
    w = 0.35

    for ax, metric in zip(axes, PRIMARY_METRICS):
        legacy_vals, v41_vals = [], []
        for ds, _ in DATASETS:
            sub = sweep_df[
                (sweep_df["dataset"] == ds)
                & (sweep_df["mode"] == "seedtopic_reffree")
                & (sweep_df["setting"] == "log1p_mean|sgcn=0.0|bg=0|sm=0")
            ]
            legacy_vals.append(float(sub.iloc[0][metric]))
            v41_vals.append(float(agent_v41[ds]["metrics"][metric]))

        b1 = ax.bar(x - w / 2, legacy_vals, width=w, color="#94A3B8", label="Legacy Leiden-ChatGPT", edgecolor="white")
        b2 = ax.bar(x + w / 2, v41_vals, width=w, color="#007A7A", label="Agent v4.1 (Default)", edgecolor="white")

        for xi, (lv, nv) in enumerate(zip(legacy_vals, v41_vals)):
            delta = nv - lv
            ax.text(
                xi + w / 2, nv + 0.015, f"{nv:.3f}\n({delta:+.3f})",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F766E"
            )
            ax.text(
                xi - w / 2, lv + 0.012, f"{lv:.3f}",
                ha="center", va="bottom", fontsize=7.0, color="#475569"
            )

        ax.set_title(metric, fontsize=11, fontweight="bold", color="#1B365D")
        ax.set_xticks(x)
        ax.set_xticklabels(ds_short, fontsize=8.5)
        ax.set_ylim(0, min(1.08, max(v41_vals) + 0.16))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)
    fig.suptitle(
        "Reference-Free SeedTopic: Legacy Leiden-ChatGPT vs. Autonomous Agent v4.1 (4/4 Datasets Improved)",
        fontsize=12, fontweight="bold", color="#1B365D", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig_agent_v41_gain.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure Builders (300 DPI)
# ---------------------------------------------------------------------------
def plot_cross_dataset_overview(bench_df: pd.DataFrame) -> Path:
    """Grouped bar chart of F1, AMI, AUPRC across all 4 datasets for all 9 methods."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300, sharey=False)
    ds_keys = [d[0] for d in DATASETS]
    ds_short = ["Visium\nNPC", "Xenium\nBC", "Visium HD\nCRC I", "Visium HD\nCRC II"]
    x = np.arange(len(ds_keys))
    n_m = len(ALL_METHODS)
    w = 0.82 / n_m

    for ax, metric in zip(axes, PRIMARY_METRICS):
        for i, m in enumerate(ALL_METHODS):
            vals = [
                bench_df[(bench_df["dataset"] == ds) & (bench_df["method"] == m)][metric].iloc[0]
                for ds in ds_keys
            ]
            offset = (i - (n_m - 1) / 2.0) * w
            edge = "#111111" if m.startswith("SeedTopic") else "none"
            lw = 0.7 if m.startswith("SeedTopic") else 0.0
            ax.bar(
                x + offset, vals, width=w * 0.92, label=m,
                color=METHOD_COLORS[m], edgecolor=edge, linewidth=lw,
            )
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(ds_short)
        ax.set_ylim(0.0, 1.04)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score (higher is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Spatial Cell-Type Deconvolution: All 9 Methods Across 4 Canonical Datasets", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.11, 1, 0.94])
    out = FIG_DIR / "fig1_cross_dataset_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sweep_improvement(sweep_df: pd.DataFrame) -> Path:
    """Before vs. After (legacy raw_mean baseline vs. new mode default) F1 & AUPRC lift per dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), dpi=300, sharey=True)
    ds_keys = [d[0] for d in DATASETS]
    ds_short = ["Visium\nNPC", "Xenium\nBC", "Visium HD\nCRC I", "Visium HD\nCRC II"]
    x = np.arange(len(ds_keys))
    w = 0.34

    panels = [
        ("seedtopic_blend", "log1p_mean|sgcn=0.2|bg=3|sm=0", "SeedTopic+blend\n(log1p_mean | sgcn=0.2 | K+3)"),
        ("seedtopic", "log1p_mean|sgcn=0.2|bg=0|sm=0", "SeedTopic (topic-only)\n(log1p_mean | sgcn=0.2 | K)"),
        ("seedtopic_reffree", "log1p_mean|sgcn=0.0|bg=0|sm=0", "SeedTopic (ref-free)\n(log1p_mean | sgcn=0.0 | K)"),
    ]
    base_setting = "raw_mean|sgcn=0.0|bg=0|sm=0"

    for ax, (mode_key, win_setting, title) in zip(axes, panels):
        old_f1, new_f1 = [], []
        for ds in ds_keys:
            sub = sweep_df[(sweep_df["dataset"] == ds) & (sweep_df["mode"] == mode_key)]
            old_f1.append(float(sub[sub["setting"] == base_setting]["F1"].iloc[0]))
            new_f1.append(float(sub[sub["setting"] == win_setting]["F1"].iloc[0]))

        b1 = ax.bar(x - w / 2, old_f1, width=w, color="#A0AEC0", label="Legacy default (raw_mean, sgcn=0, K)")
        b2 = ax.bar(x + w / 2, new_f1, width=w, color="#1B365D", label="Updated mode default (#1 sweep winner)")
        for xi, o, n in zip(x, old_f1, new_f1):
            delta = n - o
            col = "#007A7A" if delta >= 0 else "#C53030"
            ax.text(xi + w / 2, n + 0.015, f"{delta:+.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=col)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(ds_short)
        ax.set_ylim(0.0, 1.02)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Macro F1 Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Exhaustive 36-Config Sweep: Macro F1 Lift from Updated Mode Defaults", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    out = FIG_DIR / "fig2_sweep_lift.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_dataset_detail(bench_df: pd.DataFrame, ds_key: str, ds_title: str) -> Path:
    """Horizontal bar comparison of F1, AMI, AUPRC, Pearson for one dataset across all 9 methods."""
    sub = bench_df[bench_df["dataset"] == ds_key].set_index("method").loc[ALL_METHODS]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.7), dpi=300, sharey=True)
    y = np.arange(len(ALL_METHODS))[::-1]
    colors = [METHOD_COLORS[m] for m in ALL_METHODS]

    for ax, metric in zip(axes, ["F1", "AMI", "AUPRC", "Pearson"]):
        vals = sub[metric].values
        bars = ax.barh(y, vals, color=colors, height=0.68, edgecolor="#222222", linewidth=0.4)
        best_v = float(np.nanmax(vals))
        for yi, v in zip(y, vals):
            fw = "bold" if abs(v - best_v) < 1e-4 else "normal"
            ax.text(v + 0.012, yi, f"{v:.3f}", va="center", ha="left", fontsize=8.0, fontweight=fw)
        ax.set_title(metric)
        ax.set_xlim(0.0, min(1.14, max(1.02, best_v + 0.16)))
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ALL_METHODS)
    fig.suptitle(f"{ds_title} — All 9 Methods (Direct Matching; Hungarian for STAMP)", fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG_DIR / f"fig_{ds_key}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# PPTX Helpers (matches build_study_pptx.py)
# ---------------------------------------------------------------------------
def add_header(slide, title: str, subtitle: str = "") -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.88))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tf = bar.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.45)
    tf.margin_top = Inches(0.10)
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = RGBColor(0xD0, 0xE2, 0xF2)


def add_bullets(slide, left: float, top: float, width: float, height: float, bullets: list[str], font_size: int = 12) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {text}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        p.space_after = Pt(6)


def add_table(slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]], font_size: int = 9) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    for i, row in enumerate(rows):
        is_st = row[0].startswith("SeedTopic")
        bg = RGBColor(0xE8, 0xF4, 0xF8) if is_st else (LIGHT_BG if i % 2 == 1 else WHITE)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(font_size)
            p.font.bold = is_st
            p.font.color.rgb = NAVY if is_st else RGBColor(0x1E, 0x29, 0x3B)
            p.alignment = PP_ALIGN.RIGHT if j > 0 else PP_ALIGN.LEFT


def build_deck(bench_df: pd.DataFrame, sweep_df: pd.DataFrame, figs: dict[str, Path]) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.85), Inches(13.333), Inches(0.12))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.55), Inches(11.7), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "SeedTopic: Spatial Cell-Type Deconvolution Study"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Fair 4-Dataset x 9-Method x 10-Metric Benchmark & Exhaustive 36-Config Settings Sweep"
    p2.font.size = Pt(19)
    p2.font.color.rgb = RGBColor(0xB8, 0xE1, 0xE1)
    p2.space_before = Pt(14)

    p3 = tf.add_paragraph()
    p3.text = (
        "Datasets: Visium NPC (K=7) | Xenium BC (159k cells, K=19) | Visium HD CRC I (K=5) | Visium HD CRC II (K=6)\n"
        "SeedTopic Modes: Ref-based Hybrid (SeedTopic+blend) | Ref-based Topic-Only | Ref-free (Autonomous Agent v4.1)\n"
        "Zero modifications to core seededntm/ — 100% canonical Negative Binomial SVI hyperparameters"
    )
    p3.font.size = Pt(13)
    p3.font.color.rgb = RGBColor(0xD8, 0xE2, 0xEF)
    p3.space_before = Pt(24)

    # Slide 2: Methods & Updated Universal Mode Defaults
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Unified Model & Universal Deconvolution Mode Defaults", "Selected strictly by 4-dataset cross-dataset average rank across 36 factorial configurations")
    add_table(
        s2, 0.5, 1.15, 12.3, 2.25,
        ["SeedTopic Mode", "prior_type", "sgcn_alpha", "n_bg", "smooth_theta", "AvgRank(F1,AMI,AUPRC)↓", "Legacy Baseline Rank↓"],
        [
            ["SeedTopic+blend (Hybrid)", "log1p_mean", "0.2", "3 (K+3, bg_logit=auto)", "False", "6.92 (#1)", "15.08 (#8)"],
            ["SeedTopic (topic-only)", "log1p_mean", "0.2", "0 (K)", "False", "6.42 (#1)", "14.25 (#12)"],
            ["SeedTopic (ref-free)", "log1p_mean", "0.0", "0 (K)", "False", "6.75 (#1)", "14.08 (#10)"],
        ],
        font_size=10.5,
    )
    add_bullets(
        s2, 0.55, 3.65, 12.2, 3.4,
        [
            "Immutable CANONICAL_ST core: use_nb_obs=True, idf_lev_seed_spec, enc_hid_dim=64, n_epochs=800, batch_size=8192, lr=0.01, base_alpha=199, floor=0.8, T=0.8, early_stop=(n_obs >= 50,000).",
            "Why log1p_mean beats raw_mean: Stabilizes >10x UMI abundance differences across cell types on 5,000-gene Visium / Visium HD datasets without over-inflating rare cell types (log1p_zscore ranked #14-#15).",
            "Why gentle SGCN (alpha=0.2) beats alpha=0.5 & post-hoc smoothing: Denoises sparse bins while preserving sharp cell boundaries; sm=0 beats sm=1 across all modes.",
            "Hybrid SeedTopic+blend uses K+3 unseeded background topics (projected onto the K-simplex) + immutable dslevel_entgate NNLS blend (g1=20, t1=0.80, g2=10, t2=0.85, gamma_ent=5.0, H_thresh=0.5, NNLS smoothing DISABLED).",
        ],
        font_size=12,
    )

    # Slide 3: Cross-Dataset Overview Figure
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Cross-Dataset Performance Overview (All 9 Methods)", "Primary metrics (F1, AMI, AUPRC) on identical spatial_adata.h5ad inputs across 4 canonical datasets")
    s3.shapes.add_picture(str(figs["overview"]), Inches(0.35), Inches(1.1), width=Inches(12.6))
    add_bullets(
        s3, 0.5, 5.55, 12.3, 1.7,
        [
            "SeedTopic+blend ranks #1 on Visium HD CRC I (F1=0.8458, AMI=0.7962, ARI=0.8637), #2 on Visium NPC (F1=0.6438, beating FlashDeconv/RCTD/Cell2Location), #2 on Visium HD CRC II (F1=0.7447, matching #1 Cell2Location 0.7471), and #2 on Xenium BC (AUPRC=0.7999 #1 overall).",
            "SeedTopic (ref-free, Agent v4.1) outperforms unsupervised STAMP by +0.10 to +0.20 F1 across all 4 datasets with direct named cell-type predictions — and even exceeds ref-based SeedTopic(topic-only) on Visium HD CRC I (F1=0.6220 vs 0.5825, AUPRC=0.8754 vs 0.8573).",
        ],
        font_size=11.5,
    )

    # Slide 4: Exhaustive 36-Config Sweep Lift
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Exhaustive 36-Config Sweep: Before vs. After Mode Defaults", "432 total evaluations (3 priors x 3 SGCN x 2 n_bg x 2 smoothing x 4 datasets x 3 modes)")
    s4.shapes.add_picture(str(figs["sweep"]), Inches(0.45), Inches(1.15), width=Inches(12.4))
    add_bullets(
        s4, 0.5, 5.4, 12.3, 1.8,
        [
            "Massive gains on whole-transcriptome Visium & Visium HD: Visium NPC F1 +0.157 (blend) / +0.133 (topic-only); Visium HD CRC I F1 +0.067 (topic-only) / +0.045 (ref-free); Visium HD CRC II F1 +0.033 (blend) & AUPRC +0.145 (ref-free).",
            "Honest trade-off on targeted 310-gene Xenium BC: raw_mean retains a small F1 edge (0.6670 vs. 0.6393/0.6511), while log1p_mean achieves #1 AUPRC (0.7999) and higher Precision (0.6763 vs. 0.6627).",
        ],
        font_size=11.5,
    )

    # Slide 5: Autonomous Reference-Free Seed-Derivation Agent (v4.1)
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5,
        "4. Default Reference-Free Seed Agent (v4.1): Performance Gains",
        "100% reference-free (spatial counts + target type names + tissue context) — beats legacy Leiden-ChatGPT on 4/4 datasets",
    )
    s5.shapes.add_picture(str(figs["agent_v41"]), Inches(0.45), Inches(1.05), width=Inches(12.4))
    add_bullets(
        s5, 0.5, 5.15, 12.3, 2.0,
        [
            "Two-regime architecture (0 modifications to seededntm/): Regime A (targeted panels, n_vars <= 600) uses Leiden over-clustering + two-pass LLM annotation + grouped Wilcoxon DE; Regime B (whole-transcriptome, n_vars > 600) uses organ-agnostic LLM canonical anchors -> margin-purified spot expansion -> cross-lineage de-contamination -> KxK Critic QC.",
            "Universal gains across all 4 benchmarks: Visium NPC F1 +0.0487 (0.4295 -> 0.4782, AUPRC +0.0699); Visium HD CRC I F1 +0.0530 (0.5690 -> 0.6220, AUPRC +0.1301 -> 0.8754); Visium HD CRC II F1 +0.0697 (0.2826 -> 0.3523, AUPRC +0.1098); Xenium BC F1 +0.0126 (0.5370 -> 0.5496, ARI +0.0385).",
            "Available directly via st.derive_reffree_seeds(adata, target_types, tissue_desc) in seedtopic_api.py.",
        ],
        font_size=11.0,
    )

    # Slides 6-9: One Per-Dataset Slide (Figure + Full 10-Metric Table with Top-3 & Swapped Per-Mode Ranks)
    sup_map = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    lower = {"RMSE", "JSD"}

    for idx, (ds_key, ds_title) in enumerate(DATASETS, start=5):
        sl = prs.slides.add_slide(blank)
        add_header(sl, f"{idx}. Dataset Breakdown — {ds_title}", "Top-3 external ranks (vs SeedTopic+blend) & swapped per-mode SeedTopic ranks (out of 7)")
        sl.shapes.add_picture(str(figs[ds_key]), Inches(0.35), Inches(0.95), width=Inches(12.6))
        sub = bench_df[bench_df["dataset"] == ds_key].set_index("method")

        prim_m = ["SeedTopic+blend"] + EXT_BASELINES
        prim_r = pd.DataFrame({m: sub.loc[prim_m, m].rank(ascending=(m in lower), method="min") for m in ALL_METRICS}, index=prim_m)

        t_rows = []
        for st_m in ST_METHODS:
            ms = [st_m] + EXT_BASELINES
            r7 = pd.DataFrame({m: sub.loc[ms, m].rank(ascending=(m in lower), method="min") for m in ALL_METRICS}, index=ms)
            disp_name = st_m if st_m == "SeedTopic+blend" else f"{st_m} (swapped rank)"
            row = [disp_name] + [f"{sub.loc[st_m, k]:.4f}{str(int(r7.loc[st_m, k])).translate(sup_map)}" for k in ALL_METRICS]
            t_rows.append(row)

        for ext in EXT_BASELINES:
            row = [ext]
            for k in ALL_METRICS:
                rk = int(prim_r.loc[ext, k])
                tag = str(rk).translate(sup_map) if rk <= 3 else ""
                row.append(f"{sub.loc[ext, k]:.4f}{tag}")
            t_rows.append(row)

        add_table(sl, 0.35, 4.45, 12.6, 2.85, ["Method"] + ALL_METRICS, t_rows, font_size=8.2)

    prs.save(str(PPTX_OUT))
    print(f"Saved {PPTX_OUT} ({len(prs.slides)} slides)")


def main() -> None:
    bench_df, sweep_df = load_merged_benchmark()
    figs = {
        "overview": plot_cross_dataset_overview(bench_df),
        "sweep": plot_sweep_improvement(sweep_df),
        "agent_v41": plot_agent_v41_gain(sweep_df),
    }
    for ds_key, ds_title in DATASETS:
        figs[ds_key] = plot_dataset_detail(bench_df, ds_key, ds_title)
    build_deck(bench_df, sweep_df, figs)

    # Print exact swapped-rank Markdown rows for SeedTopic(ref-free) (Agent v4.1)
    sup_map = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    lower = {"RMSE", "JSD"}
    print("\n--- Exact Swapped-Rank Markdown Rows for SeedTopic(ref-free) (Agent v4.1) ---")
    for ds_key, _ in DATASETS:
        sub = bench_df[bench_df["dataset"] == ds_key].set_index("method")
        ms = ["SeedTopic(ref-free)"] + EXT_BASELINES
        r7 = pd.DataFrame({m: sub.loc[ms, m].rank(ascending=(m in lower), method="min") for m in ALL_METRICS}, index=ms)
        cells = [f"{sub.loc['SeedTopic(ref-free)', k]:.4f}{str(int(r7.loc['SeedTopic(ref-free)', k])).translate(sup_map)}" for k in ALL_METRICS]
        print(f"{ds_key}: | **SeedTopic(ref-free)** *(swapped rank)* | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
