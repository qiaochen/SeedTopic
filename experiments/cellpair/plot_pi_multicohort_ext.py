#!/usr/bin/env python3
"""Generate 4-panel (2x2) all-dataset external CCC comparison figure (pi_fig8_multicohort_external.png):
  Panel A: Paired CRC (306k cells, CosMx WTX, n=6 paired) — LOPO call rate (%)
  Panel B: Pulmonary Fibrosis (1.11M cells, Xenium, n=35) — LOPO call rate (%)
  Panel C: HCC Anti-PD-1 (16k spots, Visium WTX, 4 R vs 3 NR) — LOPO call rate (%) & small-n calibration
  Panel D: Visium HD FineST (100k spots, measured 8 um GT) — Pearson r vs measured 8 um GT
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results_cellpair_harmonics"
EXT_CRC = ROOT / "external_ccc_crc"
EXT_MULTI = ROOT / "external_ccc_multicohort"
OUT = ROOT / "pi_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

C_NAVY = "#1B365D"
C_TEAL = "#0F766E"
C_AMBER = "#D97706"
C_CORAL = "#D94F3D"
C_SLATE = "#64748B"
C_LIGHT = "#94A3B8"


def _bar_rate(
    ax,
    df: pd.DataFrame,
    items: list[tuple[str, str, str]],
    title: str,
    xlabel: str,
    extra_notes: dict[str, str] | None = None,
    xlim_mult: float = 1.56,
) -> None:
    items = [it for it in items if it[0] in df.index][::-1]
    y = np.arange(len(items))
    rates, labels, cols, txts = [], [], [], []
    for k, lbl, col in items:
        r = df.loc[k]
        tot, tst = int(r["pair_lopo_total"]), int(r["pair_tests"])
        rate = 100.0 * tot / max(tst, 1)
        rates.append(rate)
        labels.append(lbl)
        cols.append(col)
        note = extra_notes.get(k, "") if extra_notes else ""
        txts.append(f"{rate:.1f}% ({tot}/{tst}){note}")
    ax.barh(y, rates, height=0.62, color=cols, edgecolor="#334155", linewidth=0.5, zorder=3)
    vmax = max(rates) if max(rates) > 0 else 1.0
    for yi, rt, txt in zip(y, rates, txts):
        is_st = labels[yi].startswith("SeedTopic")
        ax.text(
            rt + vmax * 0.025, yi, txt, va="center", fontsize=8.2,
            fontweight="bold" if is_st else "normal",
            color=C_NAVY if is_st else "#1E293B",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(xlabel, fontsize=8.8)
    ax.set_xlim(0, vmax * xlim_mult)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title(title, pad=6, loc="left")


def main() -> None:
    df_crc = pd.read_csv(EXT_CRC / "comparison_summary.csv").set_index("method")
    df_pf = pd.read_csv(EXT_MULTI / "xenium_pf" / "comparison_summary.csv").set_index("method")
    df_hcc = pd.read_csv(EXT_MULTI / "hcc_pd1" / "comparison_summary.csv").set_index("method")
    df_hcc_cal = pd.read_csv(EXT_MULTI / "hcc_pd1" / "calibration_summary.csv").set_index("method")
    df_fn = pd.read_csv(EXT_MULTI / "finest_P2CRC" / "finest_external_summary.csv").set_index("method")

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.6, 5.15))

    # Panel A: Paired CRC (matched 306k, mCLR-matched for all 6 methods)
    _bar_rate(
        ax1, df_crc,
        [
            ("SeedTopic (mCLR, matched 306k)", "SeedTopic (mCLR)", C_NAVY),
            ("liana_mclr", "LIANA+ (mCLR)", C_AMBER),
            ("cpdb_mclr", "CellPhoneDB (mCLR)", C_SLATE),
            ("Raw LxR (native, matched 306k)", "Raw L×R (native)", C_CORAL),
            ("cellchat_mclr", "CellChat v2 (mCLR)", C_LIGHT),
            ("commot_mclr", "COMMOT (mCLR)", C_TEAL),
        ],
        "A. Paired CRC (306k cells, CosMx WTX, n=6 paired)  [higher is better →]",
        "LOPO-validated call rate (% of tested pairs, BH q < 0.05)",
        xlim_mult=1.52,
    )

    # Panel B: Xenium PF (1.11M cells, 35 donors)
    _bar_rate(
        ax2, df_pf,
        [
            ("SeedTopic (mCLR)", "SeedTopic (mCLR)", C_NAVY),
            ("Raw LxR (model_free)", "Raw L×R (native)", C_CORAL),
            ("cellchat_mclr", "CellChat v2 (mCLR)", C_LIGHT),
            ("commot_mclr", "COMMOT (mCLR)", C_TEAL),
            ("cpdb_mclr", "CellPhoneDB (mCLR)", C_SLATE),
            ("liana_mclr", "LIANA+ (mCLR)", C_AMBER),
        ],
        "B. Pulmonary Fibrosis (1.11M cells, Xenium, n=35)  [higher is better →]",
        "LOPO-validated call rate (% of tested pairs, BH q < 0.05)",
        xlim_mult=1.52,
    )

    # Panel C: HCC Anti-PD-1 (16k spots, Visium WTX, 4 R vs 3 NR — small-n stress test)
    hcc_notes = {
        "SeedTopic (mCLR)": "  [calibrated; MHC-I/COL/MHC-II top 3 nom.]",
        "liana_mclr": f"  [calibrated; null max {int(df_hcc_cal.loc['liana_mclr', 'null_lopo_max'])}]",
        "commot_mclr": f"  [calibrated; null max {int(df_hcc_cal.loc['commot_mclr', 'null_lopo_max'])}]",
        "cellchat_mclr": f"  [calibrated; null max {int(df_hcc_cal.loc['cellchat_mclr', 'null_lopo_max'])}]",
        "cpdb_mclr": f"  [null max {int(df_hcc_cal.loc['cpdb_mclr', 'null_lopo_max'])} — inflated!]",
        "Raw LxR (model_free)": "  [+77 / 0 neg — depth bias!]",
    }
    _bar_rate(
        ax3, df_hcc,
        [
            ("SeedTopic (mCLR)", "SeedTopic (mCLR)", C_NAVY),
            ("liana_mclr", "LIANA+ (mCLR)", C_AMBER),
            ("commot_mclr", "COMMOT (mCLR)", C_TEAL),
            ("cellchat_mclr", "CellChat v2 (mCLR)", C_LIGHT),
            ("cpdb_mclr", "CellPhoneDB (mCLR)", C_SLATE),
            ("Raw LxR (model_free)", "Raw L×R (native)", C_CORAL),
        ],
        "C. HCC Anti-PD-1 (4 R vs 3 NR, Small-n Null Stress)  [← lower is better]",
        "Spurious call rate (% of pairs; 0% = well-calibrated, lower is better)",
        extra_notes=hcc_notes,
        xlim_mult=2.25,
    )
    ax3.text(
        0.985, 0.34, "← Lower is better\n(0% = calibrated;\ntall bar = inflated)",
        transform=ax3.transAxes, ha="right", va="bottom", fontsize=8.0, fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor=C_TEAL, linewidth=0.9),
    )

    # Panel D: FineST Visium HD (16 um vs FineST 8 um -> measured 8 um GT)
    fn_items = [
        ("SeedTopic (theta)", "SeedTopic (θ)", C_NAVY),
        ("commot_native", "COMMOT (native)", C_TEAL),
        ("Raw LxR (model_free)", "Raw L×R (native)", C_CORAL),
        ("cellchat_native", "CellChat v2 (native)", C_LIGHT),
        ("cpdb_native", "CellPhoneDB (native)", C_SLATE),
        ("liana_native", "LIANA+ (native)", C_AMBER),
    ][::-1]
    y = np.arange(len(fn_items))
    h = 0.34
    v16 = [float(df_fn.loc[k, "pearson_16um_vs_8umGT"]) for k, _, _ in fn_items]
    vfn = [float(df_fn.loc[k, "pearson_finest_vs_8umGT"]) for k, _, _ in fn_items]
    cols = [c for _, _, c in fn_items]
    lbls = [l for _, l, _ in fn_items]

    ax4.barh(y - h / 2, v16, height=h, color="#CBD5E1", edgecolor="#475569", linewidth=0.5, label="16 µm bins", zorder=3)
    ax4.barh(y + h / 2, vfn, height=h, color=cols, edgecolor="#334155", linewidth=0.5, label="FineST 8 µm", zorder=3)
    for yi, a, b in zip(y, v16, vfn):
        delta = b - a
        sign = "+" if delta >= 0 else "−"
        ax4.text(
            max(a, b) + 0.02, yi + h * 0.25, f"{b:.3f} ({sign}{abs(delta):.2f})",
            va="center", fontsize=8.2,
            fontweight="bold" if yi == len(fn_items) - 1 else "normal",
            color=C_CORAL if delta < 0 else (C_NAVY if yi == len(fn_items) - 1 else "#1E293B"),
        )
    ax4.set_yticks(y)
    ax4.set_yticklabels(lbls, fontsize=8.5)
    ax4.set_xlabel("Pearson r vs measured 8 µm GT (Visium HD only)", fontsize=8.8)
    ax4.set_xlim(0, 1.30)
    ax4.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax4.legend(frameon=False, loc="lower right", fontsize=8.2)
    ax4.set_title("D. Visium HD FineST (100k spots, 8 µm GT)  [higher is better →]", pad=6, loc="left")

    fig.tight_layout(h_pad=1.15, w_pad=1.6)
    out_path = OUT / "pi_fig8_multicohort_external.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4-panel all-dataset external CCC figure -> {out_path}")


if __name__ == "__main__":
    main()
