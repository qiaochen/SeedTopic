#!/usr/bin/env python3
"""Generate 3-panel cross-cohort external CCC comparison figure (pi_fig8_multicohort_external.png):
  Panel A: Paired CRC (306k cells, WTX, n=6 paired) — LOPO call rate (%)
  Panel B: Pulmonary Fibrosis (1.11M cells, Xenium, n=35) — LOPO call rate (%)
  Panel C: Visium HD FineST (100k spots, measured 8 um GT) — Pearson r vs 8 um GT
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
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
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


def _bar_rate(ax, df: pd.DataFrame, items: list[tuple[str, str, str]], title: str, xlabel: str) -> None:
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
        txts.append(f"{rate:.1f}% ({tot}/{tst})")
    ax.barh(y, rates, height=0.62, color=cols, edgecolor="#334155", linewidth=0.5, zorder=3)
    vmax = max(rates) if rates else 1.0
    for yi, rt, txt in zip(y, rates, txts):
        ax.text(rt + vmax * 0.025, yi, txt, va="center", fontsize=8.4,
                fontweight="bold" if yi == len(items) - 1 else "normal", color="#1E293B")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel(xlabel, fontsize=9.2)
    ax.set_xlim(0, vmax * 1.56)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title(title, pad=8, loc="left")


def main() -> None:
    df_crc = pd.read_csv(EXT_CRC / "comparison_summary.csv").set_index("method")
    df_pf = pd.read_csv(EXT_MULTI / "xenium_pf" / "comparison_summary.csv").set_index("method")
    df_fn = pd.read_csv(EXT_MULTI / "finest_P2CRC" / "finest_external_summary.csv").set_index("method")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.35), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})

    # Panel A: Paired CRC (matched 306k, mCLR-matched for all 6 methods)
    _bar_rate(
        ax1, df_crc,
        [
            ("SeedTopic (mCLR, matched 306k)", "SeedTopic\n(mCLR)", C_NAVY),
            ("liana_mclr", "LIANA+\n(mCLR)", C_AMBER),
            ("cpdb_mclr", "CellPhoneDB\n(mCLR)", C_SLATE),
            ("Raw LxR (native, matched 306k)", "Raw L×R\n(native)", C_CORAL),
            ("cellchat_mclr", "CellChat v2\n(mCLR)", C_LIGHT),
            ("commot_mclr", "COMMOT\n(mCLR)", C_TEAL),
        ],
        "A. Paired CRC (306k cells, WTX)\nMatched mCLR LOPO call rate",
        "LOPO call rate (% of pairs)",
    )

    # Panel B: Xenium PF (1.11M cells, 35 donors)
    _bar_rate(
        ax2, df_pf,
        [
            ("SeedTopic (mCLR)", "SeedTopic\n(mCLR)", C_NAVY),
            ("Raw LxR (model_free)", "Raw L×R\n(native)", C_CORAL),
            ("cellchat_mclr", "CellChat v2\n(mCLR)", C_LIGHT),
            ("commot_mclr", "COMMOT\n(mCLR)", C_TEAL),
            ("cpdb_mclr", "CellPhoneDB\n(mCLR)", C_SLATE),
            ("liana_mclr", "LIANA+\n(mCLR)", C_AMBER),
        ],
        "B. Pulmonary Fibrosis (1.11M cells)\n35-donor LOPO call rate",
        "LOPO call rate (% of pairs)",
    )

    # Panel C: FineST Visium HD (16 um vs FineST 8 um -> measured 8 um GT)
    fn_items = [
        ("SeedTopic (theta)", "SeedTopic\n(θ)", C_NAVY),
        ("commot_native", "COMMOT\n(native)", C_TEAL),
        ("Raw LxR (model_free)", "Raw L×R\n(native)", C_CORAL),
        ("cellchat_native", "CellChat v2\n(native)", C_LIGHT),
        ("cpdb_native", "CellPhoneDB\n(native)", C_SLATE),
        ("liana_native", "LIANA+\n(native)", C_AMBER),
    ][::-1]
    y = np.arange(len(fn_items))
    h = 0.34
    v16 = [float(df_fn.loc[k, "pearson_16um_vs_8umGT"]) for k, _, _ in fn_items]
    vfn = [float(df_fn.loc[k, "pearson_finest_vs_8umGT"]) for k, _, _ in fn_items]
    cols = [c for _, _, c in fn_items]
    lbls = [l for _, l, _ in fn_items]

    ax3.barh(y - h / 2, v16, height=h, color="#CBD5E1", edgecolor="#475569", linewidth=0.5, label="16 µm bins", zorder=3)
    ax3.barh(y + h / 2, vfn, height=h, color=cols, edgecolor="#334155", linewidth=0.5, label="FineST 8 µm", zorder=3)
    for yi, a, b in zip(y, v16, vfn):
        delta = b - a
        sign = "+" if delta >= 0 else "−"
        ax3.text(max(a, b) + 0.02, yi + h * 0.25, f"{b:.3f} ({sign}{abs(delta):.2f})",
                 va="center", fontsize=8.2,
                 fontweight="bold" if yi == len(fn_items) - 1 else "normal",
                 color=C_CORAL if delta < 0 else "#1E293B")
    ax3.set_yticks(y)
    ax3.set_yticklabels(lbls, fontsize=8.8)
    ax3.set_xlabel("Pearson r vs measured 8 µm GT", fontsize=9.2)
    ax3.set_xlim(0, 1.32)
    ax3.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax3.legend(frameon=False, loc="lower right", fontsize=8.4)
    ax3.set_title("C. Visium HD FineST (100k spots)\nRecovery of measured 8 µm GT", pad=8, loc="left")

    fig.tight_layout(w_pad=1.6)
    out_path = OUT / "pi_fig8_multicohort_external.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved cross-cohort external CCC figure -> {out_path}")


if __name__ == "__main__":
    main()
