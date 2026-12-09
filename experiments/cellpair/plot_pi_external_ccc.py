#!/usr/bin/env python3
"""Generate clean external CCC baseline & null-calibration comparison figure (pi_fig7_external_ccc.png)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results_cellpair_harmonics"
EXT = ROOT / "external_ccc_crc"
OUT = ROOT / "pi_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.8,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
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
C_LIGHT = "#CBD5E1"


def main() -> None:
    df = pd.read_csv(EXT / "comparison_summary.csv").set_index("method")
    cal = pd.read_csv(EXT / "calibration_summary.csv").set_index("method")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.75), gridspec_kw={"width_ratios": [1.34, 1.0]})

    # Panel A: Discovery rate (%) of LOPO-validated Sender -> Receiver calls on exact matched 306,478-cell cache
    rows = [
        ("SeedTopic (mCLR, matched 306k)", "SeedTopic (mCLR)\n[spatial]", C_NAVY),
        ("liana_native", "LIANA+ (native)\n[non-spatial]", C_AMBER),
        ("liana_mclr", "LIANA+ (mCLR)\n[non-spatial]", "#F59E0B"),
        ("cpdb_mclr", "CellPhoneDB (mCLR)\n[non-spatial]", C_SLATE),
        ("Raw LxR (native, matched 306k)", "Raw L×R (native)\n[spatial]", C_CORAL),
        ("Raw LxR (mCLR, matched 306k)", "Raw L×R (mCLR)\n[spatial]", "#FCA5A5"),
        ("commot_mclr", "COMMOT (mCLR)\n[spatial OT]", "#14B8A6"),
        ("commot_native", "COMMOT (native)\n[spatial OT]", C_TEAL),
        ("cellchat_mclr", "CellChat v2 (mCLR)\n[spatial]", C_LIGHT),
        ("cellchat_native", "CellChat v2 (native)\n[spatial]", C_LIGHT),
        ("cpdb_native", "CellPhoneDB (native)\n[non-spatial]", C_LIGHT),
    ]

    rows = [r for r in rows if r[0] in df.index][::-1]
    y = np.arange(len(rows))
    rates, labels, cols, texts = [], [], [], []
    for key, lbl, col in rows:
        r = df.loc[key]
        rate = 100.0 * float(r["pair_lopo_total"]) / max(float(r["pair_tests"]), 1.0)
        rates.append(rate)
        labels.append(lbl)
        cols.append(col)
        pos, neg = int(r["pair_lopo_pos"]), int(r["pair_lopo_neg"])
        tot, tst = int(r["pair_lopo_total"]), int(r["pair_tests"])
        texts.append(f"{rate:.2f}%  ({tot}/{tst}; +{pos}/−{neg})")

    ax1.barh(y, rates, height=0.66, color=cols, edgecolor="#334155", linewidth=0.5, zorder=3)
    for yi, rate, txt in zip(y, rates, texts):
        ax1.text(rate + 0.20, yi, txt, va="center", fontsize=8.8,
                 fontweight="bold" if rate >= 5.0 else "normal", color="#1E293B")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.9)
    ax1.set_xlabel("Patient-replicated LOPO call rate (% of tested pairs, BH q < 0.05)")
    ax1.set_xlim(0, max(rates) * 1.62)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_title("A. Paired CRC (n = 6, exact 306k-cell cache):\nAll 6 CCC Methods (native & mCLR-matched)",
                  pad=8, loc="left", fontsize=11.3)

    # Panel B: Exact 31-flip Paired Sign-Flip Null Calibration (Sender -> Receiver pair level)
    cal_order = [
        ("SeedTopic (mCLR, matched 306k)", "SeedTopic\n(mCLR)", C_NAVY),
        ("liana_native", "LIANA+\n(native)", C_AMBER),
        ("liana_mclr", "LIANA+\n(mCLR)", "#F59E0B"),
        ("cpdb_mclr", "CPDB\n(mCLR)", C_SLATE),
        ("Raw LxR (native, matched 306k)", "Raw L×R\n(native)", C_CORAL),
        ("commot_mclr", "COMMOT\n(mCLR)", C_TEAL),
        ("cellchat_mclr", "CellChat\nv2", C_LIGHT),
    ]
    cal_order = [c for c in cal_order if c[0] in cal.index]

    x = np.arange(len(cal_order))
    obs_vals = [int(cal.loc[k, "observed_lopo"]) for k, _, _ in cal_order]
    null_max = [int(cal.loc[k, "null_lopo_max"]) for k, _, _ in cal_order]
    null_mean = [float(cal.loc[k, "null_lopo_mean"]) for k, _, _ in cal_order]

    w = 0.36
    b1 = ax2.bar(x - w / 2, obs_vals, w, color=[c[2] for c in cal_order], edgecolor="#334155", linewidth=0.5,
                 label="Observed (CRC vs REF)", zorder=3)
    b2 = ax2.bar(x + w / 2, null_max, w, color="#94A3B8", hatch="//", edgecolor="#334155", linewidth=0.5,
                 label="Null max (31 sign flips)", zorder=3)
    for rect, v in zip(b1, obs_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 2, f"{v}", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color="#1E293B")
    for rect, v, m in zip(b2, null_max, null_mean):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 2, f"{v}", ha="center", va="bottom",
                 fontsize=8.8, color="#475569")

    ax2.set_xticks(x)
    ax2.set_xticklabels([c[1] for c in cal_order], fontsize=8.6)
    ax2.set_ylabel("Sender → Receiver LOPO calls (BH q < 0.05)")
    ax2.set_ylim(0, max(obs_vals) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(frameon=False, loc="upper right", fontsize=9.0)
    ax2.set_title("B. Null-Permutation Calibration (31 sign flips)\nSeedTopic: 101 observed vs 0/31 null false calls",
                  pad=8, loc="left", fontsize=11.3)

    fig.tight_layout(w_pad=2.0)
    out_path = OUT / "pi_fig7_external_ccc.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved external CCC comparison figure -> {out_path}")


if __name__ == "__main__":
    main()
