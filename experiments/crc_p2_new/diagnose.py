#!/usr/bin/env python
"""Sanity diagnostics on whichever methods have finished (env: seededntm).

Runs the label-free evaluation (evaluate.py) into outputs/eval_interim/ (final outputs/eval/ is
untouched), then adds:
  depth_dependence.csv  Spearman between each proportion column and log total UMIs per cell
  depth_bins.csv        argmax composition per UMI quintile
  spatial_maps.png      argmax label map of the whole section per method
  prop_histograms.png   distribution of each proportion column per method

Usage:
    python experiments/crc_p2_new/diagnose.py              # -> outputs/eval_interim/
    python experiments/crc_p2_new/diagnose.py --out eval   # final: evaluation + diagnostics in outputs/eval/
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--out", default="eval_interim", help="output subdirectory of outputs/")
C.EVAL_DIR = C.OUT_DIR / _parser.parse_args().out
sys.argv = sys.argv[:1]
import evaluate as E  # noqa: E402

COLORS = {"Epithelial": "#d62728", "Immune": "#1f77b4", "Stromal": "#2ca02c"}


def main():
    import anndata as ad
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    E.main()
    out = C.EVAL_DIR
    target_types = C.load_target_types()
    st = ad.read_h5ad(C.SPATIAL_PATH, backed="r")
    cell_ids = st.obs_names.astype(str).tolist()
    coords = np.asarray(st.obsm["spatial"])
    log_umi = np.log1p(st.obs["panel_counts"].to_numpy(dtype=float))
    st.file.close()

    methods = [m for m in C.ALL_METHODS if (C.PROP_DIR / f"{m}_proportions.csv").exists()]
    props = {}
    for m in methods:
        if m in C.UNNAMED_METHODS:
            df = pd.read_csv(out / f"proportions_{m}_mapped.csv", index_col="cell_id")
        else:
            df = C.load_proportions(m)
        assert list(df.index.astype(str)) == cell_ids
        props[m] = df[target_types].to_numpy(dtype=float)

    rank_umi = E.column_ranks(log_umi[:, None])
    dep = pd.DataFrame({C.METHOD_LABELS[m]: E.cross_corr(E.column_ranks(P), rank_umi)[:, 0]
                        for m, P in props.items()}, index=pd.Index(target_types, name="cell_type")).T
    dep.index.name = "method"
    dep.to_csv(out / "depth_dependence.csv")

    q = pd.qcut(log_umi, 5, labels=[f"Q{i + 1}" for i in range(5)])
    rows = []
    for m, P in props.items():
        lab = np.array(target_types)[P.argmax(axis=1)]
        ct = pd.crosstab(q, lab, normalize="index").reindex(columns=target_types, fill_value=0)
        ct.insert(0, "method", C.METHOD_LABELS[m])
        rows.append(ct)
    depth_bins = pd.concat(rows)
    depth_bins.index.name = "umi_quintile"
    depth_bins.to_csv(out / "depth_bins.csv")

    n = len(props)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6), squeeze=False)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(cell_ids), size=min(80000, len(cell_ids)), replace=False)
    for ax, (m, P) in zip(axes[0], props.items()):
        lab = np.array(target_types)[P[sub].argmax(axis=1)]
        ax.scatter(coords[sub, 0], -coords[sub, 1], c=[COLORS[l] for l in lab], s=0.3, linewidths=0)
        ax.set_title(C.METHOD_LABELS[m]); ax.set_aspect("equal"); ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=t) for t, c in COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3)
    fig.savefig(out / "spatial_maps.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(n, len(target_types), figsize=(4 * len(target_types), 2.4 * n), squeeze=False)
    for i, (m, P) in enumerate(props.items()):
        for k, t in enumerate(target_types):
            axes[i, k].hist(P[:, k], bins=50, color=COLORS[t])
            axes[i, k].set_title(f"{C.METHOD_LABELS[m]}: {t}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "prop_histograms.png", dpi=90)
    plt.close(fig)
    print(f"Diagnostics written to {out}")


if __name__ == "__main__":
    main()
