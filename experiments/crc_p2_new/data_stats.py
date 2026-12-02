#!/usr/bin/env python
"""Basic statistics of the raw spatial and reference files (env: seededntm).

Writes outputs/data_stats.json and outputs/data_stats.md.

Usage:
    python experiments/crc_p2_new/data_stats.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

logger = C.get_logger(__name__)


def matrix_stats(X, var_names):
    X = X.tocsr()
    umis = np.asarray(X.sum(axis=1)).ravel()
    genes = np.diff(X.indptr)
    mt = np.array([str(g).startswith("MT-") for g in var_names])
    mt_frac = np.asarray(X[:, mt].sum(axis=1)).ravel() / np.maximum(umis, 1)
    q = lambda v: {p: float(np.percentile(v, p)) for p in (5, 25, 50, 75, 95)}
    return {
        "n_obs": int(X.shape[0]), "n_vars": int(X.shape[1]),
        "density": float(X.nnz / (X.shape[0] * X.shape[1])),
        "umis_per_obs": q(umis), "genes_per_obs": q(genes),
        "mean_mt_frac": float(mt_frac.mean()),
        "n_zero_count_obs": int((umis == 0).sum()), "n_obs_lt100_umis": int((umis < 100).sum()),
        "n_genes_detected": int((np.diff(X.tocsc().indptr) > 0).sum()),
    }


def main():
    import anndata as ad
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    st = ad.read_h5ad(C.SPATIAL_RAW)
    s = {"file": str(C.SPATIAL_RAW), **matrix_stats(st.X, st.var_names)}
    s["obs_columns"] = list(st.obs.columns)
    for col in ("section", "assigner", "mask_arm"):
        if col in st.obs:
            s[col] = st.obs[col].astype(str).value_counts().to_dict()
    s["n_bins_per_cell"] = {p: float(np.percentile(st.obs["n_bins"], p)) for p in (5, 50, 95)}
    s["extent_px"] = {"x": [float(st.obs["cx_px"].min()), float(st.obs["cx_px"].max())],
                      "y": [float(st.obs["cy_px"].min()), float(st.obs["cy_px"].max())]}
    st_genes = set(st.var_names)
    del st

    ref = ad.read_h5ad(C.REFERENCE_RAW)
    r = {"file": str(C.REFERENCE_RAW), **matrix_stats(ref.X, ref.var_names)}
    r["obs_columns"] = list(ref.obs.columns)
    r["cells_per_sample"] = ref.obs[C.REF_SAMPLE_COL].astype(str).value_counts().to_dict()
    r["Level1"] = ref.obs["Level1"].astype(str).value_counts().to_dict()
    r["Level2"] = ref.obs["Level2"].astype(str).value_counts().to_dict()
    p2 = ref.obs[C.REF_SAMPLE_COL].astype(str) == C.REF_SAMPLE
    r[f"{C.REF_SAMPLE}_Level2"] = ref.obs.loc[p2, "Level2"].astype(str).value_counts().to_dict()
    ref_genes = set(ref.var_names)

    overlap = {"shared": len(st_genes & ref_genes), "spatial_only": sorted(st_genes - ref_genes),
               "reference_only_n": len(ref_genes - st_genes)}
    out = {"spatial": s, "reference": r, "gene_overlap": overlap}
    with open(C.OUT_DIR / "data_stats.json", "w") as f:
        json.dump(out, f, indent=2)

    lines = ["# Data statistics", "", "| statistic | spatial | reference |", "|---|---|---|"]
    for key, fn in [("cells", lambda d: d["n_obs"]), ("genes", lambda d: d["n_vars"]),
                    ("genes detected", lambda d: d["n_genes_detected"]),
                    ("density", lambda d: f"{d['density']:.4f}"),
                    ("median UMIs/cell", lambda d: d["umis_per_obs"][50]),
                    ("median genes/cell", lambda d: d["genes_per_obs"][50]),
                    ("mean MT- fraction", lambda d: f"{d['mean_mt_frac']:.4f}"),
                    ("zero-count cells", lambda d: d["n_zero_count_obs"]),
                    ("cells < 100 UMIs", lambda d: d["n_obs_lt100_umis"])]:
        lines.append(f"| {key} | {fn(s)} | {fn(r)} |")
    lines += ["", f"Shared genes: {overlap['shared']}; spatial-only: {overlap['spatial_only']}; "
                  f"reference-only: {overlap['reference_only_n']}", "",
              f"## {C.REF_SAMPLE} Level2 cell counts", "", "| type | cells |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in r[f"{C.REF_SAMPLE}_Level2"].items()]
    (C.OUT_DIR / "data_stats.md").write_text("\n".join(lines) + "\n")
    logger.info(f"Wrote {C.OUT_DIR / 'data_stats.md'}")


if __name__ == "__main__":
    main()
