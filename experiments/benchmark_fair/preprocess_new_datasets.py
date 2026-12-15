#!/usr/bin/env python
"""Preprocess newly added public 10x datasets (atera_BC, xenium5k_OC) into the
exact canonical format of experiments/benchmark_fair/data/processed/{dataset}/:
  - spatial_adata.h5ad       (raw counts in .X, .obsm['spatial'], .obs['cell_type'])
  - reference_subset.h5ad    (raw counts in .X, .obs['Cluster'], exact K target types)
  - ground_truth.csv         (ground_truth,coord_x,coord_y)
  - seeds.json               (ref-based Wilcoxon DE top-20 genes/type, 100% in spatial.var_names)

Usage:
    micromamba run -n seededntm python experiments/benchmark_fair/preprocess_new_datasets.py --datasets atera_BC xenium5k_OC
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

BENCH_DIR = Path(__file__).resolve().parent
RAW_DIR = BENCH_DIR / "data" / "raw"
PROC_DIR = BENCH_DIR / "data" / "processed"

# Harmonized lineage mapping for Atera WTA Breast Cancer <-> Janesick FFPE Breast Cancer scRNA-seq
ATERA_BC_SPATIAL_MAP = {
    "11q13 High Grade DCIS Cells": "DCIS_Tumor",
    "Luminal-like Amorphous DCIS Cells": "DCIS_Tumor",
    "Basal-like Structured DCIS Cells": "DCIS_Tumor",
    "11q13 High Grade DCIS Cells (Mitotic)": "DCIS_Tumor",
    "11q13 High Grade DCIS Tumor Cells (G1/S)": "DCIS_Tumor",
    "CAFs, Low Grade DCIS Associated": "Fibroblast_CAF",
    "CAFs, High Grade DCIS Associated": "Fibroblast_CAF",
    "CXCL14+ Fibroblasts": "Fibroblast_CAF",
    "Endothelial Cells": "Endothelial",
    "Myoepithelial Cells": "Myoepithelial",
    "Pericytes": "Pericytes",
    "T Lymphocytes": "T_Cells",
    "Macrophages": "Macrophages",
    "Myeloid Cells": "Macrophages",
    "Dendritic Cells": "Dendritic_Cells",
    "Plasma Cells": "B_Plasma_Cells",
    "Mast Cells": "Mast_Cells",
}

ATERA_BC_REF_MAP = {
    "Invasive_Tumor": "DCIS_Tumor",
    "DCIS_1": "DCIS_Tumor",
    "DCIS_2": "DCIS_Tumor",
    "Prolif_Invasive_Tumor": "DCIS_Tumor",
    "Stromal": "Fibroblast_CAF",
    "Endothelial": "Endothelial",
    "Myoepi_ACTA2+": "Myoepithelial",
    "Myoepi_KRT15+": "Myoepithelial",
    "Perivascular-Like": "Pericytes",
    "CD4+_T_Cells": "T_Cells",
    "CD8+_T_Cells": "T_Cells",
    "Macrophages_1": "Macrophages",
    "Macrophages_2": "Macrophages",
    "IRF7+_DCs": "Dendritic_Cells",
    "LAMP3+_DCs": "Dendritic_Cells",
    "B_Cells": "B_Plasma_Cells",
    "Mast_Cells": "Mast_Cells",
}

# Exact 1-to-1 matched mapping for Xenium Prime 5K Ovarian Cancer <-> 10x matched scFFPE Flex reference
XENIUM5K_OC_SPATIAL_MAP = {
    "Tumor Cells": "Tumor_Cells",
    "Proliferative Tumor Cells": "Proliferative_Tumor",
    "VEGFA+ Tumor Cells": "VEGFA_Tumor",
    "Inflammatory Tumor Cells": "Inflammatory_Tumor",
    "Malignant Cells Lining Cyst": "Malignant_Cyst",
    "Fallopian Tube Epithelium": "Fallopian_Epithelium",
    "Ciliated Epithelial Cells": "Ciliated_Epithelial",
    "Smooth Muscle Cells": "Smooth_Muscle",
    "Tumor Associated Fibroblasts": "Tumor_Fibroblasts",
    "Stromal Associated Fibroblasts": "Stromal_Fibroblasts",
    "Stromal Associated Endothelial Cells": "Endothelial",
    "Tumor Associated Endothelial Cells": "Endothelial",
    "Pericytes": "Pericytes",
    "Macrophages": "Macrophages",
    "T and NK Cells": "T_NK_Cells",
}

XENIUM5K_OC_REF_MAP = {
    "Tumor Cells": "Tumor_Cells",
    "Proliferative Tumor Cells": "Proliferative_Tumor",
    "VEGFA+ Tumor Cells": "VEGFA_Tumor",
    "Inflammatory Tumor Cells": "Inflammatory_Tumor",
    "Malignant Cells Lining Cyst": "Malignant_Cyst",
    "Fallopian Tube Epithelium": "Fallopian_Epithelium",
    "Ciliated Epithelial Cells": "Ciliated_Epithelial",
    "Smooth Muscle Cells": "Smooth_Muscle",
    "Tumor Associated Fibroblasts": "Tumor_Fibroblasts",
    "Stromal Associated Fibroblasts": "Stromal_Fibroblasts",
    "Endothelial Cells": "Endothelial",
    "Pericytes": "Pericytes",
    "Macrophages": "Macrophages",
    "T & NK Cells": "T_NK_Cells",
}

# Harmonized lineage mapping for Atera WTA Cervical Cancer <-> GSE297041 (18-sample CESC scRNA-seq)
ATERA_CC_SPATIAL_MAP = {
    "Metabolic Invasive Basal Cells": "Tumor_Squamous",
    "Hypoxic Tumor Cells": "Tumor_Squamous",
    "Differentiating Tumor Cells": "Tumor_Squamous",
    "Migratory Invasive Basal Cells": "Tumor_Squamous",
    "Parabasal Tumor Cells": "Tumor_Squamous",
    "Dyskeratotic Tumor Cells": "Tumor_Squamous",
    "Proliferative Parabasal Cells": "Tumor_Squamous",
    "Cytotoxic T Cells": "T_Cells",
    "Naive & Memory T Cells": "T_Cells",
    "Regulatory T Cells": "T_Cells",
    "Exhausted T Cells": "T_Cells",
    "B Cells": "B_Cells",
    "Plasma Cells": "Plasma_Cells",
    "Macrophages": "Myeloid_Macro_DC",
    "Dendritic Cells": "Myeloid_Macro_DC",
    "Neutrophils": "Neutrophils",
    "Mast Cells": "Mast_Cells",
    "Interstitial Fibroblasts": "Fibroblasts",
    "Cancer Associated Fibroblasts": "Fibroblasts",
    "Stroma & Smooth Muscle": "Smooth_Muscle_Stroma",
    "Smooth Muscle": "Smooth_Muscle_Stroma",
    "Endothelial Cells": "Endothelial",
}

ATERA_CC_REF_CLUSTER_MAP = {
    4: "Tumor_Squamous",
    6: "Tumor_Squamous",
    7: "Tumor_Squamous",
    8: "Tumor_Squamous",
    9: "Tumor_Squamous",
    11: "Tumor_Squamous",
    14: "Tumor_Squamous",
    18: "Tumor_Squamous",
    19: "Tumor_Squamous",
    20: "Tumor_Squamous",
    0: "T_Cells",
    2: "T_Cells",
    13: "T_Cells",
    22: "B_Cells",
    16: "Plasma_Cells",
    3: "Myeloid_Macro_DC",
    5: "Myeloid_Macro_DC",
    1: "Neutrophils",
    10: "Neutrophils",
    24: "Mast_Cells",
    12: "Fibroblasts",
    17: "Smooth_Muscle_Stroma",
    15: "Endothelial",
}


def derive_ref_seeds(ref_adata: ad.AnnData, spatial_var_names: list[str], top_n: int = 20) -> dict:
    """Yanai tau^2-weighted Wilcoxon DE top-20 seed derivation restricted to spatial_var_names.

    Suppresses ubiquitous/pan-lineage genes (low Yanai tau) and cross-type contamination
    (rel_expr < 0.8) without starving fine subtypes or touching spatial labels.
    """
    sp_set = set(spatial_var_names)
    shared = [str(g) for g in ref_adata.var_names if str(g) in sp_set]
    work = ref_adata[:, shared].copy()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)

    target_types = sorted(work.obs["Cluster"].astype(str).unique().tolist())
    K, G = len(target_types), len(shared)
    X_r = work.X.tocsr() if sparse.issparse(work.X) else sparse.csr_matrix(work.X)
    labels = work.obs["Cluster"].astype(str).values
    mu = np.zeros((K, G), dtype=np.float64)
    for k, ct in enumerate(target_types):
        mu[k] = np.asarray(X_r[labels == ct].mean(axis=0)).ravel()

    mu_max = mu.max(axis=0) + 1e-8
    tau = np.sum(1.0 - mu / mu_max[None, :], axis=0) / max(1, K - 1)
    rel_expr = mu / mu_max[None, :]

    work.obs["Cluster"] = work.obs["Cluster"].astype("category")
    sc.tl.rank_genes_groups(work, groupby="Cluster", method="wilcoxon", n_genes=G)
    g2i = {g: i for i, g in enumerate(shared)}
    zmat = np.zeros((K, G), dtype=np.float64)
    for k, ct in enumerate(target_types):
        names = work.uns["rank_genes_groups"]["names"][ct]
        scores = work.uns["rank_genes_groups"]["scores"][ct]
        for g, s in zip(names, scores):
            zmat[k, g2i[str(g)]] = max(0.0, float(s))

    seeds = {}
    for idx, ct in enumerate(target_types):
        w_rel = np.where(rel_expr[idx] >= 0.8, 1.0, 0.1)
        sv = zmat[idx] * (tau ** 2) * w_rel
        feats = [shared[i] for i in np.argsort(-sv)[:top_n]]
        assert len(feats) >= 3, f"Type collapse for {ct}: only {len(feats)} genes"
        seeds[ct] = {"features": feats, "topic_index": idx}
    return seeds


def save_canonical(
    ds_name: str,
    spatial_adata: ad.AnnData,
    ref_adata: ad.AnnData,
    n_top_hvg: int | None = None,
) -> None:
    out_dir = PROC_DIR / ds_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure raw CSR float32/int counts in .X
    if not sparse.issparse(spatial_adata.X):
        spatial_adata.X = sparse.csr_matrix(spatial_adata.X)
    else:
        spatial_adata.X = spatial_adata.X.tocsr()
    if not sparse.issparse(ref_adata.X):
        ref_adata.X = sparse.csr_matrix(ref_adata.X)
    else:
        ref_adata.X = ref_adata.X.tocsr()

    # Keep only cells with > 0 total counts
    sp_counts = np.asarray(spatial_adata.X.sum(axis=1)).ravel()
    if (sp_counts == 0).any():
        print(f"  Dropping {(sp_counts == 0).sum()} zero-count spatial cells")
        spatial_adata = spatial_adata[sp_counts > 0].copy()

    # Intersect genes with reference
    shared_genes = sorted(set(spatial_adata.var_names) & set(ref_adata.var_names))
    print(f"  Shared genes between spatial & reference: {len(shared_genes)}")
    spatial_adata = spatial_adata[:, shared_genes].copy()
    ref_adata = ref_adata[:, shared_genes].copy()

    # For whole-transcriptome (>6,000 genes), select top-5,000 HVGs (identical to visium_NPC / visiumHD_CRC)
    if n_top_hvg is not None and spatial_adata.n_vars > n_top_hvg:
        print(f"  Selecting top {n_top_hvg} HVGs (seurat_v3 on raw spatial counts)...")
        sc.pp.highly_variable_genes(spatial_adata, n_top_genes=n_top_hvg, flavor="seurat_v3", subset=False)
        hvg_genes = spatial_adata.var_names[spatial_adata.var["highly_variable"]].tolist()
        spatial_adata = spatial_adata[:, hvg_genes].copy()
        ref_adata = ref_adata[:, hvg_genes].copy()

    # Re-check non-zero counts after gene subsetting
    sp_counts = np.asarray(spatial_adata.X.sum(axis=1)).ravel()
    if (sp_counts == 0).any():
        print(f"  Dropping {(sp_counts == 0).sum()} zero-count spatial cells post-HVG")
        spatial_adata = spatial_adata[sp_counts > 0].copy()

    ref_counts = np.asarray(ref_adata.X.sum(axis=1)).ravel()
    if (ref_counts == 0).any():
        print(f"  Dropping {(ref_counts == 0).sum()} zero-count reference cells")
        ref_adata = ref_adata[ref_counts > 0].copy()

    # Derive ref-based Wilcoxon top-20 seeds
    seeds = derive_ref_seeds(ref_adata, list(spatial_adata.var_names), top_n=20)
    print(f"  Derived {len(seeds)} ref-based seed types (20 genes/type, 0 missing)")

    # Write ground_truth.csv
    coords = np.asarray(spatial_adata.obsm["spatial"], dtype=np.float64)
    gt_df = pd.DataFrame({
        "ground_truth": spatial_adata.obs["cell_type"].astype(str).values,
        "coord_x": coords[:, 0],
        "coord_y": coords[:, 1],
    })
    gt_df.to_csv(out_dir / "ground_truth.csv", index=False)

    # Save h5ad & seeds.json
    spatial_adata.write_h5ad(out_dir / "spatial_adata.h5ad")
    ref_adata.write_h5ad(out_dir / "reference_subset.h5ad")
    (out_dir / "seeds.json").write_text(json.dumps(seeds, indent=2) + "\n")

    print(f"  [SAVED] {out_dir}")
    print(f"          spatial_adata:    {spatial_adata.shape} (K={spatial_adata.obs['cell_type'].nunique()})")
    print(f"          reference_subset: {ref_adata.shape} (K={ref_adata.obs['Cluster'].nunique()})")
    print("          Spatial label counts:")
    for ct, cnt in spatial_adata.obs["cell_type"].value_counts().items():
        print(f"            {ct:24s}: {cnt:7d}")


def preprocess_atera_bc() -> None:
    print("\n=== Preprocessing atera_BC (Atera WTA FFPE Breast Cancer) ===")
    raw = RAW_DIR / "atera_BC"
    adata = sc.read_10x_h5(str(raw / "cell_feature_matrix.h5"))
    adata.var_names_make_unique()
    adata.obs_names = adata.obs_names.astype(str)

    cells = pd.read_parquet(raw / "cells.parquet")
    cells["cell_id"] = cells["cell_id"].astype(str)
    cells = cells.set_index("cell_id")

    groups = pd.read_csv(raw / "cell_groups.csv")
    groups["cell_id"] = groups["cell_id"].astype(str)
    groups = groups.set_index("cell_id")
    groups["mapped"] = groups["group"].map(ATERA_BC_SPATIAL_MAP)
    groups = groups[groups["mapped"].notna()]

    common_ids = [cid for cid in adata.obs_names if cid in groups.index and cid in cells.index]
    adata = adata[common_ids].copy()
    adata.obs["cell_type"] = groups.loc[common_ids, "mapped"].astype(str).values
    adata.obs["orig_group"] = groups.loc[common_ids, "group"].astype(str).values
    adata.obsm["spatial"] = cells.loc[common_ids, ["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)

    # Load Janesick Breast Cancer FFPE scRNA-seq reference
    ref = ad.read_h5ad(PROC_DIR / "xenium_BC" / "reference_subset.h5ad")
    ref.var_names_make_unique()
    ref.obs["Cluster"] = ref.obs["Annotation"].astype(str).map(ATERA_BC_REF_MAP)
    ref = ref[ref.obs["Cluster"].notna()].copy()
    ref.obs["Cluster"] = ref.obs["Cluster"].astype(str)

    assert set(adata.obs["cell_type"].unique()) == set(ref.obs["Cluster"].unique()), (
        f"Label mismatch: spatial={set(adata.obs['cell_type'].unique())} vs ref={set(ref.obs['Cluster'].unique())}"
    )
    save_canonical("atera_BC", adata, ref, n_top_hvg=5000)


def preprocess_xenium5k_oc() -> None:
    print("\n=== Preprocessing xenium5k_OC (Xenium Prime 5K FFPE Ovarian Cancer) ===")
    raw = RAW_DIR / "xenium5k_OC"
    adata = sc.read_10x_h5(str(raw / "cell_feature_matrix.h5"))
    adata.var_names_make_unique()
    adata.obs_names = adata.obs_names.astype(str)

    cells = pd.read_parquet(raw / "cells.parquet")
    cells["cell_id"] = cells["cell_id"].astype(str)
    cells = cells.set_index("cell_id")

    groups = pd.read_csv(raw / "cell_groups.csv")
    groups["cell_id"] = groups["cell_id"].astype(str)
    groups = groups.set_index("cell_id")
    groups["mapped"] = groups["group"].map(XENIUM5K_OC_SPATIAL_MAP)
    groups = groups[groups["mapped"].notna()]

    common_ids = [cid for cid in adata.obs_names if cid in groups.index and cid in cells.index]
    adata = adata[common_ids].copy()
    adata.obs["cell_type"] = groups.loc[common_ids, "mapped"].astype(str).values
    adata.obs["orig_group"] = groups.loc[common_ids, "group"].astype(str).values
    adata.obsm["spatial"] = cells.loc[common_ids, ["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)

    # Load official matched 10x Ovarian Cancer scFFPE Flex reference
    ref = sc.read_10x_h5(str(raw / "sc_reference_counts.h5"))
    ref.var_names_make_unique()
    ref.obs_names = ref.obs_names.astype(str)
    ref_ann = pd.read_csv(raw / "sc_reference_annotations.csv")
    ref_ann["Barcode"] = ref_ann["Barcode"].astype(str)
    ref_ann = ref_ann.set_index("Barcode")
    ref_ann["mapped"] = ref_ann["Cell Annotation"].map(XENIUM5K_OC_REF_MAP)
    ref_ann = ref_ann[ref_ann["mapped"].notna()]

    ref_ids = [b for b in ref.obs_names if b in ref_ann.index]
    ref = ref[ref_ids].copy()
    ref.obs["Cluster"] = ref_ann.loc[ref_ids, "mapped"].astype(str).values

    assert set(adata.obs["cell_type"].unique()) == set(ref.obs["Cluster"].unique()), (
        f"Label mismatch: spatial={set(adata.obs['cell_type'].unique())} vs ref={set(ref.obs['Cluster'].unique())}"
    )
    save_canonical("xenium5k_OC", adata, ref, n_top_hvg=None)


def preprocess_atera_cc() -> None:
    print("\n=== Preprocessing atera_CC (Atera WTA FFPE Cervical Cancer) ===")
    raw = RAW_DIR / "atera_CC"
    adata = sc.read_10x_h5(str(raw / "cell_feature_matrix.h5"))
    adata.var_names_make_unique()
    adata.obs_names = adata.obs_names.astype(str)

    cells = pd.read_parquet(raw / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
    cells["cell_id"] = cells["cell_id"].astype(str)
    cells = cells.set_index("cell_id")

    groups = pd.read_csv(raw / "cell_groups.csv")
    groups["cell_id"] = groups["cell_id"].astype(str)
    groups = groups.set_index("cell_id")
    groups["mapped"] = groups["group"].map(ATERA_CC_SPATIAL_MAP)
    groups = groups[groups["mapped"].notna()]

    common_ids = [cid for cid in adata.obs_names if cid in groups.index and cid in cells.index]
    adata = adata[common_ids].copy()
    adata.obs["cell_type"] = groups.loc[common_ids, "mapped"].astype(str).values
    adata.obs["orig_group"] = groups.loc[common_ids, "group"].astype(str).values
    adata.obsm["spatial"] = cells.loc[common_ids, ["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)

    # Load external GSE297041 (18-sample human CESC scRNA-seq) reference
    ref = ad.read_h5ad(raw / "gse297041_raw.h5ad")
    ref.var_names_make_unique()
    ref.obs["Cluster"] = ref.obs["seurat_clusters"].astype(int).map(ATERA_CC_REF_CLUSTER_MAP)
    ref = ref[ref.obs["Cluster"].notna()].copy()
    ref.obs["Cluster"] = ref.obs["Cluster"].astype(str)

    # Stratified cap at 2,500 cells/type (seed=0) to keep reference balanced & fast (~19k cells)
    rng = np.random.default_rng(0)
    keep_idx = []
    for ct, grp in ref.obs.groupby("Cluster", observed=True):
        idx = grp.index.to_numpy()
        if len(idx) > 2500:
            idx = rng.choice(idx, size=2500, replace=False)
        keep_idx.extend(idx.tolist())
    ref = ref[keep_idx].copy()

    assert set(adata.obs["cell_type"].unique()) == set(ref.obs["Cluster"].unique()), (
        f"Label mismatch: spatial={set(adata.obs['cell_type'].unique())} vs ref={set(ref.obs['Cluster'].unique())}"
    )
    save_canonical("atera_CC", adata, ref, n_top_hvg=5000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["atera_BC", "xenium5k_OC"],
        choices=["atera_BC", "xenium5k_OC", "atera_CC"],
    )
    args = ap.parse_args()
    if "atera_BC" in args.datasets:
        preprocess_atera_bc()
    if "xenium5k_OC" in args.datasets:
        preprocess_xenium5k_oc()
    if "atera_CC" in args.datasets:
        preprocess_atera_cc()


if __name__ == "__main__":
    main()
