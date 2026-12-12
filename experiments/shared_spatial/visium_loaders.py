"""Benchmark-agnostic raw-count Visium cohort loaders shared across spatial studies.

Each loader returns an `AnnData` with:
  - `adata.X`              : CSR float32 raw integer UMI counts (zero normalization)
  - `adata.obsm["spatial"]`: float32 coordinates with large per-slide x-offsets so
                             spatial kNN graphs never bridge across tissue slides
  - `adata.obs["slide"]`   : slide identifier
  - cohort-specific external ground-truth columns (`ko_group`, `condition`, `patient`,
    `region`, `subtype`)

No gene-set filtering (neither MSigDB Hallmarks nor PROGENy footprints) is performed here;
each benchmark applies its own HVG + gene-set union on top of the returned raw AnnData.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

PERTURBMAP_DIR = REPO_ROOT / "experiments" / "gene_programs" / "data" / "perturb_map" / "extracted"
HCC_PD1_H5AD = REPO_ROOT / "experiments" / "cellpair" / "data" / "processed" / "hcc_pd1" / "cells.h5ad"
GBM_DIR = REPO_ROOT / "experiments" / "gene_programs" / "data" / "gbm_greenwald" / "extracted"

# External clinical/anatomical metadata for Greenwald et al. Cell 2024 (GSE237183)
GBM_SLIDE_META: dict[str, tuple[str, str, str]] = {
    "GSM7596550_UKF243_T_ST": ("UKF243", "core", "IDH_WT_GBM"),
    "GSM7596551_UKF248_T_ST": ("UKF248", "core", "IDH_WT_GBM"),
    "GSM7596552_UKF251_T_ST": ("UKF251", "core", "IDH_WT_GBM"),
    "GSM7596553_UKF255_T_ST": ("UKF255", "core", "IDH_WT_GBM"),
    "GSM7596554_UKF259_T_ST": ("UKF259", "core", "IDH_WT_GBM"),
    "GSM7596555_UKF260_T_ST": ("UKF260", "core", "IDH_WT_GBM"),
    "GSM7596556_UKF262_T_ST": ("UKF262", "core", "IDH_WT_GBM"),
    "GSM7596557_UKF266_T_ST": ("UKF266", "core", "IDH_WT_GBM"),
    "GSM7596558_UKF269_T_ST": ("UKF269", "core", "IDH_WT_GBM"),
    "GSM7596559_UKF275_T_ST": ("UKF275", "core", "IDH_WT_GBM"),
    "GSM7596560_UKF296_T_ST": ("UKF296", "core", "IDH_WT_GBM"),
    "GSM7596561_UKF304_T_ST": ("UKF304", "core", "IDH_WT_GBM"),
    "GSM7596562_UKF313_T_ST": ("UKF313", "core", "IDH_WT_GBM"),
    "GSM7596563_UKF334_T_ST": ("UKF334", "core", "IDH_WT_GBM"),
    "GSM7596564_UKF243_C_ST": ("UKF243", "infiltrating", "IDH_WT_GBM"),
    "GSM7596565_UKF248_C_ST": ("UKF248", "infiltrating", "IDH_WT_GBM"),
    "GSM7596566_UKF259_C_ST": ("UKF259", "infiltrating", "IDH_WT_GBM"),
    "GSM7596567_UKF269_C_ST": ("UKF269", "infiltrating", "IDH_WT_GBM"),
    "GSM7596568_MGH258_ST": ("MGH258", "core", "IDH_mut"),
    "GSM7596569_ZH881_1A_ST": ("ZH881", "core", "IDH_mut"),
    "GSM7596570_ZH881_1B_ST": ("ZH881", "core", "IDH_mut"),
    "GSM7596571_ZH881_2_ST": ("ZH881", "core", "IDH_mut"),
    "GSM7596572_ZH916_ST": ("ZH916", "core", "IDH_mut"),
    "GSM7596573_ZH1007_ST": ("ZH1007", "core", "IDH_mut"),
}
GBM_PAIRED_PATIENTS: tuple[str, ...] = ("UKF243", "UKF248", "UKF259", "UKF269")


def _map_perturbmap_ko_group(kmeans: str, phenotypes: str) -> str:
    k = str(kmeans).strip().lower()
    p = str(phenotypes).strip()
    if p.startswith("Tgfbr2"):
        return "Tgfbr2_KO"
    if p.startswith("Ifngr2"):
        return "Ifngr2_KO"
    if p.startswith("Jak2"):
        return "Jak2_KO"
    if k == "tumor" and p.startswith("KP_"):
        return "WT_tumor"
    if k == "normal" and (p in ("NA", "nan", "", "None")):
        return "Normal"
    return "Other"


def load_perturbmap_raw() -> ad.AnnData:
    """Load raw-count Perturb-map Visium cohort (Dhainaut et al. Cell 2022, GSE193460)."""
    slides = []
    for h5 in sorted(PERTURBMAP_DIR.glob("*_filtered_feature_bc_matrix.h5")):
        prefix = h5.name.replace("_filtered_feature_bc_matrix.h5", "")
        slide_id = "_".join(prefix.split("_")[1:])
        a = sc.read_10x_h5(h5)
        a.var_names_make_unique()
        a.X = a.X.tocsr().astype(np.float32)
        ann = pd.read_csv(PERTURBMAP_DIR / f"{prefix}_spot_annotation.csv.gz").set_index("barcode")
        pos = pd.read_csv(
            PERTURBMAP_DIR / f"{prefix}_tissue_positions_list.csv.gz",
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        ).set_index("barcode")
        common = [bc for bc in a.obs_names if bc in ann.index and bc in pos.index]
        a = a[common].copy()
        a.obs["slide"] = slide_id
        a.obs["ko_group"] = [
            _map_perturbmap_ko_group(ann.loc[bc, "kmeans"], ann.loc[bc, "phenotypes"])
            for bc in common
        ]
        coords = pos.loc[common, ["pxl_row", "pxl_col"]].to_numpy(dtype=np.float32)
        coords[:, 0] = coords[:, 0] - coords[:, 0].min() + float(len(slides) * 20_000.0)
        coords[:, 1] = coords[:, 1] - coords[:, 1].min()
        a.obsm["spatial"] = coords
        a.obs_names = [f"{slide_id}_{bc}" for bc in common]
        slides.append(a)
    adata = ad.concat(slides, join="inner", merge="same")
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)
    return adata


def load_hcc_pd1_raw() -> ad.AnnData:
    """Load raw-count Human HCC anti-PD-1 Visium cohort (Liu et al. J. Hepatol. 2023)."""
    adata = ad.read_h5ad(HCC_PD1_H5AD)
    adata.var_names_make_unique()
    adata.X = (
        adata.X.tocsr().astype(np.float32)
        if sparse.issparse(adata.X)
        else sparse.csr_matrix(np.asarray(adata.X, dtype=np.float32))
    )
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32).copy()
    for i, s in enumerate(sorted(adata.obs["sample"].astype(str).unique())):
        m = adata.obs["sample"].astype(str).to_numpy() == s
        coords[m, 0] = coords[m, 0] - coords[m, 0].min() + float(i * 30_000.0)
        coords[m, 1] = coords[m, 1] - coords[m, 1].min()
    adata.obsm["spatial"] = coords
    adata.obs["slide"] = adata.obs["sample"].astype(str)
    return adata


def load_gbm_raw() -> ad.AnnData:
    """Load raw-count Human GBM Visium Atlas (Greenwald et al. Cell 2024, GSE237183)."""
    slides = []
    for h5 in sorted(GBM_DIR.glob("*_filtered_feature_bc_matrix.h5")):
        prefix = h5.name.replace("_filtered_feature_bc_matrix.h5", "")
        if prefix not in GBM_SLIDE_META:
            continue
        patient, region, subtype = GBM_SLIDE_META[prefix]
        a = sc.read_10x_h5(h5)
        a.var_names_make_unique()
        a.X = a.X.tocsr().astype(np.float32)
        pos = pd.read_csv(
            GBM_DIR / f"{prefix}_tissue_positions_list.csv.gz",
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        ).set_index("barcode")
        common = [bc for bc in a.obs_names if bc in pos.index]
        a = a[common].copy()
        a.obs["slide"] = prefix
        a.obs["patient"] = patient
        a.obs["region"] = region
        a.obs["subtype"] = subtype
        coords = pos.loc[common, ["pxl_row", "pxl_col"]].to_numpy(dtype=np.float32)
        coords[:, 0] = coords[:, 0] - coords[:, 0].min() + float(len(slides) * 30_000.0)
        coords[:, 1] = coords[:, 1] - coords[:, 1].min()
        a.obsm["spatial"] = coords
        a.obs_names = [f"{prefix}_{bc}" for bc in common]
        slides.append(a)
    adata = ad.concat(slides, join="inner", merge="same")
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)
    return adata
