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
    "GSM7596587_mgh258":    ("MGH258", "unannotated",  "IDH_WT_GBM"),
    "GSM7596588_zh881inf":  ("ZH881",  "infiltrating", "IDH_WT_GBM"),
    "GSM7596589_zh881t1":   ("ZH881",  "core",         "IDH_WT_GBM"),
    "GSM7596590_zh916bulk": ("ZH916",  "bulk",         "IDH_WT_GBM"),
    "GSM7596591_zh916inf":  ("ZH916",  "infiltrating", "IDH_WT_GBM"),
    "GSM7596592_zh916t1":   ("ZH916",  "core",         "IDH_WT_GBM"),
    "GSM7596593_zh1007inf": ("ZH1007", "infiltrating", "IDH_WT_GBM"),
    "GSM7596594_zh1007nec": ("ZH1007", "core",         "IDH_WT_GBM"),
    "GSM7596595_zh1019inf": ("ZH1019", "infiltrating", "IDH_WT_GBM"),
    "GSM7596596_zh1019t1":  ("ZH1019", "core",         "IDH_WT_GBM"),
    "GSM7596597_zh8811a":   ("ZH881",  "bulk",         "IDH_WT_GBM"),
    "GSM7596598_zh8811b":   ("ZH881",  "bulk",         "IDH_WT_GBM"),
    "GSM7596599_zh8812":    ("ZH881",  "bulk",         "IDH_WT_GBM"),
    "GSM7596600_bwh23":     ("BWH23",  "unannotated",  "IDH_mut"),
    "GSM7596601_bwh24":     ("BWH24",  "unannotated",  "IDH_mut"),
    "GSM7596602_bwh25":     ("BWH25",  "unannotated",  "IDH_mut"),
    "GSM7596603_bwh28":     ("BWH28",  "unannotated",  "IDH_mut"),
    "GSM7596604_bwh35":     ("BWH35",  "unannotated",  "IDH_mut"),
    "GSM7596605_mgh259":    ("MGH259", "unannotated",  "IDH_mut"),
}
GBM_PAIRED_PATIENTS: tuple[str, ...] = ("ZH881", "ZH916", "ZH1007", "ZH1019")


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
        if "barcode" in pos.index:
            pos = pos.drop(index="barcode")
        pos["pxl_col"] = pd.to_numeric(pos["pxl_col"], errors="coerce")
        pos["pxl_row"] = pd.to_numeric(pos["pxl_row"], errors="coerce")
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
