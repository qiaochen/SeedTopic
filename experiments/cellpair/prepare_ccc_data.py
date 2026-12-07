"""Build unified cell-level AnnData for the CCC validation datasets.

Each output `data/processed/{dataset}/cells.h5ad` has
  X                raw integer counts (CSR), var_names = gene symbols
  obs.cell_type    author annotation (or documented label transfer)
  obs.sample       tissue section; edges never cross samples
  obs.condition    case/control label ("NA" when the dataset has none)
  obs.patient      donor id (pseudo-replication guard for differential tests)
  obsm.spatial     coordinates in microns (pixels/arbitrary units where noted)
  uns.provenance   JSON string with sources, filters and label provenance

Datasets (reference paper in brackets):
  vhd_crc      Visium HD CRC 8um bins, 3 tumour + 2 normal-adjacent  [FineST, Harmonics]
  hcc_pd1      Visium HCC anti-PD-1, 4 responders + 3 non-responders [FineST]
  xenium_pf    Xenium lung, 9 unaffected + 26 pulmonary fibrosis      [Harmonics]
  cosmx_nsclc  CosMx NSCLC, 8 sections / 5 patients                  [NicheCompass]
  slideseqv2   Slide-seqV2 mouse hippocampus                         [COMMOT, NicheCompass]
  seqfish      seqFISH mouse organogenesis                           [NicheCompass]
  crc_wtx      CosMx whole transcriptome CRC, 8 sections / 7 patients, pathologist domains
               REF / TVA / CRC                                        [Crowell et al. 2025]

Usage:
  python experiments/cellpair/prepare_ccc_data.py --dataset hcc_pd1 --clean
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger("prepare_ccc_data")

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
PROCESSED = HERE / "data" / "processed"
CRC_SC_REF = (HERE.parents[1] / "experiments" / "benchmark_fair" / "data" / "raw"
              / "visiumHD_CRC_reference" / "sc_reference.h5ad")

DATASETS = ["vhd_crc", "hcc_pd1", "xenium_pf", "cosmx_nsclc", "slideseqv2", "seqfish", "crc_wtx"]

# Cells kept per sample: a contiguous square window around the tissue median.
MAX_CELLS_PER_SAMPLE = {"vhd_crc": 100_000, "xenium_pf": 30_000, "cosmx_nsclc": 60_000}
MIN_COUNTS = {"vhd_crc": 20, "hcc_pd1": 200, "xenium_pf": 10, "cosmx_nsclc": 20,
              "slideseqv2": 10, "seqfish": 10, "crc_wtx": 20}

# crc_wtx: whole fields of view (the authors removed cells near FOV borders, so a FOV is a
# natural tile) sampled per section and pathologist domain until CRC_CELLS_PER_DOMAIN cells.
CRC_WTX_SECTIONS = ("110", "120", "210", "221", "222", "231", "232", "242")
CRC_CELLS_PER_DOMAIN = 25_000
CRC_FOV_SEED = 0
CRC_WTX_CLASSES = {
    "epi.stem-like_LGR5": "epi_stem", "epi.stem-like_CLU": "epi_stem",
    "epi.prolif": "epi_prolif", "epi.prolif_H1": "epi_prolif", "epi.prolif_STMN1": "epi_prolif",
    "epi.prolif_TACC3": "epi_prolif",
    "epi.fetal-like_EMP1": "epi_fetal", "epi.fetal-like_MMP7": "epi_fetal",
    "epi.inflam_REG1A": "epi_fetal",
    "epi.goblet": "epi_secretory", "epi.goblet-like_REG4": "epi_secretory",
    "epi.paneth-like_DEFA6": "epi_secretory",
    "epi.entero": "epi_entero", "epi.entero-like_ACSF2": "epi_entero",
    "epi.entero-like_EREG": "epi_entero",
    "epi.EE": "epi_EE",
    "CAF": "CAF", "CAF.myo_FAP": "CAF", "CAF_F3": "CAF", "IAF_MMP": "CAF",
    "fib_ADAMDEC1": "fibroblast", "fib_C7": "fibroblast", "fib_JUN/FOS": "fibroblast",
    "fib_PI16": "fibroblast", "fib.TLS": "fibroblast",
    "SMC/fib.myo": "SMC_myofib", "pericytes": "pericyte", "BEC": "endothelial",
    "LEC": "lymphatic", "Th": "T_CD4", "Tc": "T_CD8", "B.activated": "B", "B.naive": "B",
    "PC_IgA1": "plasma", "PC_IgD": "plasma", "PC_IgG": "plasma", "PC_IgM": "plasma",
    "TAM": "macrophage", "PVM": "macrophage", "cDC": "DC", "DC.lymphoid": "DC",
    "neutrophil": "neutrophil", "mast": "mast",
}
MIN_CELLS_PER_TYPE = 20

CRC_COARSE = {
    "Tumor I": "Tumor", "Tumor II": "Tumor", "Tumor III": "Tumor", "Tumor IV": "Tumor",
    "Tumor V": "Tumor", "Goblet": "Goblet", "Enterocyte": "Enterocyte",
    "Epithelial": "Epithelial_other", "Tuft": "Epithelial_other",
    "Neuroendocrine": "Epithelial_other", "CAF": "CAF", "Fibroblast": "Fibroblast",
    "Vascular Fibroblast": "Fibroblast", "Proliferating Fibroblast": "Fibroblast",
    "Myofibroblast": "Myofibroblast", "Smooth Muscle": "SMC", "SM Stress Response": "SMC",
    "Unknown III (SM)": "SMC", "vSM": "Pericyte_vSM", "Pericytes": "Pericyte_vSM",
    "Endothelial": "Endothelial", "Lymphatic Endothelial": "Lymphatic",
    "CD4 T cell": "CD4_T", "CD8 Cytotoxic T cell": "CD8_T_NK", "CD8 T cell": "CD8_T_NK",
    "NK": "CD8_T_NK", "Mature B": "B", "Memory B": "B", "Plasma": "Plasma",
    "Macrophage": "Macrophage", "Proliferating Macrophages": "Macrophage",
    "Neutrophil": "Neutrophil", "Mast": "Mast", "mRegDC": "DC", "pDC": "DC", "cDC I": "DC",
    "Proliferating Immune II": "Proliferating_immune", "Enteric Glial": "Glial",
    "Adipocyte": "Adipocyte",
}

# Canonical HCC TME markers (FineST / original study cell classes).
HCC_MARKERS = {
    "Hepatocyte_malignant": ["ALB", "APOA1", "APOC3", "TF", "HP", "FGB", "SERPINA1", "APOA2"],
    "Cholangiocyte": ["KRT19", "KRT7", "EPCAM", "SOX9", "SPP1"],
    "Fibroblast_CAF": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "ACTA2", "TAGLN", "POSTN"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "PLVAP", "ENG", "RAMP2"],
    "Macrophage": ["CD68", "CD163", "C1QA", "C1QB", "C1QC", "LYZ", "AIF1", "CSF1R"],
    "T_NK": ["CD3D", "CD3E", "CD2", "TRAC", "NKG7", "GZMA", "CCL5"],
    "B_plasma": ["MS4A1", "CD79A", "IGKC", "JCHAIN", "MZB1", "IGHG1"],
}


def to_int_csr(X) -> sp.csr_matrix:
    X = sp.csr_matrix(X)
    if not np.allclose(X.data, np.round(X.data)):
        raise ValueError("matrix is not integer counts")
    X.data = np.round(X.data).astype(np.float32)
    X.eliminate_zeros()
    return X


def crop_center(coords: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n cells closest (Chebyshev) to the median: a square window."""
    if len(coords) <= n:
        return np.arange(len(coords))
    d = np.abs(coords - np.median(coords, 0)).max(1)
    return np.sort(np.argsort(d, kind="stable")[:n])


def finalize(adata, dataset: str, prov: dict):
    """Filter low-count cells and rare types, crop per sample, attach provenance."""
    import anndata as ad

    n0 = adata.n_obs
    tot = np.asarray(adata.X.sum(1)).ravel()
    adata = adata[tot >= MIN_COUNTS[dataset]].copy()
    cap = MAX_CELLS_PER_SAMPLE.get(dataset)
    if cap:
        keep = []
        for s in adata.obs["sample"].unique():
            idx = np.where(adata.obs["sample"].to_numpy() == s)[0]
            keep.append(idx[crop_center(adata.obsm["spatial"][idx], cap)])
        adata = adata[np.sort(np.concatenate(keep))].copy()
    vc = adata.obs["cell_type"].value_counts()
    rare = vc[vc < MIN_CELLS_PER_TYPE].index.tolist()
    adata = adata[~adata.obs["cell_type"].isin(rare)].copy()
    adata.var_names_make_unique()
    for c in ["cell_type", "sample", "condition", "patient"]:
        adata.obs[c] = adata.obs[c].astype(str).astype("category")
    prov.update({
        "dataset": dataset, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_cells_before_filter": int(n0), "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars), "min_counts": MIN_COUNTS[dataset],
        "max_cells_per_sample": cap, "dropped_rare_types": rare,
        "samples": adata.obs["sample"].value_counts().sort_index().to_dict(),
        "conditions": adata.obs.groupby("sample", observed=True)["condition"].first().to_dict(),
        "cell_types": adata.obs["cell_type"].value_counts().to_dict(),
        "median_counts": float(np.median(np.asarray(adata.X.sum(1)).ravel())),
    })
    adata.uns["provenance"] = json.dumps(prov, default=str)
    assert isinstance(adata, ad.AnnData)
    return adata


# ---------------------------------------------------------------- vhd_crc
def _nb_reference(ref_path: Path, coarse: dict, n_markers: int = 60):
    import anndata as ad

    ref = ad.read_h5ad(ref_path)
    lab = ref.obs["Cluster"].astype(str).map(coarse)
    ok = lab.notna().to_numpy()
    X = sp.csr_matrix(ref.X)[ok]
    lab = lab[ok].to_numpy()
    genes = np.asarray(ref.var_names).astype(str)
    types = np.unique(lab)
    G = sp.csr_matrix((np.ones(len(lab)), (np.searchsorted(types, lab), np.arange(len(lab)))),
                      shape=(len(types), len(lab)))
    sums = np.asarray((G @ X).todense())
    cp = sums / sums.sum(1, keepdims=True) * 1e4
    sel = set()
    for t in range(len(types)):
        rest = np.delete(cp, t, 0).mean(0)
        lfc = np.log2((cp[t] + 0.1) / (rest + 0.1))
        lfc[cp[t] < 0.5] = -np.inf
        sel.update(np.argsort(-lfc)[:n_markers].tolist())
    sel = np.array(sorted(sel))
    p = (sums[:, sel] + 1.0) / (sums[:, sel] + 1.0).sum(1, keepdims=True)
    return types, genes[sel], np.log(p)


def _nb_classify(X: sp.csr_matrix, var_names, types, ref_genes, logp) -> np.ndarray:
    pos = pd.Index(var_names).get_indexer(ref_genes)
    have = pos >= 0
    if have.mean() < 0.9:
        raise ValueError(f"only {have.mean():.2f} of reference marker genes in spatial data")
    ll = X[:, pos[have]] @ logp[:, have].T
    return types[np.asarray(ll).argmax(1)]


def prep_vhd_crc(raw: Path):
    import anndata as ad
    import scanpy as sc

    samples = {"P1CRC": "CRC", "P2CRC": "CRC", "P5CRC": "CRC", "P3NAT": "NAT",
               "P5NAT": "NAT"}
    types, ref_genes, logp = _nb_reference(CRC_SC_REF, CRC_COARSE)
    parts, agree = [], {}
    for s, cond in samples.items():
        a = sc.read_10x_h5(raw / f"{s}_filtered_feature_bc_matrix.h5")
        a.var_names_make_unique()
        with gzip.open(raw / f"{s}_tissue_positions.parquet.gz", "rb") as fh:
            pos = pd.read_parquet(io.BytesIO(fh.read())).set_index("barcode")
        with gzip.open(raw / f"{s}_scalefactors_json.json.gz", "rt") as fh:
            scf = json.load(fh)
        pos = pos.loc[a.obs_names]
        a = a[pos["in_tissue"].to_numpy() == 1].copy()
        pos = pos.loc[a.obs_names]
        um = float(scf["microns_per_pixel"])
        a.obsm["spatial"] = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(float) * um
        a.X = to_int_csr(a.X)
        a.obs["cell_type"] = _nb_classify(a.X, a.var_names, types, ref_genes, logp)
        a.obs["sample"] = s
        a.obs["condition"] = cond
        a.obs["patient"] = s[:2]
        meta = raw / f"{s}_Metadata.parquet"
        if meta.exists():
            m = pd.read_parquet(meta).set_index("barcode")
            m = m.reindex(a.obs_names)
            a.obs["tenx_label"] = m["DeconvolutionLabel1"].astype(str).map(CRC_COARSE).fillna("NA")
            single = (m["DeconvolutionClass"] == "singlet").to_numpy()
            agree[s] = float((a.obs["tenx_label"].to_numpy()[single]
                              == a.obs["cell_type"].to_numpy()[single]).mean())
        else:
            a.obs["tenx_label"] = "NA"
        a.obs_names = [f"{s}_{b}" for b in a.obs_names]
        parts.append(a)
        logger.info("%s: %d in-tissue bins, %.1f um/px", s, a.n_obs, um)
    adata = ad.concat(parts, join="inner", merge="same")
    prov = {"source": "GSE280318 (Visium HD 8um) + 10XGenomics/HumanColonCancer_VisiumHD",
            "cell_type_source": "multinomial naive-Bayes label transfer from the 10x Flex "
                                "CRC atlas (benchmark_fair visiumHD_CRC_reference), "
                                "coarse classes CRC_COARSE, same procedure for all samples",
            "label_agreement_with_10x_singlets": agree, "units": "microns"}
    return finalize(adata, "vhd_crc", prov)


# ---------------------------------------------------------------- hcc_pd1
def prep_hcc_pd1(raw: Path):
    import anndata as ad
    import scanpy as sc

    samples = {"HCC1R": "R", "HCC2R": "R", "HCC3R": "R", "HCC4R": "R",
               "HCC5NR": "NR", "HCC6NR": "NR", "HCC7NR": "NR"}
    parts = []
    for s, cond in samples.items():
        a = sc.read_10x_h5(raw / s / "filtered_feature_bc_matrix.h5")
        a.var_names_make_unique()
        pos = pd.read_csv(raw / s / "spatial" / "tissue_positions_list.csv", header=None,
                          index_col=0)
        pos.columns = ["in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
        pos = pos.loc[a.obs_names]
        scf = json.loads((raw / s / "spatial" / "scalefactors_json.json").read_text())
        um = 55.0 / float(scf["spot_diameter_fullres"])
        a.obsm["spatial"] = pos[["pxl_col", "pxl_row"]].to_numpy(float) * um
        a.X = to_int_csr(a.X)
        b = a.copy()
        sc.pp.normalize_total(b, target_sum=1e4)
        sc.pp.log1p(b)
        scores = []
        for t, genes in HCC_MARKERS.items():
            g = [x for x in genes if x in b.var_names]
            if len(g) < 3:
                raise ValueError(f"{s}: only {g} of {t} markers present")
            sc.tl.score_genes(b, g, score_name=t, random_state=0)
            v = b.obs[t].to_numpy()
            scores.append((v - v.mean()) / (v.std() + 1e-8))
        a.obs["cell_type"] = np.array(list(HCC_MARKERS))[np.stack(scores, 1).argmax(1)]
        a.obs["sample"] = s
        a.obs["condition"] = cond
        a.obs["patient"] = s
        a.obs_names = [f"{s}_{x}" for x in a.obs_names]
        parts.append(a)
    adata = ad.concat(parts, join="inner", merge="same")
    prov = {"source": "GSE238264 processed Visium (Space Ranger outs)",
            "cell_type_source": "dominant spot class = argmax of z-scored scanpy "
                                "score_genes over HCC_MARKERS (GEO labels are k-means ids)",
            "markers": HCC_MARKERS, "units": "microns (55um / spot_diameter_fullres)"}
    return finalize(adata, "hcc_pd1", prov)


# ---------------------------------------------------------------- R exports
def _read_export(d: Path):
    import anndata as ad
    from scipy.io import mmread

    X = mmread(d / "counts.mtx").T.tocsr()
    genes = (d / "genes.txt").read_text().split("\n")
    cells = (d / "cells.txt").read_text().split("\n")
    genes, cells = [g for g in genes if g], [c for c in cells if c]
    meta = pd.read_csv(d / "meta.csv", index_col=0, low_memory=False).loc[cells]
    return ad.AnnData(X=to_int_csr(X), obs=meta, var=pd.DataFrame(index=genes))


def prep_xenium_pf(raw: Path):
    a = _read_export(raw / "export")
    a.obs["cell_type"] = a.obs["final_CT"].astype(str)
    a.obs["condition"] = a.obs["disease_status"].astype(str)
    a.obs["sample"] = a.obs["sample"].astype(str)
    a.obs["patient"] = a.obs["patient"].astype(str)
    a.obsm["spatial"] = a.obs[["x_centroid", "y_centroid"]].to_numpy(float)
    prov = {"source": "GSE250346 Seurat object (corrected gene names, 082024)",
            "cell_type_source": "author final_CT", "units": "microns (Xenium centroids)",
            "extra_obs": ["sample_affect", "percent_pathology", "tma"]}
    return finalize(a, "xenium_pf", prov)


def prep_cosmx_nsclc(raw: Path):
    a = _read_export(raw / "export")
    genes = np.asarray(a.var_names)
    keep = ~pd.Series(genes).str.startswith(("NegPrb", "Negative", "SystemControl")).to_numpy()
    a = a[:, keep].copy()
    ct_col = "cell_type"
    a.obs["cell_type"] = a.obs[ct_col].astype(str).str.replace(r"^tumor \d+$", "tumor",
                                                                 regex=True)
    a.obs["sample"] = a.obs["Run_Tissue_name"].astype(str)
    a.obs["patient"] = a.obs["patient"].astype(str)
    a.obs["condition"] = "NA"
    a.obsm["spatial"] = a.obs[["sdimx", "sdimy"]].to_numpy(float)
    prov = {"source": "NanoString SMI public release, Giotto object",
            "cell_type_source": f"author {ct_col}; patient-specific 'tumor N' merged to 'tumor'",
            "units": "Giotto global coordinates (px)"}
    return finalize(a, "cosmx_nsclc", prov)


def crc_fov_sample(fov: np.ndarray, domain: np.ndarray, n_per_domain: int,
                   seed: int) -> np.ndarray:
    """Cell mask: whole FOVs, assigned to their majority domain, drawn in random order per
    domain until >= n_per_domain cells (all FOVs of a domain if fewer)."""
    df = pd.DataFrame({"fov": fov, "dom": domain})
    major = df.dropna().groupby("fov")["dom"].agg(lambda x: x.value_counts().index[0])
    size = df.groupby("fov").size()
    keep = []
    rng = np.random.default_rng(seed)
    for dom in sorted(major.unique()):
        f = np.sort(major.index[major == dom].to_numpy())
        tot = 0
        for x in f[rng.permutation(len(f))]:
            if tot >= n_per_domain:
                break
            keep.append(x)
            tot += int(size[x])
    return np.isin(fov, keep)


def prep_crc_wtx(raw: Path):
    import anndata as ad

    parts, per = [], {}
    for s in CRC_WTX_SECTIONS:
        a = ad.read_h5ad(raw / f"{s}.h5ad")
        a = a[a.obs["fil"].astype(bool).to_numpy() & a.obs["lv2"].notna().to_numpy()].copy()
        lv2 = a.obs["lv2"].astype(str)
        unknown = sorted(set(lv2) - set(CRC_WTX_CLASSES))
        if unknown:
            raise ValueError(f"section {s}: unmapped lv2 labels {unknown}")
        dom = a.obs["typ"].astype(object).where(a.obs["typ"].notna(), None)
        dom = dom.map(lambda x: None if x is None else
                      str(x).split("_", 1)[1].rstrip("0123456789"))
        m = crc_fov_sample(a.obs["fov"].to_numpy(), dom.to_numpy(), CRC_CELLS_PER_DOMAIN,
                           CRC_FOV_SEED)
        a = a[m].copy()
        dom = dom[m]
        b = ad.AnnData(X=to_int_csr(a.X), var=pd.DataFrame(index=np.asarray(a.var_names, str)),
                       obs=pd.DataFrame(index=[f"{s}_{c}" for c in a.obs_names]))
        b.obs["cell_type"] = lv2[m].map(CRC_WTX_CLASSES).to_numpy()
        b.obs["lv2"] = lv2[m].to_numpy()
        b.obs["niche"] = dom.fillna("none").to_numpy()
        b.obs["sample"] = s
        b.obs["patient"] = a.obs["pid"].astype(str).to_numpy()
        b.obs["condition"] = "NA"
        b.obs["fov"] = [f"{s}|{x}" for x in a.obs["fov"]]
        b.obsm["spatial"] = a.obs[["CenterX_global_mm", "CenterY_global_mm"]].to_numpy(float) * 1e3
        per[s] = {"cells": int(b.n_obs), "fovs": int(len(set(b.obs["fov"]))),
                  "niches": b.obs["niche"].value_counts().to_dict()}
        parts.append(b)
        logger.info("crc_wtx section %s: %s", s, per[s])
    a = ad.concat(parts, join="inner", merge="same")
    a.obs_names_make_unique()
    prov = {"source": "Crowell et al. 2025 (bioRxiv 2025.06.23.660674), Zenodo 15574384 h5ad",
            "cell_type_source": "author lv2 (43 subpopulations) grouped by CRC_WTX_CLASSES",
            "niche_source": "author typ (pathologist domain REF / TVA / CRC; subregion digits "
                            "removed; 'none' outside annotated domains)",
            "qc": "author fil == True", "units": "microns (global mm x 1000)",
            "fov_sampling": {"cells_per_domain": CRC_CELLS_PER_DOMAIN, "seed": CRC_FOV_SEED},
            "per_section": per, "classes": CRC_WTX_CLASSES}
    return finalize(a, "crc_wtx", prov)


# ---------------------------------------------------------------- squidpy
def prep_slideseqv2(raw: Path):
    import anndata as ad

    src = ad.read_h5ad(raw / "slideseqv2.h5ad")
    R = sp.csr_matrix(src.raw.X)
    counts = R.copy()
    e = np.expm1(counts.data)
    rows = np.repeat(np.arange(R.shape[0]), np.diff(R.indptr))
    mins = np.full(R.shape[0], np.inf)
    np.minimum.at(mins, rows, e)
    k = e / mins[rows]
    dev = np.abs(k - np.round(k))
    if np.quantile(dev, 0.999) > 0.05:
        raise ValueError(f"counts not recoverable from log1p-normalized raw (dev {dev.max():.3f})")
    counts.data = np.round(k).astype(np.float32)
    a = ad.AnnData(X=counts, obs=src.obs[["cluster"]].copy(),
                   var=pd.DataFrame(index=np.asarray(src.raw.var_names).astype(str)))
    a.obs["cell_type"] = a.obs["cluster"].astype(str)
    a.obs["sample"] = "slideseqv2"
    a.obs["condition"] = "NA"
    a.obs["patient"] = "mouse1"
    a.obsm["spatial"] = np.asarray(src.obsm["spatial"], float)
    prov = {"source": "squidpy.datasets.slideseqv2 (Stickels et al. 2021)",
            "count_recovery": "counts = round(expm1(raw) / per-bead min(expm1(raw))); "
                              f"99.9% quantile deviation from integer {np.quantile(dev, .999):.4f}",
            "cell_type_source": "author cluster", "units": "microns (Slide-seq puck)",
            "lr_matching": "human CellChatDB, case-insensitive symbols (mouse)"}
    return finalize(a, "slideseqv2", prov)


def prep_seqfish(raw: Path):
    import anndata as ad

    src = ad.read_h5ad(raw / "seqfish.h5ad")
    a = ad.AnnData(X=to_int_csr(src.raw.X), obs=src.obs[["celltype_mapped_refined"]].copy(),
                   var=pd.DataFrame(index=np.asarray(src.raw.var_names).astype(str)))
    a.obs["cell_type"] = a.obs["celltype_mapped_refined"].astype(str)
    a = a[a.obs["cell_type"] != "Low quality"].copy()
    a.obs["sample"] = "embryo"
    a.obs["condition"] = "NA"
    a.obs["patient"] = "embryo"
    a.obsm["spatial"] = np.asarray(src.obsm["spatial"], float)[
        src.obs["celltype_mapped_refined"].astype(str).to_numpy() != "Low quality"]
    prov = {"source": "squidpy.datasets.seqfish (Lohoff et al. 2022)",
            "cell_type_source": "author celltype_mapped_refined (Low quality removed)",
            "units": "arbitrary (squidpy)", "lr_matching": "human CellChatDB, case-insensitive"}
    return finalize(a, "seqfish", prov)


PREP = {"vhd_crc": (prep_vhd_crc, "vhd_crc"), "hcc_pd1": (prep_hcc_pd1, "hcc_pd1"),
        "xenium_pf": (prep_xenium_pf, "xenium_pf"),
        "cosmx_nsclc": (prep_cosmx_nsclc, "cosmx_nsclc"),
        "slideseqv2": (prep_slideseqv2, "squidpy"), "seqfish": (prep_seqfish, "squidpy"),
        "crc_wtx": (prep_crc_wtx, "crc_wtx")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = PROCESSED / args.dataset
    if args.clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    fn, sub = PREP[args.dataset]
    adata = fn(RAW / sub)
    adata.write_h5ad(out / "cells.h5ad", compression="gzip")
    prov = json.loads(adata.uns["provenance"])
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    logger.info("%s: %s", args.dataset, json.dumps(
        {k: prov[k] for k in ["n_cells", "n_genes", "samples", "conditions", "median_counts"]},
        default=str))


if __name__ == "__main__":
    main()
