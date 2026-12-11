#!/usr/bin/env python3
"""Real-Data Spatial Gene-Program Benchmark: Human GBM Atlas (Greenwald et al., Cell 2024; GSE237183).

Evaluates canonical SeedTopic vs 6 baselines (Scanpy score_genes, AUCell, UCell, NMF,
NicheCompass, Spectra) across all 19 human glioma 10x Visium slides (39,566 spots):
  - 4 matched human GBM patients (8 slides) with paired Core (T1 contrast-enhancing / necrotic)
    vs Infiltrating margin sections (ZH881, ZH916, ZH1007, ZH1019)
  - 13 IDH-WT GBM slides vs 6 IDH-mutant glioma slides

Two zero-circularity tasks:
  1. `full`:   12 human MSigDB Hallmarks (100% seeds) -> paired Core vs Infiltrating AUROC /
               Cohen's d across 4 matched GBM patients, IDH-WT GBM vs IDH-mutant AUROC,
               and spatial Moran's I across all 19 slides.
  2. `drop50`: 50% of each Hallmark's genes withheld from input seeds -> held-out Hallmark
               gene recovery in learned beta (beta_auprc, beta_ndcg, beta_recall20) +
               anatomical/subtype AUROC retention.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb

DATA_DIR = HERE / "data" / "gbm_greenwald" / "extracted"
HALLMARK_PATH = HERE / "data" / "gene_sets" / "msigdb_hallmark_human.json"
OUT_ROOT = HERE / "results_gbm"

HALLMARKS_12 = [
    "Hypoxia",
    "Glycolysis",
    "Angiogenesis",
    "Epithelial Mesenchymal Transition",
    "G2-M Checkpoint",
    "TNF-alpha Signaling via NF-kB",
    "Inflammatory Response",
    "Interferon Gamma Response",
    "Interferon Alpha Response",
    "IL-6/JAK/STAT3 Signaling",
    "TGF-beta Signaling",
    "Oxidative Phosphorylation",
]

# Slide metadata from GSE237183_series_matrix.txt.gz: (prefix, patient, region, subtype)
SLIDE_META = {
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

PAIRED_PATIENTS = ("ZH881", "ZH916", "ZH1007", "ZH1019")
CORE_UP_PROGRAMS = [
    "Hypoxia",
    "Glycolysis",
    "Angiogenesis",
    "Epithelial Mesenchymal Transition",
    "G2-M Checkpoint",
    "TNF-alpha Signaling via NF-kB",
]
GBM_UP_PROGRAMS = [
    "Hypoxia",
    "Angiogenesis",
    "Epithelial Mesenchymal Transition",
    "Inflammatory Response",
    "Glycolysis",
    "Interferon Gamma Response",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("gbm_gp")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def load_gbm_adata(n_hvg: int = 2000) -> tuple[ad.AnnData, dict[str, list[str]]]:
    hm_all = json.loads(HALLMARK_PATH.read_text())
    slides = []
    for h5 in sorted(DATA_DIR.glob("*_filtered_feature_bc_matrix.h5")):
        prefix = h5.name.replace("_filtered_feature_bc_matrix.h5", "")
        patient, region, subtype = SLIDE_META[prefix]
        a = sc.read_10x_h5(h5)
        a.var_names_make_unique()
        a.X = a.X.tocsr().astype(np.float32)

        pos_path = DATA_DIR / f"{prefix}_tissue_positions_list.csv.gz"
        pos = pd.read_csv(
            pos_path,
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        ).set_index("barcode")
        # Handle optional header row if present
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
        a.obsm["spatial"] = pos.loc[common, ["pxl_col", "pxl_row"]].to_numpy(dtype=np.float32)
        a.obs_names = [f"{prefix}_{bc}" for bc in common]
        slides.append(a)

    adata = ad.concat(slides, join="inner", merge="same")
    adata.obs["slide"] = adata.obs["slide"].astype(str)
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)

    gene_counts = np.asarray(adata.X.sum(axis=0)).ravel()
    expressed = set(adata.var_names[gene_counts >= 20])
    hallmark_genes_present: dict[str, list[str]] = {}
    all_hm_genes: set[str] = set()
    for name in HALLMARKS_12:
        genes = sorted([g for g in set(hm_all[name]) if g in expressed])
        assert len(genes) >= 10, f"Hallmark {name!r} has only {len(genes)} expressed genes"
        hallmark_genes_present[name] = genes
        all_hm_genes.update(genes)

    tmp = adata.copy()
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=n_hvg, flavor="seurat")
    hvgs = set(tmp.var_names[tmp.var["highly_variable"]])
    keep_genes = [g for g in adata.var_names if (g in hvgs or g in all_hm_genes)]
    adata = adata[:, keep_genes].copy()
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)
    # Drop spots with zero counts across kept genes (prevents 0/0 NaN in NB/log1p models)
    spot_counts = np.asarray(adata.X.sum(axis=1)).ravel()
    if (spot_counts <= 0).any():
        logger.info("Dropping %d zero-count spots", int((spot_counts <= 0).sum()))
        adata = adata[spot_counts > 0].copy()
    return adata, hallmark_genes_present


def build_seeds(hallmark_genes: dict[str, list[str]], task: str, seed: int = 0) -> tuple[dict[str, dict], dict[str, set[str]]]:
    rng = np.random.default_rng(2026 + seed)
    seeds_dict: dict[str, dict] = {}
    heldout: dict[str, set[str]] = {}
    for idx, name in enumerate(HALLMARKS_12):
        genes = list(hallmark_genes[name])
        if task == "drop50":
            perm = rng.permutation(len(genes))
            half = len(genes) // 2
            kept = sorted([genes[i] for i in perm[:half]])
            ho = {genes[i] for i in perm[half:]}
        else:
            kept = genes
            ho = set()
        seeds_dict[name] = {"topic_index": idx, "genes": kept}
        heldout[name] = ho
    return seeds_dict, heldout


def morans_i(values: np.ndarray, coords: np.ndarray, slide: np.ndarray, k: int = 6) -> float:
    N, P = values.shape
    rows, cols = [], []
    for sl in np.unique(slide):
        idx = np.flatnonzero(slide == sl)
        _, nn = cKDTree(coords[idx]).query(coords[idx], k=min(k + 1, len(idx)))
        for j in range(1, nn.shape[1]):
            rows.append(idx)
            cols.append(idx[nn[:, j]])
    src = np.concatenate(rows)
    dst = np.concatenate(cols)
    W_sum = float(len(src))
    vals = []
    for p in range(P):
        x = values[:, p].astype(np.float64)
        z = x - x.mean()
        denom = float(np.dot(z, z))
        if denom < 1e-12:
            continue
        vals.append((N / W_sum) * (float(np.dot(z[src], z[dst])) / denom))
    return float(np.mean(vals)) if vals else float("nan")


def align_nmf_to_hallmarks(res: gpb.GPResult, adata: ad.AnnData, seeds_dict: dict[str, dict]) -> gpb.GPResult:
    var_names = list(adata.var_names.astype(str))
    g2i = {g: i for i, g in enumerate(var_names)}
    K = len(HALLMARKS_12)
    W = np.asarray(res.loadings, dtype=np.float64)
    W_norm = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    C = np.zeros((K, W.shape[0]), dtype=np.float64)
    for k, name in enumerate(HALLMARKS_12):
        idx = [g2i[g] for g in seeds_dict[name]["genes"]]
        C[k, :] = W_norm[:, idx].mean(axis=1)
    _, c_ind = linear_sum_assignment(-C)
    return gpb.GPResult(
        method=res.method,
        usage=res.usage[:, c_ind],
        loadings=res.loadings[c_ind],
        program_names=list(HALLMARKS_12),
        runtime_s=res.runtime_s,
        meta=res.meta,
    )


def evaluate_gbm(
    res: gpb.GPResult,
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    heldout: dict[str, set[str]],
    task: str,
) -> dict:
    if res.method == "nmf":
        res = align_nmf_to_hallmarks(res, adata, seeds_dict)

    usage = np.asarray(res.usage, dtype=np.float64)
    loadings = np.asarray(res.loadings, dtype=np.float64) if res.loadings is not None else None
    slide = adata.obs["slide"].astype(str).values
    patient = adata.obs["patient"].astype(str).values
    region = adata.obs["region"].astype(str).values
    subtype = adata.obs["subtype"].astype(str).values
    var_names = list(adata.var_names.astype(str))

    row: dict = {
        "task": task,
        "method": res.method,
        "runtime_s": res.runtime_s,
        "morans_i": morans_i(usage, adata.obsm["spatial"], slide, k=6),
    }

    # 1. Paired Core vs Infiltrating margin within each of the 4 matched GBM patients
    core_aurocs, core_ds = [], []
    for pname in CORE_UP_PROGRAMS:
        k = HALLMARKS_12.index(pname)
        pat_aucs, pat_ds = [], []
        for pat in PAIRED_PATIENTS:
            m_pos = (patient == pat) & (region == "core")
            m_neg = (patient == pat) & (region == "infiltrating")
            s_pos, s_neg = usage[m_pos, k], usage[m_neg, k]
            y = np.concatenate([np.ones(len(s_pos), dtype=int), np.zeros(len(s_neg), dtype=int)])
            s = np.concatenate([s_pos, s_neg])
            pat_aucs.append(float(roc_auc_score(y, s)))
            pooled = float(np.sqrt(0.5 * (np.var(s_pos, ddof=1) + np.var(s_neg, ddof=1))))
            pat_ds.append(float((s_pos.mean() - s_neg.mean()) / max(pooled, 1e-8)))
        short = pname.split()[0].replace("-", "")
        row[f"Core_vs_Inf__{short}__auroc"] = float(np.mean(pat_aucs))
        core_aurocs.append(float(np.mean(pat_aucs)))
        core_ds.append(float(np.mean(pat_ds)))
    row["mean_core_vs_inf_auroc"] = float(np.mean(core_aurocs))
    row["mean_core_vs_inf_cohens_d"] = float(np.mean(core_ds))

    # 2. Slide-level IDH-WT GBM (13 slides) vs IDH-mutant glioma (6 slides) AUROC
    slide_ids = sorted(np.unique(slide))
    slide_means = np.vstack([usage[slide == sl].mean(axis=0) for sl in slide_ids])
    slide_y = np.array([1 if SLIDE_META[sl][2] == "IDH_WT_GBM" else 0 for sl in slide_ids], dtype=int)
    gbm_slide_aucs, gbm_spot_aucs = [], []
    for pname in GBM_UP_PROGRAMS:
        k = HALLMARKS_12.index(pname)
        gbm_slide_aucs.append(float(roc_auc_score(slide_y, slide_means[:, k])))
        y_spot = (subtype == "IDH_WT_GBM").astype(int)
        gbm_spot_aucs.append(float(roc_auc_score(y_spot, usage[:, k])))
    row["mean_gbm_vs_idhm_slide_auroc"] = float(np.mean(gbm_slide_aucs))
    row["mean_gbm_vs_idhm_spot_auroc"] = float(np.mean(gbm_spot_aucs))

    # 3. Held-out Hallmark gene recovery in learned beta (drop50 task)
    b_aups, b_ndcgs, b_recs = [], [], []
    if loadings is not None and task == "drop50":
        for k, name in enumerate(HALLMARKS_12):
            seed_set = set(seeds_dict[name]["genes"])
            ho_set = heldout[name]
            non_seed_idx = [i for i, g in enumerate(var_names) if g not in seed_set]
            y_ho = np.array([1 if var_names[i] in ho_set else 0 for i in non_seed_idx], dtype=int)
            s_ho = loadings[k, non_seed_idx]
            if y_ho.sum() > 0 and y_ho.sum() < len(y_ho) and np.isfinite(s_ho).all():
                b_aups.append(float(average_precision_score(y_ho, s_ho)))
                b_ndcgs.append(float(ndcg_score(y_ho[None, :], s_ho[None, :], k=20)))
                top20 = np.argsort(-s_ho)[:20]
                b_recs.append(float(y_ho[top20].sum() / y_ho.sum()))
    row["beta_auprc"] = float(np.mean(b_aups)) if b_aups else float("nan")
    row["beta_ndcg"] = float(np.mean(b_ndcgs)) if b_ndcgs else float("nan")
    row["beta_recall20"] = float(np.mean(b_recs)) if b_recs else float("nan")
    return row


def write_markdown_report(out_dir: Path) -> Path:
    lines = ["# Real-Data Spatial GP Benchmark: Human GBM Atlas (GSE237183, Greenwald et al. Cell 2024)\n"]
    for task in ("full", "drop50"):
        mpath = out_dir / f"metrics_{task}.json"
        if not mpath.exists():
            continue
        doc = json.loads(mpath.read_text())
        df = pd.DataFrame(doc["rows"])
        lines.append(f"## Task: `{task}`\n")
        cols = [
            "method",
            "Core_vs_Inf__Hypoxia__auroc",
            "Core_vs_Inf__Glycolysis__auroc",
            "Core_vs_Inf__Angiogenesis__auroc",
            "Core_vs_Inf__Epithelial__auroc",
            "Core_vs_Inf__G2M__auroc",
            "Core_vs_Inf__TNFalpha__auroc",
            "mean_core_vs_inf_auroc",
            "mean_core_vs_inf_cohens_d",
            "mean_gbm_vs_idhm_slide_auroc",
            "mean_gbm_vs_idhm_spot_auroc",
            "morans_i",
        ]
        if task == "drop50":
            cols += ["beta_auprc", "beta_ndcg", "beta_recall20"]
        cols += ["runtime_s"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in df.iterrows():
            vals = [str(r["method"])]
            for c in cols[1:]:
                v = r.get(c, float("nan"))
                vals.append("NaN" if pd.isna(v) else f"{float(v):.3f}")
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    md_path = out_dir / "GBM_GP.md"
    md_path.write_text("\n".join(lines) + "\n")
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("full", "drop50"), required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    if a.summarize_only:
        md = write_markdown_report(a.out)
        print(f"Wrote {md}")
        return

    adata, hallmark_genes = load_gbm_adata(n_hvg=2000)
    seeds_dict, heldout = build_seeds(hallmark_genes, task=a.task, seed=0)
    seeds_md5 = hashlib.md5(json.dumps(seeds_dict, sort_keys=True).encode()).hexdigest()

    logger.info(
        "GBM GP start: git=%s task=%s shape=%s seeds_md5=%s methods=%s",
        git_commit(), a.task, adata.shape, seeds_md5, a.methods,
    )

    mpath = a.out / f"metrics_{a.task}.json"
    rows = json.loads(mpath.read_text()).get("rows", []) if mpath.exists() else []

    for method in a.methods:
        logger.info("Running method=%s on GBM task=%s", method, a.task)
        if method == "seedtopic":
            res = gpb.run_seedtopic(adata, seeds_dict, n_unseeded=0, device=a.device, gp_bg_alr=True)
        elif method == "score_genes":
            res = gpb.run_score_genes(adata, seeds_dict)
        elif method == "aucell":
            res = gpb.run_aucell(adata, seeds_dict)
        elif method == "ucell":
            res = gpb.run_ucell(adata, seeds_dict)
        elif method == "nmf":
            res = gpb.run_nmf(adata, n_components=len(seeds_dict))
        elif method == "nichecompass":
            res = gpb.run_nichecompass(adata, seeds_dict, n_unseeded=0)
        elif method == "spectra":
            res = gpb.run_spectra(adata, seeds_dict, n_unseeded=0)
        else:
            raise ValueError(f"Unknown method: {method}")

        row = evaluate_gbm(res, adata, seeds_dict, heldout, task=a.task)
        rows = [r for r in rows if r["method"] != method] + [row]
        logger.info(
            "  [%s/%s] core_vs_inf=%.3f gbm_vs_idhm_slide=%.3f beta_auprc=%.3f morans_i=%.3f (%.1fs)",
            a.task, method, row["mean_core_vs_inf_auroc"],
            row["mean_gbm_vs_idhm_slide_auroc"],
            row["beta_auprc"] if np.isfinite(row["beta_auprc"]) else -1.0,
            row["morans_i"], row["runtime_s"],
        )

    doc = {
        "dataset": "GBM_Greenwald_GSE237183",
        "task": a.task,
        "git_commit": git_commit(),
        "shape": list(adata.shape),
        "seeds_md5": seeds_md5,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
    }
    mpath.write_text(json.dumps(doc, indent=2))
    md = write_markdown_report(a.out)
    logger.info("Saved %s and %s", mpath, md)


if __name__ == "__main__":
    main()
