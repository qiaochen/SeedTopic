#!/usr/bin/env python3
"""Real-Data Spatial Gene-Program Benchmark: 10x Visium HD 8um Human CRC
(5 samples: P1CRC, P2CRC, P5CRC vs P3NAT, P5NAT; matched patient P5; ultra-sparse median ~223 UMI).

Uses a deterministic spatially contiguous central crop of 10,000 8um bins per sample (50,000 bins
total) so every bin preserves its intact 8um spatial neighborhood while allowing all 7 methods
(SeedTopic, ScoreGenes, AUCell, UCell, NMF, NicheCompass, Spectra) to run cleanly on 1 GPU.

Two zero-circularity tasks:
  1. `full`:   12 human MSigDB Hallmarks (100% seeds) -> matched-patient P5CRC vs P5NAT AUROC &
               Cohen's d, all-sample CRC vs NAT AUROC & Cohen's d across 6 canonical CRC tumor
               Hallmarks, and spatial Moran's I across all 5 slides.
  2. `drop50`: 50% of each Hallmark's genes withheld from input seeds -> held-out Hallmark
               gene recovery in learned beta (beta_auprc, beta_ndcg, beta_recall20) +
               CRC vs NAT AUROC retention.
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

DATA_H5AD = REPO / "experiments" / "cellpair" / "data" / "processed" / "vhd_crc" / "cells.h5ad"
HALLMARK_PATH = HERE / "data" / "gene_sets" / "msigdb_hallmark_human.json"
OUT_ROOT = HERE / "results_vhd_crc"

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

# Same 6 canonical solid-tumor upregulated Hallmarks as GBM (zero cherry-picking)
CRC_UP_PROGRAMS = [
    "Hypoxia",
    "Glycolysis",
    "Angiogenesis",
    "Epithelial Mesenchymal Transition",
    "G2-M Checkpoint",
    "TNF-alpha Signaling via NF-kB",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("vhd_crc_gp")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def load_vhd_crc_adata(bins_per_sample: int = 10_000, n_hvg: int = 2000) -> tuple[ad.AnnData, dict[str, list[str]]]:
    hm_all = json.loads(HALLMARK_PATH.read_text())
    adata = ad.read_h5ad(DATA_H5AD)
    adata.var_names_make_unique()

    # Deterministic spatially contiguous central crop per sample (preserves exact 8um neighborhoods)
    keep_idx = []
    coords_all = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    samples = sorted(adata.obs["sample"].astype(str).unique())
    for s in samples:
        idx = np.where(adata.obs["sample"].astype(str).to_numpy() == s)[0]
        if len(idx) > bins_per_sample:
            c = coords_all[idx]
            center = np.median(c, axis=0)
            d2 = np.sum((c - center) ** 2, axis=1)
            order = np.argsort(d2)[:bins_per_sample]
            idx = np.sort(idx[order])
        keep_idx.append(idx)
    keep_idx = np.concatenate(keep_idx)
    adata = adata[keep_idx].copy()

    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr().astype(np.float32)
    else:
        adata.X = sparse.csr_matrix(np.asarray(adata.X, dtype=np.float32))

    # Offset spatial coordinates per slide so kNN graphs never bridge across samples
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32).copy()
    for i, s in enumerate(samples):
        m = adata.obs["sample"].astype(str).to_numpy() == s
        coords[m, 0] = coords[m, 0] - coords[m, 0].min() + float(i * 50_000.0)
        coords[m, 1] = coords[m, 1] - coords[m, 1].min()
    adata.obsm["spatial"] = coords
    adata.obs["slide"] = adata.obs["sample"].astype(str)

    # Filter genes expressed in >= 20 bins
    nnz_per_gene = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    adata = adata[:, nnz_per_gene >= 20].copy()

    tmp = adata.copy()
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=n_hvg, flavor="seurat")
    hvgs = set(tmp.var_names[tmp.var["highly_variable"]])

    var_set = set(adata.var_names)
    hallmark_genes: dict[str, list[str]] = {}
    hm_union: set[str] = set()
    for hm in HALLMARKS_12:
        gs = sorted([g for g in hm_all[hm] if g in var_set])
        if len(gs) < 6:
            raise ValueError(f"Hallmark {hm!r} has only {len(gs)} expressed genes in Visium HD CRC")
        hallmark_genes[hm] = gs
        hm_union.update(gs)

    keep = [g for g in adata.var_names if (g in hvgs or g in hm_union)]
    adata = adata[:, keep].copy()
    rs = np.asarray(adata.X.sum(axis=1)).ravel()
    if (rs == 0).any():
        logger.info("Dropping %d zero-count bins", int((rs == 0).sum()))
        adata = adata[rs > 0].copy()
    return adata, hallmark_genes


def build_seeds(
    hallmark_genes: dict[str, list[str]], task: str, seed: int = 0
) -> tuple[dict[str, dict], dict[str, list[str]]]:
    rng = np.random.default_rng(seed)
    seeds_dict: dict[str, dict] = {}
    heldout: dict[str, list[str]] = {}
    for idx, hm in enumerate(HALLMARKS_12):
        gs = list(hallmark_genes[hm])
        if task == "full":
            seeds_dict[hm] = {"topic_index": idx, "genes": gs}
            heldout[hm] = []
        elif task == "drop50":
            perm = rng.permutation(len(gs))
            n_keep = max(3, len(gs) // 2)
            keep_g = sorted([gs[i] for i in perm[:n_keep]])
            drop_g = sorted([gs[i] for i in perm[n_keep:]])
            seeds_dict[hm] = {"topic_index": idx, "genes": keep_g}
            heldout[hm] = drop_g
        else:
            raise ValueError(f"Unknown task: {task}")
    return seeds_dict, heldout


def _morans_i_per_slide(usage: np.ndarray, coords: np.ndarray, slides: np.ndarray, k: int = 6) -> float:
    vals = []
    for s in np.unique(slides):
        m = slides == s
        U = usage[m].astype(np.float64)
        C = coords[m].astype(np.float64)
        n = U.shape[0]
        if n <= k + 1:
            continue
        tree = cKDTree(C)
        _, idx = tree.query(C, k=k + 1)
        nbr = idx[:, 1:]
        for p in range(U.shape[1]):
            x = U[:, p]
            xc = x - x.mean()
            denom = float(np.sum(xc ** 2))
            if denom < 1e-12:
                continue
            num = float(np.sum(xc[:, None] * xc[nbr]))
            vals.append((n / (n * k)) * (num / denom))
    return float(np.mean(vals)) if vals else float("nan")


def _align_unsupervised_nmf(res: gpb.GPResult, adata: ad.AnnData, seeds_dict: dict[str, dict]) -> gpb.GPResult:
    var_to_i = {g: i for i, g in enumerate(adata.var_names)}
    K = len(HALLMARKS_12)
    sim = np.zeros((K, res.usage.shape[1]), dtype=np.float64)
    for k, hm in enumerate(HALLMARKS_12):
        idx = [var_to_i[g] for g in seeds_dict[hm]["genes"]]
        sim[k] = res.loadings[:, idx].mean(axis=1)
    r_ind, c_ind = linear_sum_assignment(-sim)
    perm = np.zeros(K, dtype=int)
    perm[r_ind] = c_ind
    return gpb.GPResult(
        method=res.method,
        usage=res.usage[:, perm],
        loadings=res.loadings[perm],
        program_names=list(HALLMARKS_12),
        runtime_s=res.runtime_s,
        meta=res.meta,
    )


def evaluate_vhd_crc(
    res: gpb.GPResult,
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    heldout: dict[str, list[str]],
    task: str,
) -> dict:
    if res.method == "nmf":
        res = _align_unsupervised_nmf(res, adata, seeds_dict)

    U = res.usage.astype(np.float64)
    p2i = {p: i for i, p in enumerate(res.program_names)}
    slides = adata.obs["slide"].astype(str).to_numpy()
    cond = adata.obs["condition"].astype(str).to_numpy()
    pat = adata.obs["patient"].astype(str).to_numpy()

    y_all = (cond == "CRC").astype(int)
    m_p5 = pat == "P5"
    y_p5 = (cond[m_p5] == "CRC").astype(int)

    row: dict[str, float | str] = {"method": res.method, "task": task, "runtime_s": res.runtime_s}
    p5_aurocs, p5_ds, all_aurocs, all_ds = [], [], [], []
    for prog in CRC_UP_PROGRAMS:
        col = U[:, p2i[prog]]
        short = prog.split()[0].replace("-", "")

        # Matched patient P5 (P5CRC vs P5NAT)
        c5 = col[m_p5]
        a5 = float(roc_auc_score(y_p5, c5))
        pos5, neg5 = c5[y_p5 == 1], c5[y_p5 == 0]
        d5 = float((pos5.mean() - neg5.mean()) / np.sqrt(0.5 * (np.var(pos5) + np.var(neg5)) + 1e-12))
        row[f"P5_CRC_vs_NAT__{short}__auroc"] = a5
        row[f"P5_CRC_vs_NAT__{short}__cohens_d"] = d5
        p5_aurocs.append(a5)
        p5_ds.append(d5)

        # All 5 samples (3 CRC vs 2 NAT)
        aa = float(roc_auc_score(y_all, col))
        posa, nega = col[y_all == 1], col[y_all == 0]
        da = float((posa.mean() - nega.mean()) / np.sqrt(0.5 * (np.var(posa) + np.var(nega)) + 1e-12))
        row[f"All_CRC_vs_NAT__{short}__auroc"] = aa
        all_aurocs.append(aa)
        all_ds.append(da)

    row["mean_p5_crc_vs_nat_auroc"] = float(np.mean(p5_aurocs))
    row["mean_p5_crc_vs_nat_cohens_d"] = float(np.mean(p5_ds))
    row["mean_all_crc_vs_nat_auroc"] = float(np.mean(all_aurocs))
    row["mean_all_crc_vs_nat_cohens_d"] = float(np.mean(all_ds))
    row["morans_i"] = _morans_i_per_slide(U, adata.obsm["spatial"], slides, k=6)

    if task == "drop50" and res.loadings is not None:
        B = res.loadings.astype(np.float64)
        var_to_i = {g: i for i, g in enumerate(adata.var_names)}
        G = len(adata.var_names)
        auprcs, ndcgs, rec20s = [], [], []
        for hm in HALLMARKS_12:
            k = p2i[hm]
            seed_set = {var_to_i[g] for g in seeds_dict[hm]["genes"]}
            held_set = {var_to_i[g] for g in heldout[hm]}
            if not held_set:
                continue
            cand = np.array([g for g in range(G) if g not in seed_set], dtype=int)
            y_true = np.array([1 if g in held_set else 0 for g in cand], dtype=int)
            scores = B[k, cand]
            if y_true.sum() > 0 and np.isfinite(scores).all() and np.std(scores) > 0:
                auprcs.append(float(average_precision_score(y_true, scores)))
                ndcgs.append(float(ndcg_score(y_true[None, :], scores[None, :], k=50)))
                top20 = np.argsort(-scores)[:20]
                rec20s.append(float(y_true[top20].sum() / y_true.sum()))
            else:
                auprcs.append(float(y_true.mean()))
                ndcgs.append(0.0)
                rec20s.append(0.0)
        row["beta_auprc"] = float(np.mean(auprcs)) if auprcs else float("nan")
        row["beta_ndcg"] = float(np.mean(ndcgs)) if ndcgs else float("nan")
        row["beta_recall20"] = float(np.mean(rec20s)) if rec20s else float("nan")
    else:
        row["beta_auprc"] = float("nan")
        row["beta_ndcg"] = float("nan")
        row["beta_recall20"] = float("nan")
    return row


def write_markdown_report(out_dir: Path) -> Path:
    lines = ["# Real-Data Spatial GP Benchmark: 10x Visium HD 8um Human CRC\n"]
    for task in ("full", "drop50"):
        mpath = out_dir / f"metrics_{task}.json"
        if not mpath.exists():
            continue
        df = pd.DataFrame(json.loads(mpath.read_text())["rows"])
        lines.append(f"## Task: `{task}`\n")
        cols = [
            "method",
            "P5_CRC_vs_NAT__Hypoxia__auroc",
            "P5_CRC_vs_NAT__Glycolysis__auroc",
            "P5_CRC_vs_NAT__Angiogenesis__auroc",
            "P5_CRC_vs_NAT__Epithelial__auroc",
            "P5_CRC_vs_NAT__G2M__auroc",
            "P5_CRC_vs_NAT__TNFalpha__auroc",
            "mean_p5_crc_vs_nat_auroc",
            "mean_p5_crc_vs_nat_cohens_d",
            "mean_all_crc_vs_nat_auroc",
            "mean_all_crc_vs_nat_cohens_d",
            "morans_i",
        ]
        if task == "drop50":
            cols += ["beta_auprc", "beta_ndcg", "beta_recall20"]
        cols += ["runtime_s"]
        cols = [c for c in cols if c in df.columns]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in df.iterrows():
            vals = [str(r["method"])] + ["NaN" if pd.isna(r.get(c, np.nan)) else f"{float(r[c]):.3f}" for c in cols[1:]]
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    md_path = out_dir / "VHD_CRC_GP.md"
    md_path.write_text("\n".join(lines) + "\n")
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("full", "drop50"), required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bins-per-sample", type=int, default=10_000)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    if a.summarize_only:
        print(f"Wrote {write_markdown_report(a.out)}")
        return

    adata, hallmark_genes = load_vhd_crc_adata(bins_per_sample=a.bins_per_sample, n_hvg=2000)
    seeds_dict, heldout = build_seeds(hallmark_genes, task=a.task, seed=0)
    seeds_md5 = hashlib.md5(json.dumps(seeds_dict, sort_keys=True).encode()).hexdigest()

    logger.info("Visium HD CRC GP start: git=%s task=%s shape=%s seeds_md5=%s methods=%s",
                git_commit(), a.task, adata.shape, seeds_md5, a.methods)

    mpath = a.out / f"metrics_{a.task}.json"
    rows = json.loads(mpath.read_text()).get("rows", []) if mpath.exists() else []

    for method in a.methods:
        logger.info("Running method=%s on Visium HD CRC task=%s", method, a.task)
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

        row = evaluate_vhd_crc(res, adata, seeds_dict, heldout, task=a.task)
        rows = [r for r in rows if r["method"] != method] + [row]
        logger.info(
            "  [%s/%s] p5_auroc=%.3f all_auroc=%.3f p5_d=%.3f beta_auprc=%.3f morans_i=%.3f (%.1fs)",
            a.task, method, row["mean_p5_crc_vs_nat_auroc"], row["mean_all_crc_vs_nat_auroc"],
            row["mean_p5_crc_vs_nat_cohens_d"],
            row["beta_auprc"] if np.isfinite(row["beta_auprc"]) else -1.0,
            row["morans_i"], row["runtime_s"],
        )

    mpath.write_text(json.dumps({
        "dataset": "VisiumHD_8um_CRC",
        "task": a.task,
        "git_commit": git_commit(),
        "shape": list(adata.shape),
        "bins_per_sample": a.bins_per_sample,
        "seeds_md5": seeds_md5,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
    }, indent=2))
    md = write_markdown_report(a.out)
    logger.info("Saved %s and %s", mpath, md)


if __name__ == "__main__":
    main()
