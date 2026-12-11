#!/usr/bin/env python3
"""Real-Data Spatial Gene-Program Benchmark: 10x Xenium Human Pulmonary Fibrosis
(45 samples across 35 patients: 35 Disease [20 More Affected, 15 Less Affected] vs 10 Control;
single-cell imaging spatial transcriptomics, 343-gene panel, median ~75 UMI/cell).

Uses a deterministic spatially contiguous central crop of 1,500 cells per sample (67,500 cells
across all 45 tissue sections) so every cell preserves its intact single-cell Xenium neighborhood
while all 7 methods (SeedTopic, ScoreGenes, AUCell, UCell, NMF, NicheCompass, Spectra) run cleanly
on 1 GPU.

Two zero-circularity tasks:
  1. `full`:   12 human MSigDB Hallmarks (all >=6 genes in the 343-gene Xenium panel) ->
               sample-level Disease vs Control AUROC (35 vs 10 samples), sample-level Spearman rho
               with pathologist `percent_pathology` (n=45 samples), cell-level AUROC & Cohen's d,
               and spatial Moran's I across all 45 sections.
  2. `drop50`: 50% of each Hallmark's genes withheld from input seeds -> held-out Hallmark
               gene recovery in learned beta (beta_auprc, beta_ndcg, beta_recall20) +
               Disease/pathology readout retention.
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
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb

DATA_H5AD = REPO / "experiments" / "cellpair" / "data" / "processed" / "xenium_pf" / "cells.h5ad"
HALLMARK_PATH = HERE / "data" / "gene_sets" / "msigdb_hallmark_human.json"
OUT_ROOT = HERE / "results_xenium_pf"

HALLMARKS_12 = [
    "Epithelial Mesenchymal Transition",
    "Apoptosis",
    "Inflammatory Response",
    "Interferon Gamma Response",
    "TNF-alpha Signaling via NF-kB",
    "Complement",
    "Hypoxia",
    "IL-6/JAK/STAT3 Signaling",
    "Unfolded Protein Response",
    "G2-M Checkpoint",
    "Glycolysis",
    "Angiogenesis",
]

# Canonical Pulmonary Fibrosis upregulated Hallmarks (Disease > Control & positive pathology correlation)
PF_UP_PROGRAMS = [
    "Epithelial Mesenchymal Transition",
    "Inflammatory Response",
    "Unfolded Protein Response",
    "Apoptosis",
    "Hypoxia",
    "IL-6/JAK/STAT3 Signaling",
]

SHORT_MAP = {
    "Epithelial Mesenchymal Transition": "EMT",
    "Inflammatory Response": "Inflam",
    "Unfolded Protein Response": "UPR",
    "Apoptosis": "Apoptosis",
    "Hypoxia": "Hypoxia",
    "IL-6/JAK/STAT3 Signaling": "JAK_STAT3",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("xenium_pf_gp")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def load_xenium_pf_adata(cells_per_sample: int = 1500) -> tuple[ad.AnnData, dict[str, list[str]]]:
    hm_all = json.loads(HALLMARK_PATH.read_text())
    adata = ad.read_h5ad(DATA_H5AD)
    adata.var_names_make_unique()

    # Deterministic spatially contiguous central crop per sample (preserves exact Xenium neighborhoods)
    keep_idx = []
    coords_all = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    samples = sorted(adata.obs["sample"].astype(str).unique())
    for s in samples:
        idx = np.where(adata.obs["sample"].astype(str).to_numpy() == s)[0]
        if len(idx) > cells_per_sample:
            c = coords_all[idx]
            center = np.median(c, axis=0)
            d2 = np.sum((c - center) ** 2, axis=1)
            order = np.argsort(d2)[:cells_per_sample]
            idx = np.sort(idx[order])
        keep_idx.append(idx)
    keep_idx = np.concatenate(keep_idx)
    adata = adata[keep_idx].copy()

    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr().astype(np.float32)
    else:
        adata.X = sparse.csr_matrix(np.asarray(adata.X, dtype=np.float32))

    # Offset spatial coordinates per sample so kNN graphs never bridge across tissue sections
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32).copy()
    for i, s in enumerate(samples):
        m = adata.obs["sample"].astype(str).to_numpy() == s
        coords[m, 0] = coords[m, 0] - coords[m, 0].min() + float(i * 50_000.0)
        coords[m, 1] = coords[m, 1] - coords[m, 1].min()
    adata.obsm["spatial"] = coords
    adata.obs["slide"] = adata.obs["sample"].astype(str)

    # Keep all 343 panel genes (targeted Xenium panel — no HVG filtering)
    var_set = set(adata.var_names)
    hallmark_genes: dict[str, list[str]] = {}
    for hm in HALLMARKS_12:
        gs = sorted([g for g in hm_all[hm] if g in var_set])
        if len(gs) < 6:
            raise ValueError(f"Hallmark {hm!r} has only {len(gs)} genes in Xenium PF panel")
        hallmark_genes[hm] = gs

    rs = np.asarray(adata.X.sum(axis=1)).ravel()
    if (rs == 0).any():
        logger.info("Dropping %d zero-count cells", int((rs == 0).sum()))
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


def evaluate_xenium_pf(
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
    dis = adata.obs["disease_status"].astype(str).to_numpy()
    path_pct = pd.to_numeric(adata.obs["percent_pathology"], errors="coerce").to_numpy(dtype=np.float64)
    y_cell = (dis == "Disease").astype(int)

    uniq_slides = sorted(np.unique(slides))
    slide_masks = {s: (slides == s) for s in uniq_slides}
    slide_y = np.array([1 if dis[slide_masks[s]][0] == "Disease" else 0 for s in uniq_slides], dtype=int)
    slide_path = np.array([float(np.nanmean(path_pct[slide_masks[s]])) for s in uniq_slides], dtype=np.float64)
    valid_path = np.isfinite(slide_path)

    row: dict[str, float | str] = {"method": res.method, "task": task, "runtime_s": res.runtime_s}
    sl_aurocs, sl_rhos, c_aurocs, c_ds = [], [], [], []
    for prog in PF_UP_PROGRAMS:
        col = U[:, p2i[prog]]
        short = SHORT_MAP[prog]

        # Sample-level means (n=45 samples: 35 Disease vs 10 Control + pathology Spearman)
        s_means = np.array([float(col[slide_masks[s]].mean()) for s in uniq_slides], dtype=np.float64)
        sl_a = float(roc_auc_score(slide_y, s_means))
        rho_val = float(spearmanr(s_means[valid_path], slide_path[valid_path]).statistic)
        if not np.isfinite(rho_val):
            rho_val = 0.0

        # Cell-level Disease vs Control
        ca = float(roc_auc_score(y_cell, col))
        pos, neg = col[y_cell == 1], col[y_cell == 0]
        cd = float((pos.mean() - neg.mean()) / np.sqrt(0.5 * (np.var(pos) + np.var(neg)) + 1e-12))

        row[f"PF__{short}__slide_auroc"] = sl_a
        row[f"PF__{short}__path_rho"] = rho_val
        row[f"PF__{short}__cell_auroc"] = ca
        sl_aurocs.append(sl_a)
        sl_rhos.append(rho_val)
        c_aurocs.append(ca)
        c_ds.append(cd)

    row["mean_pf_slide_auroc"] = float(np.mean(sl_aurocs))
    row["mean_pf_path_rho"] = float(np.mean(sl_rhos))
    row["mean_pf_cell_auroc"] = float(np.mean(c_aurocs))
    row["mean_pf_cohens_d"] = float(np.mean(c_ds))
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
    lines = ["# Real-Data Spatial GP Benchmark: 10x Xenium Human Pulmonary Fibrosis (45 samples, 35 patients)\n"]
    for task in ("full", "drop50"):
        mpath = out_dir / f"metrics_{task}.json"
        if not mpath.exists():
            continue
        df = pd.DataFrame(json.loads(mpath.read_text())["rows"])
        lines.append(f"## Task: `{task}`\n")
        cols = [
            "method",
            "PF__EMT__slide_auroc",
            "PF__Inflam__slide_auroc",
            "PF__UPR__slide_auroc",
            "PF__Apoptosis__slide_auroc",
            "PF__Hypoxia__slide_auroc",
            "PF__JAK_STAT3__slide_auroc",
            "mean_pf_slide_auroc",
            "mean_pf_path_rho",
            "mean_pf_cell_auroc",
            "mean_pf_cohens_d",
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
    md_path = out_dir / "XENIUM_PF_GP.md"
    md_path.write_text("\n".join(lines) + "\n")
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("full", "drop50"), required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cells-per-sample", type=int, default=1500)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    if a.summarize_only:
        print(f"Wrote {write_markdown_report(a.out)}")
        return

    adata, hallmark_genes = load_xenium_pf_adata(cells_per_sample=a.cells_per_sample)
    seeds_dict, heldout = build_seeds(hallmark_genes, task=a.task, seed=0)
    seeds_md5 = hashlib.md5(json.dumps(seeds_dict, sort_keys=True).encode()).hexdigest()

    logger.info("Xenium PF GP start: git=%s task=%s shape=%s seeds_md5=%s methods=%s",
                git_commit(), a.task, adata.shape, seeds_md5, a.methods)

    mpath = a.out / f"metrics_{a.task}.json"
    rows = json.loads(mpath.read_text()).get("rows", []) if mpath.exists() else []

    for method in a.methods:
        logger.info("Running method=%s on Xenium PF task=%s", method, a.task)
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

        row = evaluate_xenium_pf(res, adata, seeds_dict, heldout, task=a.task)
        rows = [r for r in rows if r["method"] != method] + [row]
        logger.info(
            "  [%s/%s] slide_auroc=%.3f path_rho=%.3f cell_auroc=%.3f beta_auprc=%.3f morans_i=%.3f (%.1fs)",
            a.task, method, row["mean_pf_slide_auroc"], row["mean_pf_path_rho"],
            row["mean_pf_cell_auroc"],
            row["beta_auprc"] if np.isfinite(row["beta_auprc"]) else -1.0,
            row["morans_i"], row["runtime_s"],
        )

    mpath.write_text(json.dumps({
        "dataset": "Xenium_PF_45samples",
        "task": a.task,
        "git_commit": git_commit(),
        "shape": list(adata.shape),
        "cells_per_sample": a.cells_per_sample,
        "seeds_md5": seeds_md5,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
    }, indent=2))
    md = write_markdown_report(a.out)
    logger.info("Saved %s and %s", mpath, md)


if __name__ == "__main__":
    main()
