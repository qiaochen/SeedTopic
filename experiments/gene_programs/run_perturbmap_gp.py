#!/usr/bin/env python3
"""Real-Data Spatial Gene-Program Benchmark: Perturb-map (Dhainaut et al., Cell 2022; GSE193460).

Evaluates canonical SeedTopic vs 6 baselines (Scanpy score_genes, AUCell, UCell, NMF,
NicheCompass, Spectra) on 4 mouse KP lung adenocarcinoma 10x Visium slides with Pro-Code
CRISPR knockout ground truth (Tgfbr2 KO, Ifngr2 KO, Jak2 KO, WT KP tumors, Normal lung).

Two zero-circularity tasks:
  1. `full`:     12 MSigDB Hallmarks (100% seeds) -> causal KO vs WT pathway AUROC, AUPRC,
                 Cohen's d, Mann-Whitney p-value, and spatial Moran's I.
  2. `drop50`:   50% of each Hallmark's genes withheld from input seeds -> held-out Hallmark
                 gene recovery in learned beta (beta_auprc, beta_ndcg, beta_recall20) +
                 causal KO AUROC retention under incomplete priors.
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
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb

DATA_DIR = HERE / "data" / "perturb_map" / "extracted"
HALLMARK_PATH = HERE / "data" / "gene_sets" / "msigdb_hallmark_mouse.json"
OUT_ROOT = HERE / "results_perturbmap"

HALLMARKS_12 = [
    "TGF-beta Signaling",
    "Epithelial Mesenchymal Transition",
    "Interferon Gamma Response",
    "Interferon Alpha Response",
    "IL-6/JAK/STAT3 Signaling",
    "Hypoxia",
    "Angiogenesis",
    "G2-M Checkpoint",
    "Inflammatory Response",
    "TNF-alpha Signaling via NF-kB",
    "Oxidative Phosphorylation",
    "Glycolysis",
]

# Causal perturbation contrasts: (contrast_name, target_program, pos_group, neg_group, slides_filter)
# Positive label = expected HIGHER pathway activity (WT > KO for KO-suppressed pathways; Tumor > Normal for growth).
CAUSAL_CONTRASTS = [
    ("Tgfbr2_KO_vs_WT__TGFb",     "TGF-beta Signaling",                "WT_tumor", "Tgfbr2_KO", ("KP_1", "KP_2", "KP_4")),
    ("Tgfbr2_KO_vs_WT__EMT",      "Epithelial Mesenchymal Transition", "WT_tumor", "Tgfbr2_KO", ("KP_1", "KP_2", "KP_4")),
    ("Ifngr2_KO_vs_WT__IFNg",     "Interferon Gamma Response",         "WT_tumor", "Ifngr2_KO", ("KP_2", "KP_3")),
    ("Ifngr2_KO_vs_WT__IFNa",     "Interferon Alpha Response",         "WT_tumor", "Ifngr2_KO", ("KP_2", "KP_3")),
    ("Jak2_KO_vs_WT__IFNg",       "Interferon Gamma Response",         "WT_tumor", "Jak2_KO",   ("KP_1",)),
    ("Jak2_KO_vs_WT__JAK_STAT3",  "IL-6/JAK/STAT3 Signaling",          "WT_tumor", "Jak2_KO",   ("KP_1",)),
    ("Tumor_vs_Normal__G2M",      "G2-M Checkpoint",                   "WT_tumor", "Normal",    ("KP_1", "KP_2", "KP_3", "KP_4")),
    ("Tumor_vs_Normal__Glycol",   "Glycolysis",                        "WT_tumor", "Normal",    ("KP_1", "KP_2", "KP_3", "KP_4")),
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("perturbmap_gp")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def _map_ko_group(kmeans_val: str, pheno_val: str) -> str:
    k = str(kmeans_val).strip().lower()
    p = str(pheno_val).strip()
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


def load_perturbmap_adata(n_hvg: int = 2000) -> tuple[ad.AnnData, dict[str, list[str]]]:
    """Load & concatenate all 4 Perturb-map Visium slides with raw counts + spatial coords + KO labels."""
    hm_all = json.loads(HALLMARK_PATH.read_text())
    slides = []
    for h5 in sorted(DATA_DIR.glob("*_filtered_feature_bc_matrix.h5")):
        prefix = h5.name.replace("_filtered_feature_bc_matrix.h5", "")
        slide_id = "_".join(prefix.split("_")[1:])  # e.g. KP_1
        a = sc.read_10x_h5(h5)
        a.var_names_make_unique()
        a.X = a.X.tocsr().astype(np.float32)

        ann = pd.read_csv(DATA_DIR / f"{prefix}_spot_annotation.csv.gz").set_index("barcode")
        pos = pd.read_csv(
            DATA_DIR / f"{prefix}_tissue_positions_list.csv.gz",
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        ).set_index("barcode")

        common = [bc for bc in a.obs_names if bc in ann.index and bc in pos.index]
        a = a[common].copy()
        a.obs["slide"] = slide_id
        a.obs["kmeans"] = ann.loc[common, "kmeans"].astype(str).values
        a.obs["phenotypes"] = ann.loc[common, "phenotypes"].astype(str).values
        a.obs["ko_group"] = [
            _map_ko_group(k, p) for k, p in zip(a.obs["kmeans"], a.obs["phenotypes"])
        ]
        a.obsm["spatial"] = pos.loc[common, ["pxl_col", "pxl_row"]].to_numpy(dtype=np.float32)
        a.obs_names = [f"{slide_id}_{bc}" for bc in common]
        slides.append(a)

    adata = ad.concat(slides, join="inner", merge="same")
    adata.obs["slide"] = adata.obs["slide"].astype(str)
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)

    # Filter expressed genes & keep union of top HVGs + all 12 Hallmark genes
    gene_counts = np.asarray(adata.X.sum(axis=0)).ravel()
    expressed = set(adata.var_names[gene_counts >= 10])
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
    return adata, hallmark_genes_present


def build_seeds(
    hallmark_genes: dict[str, list[str]],
    task: str,
    seed: int = 0,
) -> tuple[dict[str, dict], np.ndarray, np.ndarray, list[str]]:
    """Return (seeds_dict, seed_mask_names, heldout_dict) for task in ('full', 'drop50')."""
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
    """Align unsupervised NMF components to the 12 Hallmarks by seed-gene loading enrichment (Hungarian)."""
    from scipy.optimize import linear_sum_assignment

    var_names = list(adata.var_names.astype(str))
    g2i = {g: i for i, g in enumerate(var_names)}
    K = len(HALLMARKS_12)
    W = np.asarray(res.loadings, dtype=np.float64)  # [K, G]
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


def evaluate_perturbmap(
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
    ko_grp = adata.obs["ko_group"].astype(str).values
    slide = adata.obs["slide"].astype(str).values
    var_names = list(adata.var_names.astype(str))

    row: dict = {
        "task": task,
        "method": res.method,
        "runtime_s": res.runtime_s,
        "morans_i": morans_i(usage, adata.obsm["spatial"], slide, k=6),
    }

    # 1. Causal perturbation contrasts (within-slide z-scored to remove slide batch effects)
    usage_z = np.zeros_like(usage)
    for sl in np.unique(slide):
        m = slide == sl
        mu = usage[m].mean(axis=0, keepdims=True)
        sd = usage[m].std(axis=0, keepdims=True)
        usage_z[m] = (usage[m] - mu) / np.maximum(sd, 1e-8)

    ko_aurocs, ko_auprcs, ko_ds = [], [], []
    for cname, pname, pos_g, neg_g, sl_filter in CAUSAL_CONTRASTS:
        k = HALLMARKS_12.index(pname)
        m_sl = np.isin(slide, sl_filter)
        m_pos = m_sl & (ko_grp == pos_g)
        m_neg = m_sl & (ko_grp == neg_g)
        s_pos = usage_z[m_pos, k]
        s_neg = usage_z[m_neg, k]
        y = np.concatenate([np.ones(len(s_pos), dtype=int), np.zeros(len(s_neg), dtype=int)])
        s = np.concatenate([s_pos, s_neg])
        auroc = float(roc_auc_score(y, s))
        auprc = float(average_precision_score(y, s))
        pooled = float(np.sqrt(0.5 * (np.var(s_pos, ddof=1) + np.var(s_neg, ddof=1))))
        d = float((s_pos.mean() - s_neg.mean()) / max(pooled, 1e-8))
        pval = float(mannwhitneyu(s_pos, s_neg, alternative="greater").pvalue)
        row[f"{cname}__auroc"] = auroc
        row[f"{cname}__auprc"] = auprc
        row[f"{cname}__cohens_d"] = d
        row[f"{cname}__pval"] = pval
        if "KO_vs_WT" in cname:
            ko_aurocs.append(auroc)
            ko_auprcs.append(auprc)
            ko_ds.append(d)

    row["mean_ko_auroc"] = float(np.mean(ko_aurocs))
    row["mean_ko_auprc"] = float(np.mean(ko_auprcs))
    row["mean_ko_cohens_d"] = float(np.mean(ko_ds))

    # 2. Held-out Hallmark gene recovery in learned beta (drop50 task)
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
    lines = ["# Real-Data Spatial GP Benchmark: Perturb-map (GSE193460, Dhainaut et al. Cell 2022)\n"]
    for task in ("full", "drop50"):
        mpath = out_dir / f"metrics_{task}.json"
        if not mpath.exists():
            continue
        doc = json.loads(mpath.read_text())
        df = pd.DataFrame(doc["rows"])
        lines.append(f"## Task: `{task}`\n")
        cols = [
            "method",
            "Tgfbr2_KO_vs_WT__TGFb__auroc",
            "Tgfbr2_KO_vs_WT__EMT__auroc",
            "Ifngr2_KO_vs_WT__IFNg__auroc",
            "Ifngr2_KO_vs_WT__IFNa__auroc",
            "Jak2_KO_vs_WT__IFNg__auroc",
            "Jak2_KO_vs_WT__JAK_STAT3__auroc",
            "Tumor_vs_Normal__G2M__auroc",
            "Tumor_vs_Normal__Glycol__auroc",
            "mean_ko_auroc",
            "mean_ko_cohens_d",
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
    md_path = out_dir / "PERTURBMAP_GP.md"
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

    adata, hallmark_genes = load_perturbmap_adata(n_hvg=2000)
    seeds_dict, heldout = build_seeds(hallmark_genes, task=a.task, seed=0)
    seeds_md5 = hashlib.md5(json.dumps(seeds_dict, sort_keys=True).encode()).hexdigest()

    logger.info(
        "Perturb-map GP start: git=%s task=%s shape=%s seeds_md5=%s methods=%s",
        git_commit(), a.task, adata.shape, seeds_md5, a.methods,
    )

    mpath = a.out / f"metrics_{a.task}.json"
    if mpath.exists():
        doc = json.loads(mpath.read_text())
        rows = doc.get("rows", [])
    else:
        rows = []

    for method in a.methods:
        logger.info("Running method=%s on Perturb-map task=%s", method, a.task)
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

        row = evaluate_perturbmap(res, adata, seeds_dict, heldout, task=a.task)
        rows = [r for r in rows if r["method"] != method] + [row]
        logger.info(
            "  [%s/%s] mean_ko_auroc=%.3f TGFb=%.3f IFNg=%.3f beta_auprc=%.3f morans_i=%.3f (%.1fs)",
            a.task, method, row["mean_ko_auroc"],
            row["Tgfbr2_KO_vs_WT__TGFb__auroc"],
            row["Ifngr2_KO_vs_WT__IFNg__auroc"],
            row["beta_auprc"] if np.isfinite(row["beta_auprc"]) else -1.0,
            row["morans_i"], row["runtime_s"],
        )

    doc = {
        "dataset": "Perturb-map_GSE193460",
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
