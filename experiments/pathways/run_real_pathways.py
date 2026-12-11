#!/usr/bin/env python3
"""Real-Data Spatial Signaling Pathway Activity Benchmark (PROGENy 14 Pathways × 9 Methods).

Evaluates SeedTopic (simplex + ALR from 1 trained model) vs. PROGENy ULM, PROGENy MLM, ssGSEA,
Scanpy score_genes, AUCell, UCell, NicheCompass, and Spectra on 3 real spatial cohorts with
external biological ground truth:
  1. `perturbmap` (GSE193460, mouse KP lung Visium): Causal CRISPR KO clones (`Tgfbr2_KO -> TGFb`,
     `Ifngr2_KO -> JAK-STAT`, `Jak2_KO -> JAK-STAT`, `Tumor vs Normal -> MAPK, EGFR, Hypoxia, VEGF`).
  2. `hcc_pd1` (Liu et al. J. Hepatol 2023, 7 HCC patients): Anti-PD-1 Responders vs Non-Responders
     on canonical immunotherapy signaling (`JAK-STAT`, `NFkB`, `TNFa`, `Trail`).
  3. `gbm` (GSE237183, 19 human glioma slides): Paired Core vs Infiltrating margin + IDH-WT vs
     IDH-mutant on canonical GBM signaling (`Hypoxia`, `VEGF`, `NFkB`, `TNFa`, `EGFR`, `MAPK`).

Two zero-circularity tasks:
  - `full`:   100% of PROGENy pathway footprints (top 100 signed for ULM/MLM; top 50 positive seeds).
  - `drop50`: 50% of positive target genes withheld from seeds & W -> held-out target recovery
              (`beta_auprc`, `beta_ndcg@50`, `beta_recall@20`) + biological contrast retention.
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
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GP_DIR = REPO / "experiments" / "gene_programs"
for p in (REPO, GP_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb
import pathway_baselines as pwb
import run_gbm_gp as gbm_mod
import run_hcc_gp as hcc_mod
import run_perturbmap_gp as pmap_mod

OUT_ROOT = HERE / "results_real_pathways"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("real_pathways")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def load_real_pathway_adata(dataset: str, n_hvg: int = 2000) -> tuple[ad.AnnData, dict[str, dict], np.ndarray, list[str]]:
    """Load raw-count spatial AnnData retaining top n_hvg HVGs + all PROGENy top-100 footprint genes."""
    if dataset == "perturbmap":
        species = "mouse"
        slides = []
        for h5 in sorted(pmap_mod.DATA_DIR.glob("*_filtered_feature_bc_matrix.h5")):
            prefix = h5.name.replace("_filtered_feature_bc_matrix.h5", "")
            slide_id = "_".join(prefix.split("_")[1:])
            a = sc.read_10x_h5(h5)
            a.var_names_make_unique()
            a.X = a.X.tocsr().astype(np.float32)
            ann = pd.read_csv(pmap_mod.DATA_DIR / f"{prefix}_spot_annotation.csv.gz").set_index("barcode")
            pos = pd.read_csv(
                pmap_mod.DATA_DIR / f"{prefix}_tissue_positions_list.csv.gz",
                header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
            ).set_index("barcode")
            common = [bc for bc in a.obs_names if bc in ann.index and bc in pos.index]
            a = a[common].copy()
            a.obs["slide"] = slide_id
            a.obs["ko_group"] = [pmap_mod._map_ko_group(str(ann.loc[bc, "kmeans"]), str(ann.loc[bc, "phenotypes"])) for bc in common]
            coords = pos.loc[common, ["pxl_row", "pxl_col"]].to_numpy(dtype=np.float32)
            coords[:, 0] = coords[:, 0] - coords[:, 0].min() + float(len(slides) * 20_000.0)
            coords[:, 1] = coords[:, 1] - coords[:, 1].min()
            a.obsm["spatial"] = coords
            a.obs_names = [f"{slide_id}_{bc}" for bc in common]
            slides.append(a)
        adata = ad.concat(slides, join="inner", merge="same")
    elif dataset == "hcc_pd1":
        species = "human"
        adata = ad.read_h5ad(hcc_mod.DATA_H5AD)
        adata.var_names_make_unique()
        adata.X = adata.X.tocsr().astype(np.float32) if sparse.issparse(adata.X) else sparse.csr_matrix(np.asarray(adata.X, dtype=np.float32))
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float32).copy()
        for i, s in enumerate(sorted(adata.obs["sample"].astype(str).unique())):
            m = adata.obs["sample"].astype(str).to_numpy() == s
            coords[m, 0] = coords[m, 0] - coords[m, 0].min() + float(i * 30_000.0)
            coords[m, 1] = coords[m, 1] - coords[m, 1].min()
        adata.obsm["spatial"] = coords
        adata.obs["slide"] = adata.obs["sample"].astype(str)
    elif dataset == "gbm":
        species = "human"
        slides = []
        for h5 in sorted(gbm_mod.DATA_DIR.glob("*_filtered_feature_bc_matrix.h5")):
            prefix = h5.name.replace("_filtered_feature_bc_matrix.h5", "")
            if prefix not in gbm_mod.SLIDE_META:
                continue
            patient, region, subtype = gbm_mod.SLIDE_META[prefix]
            a = sc.read_10x_h5(h5)
            a.var_names_make_unique()
            a.X = a.X.tocsr().astype(np.float32)
            pos = pd.read_csv(
                gbm_mod.DATA_DIR / f"{prefix}_tissue_positions_list.csv.gz",
                header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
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
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Filter expressed genes (>=20 spots)
    nnz = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    adata = adata[:, nnz >= 20].copy()

    # Load PROGENy footprints on full expressed gene list first
    seeds_all, W_all, pw_names = pwb.load_progeny_footprints(list(adata.var_names), species=species)
    progeny_genes = set(adata.var_names[np.any(W_all != 0, axis=1)])
    for info in seeds_all.values():
        progeny_genes.update(info["genes"])

    tmp = adata.copy()
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=n_hvg, flavor="seurat")
    hvgs = set(tmp.var_names[tmp.var["highly_variable"]])

    keep = [g for g in adata.var_names if (g in hvgs or g in progeny_genes)]
    adata = adata[:, keep].copy()
    rs = np.asarray(adata.X.sum(axis=1)).ravel()
    if (rs == 0).any():
        adata = adata[rs > 0].copy()

    seeds_dict, W, pw_names = pwb.load_progeny_footprints(list(adata.var_names), species=species)
    return adata, seeds_dict, W, pw_names


def apply_task_split(
    adata: ad.AnnData, seeds_full: dict[str, dict], W_full: np.ndarray, pw_names: list[str], task: str, seed: int = 0
) -> tuple[dict[str, dict], np.ndarray, dict[str, list[str]]]:
    if task == "full":
        return seeds_full, W_full.copy(), {pw: [] for pw in pw_names}
    rng = np.random.default_rng(seed)
    g2i = {g: i for i, g in enumerate(adata.var_names)}
    W_obs = W_full.copy()
    seeds_obs: dict[str, dict] = {}
    heldout: dict[str, list[str]] = {}
    for k, pw in enumerate(pw_names):
        gs = list(seeds_full[pw]["genes"])
        perm = rng.permutation(len(gs))
        n_keep = max(3, len(gs) // 2)
        keep_g = sorted([gs[i] for i in perm[:n_keep]])
        drop_g = sorted([gs[i] for i in perm[n_keep:]])
        seeds_obs[pw] = {"topic_index": k, "genes": keep_g}
        heldout[pw] = drop_g
        for g in drop_g:
            W_obs[g2i[g], k] = 0.0
    return seeds_obs, W_obs, heldout


def _eval_beta(res: gpb.GPResult, adata: ad.AnnData, seeds_obs: dict[str, dict], heldout: dict[str, list[str]], pw_names: list[str], task: str) -> dict:
    if task != "drop50" or res.loadings is None:
        return {"beta_auprc": float("nan"), "beta_ndcg": float("nan"), "beta_recall20": float("nan")}
    B = res.loadings.astype(np.float64)
    p2i = {p: i for i, p in enumerate(res.program_names)}
    g2i = {g: i for i, g in enumerate(adata.var_names)}
    G = len(adata.var_names)
    aps, ndcgs, recs = [], [], []
    for pw in pw_names:
        k = p2i[pw]
        s_set = {g2i[g] for g in seeds_obs[pw]["genes"]}
        h_set = {g2i[g] for g in heldout[pw]}
        if not h_set:
            continue
        cand = np.array([g for g in range(G) if g not in s_set], dtype=int)
        y_t = np.array([1 if g in h_set else 0 for g in cand], dtype=int)
        sc_v = B[k, cand]
        if y_t.sum() > 0 and np.isfinite(sc_v).all() and np.std(sc_v) > 0:
            aps.append(float(average_precision_score(y_t, sc_v)))
            ndcgs.append(float(ndcg_score(y_t[None, :], sc_v[None, :], k=50)))
            recs.append(float(y_t[np.argsort(-sc_v)[:20]].sum() / y_t.sum()))
    return {
        "beta_auprc": float(np.mean(aps)) if aps else float("nan"),
        "beta_ndcg": float(np.mean(ndcgs)) if ndcgs else float("nan"),
        "beta_recall20": float(np.mean(recs)) if recs else float("nan"),
    }


def evaluate_real_pathways(
    dataset: str, res: gpb.GPResult, adata: ad.AnnData, seeds_obs: dict[str, dict], heldout: dict[str, list[str]], pw_names: list[str], task: str
) -> dict:
    U = res.usage.astype(np.float64)
    p2i = {p: i for i, p in enumerate(res.program_names)}
    row: dict[str, float | str] = {"method": res.method, "dataset": dataset, "task": task, "runtime_s": res.runtime_s}

    if dataset == "perturbmap":
        slides = adata.obs["slide"].astype(str).to_numpy()
        grp = adata.obs["ko_group"].astype(str).to_numpy()
        contrasts = [
            ("Tgfbr2_KO__TGFb", "TGFb", "WT_tumor", "Tgfbr2_KO", ("KP_1", "KP_2", "KP_4")),
            ("Ifngr2_KO__JAKSTAT", "JAK-STAT", "WT_tumor", "Ifngr2_KO", ("KP_2", "KP_3")),
            ("Jak2_KO__JAKSTAT", "JAK-STAT", "WT_tumor", "Jak2_KO", ("KP_1",)),
            ("Tumor_Normal__MAPK", "MAPK", "WT_tumor", "Normal", ("KP_1", "KP_2", "KP_3", "KP_4")),
            ("Tumor_Normal__EGFR", "EGFR", "WT_tumor", "Normal", ("KP_1", "KP_2", "KP_3", "KP_4")),
            ("Tumor_Normal__Hypoxia", "Hypoxia", "WT_tumor", "Normal", ("KP_1", "KP_2", "KP_3", "KP_4")),
            ("Tumor_Normal__VEGF", "VEGF", "WT_tumor", "Normal", ("KP_1", "KP_2", "KP_3", "KP_4")),
        ]
        ko_aucs, tn_aucs = [], []
        for cname, pw, pos_g, neg_g, sl_f in contrasts:
            if pw not in p2i:
                continue
            m = np.isin(slides, sl_f) & np.isin(grp, [pos_g, neg_g])
            y = (grp[m] == pos_g).astype(int)
            auc = float(roc_auc_score(y, U[m, p2i[pw]]))
            row[f"{cname}__auroc"] = auc
            if neg_g != "Normal":
                ko_aucs.append(auc)
            else:
                tn_aucs.append(auc)
        row["mean_ko_auroc"] = float(np.mean(ko_aucs))
        row["mean_tn_auroc"] = float(np.mean(tn_aucs))
    elif dataset == "hcc_pd1":
        slides = adata.obs["slide"].astype(str).to_numpy()
        cond = adata.obs["condition"].astype(str).to_numpy()
        y_spot = (cond == "R").astype(int)
        sl_aucs, sp_aucs = [], []
        for pw in ("JAK-STAT", "NFkB", "TNFa", "Trail"):
            if pw not in p2i:
                continue
            col = U[:, p2i[pw]]
            sp_a = float(roc_auc_score(y_spot, col))
            s_m, s_y = [], []
            for s in sorted(np.unique(slides)):
                m = slides == s
                s_m.append(float(col[m].mean()))
                s_y.append(1 if cond[m][0] == "R" else 0)
            sl_a = float(roc_auc_score(s_y, s_m))
            row[f"R_vs_NR__{pw}__slide_auroc"] = sl_a
            row[f"R_vs_NR__{pw}__spot_auroc"] = sp_a
            sl_aucs.append(sl_a)
            sp_aucs.append(sp_a)
        row["mean_r_vs_nr_slide_auroc"] = float(np.mean(sl_aucs))
        row["mean_r_vs_nr_spot_auroc"] = float(np.mean(sp_aucs))
    elif dataset == "gbm":
        slides = adata.obs["slide"].astype(str).to_numpy()
        pat = adata.obs["patient"].astype(str).to_numpy()
        reg = adata.obs["region"].astype(str).to_numpy()
        sub = adata.obs["subtype"].astype(str).to_numpy()
        core_aucs, idh_sl_aucs = [], []
        for pw in ("Hypoxia", "VEGF", "NFkB", "TNFa", "EGFR", "MAPK"):
            if pw not in p2i:
                continue
            col = U[:, p2i[pw]]
            p_aucs = []
            for pt in gbm_mod.PAIRED_PATIENTS:
                m = (pat == pt) & np.isin(reg, ["core", "infiltrating"])
                y = (reg[m] == "core").astype(int)
                p_aucs.append(float(roc_auc_score(y, col[m])))
            ca = float(np.mean(p_aucs))
            row[f"Core_vs_Inf__{pw}__auroc"] = ca
            core_aucs.append(ca)
            s_m, s_y = [], []
            for s in sorted(np.unique(slides)):
                m = slides == s
                s_m.append(float(col[m].mean()))
                s_y.append(1 if sub[m][0] == "IDH_WT_GBM" else 0)
            idh_sl_aucs.append(float(roc_auc_score(s_y, s_m)))
        row["mean_core_vs_inf_auroc"] = float(np.mean(core_aucs))
        row["mean_gbm_vs_idhm_slide_auroc"] = float(np.mean(idh_sl_aucs))

    row.update(_eval_beta(res, adata, seeds_obs, heldout, pw_names, task))
    return row


def write_report(out_dir: Path, dataset: str) -> Path:
    lines = [f"# Real-Data Signaling Pathway Benchmark (PROGENy 14 Pathways): `{dataset}`\n"]
    for task in ("full", "drop50"):
        p = out_dir / f"{dataset}_{task}.json"
        if not p.exists():
            continue
        df = pd.DataFrame(json.loads(p.read_text())["rows"])
        cols = [c for c in df.columns if c not in ("dataset", "task")]
        lines.append(f"## Task: `{task}`\n")
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in df.iterrows():
            vals = [str(r["method"])] + ["NaN" if pd.isna(r[c]) else f"{float(r[c]):.3f}" for c in cols[1:]]
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    md = out_dir / f"{dataset.upper()}_PATHWAYS.md"
    md.write_text("\n".join(lines) + "\n")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("perturbmap", "hcc_pd1", "gbm"), required=True)
    ap.add_argument("--task", choices=("full", "drop50"), required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    adata, seeds_full, W_full, pw_names = load_real_pathway_adata(a.dataset, n_hvg=2000)
    seeds_obs, W_obs, heldout = apply_task_split(adata, seeds_full, W_full, pw_names, a.task, seed=0)
    logger.info("Real pathways start: ds=%s task=%s shape=%s n_pw=%d methods=%s",
                a.dataset, a.task, adata.shape, len(pw_names), a.methods)

    mpath = a.out / f"{a.dataset}_{a.task}.json"
    rows = json.loads(mpath.read_text()).get("rows", []) if mpath.exists() else []

    for m in a.methods:
        logger.info("Running %s on %s/%s", m, a.dataset, a.task)
        if m == "seedtopic":
            res_s, res_a = pwb.run_seedtopic_both(adata, seeds_obs, device=a.device)
            for res in (res_s, res_a):
                row = evaluate_real_pathways(a.dataset, res, adata, seeds_obs, heldout, pw_names, a.task)
                rows = [r for r in rows if r["method"] != res.method] + [row]
            continue
        elif m == "progeny_ulm":
            res = pwb.run_progeny_ulm(adata, W_obs, pw_names)
        elif m == "progeny_mlm":
            res = pwb.run_progeny_mlm(adata, W_obs, pw_names)
        elif m == "ssgsea":
            res = pwb.run_ssgsea(adata, seeds_obs)
        elif m == "score_genes":
            res = gpb.run_score_genes(adata, seeds_obs)
        elif m == "aucell":
            res = gpb.run_aucell(adata, seeds_obs)
        elif m == "ucell":
            res = gpb.run_ucell(adata, seeds_obs)
        elif m == "nichecompass":
            res = gpb.run_nichecompass(adata, seeds_obs, n_unseeded=0)
        elif m == "spectra":
            res = gpb.run_spectra(adata, seeds_obs, n_unseeded=0)
        else:
            raise ValueError(f"Unknown method: {m}")

        row = evaluate_real_pathways(a.dataset, res, adata, seeds_obs, heldout, pw_names, a.task)
        rows = [r for r in rows if r["method"] != res.method] + [row]

    mpath.write_text(json.dumps({
        "dataset": a.dataset, "task": a.task, "git_commit": git_commit(),
        "shape": list(adata.shape), "n_pathways": len(pw_names),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows,
    }, indent=2))
    md = write_report(a.out, a.dataset)
    logger.info("Saved %s and %s", mpath, md)


if __name__ == "__main__":
    main()
