#!/usr/bin/env python3
"""2x2 Ablation of GP Topic Prior (raw vs log1p_zscore) x Background Topic (off vs on)
for Canonical SeedTopic across BOTH real-data Spatial GP benchmarks:
  1. Perturb-map (GSE193460, 4 mouse KP lung Visium slides, 6,363 spots; full & drop50)
  2. Human GBM Spatial Atlas (GSE237183, 19 human glioma Visium slides, 39,564 spots; full & drop50)

All 4 variants share 100% identical canonical SeedTopic hyperparameters (CANONICAL_ST),
idf_lev_seed_spec representation, per-spot Dirichlet alpha (base_alpha=199, floor=0.8),
temperature=0.8, Negative Binomial observation model, and zero core edits.

Variants:
  - raw_bg_off    : raw-count compute_topic_prior, K topics (no Background)
  - raw_bg_on     : raw-count compute_topic_prior + 1 unseeded Background topic (K+1 -> theta[:, :K])
  - zscore_bg_off : log1p(norm1e4) z-scored prior, K topics (no Background)
  - zscore_bg_on  : log1p(norm1e4) z-scored prior + 1 unseeded Background topic (K+1 -> theta[:, :K])
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax as scipy_softmax
from scipy.stats import entropy as scipy_entropy

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb
import run_gbm_gp as gbm
import run_perturbmap_gp as pmap

OUT_ROOT = HERE / "results_bg_ablation"
VARIANTS = ("raw_bg_off", "raw_bg_on", "zscore_bg_off", "zscore_bg_on")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ablate_gp_bg")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def run_seedtopic_variant(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    variant: str,
    device: str = "cuda:0",
    n_epochs: int = gpb.CANONICAL_ST["n_epochs"],
) -> gpb.GPResult:
    """Run canonical SeedTopic with specified (prior_type, bg_topic) variant."""
    import torch
    from seededntm.experiment import preprocess_ST
    from seededntm.util import compute_topic_prior
    from experiments.run_seedtopic import compute_representation
    from experiments.benchmark_fair import run_rep_prior_ablation as rpa

    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    use_zscore = variant.startswith("zscore_")
    use_bg = variant.endswith("_bg_on")

    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    seeded_names = gpb.validate_seeds(seeds_dict, var_names)
    K_seeded = len(seeded_names)
    K_model = K_seeded + (1 if use_bg else 0)

    a = adata.copy()
    if sparse.issparse(a.X):
        X_dense = np.asarray(a.X.todense(), dtype=np.float32)
        a.X = a.X.tocsr().astype(np.float32)
    else:
        X_dense = np.asarray(a.X, dtype=np.float32)
        a.X = X_dense.copy()
    a.obsm["rna_count"] = X_dense

    seeds_full = {}
    for idx, pname in enumerate(seeded_names):
        glist = list(seeds_dict[pname]["genes"])
        seeds_full[pname] = {"features": glist, "genes": glist, "topic_index": idx}

    # Canonical representation: idf_lev_seed_spec (always computed on the K seeded programs)
    rep = compute_representation(
        a.X, np.array(var_names), seeds_full, gpb.CANONICAL_ST["representation"], K_seeded
    )
    a.obsm["seedtopic_input_rep"] = rep

    # Topic prior according to variant
    temp = gpb.CANONICAL_ST["temperature"]
    if use_zscore:
        lib_p = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
        X_log_p = np.log1p(X_dense / lib_p * 1e4)
        g2i_p = {g: i for i, g in enumerate(var_names)}
        raw_s = np.zeros((a.n_obs, K_seeded), dtype=np.float64)
        for idx, pname in enumerate(seeded_names):
            fidx = [g2i_p[g] for g in seeds_full[pname]["genes"]]
            raw_s[:, idx] = X_log_p[:, fidx].mean(axis=1)
        z_s = (raw_s - raw_s.mean(axis=0, keepdims=True)) / np.maximum(raw_s.std(axis=0, keepdims=True), 1e-8)
        if use_bg:
            logits = np.hstack([z_s, np.zeros((a.n_obs, 1), dtype=np.float64)])
            seeds_full["Background"] = {"features": [], "genes": [], "topic_index": K_seeded}
        else:
            logits = z_s
        topic_prior = scipy_softmax(logits / temp, axis=1)
    else:
        prior_seeded = compute_topic_prior(a, seeds_full, temperature=temp)
        if use_bg:
            bg_mass = np.full((a.n_obs, 1), 1.0 / K_model, dtype=np.float64)
            topic_prior = np.hstack([prior_seeded * (K_seeded / K_model), bg_mass])
            topic_prior = topic_prior / np.maximum(topic_prior.sum(axis=1, keepdims=True), 1e-12)
            seeds_full["Background"] = {"features": [], "genes": [], "topic_index": K_seeded}
        else:
            topic_prior = prior_seeded

    # Per-spot Dirichlet alpha (base_alpha=199, floor=0.8)
    per_spot_ent = scipy_entropy(topic_prior, axis=1)
    max_ent = np.log(K_model)
    confidence = np.clip(1.0 - per_spot_ent / max_ent, 0.0, 1.0)
    alpha_np = (
        gpb.CANONICAL_ST["base_alpha"]
        * (gpb.CANONICAL_ST["floor"] + (1.0 - gpb.CANONICAL_ST["floor"]) * confidence)
    ).astype(np.float32)

    early_stop = a.n_obs >= gpb.CANONICAL_ST["early_stop_min_cells"]
    run_device = "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    tmp = Path(tempfile.mkdtemp(prefix=f"st_bg_{variant}_"))
    try:
        seeds_json = tmp / "seeds.json"
        seeds_json.write_text(json.dumps(seeds_full))
        exp_data = preprocess_ST(
            adata=a,
            n_topics=K_model,
            input_rep=rep,
            out_counts=X_dense,
            out_normal=None,
            condition_feat_path=str(seeds_json),
            topic_prior=topic_prior.astype(np.float32),
        )
        df_topic = rpa.run_perspot_dirichlet(
            exp_data,
            K_model,
            str(tmp),
            alpha_np,
            run_device,
            early_stop=early_stop,
            n_epochs=int(n_epochs),
            batch_size=gpb.CANONICAL_ST["batch_size"],
            seed=gpb.CANONICAL_ST["seed"],
        )
        theta_raw = df_topic.to_numpy(dtype=np.float32)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    theta = theta_raw[:, :K_seeded].astype(np.float32)

    lib = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense / lib * 1e4)
    X_c = X_log - X_log.mean(axis=0, keepdims=True)
    X_sd = np.maximum(np.sqrt((X_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    T_c = theta - theta.mean(axis=0, keepdims=True)
    T_sd = np.maximum(np.sqrt((T_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    beta = ((T_c / T_sd).T @ (X_c / X_sd) / max(a.n_obs, 1)).astype(np.float32)

    return gpb.GPResult(
        method=f"seedtopic__{variant}",
        usage=theta,
        loadings=beta,
        program_names=seeded_names,
        runtime_s=round(time.time() - t0, 2),
        meta={"variant": variant, "use_zscore": use_zscore, "use_bg": use_bg, "canonical": gpb.CANONICAL_ST},
    )


def write_report(out_dir: Path) -> Path:
    lines = ["# SeedTopic GP Prior & Background-Topic 2x2 Ablation\n"]

    # Perturb-map tables
    pmap_cols_base = [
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
    for task in ("full", "drop50"):
        p = out_dir / f"perturbmap_{task}.json"
        if not p.exists():
            continue
        df = pd.DataFrame(json.loads(p.read_text())["rows"])
        cols = list(pmap_cols_base) + (["beta_auprc", "beta_ndcg", "beta_recall20"] if task == "drop50" else []) + ["runtime_s"]
        lines.append(f"## Perturb-map (`GSE193460`) — `{task}`\n")
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in df.iterrows():
            vals = [str(r["method"])] + ["NaN" if pd.isna(r.get(c, np.nan)) else f"{float(r[c]):.3f}" for c in cols[1:]]
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    # GBM tables
    gbm_cols_base = [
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
    for task in ("full", "drop50"):
        p = out_dir / f"gbm_{task}.json"
        if not p.exists():
            continue
        df = pd.DataFrame(json.loads(p.read_text())["rows"])
        cols = list(gbm_cols_base) + (["beta_auprc", "beta_ndcg", "beta_recall20"] if task == "drop50" else []) + ["runtime_s"]
        lines.append(f"## Human GBM (`GSE237183`) — `{task}`\n")
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in df.iterrows():
            vals = [str(r["method"])] + ["NaN" if pd.isna(r.get(c, np.nan)) else f"{float(r[c]):.3f}" for c in cols[1:]]
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    md = out_dir / "BG_ABLATION.md"
    md.write_text("\n".join(lines) + "\n")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", choices=("perturbmap", "gbm"), default=["perturbmap", "gbm"])
    ap.add_argument("--tasks", nargs="+", choices=("full", "drop50"), default=["full", "drop50"])
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-epochs", type=int, default=gpb.CANONICAL_ST["n_epochs"])
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    logger.info("BG ablation start: git=%s datasets=%s tasks=%s variants=%s", commit, a.datasets, a.tasks, a.variants)

    for ds in a.datasets:
        if ds == "perturbmap":
            adata, hm_genes = pmap.load_perturbmap_adata(n_hvg=2000)
        else:
            adata, hm_genes = gbm.load_gbm_adata(n_hvg=2000)

        for task in a.tasks:
            if ds == "perturbmap":
                seeds_dict, heldout = pmap.build_seeds(hm_genes, task=task, seed=0)
            else:
                seeds_dict, heldout = gbm.build_seeds(hm_genes, task=task, seed=0)
            seeds_md5 = hashlib.md5(json.dumps(seeds_dict, sort_keys=True).encode()).hexdigest()

            out_json = a.out / f"{ds}_{task}.json"
            rows = json.loads(out_json.read_text()).get("rows", []) if out_json.exists() else []

            for v in a.variants:
                logger.info("Running [%s/%s] variant=%s (shape=%s)", ds, task, v, adata.shape)
                res = run_seedtopic_variant(adata, seeds_dict, variant=v, device=a.device, n_epochs=a.n_epochs)
                if ds == "perturbmap":
                    row = pmap.evaluate_perturbmap(res, adata, seeds_dict, heldout, task=task)
                    logger.info(
                        "  [%s/%s/%s] mean_ko=%.3f d=%.3f Tum_G2M=%.3f Tum_Glyc=%.3f beta_auprc=%.3f (%.1fs)",
                        ds, task, v, row["mean_ko_auroc"], row["mean_ko_cohens_d"],
                        row["Tumor_vs_Normal__G2M__auroc"], row["Tumor_vs_Normal__Glycol__auroc"],
                        row["beta_auprc"] if np.isfinite(row["beta_auprc"]) else -1.0, row["runtime_s"],
                    )
                else:
                    row = gbm.evaluate_gbm(res, adata, seeds_dict, heldout, task=task)
                    logger.info(
                        "  [%s/%s/%s] core_vs_inf=%.3f d=%.3f slide=%.3f spot=%.3f beta_auprc=%.3f (%.1fs)",
                        ds, task, v, row["mean_core_vs_inf_auroc"], row["mean_core_vs_inf_cohens_d"],
                        row["mean_gbm_vs_idhm_slide_auroc"], row["mean_gbm_vs_idhm_spot_auroc"],
                        row["beta_auprc"] if np.isfinite(row["beta_auprc"]) else -1.0, row["runtime_s"],
                    )
                rows = [r for r in rows if r["method"] != res.method] + [row]
                out_json.write_text(json.dumps({
                    "dataset": ds,
                    "task": task,
                    "git_commit": commit,
                    "shape": list(adata.shape),
                    "seeds_md5": seeds_md5,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "rows": rows,
                }, indent=2))
                write_report(a.out)

    logger.info("BG ablation COMPLETE. Report: %s", a.out / "BG_ABLATION.md")


if __name__ == "__main__":
    main()
