#!/usr/bin/env python3
"""Evaluate Canonical SeedTopic with (log1p z-scored prior + 1 unseeded Background topic)
under BOTH simplex readout (`theta[:, :K]`) and Aitchison ALR readout (`log(theta[:, :K]) - log(theta[:, K:])`)
from the EXACT SAME trained model across all 5 real-data Spatial GP benchmarks:
  1. Perturb-map (GSE193460, Visium, CRISPR KO)
  2. Xenium Pulmonary Fibrosis (10x Xenium, 45 samples / 35 patients)
  3. Human HCC anti-PD-1 (Visium, 7 patients, R vs NR)
  4. Human GBM Spatial Atlas (GSE237183, Visium, 19 slides)
  5. Visium HD 8um Human CRC (5 samples, 50k contiguous bins)
"""
from __future__ import annotations

import argparse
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
import run_hcc_gp as hcc
import run_perturbmap_gp as pmap
import run_vhd_crc_gp as vhd
import run_xenium_pf_gp as xpf

OUT_ROOT = HERE / "results_alr_all5"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("eval_gp_alr_all5")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def _compute_beta(X_dense: np.ndarray, usage: np.ndarray) -> np.ndarray:
    lib = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense / lib * 1e4)
    X_c = X_log - X_log.mean(axis=0, keepdims=True)
    X_sd = np.maximum(np.sqrt((X_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    T_c = usage - usage.mean(axis=0, keepdims=True)
    T_sd = np.maximum(np.sqrt((T_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    return ((T_c / T_sd).T @ (X_c / X_sd) / max(X_dense.shape[0], 1)).astype(np.float32)


def fit_seedtopic_bg_both_readouts(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    device: str = "cuda:0",
    n_epochs: int = gpb.CANONICAL_ST["n_epochs"],
) -> tuple[gpb.GPResult, gpb.GPResult]:
    """Train canonical SeedTopic (zscore prior + 1 Background topic) ONCE, return (simplex_res, alr_res)."""
    import torch
    from seededntm.experiment import preprocess_ST
    from experiments.run_seedtopic import compute_representation
    from experiments.benchmark_fair import run_rep_prior_ablation as rpa

    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    seeded_names = gpb.validate_seeds(seeds_dict, var_names)
    K_seeded = len(seeded_names)
    K_model = K_seeded + 1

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

    rep = compute_representation(
        a.X, np.array(var_names), seeds_full, gpb.CANONICAL_ST["representation"], K_seeded
    )
    a.obsm["seedtopic_input_rep"] = rep

    lib_p = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log_p = np.log1p(X_dense / lib_p * 1e4)
    g2i_p = {g: i for i, g in enumerate(var_names)}
    raw_s = np.zeros((a.n_obs, K_seeded), dtype=np.float64)
    for idx, pname in enumerate(seeded_names):
        fidx = [g2i_p[g] for g in seeds_full[pname]["genes"]]
        raw_s[:, idx] = X_log_p[:, fidx].mean(axis=1)
    z_s = (raw_s - raw_s.mean(axis=0, keepdims=True)) / np.maximum(raw_s.std(axis=0, keepdims=True), 1e-8)
    z_all = np.hstack([z_s, np.zeros((a.n_obs, 1), dtype=np.float64)])
    topic_prior = scipy_softmax(z_all / gpb.CANONICAL_ST["temperature"], axis=1)
    seeds_full["Background"] = {"features": [], "genes": [], "topic_index": K_seeded}

    per_spot_ent = scipy_entropy(topic_prior, axis=1)
    max_ent = np.log(K_model)
    confidence = np.clip(1.0 - per_spot_ent / max_ent, 0.0, 1.0)
    alpha_np = (
        gpb.CANONICAL_ST["base_alpha"]
        * (gpb.CANONICAL_ST["floor"] + (1.0 - gpb.CANONICAL_ST["floor"]) * confidence)
    ).astype(np.float32)

    early_stop = a.n_obs >= gpb.CANONICAL_ST["early_stop_min_cells"]
    run_device = "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    tmp = Path(tempfile.mkdtemp(prefix="st_alr5_"))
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

    rt = round(time.time() - t0, 2)
    theta_simplex = theta_raw[:, :K_seeded].astype(np.float32)
    eps = 1e-6
    theta_alr = (
        np.log(np.clip(theta_raw[:, :K_seeded], eps, None))
        - np.log(np.clip(theta_raw[:, K_seeded : K_seeded + 1], eps, None))
    ).astype(np.float32)

    res_simplex = gpb.GPResult(
        method="seedtopic_simplex",
        usage=theta_simplex,
        loadings=_compute_beta(X_dense, theta_simplex),
        program_names=seeded_names,
        runtime_s=rt,
        meta={"readout": "simplex", "canonical": gpb.CANONICAL_ST},
    )
    res_alr = gpb.GPResult(
        method="seedtopic_alr",
        usage=theta_alr,
        loadings=_compute_beta(X_dense, theta_alr),
        program_names=seeded_names,
        runtime_s=rt,
        meta={"readout": "alr", "canonical": gpb.CANONICAL_ST},
    )
    return res_simplex, res_alr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=("perturbmap", "xenium_pf", "hcc_pd1", "gbm", "vhd_crc"),
        default=["perturbmap", "xenium_pf", "hcc_pd1", "gbm", "vhd_crc"],
    )
    ap.add_argument("--tasks", nargs="+", choices=("full", "drop50"), default=["full", "drop50"])
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    md_lines = ["# SeedTopic Simplex vs ALR (Background-Referenced) Across All 5 Real Datasets\n"]

    for ds in a.datasets:
        if ds == "perturbmap":
            adata, hm = pmap.load_perturbmap_adata(n_hvg=2000)
            build_fn, eval_fn = pmap.build_seeds, pmap.evaluate_perturbmap
        elif ds == "xenium_pf":
            adata, hm = xpf.load_xenium_pf_adata(cells_per_sample=1500)
            build_fn, eval_fn = xpf.build_seeds, xpf.evaluate_xenium_pf
        elif ds == "hcc_pd1":
            adata, hm = hcc.load_hcc_adata(n_hvg=2000)
            build_fn, eval_fn = hcc.build_seeds, hcc.evaluate_hcc
        elif ds == "gbm":
            adata, hm = gbm.load_gbm_adata(n_hvg=2000)
            build_fn, eval_fn = gbm.build_seeds, gbm.evaluate_gbm
        elif ds == "vhd_crc":
            adata, hm = vhd.load_vhd_crc_adata(bins_per_sample=10_000, n_hvg=2000)
            build_fn, eval_fn = vhd.build_seeds, vhd.evaluate_vhd_crc

        for task in a.tasks:
            seeds_dict, heldout = build_fn(hm, task=task, seed=0)
            logger.info("Running [%s/%s] shape=%s", ds, task, adata.shape)
            res_s, res_a = fit_seedtopic_bg_both_readouts(adata, seeds_dict, device=a.device)
            row_s = eval_fn(res_s, adata, seeds_dict, heldout, task=task)
            row_a = eval_fn(res_a, adata, seeds_dict, heldout, task=task)
            out_json = a.out / f"{ds}_{task}.json"
            out_json.write_text(json.dumps({
                "dataset": ds, "task": task, "git_commit": commit,
                "shape": list(adata.shape), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "rows": [row_s, row_a],
            }, indent=2))

            df = pd.DataFrame([row_s, row_a])
            cols = [c for c in df.columns if c not in ("task",)]
            md_lines.append(f"## `{ds}` — `{task}`\n")
            md_lines.append("| " + " | ".join(cols) + " |")
            md_lines.append("|" + "|".join(["---"] * len(cols)) + "|")
            for _, r in df.iterrows():
                vals = [str(r["method"])] + [
                    "NaN" if pd.isna(r[c]) else f"{float(r[c]):.3f}" for c in cols[1:]
                ]
                md_lines.append("| " + " | ".join(vals) + " |")
            md_lines.append("")
            (a.out / "ALR_ALL5.md").write_text("\n".join(md_lines) + "\n")
            logger.info("Saved %s", out_json)

    logger.info("ALR all-5 evaluation COMPLETE.")


if __name__ == "__main__":
    main()
