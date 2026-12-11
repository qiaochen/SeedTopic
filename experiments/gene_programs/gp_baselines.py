#!/usr/bin/env python3
"""Unified Spatial Gene Program (GP) method runners.

All methods receive the EXACT SAME raw-count AnnData (`adata.X` = raw counts,
`adata.obsm["spatial"]` = coordinates) and the EXACT SAME validated seed dictionary
(`{program_name: {"topic_index": int, "genes": list[str]}}`, mandatory >=3 genes/program
anti-collapse check, all seed genes present in `adata.var_names`).

Methods:
  1. seedtopic    — Canonical SeedTopic (`seededntm`, immutable hyperparameters, zero core edits)
  2. score_genes  — Control-matched mean expression (`scanpy.tl.score_genes` / Seurat AddModuleScore)
  3. aucell       — Rank-based AUCell recovery curve (top 5% genes, Aibar et al. Nat Methods 2017)
  4. ucell        — Mann-Whitney U rank signature score (Andreatta & Carmona CSBJ 2021)
  5. nmf          — Unsupervised NMF on log1p-normalized counts (returns W & H)
  6. nichecompass — Spatially aware GNN-VAE with prior GP mask + de novo GPs (Birk et al. Nat Genet 2025)
  7. spectra      — Knowledge-guided factor analysis (Kunes et al. Nat Biotech 2023)

Each runner returns a `GPResult(usage [N, K], loadings [K, G] | None, names, runtime_s, meta)`.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

logger = logging.getLogger("gp_baselines")

# Canonical SeedTopic hyperparameters (IMMUTABLE per .cursor/rules/experiment-conventions.mdc)
CANONICAL_ST = {
    "use_nb_obs": True,
    "enc_hid_dim": 64,
    "n_epochs": 800,
    "batch_size": 8192,
    "lr": 0.01,
    "wt_fusion_top_seed": 1.0,
    "pos_scale": 0.5,
    "dropout": 0.2,
    "is_group_mode": False,
    "seed": 0,
    "clip_norm": 5.0,
    "base_alpha": 199.0,
    "floor": 0.8,
    "temperature": 0.8,
    "k_neighbors": 6,
    "representation": "idf_lev_seed_spec",
    "prior_mode": "standard",
    "early_stop_min_cells": 50_000,
}


@dataclass
class GPResult:
    method: str
    usage: np.ndarray           # [N, K_total] float32 spot/cell program usage
    loadings: np.ndarray | None # [K_total, G] float32 learned gene loadings (or None for fixed scorers)
    program_names: list[str]
    runtime_s: float
    meta: dict


def validate_seeds(seeds_dict: dict[str, dict], var_names: list[str], min_genes: int = 3) -> list[str]:
    """Mandatory anti-collapse & gene-existence check (fails loudly if any gene is missing or <3 genes)."""
    var_set = set(var_names)
    ordered = sorted(seeds_dict.items(), key=lambda kv: int(kv[1]["topic_index"]))
    expected_idx = list(range(len(ordered)))
    actual_idx = [int(info["topic_index"]) for _, info in ordered]
    if actual_idx != expected_idx:
        raise ValueError(f"Non-contiguous topic_index in seeds: {actual_idx}")
    names = []
    for pname, info in ordered:
        genes = list(info["genes"])
        missing = [g for g in genes if g not in var_set]
        if missing:
            raise ValueError(f"Program {pname!r} has missing seed genes not in adata.var_names: {missing[:5]}")
        if len(genes) < min_genes:
            raise ValueError(f"Program {pname!r} collapsed: only {len(genes)} < {min_genes} seed genes")
        names.append(pname)
    return names


def _dense_float(X) -> np.ndarray:
    return X.toarray().astype(np.float64) if sparse.issparse(X) else np.asarray(X, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Canonical SeedTopic (`seededntm`, zero core edits)
# ---------------------------------------------------------------------------
def run_seedtopic(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    n_unseeded: int = 0,
    n_epochs: int = CANONICAL_ST["n_epochs"],
    device: str = "cuda:0",
    work_dir: Path | None = None,
    gp_bg_alr: bool = False,
) -> GPResult:
    """Fit canonical SeedTopic on raw-count spatial AnnData with seeded (+ optional unseeded) GP topics.

    Uses the exact canonical pipeline from `experiments/benchmark_fair/run_fair_benchmark.py`
    (idf_lev_seed_spec representation, standard topic prior, per-spot Dirichlet alpha with
    base_alpha=199 and floor=0.8, Negative Binomial observation model, zero core edits).
    """
    import torch
    from scipy.stats import entropy as scipy_entropy
    from seededntm.experiment import preprocess_ST
    from seededntm.util import compute_topic_prior
    from experiments.run_seedtopic import compute_representation
    from experiments.benchmark_fair import run_rep_prior_ablation as rpa

    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    seeded_names = validate_seeds(seeds_dict, var_names)
    K_seeded = len(seeded_names)
    K_total = K_seeded + int(n_unseeded)
    all_names = seeded_names + [f"DeNovo_{i}" for i in range(int(n_unseeded))]

    # Prepare clean copy with raw counts in .X
    a = adata.copy()
    if sparse.issparse(a.X):
        X_dense = np.asarray(a.X.todense(), dtype=np.float32)
        a.X = a.X.tocsr().astype(np.float32)
    else:
        X_dense = np.asarray(a.X, dtype=np.float32)
        a.X = X_dense.copy()
    a.obsm["rna_count"] = X_dense

    # Build canonical seeds JSON (both "features" and "genes" keys for seededntm compatibility)
    seeds_full = {}
    for idx, pname in enumerate(seeded_names):
        glist = list(seeds_dict[pname]["genes"])
        seeds_full[pname] = {"features": glist, "genes": glist, "topic_index": idx}

    # Canonical representation: idf_lev_seed_spec
    rep = compute_representation(
        a.X, np.array(var_names), seeds_full, CANONICAL_ST["representation"], K_seeded
    )
    a.obsm["seedtopic_input_rep"] = rep

    # Canonical topic prior: standard (temperature=0.8), strictly indexed by topic_index
    from scipy.special import softmax as scipy_softmax
    K_model = K_total + (1 if gp_bg_alr else 0)
    if gp_bg_alr:
        # Scale-invariant log1p per-program z-scored prior + 0-logit unseeded Background topic
        lib_p = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
        X_log_p = np.log1p(X_dense / lib_p * 1e4)
        g2i_p = {g: i for i, g in enumerate(var_names)}
        raw_s = np.zeros((a.n_obs, K_seeded), dtype=np.float64)
        for idx, pname in enumerate(seeded_names):
            fidx = [g2i_p[g] for g in seeds_full[pname]["genes"]]
            raw_s[:, idx] = X_log_p[:, fidx].mean(axis=1)
        z_s = (raw_s - raw_s.mean(axis=0, keepdims=True)) / np.maximum(raw_s.std(axis=0, keepdims=True), 1e-8)
        z_all = np.hstack([z_s, np.zeros((a.n_obs, 1), dtype=np.float64)])
        topic_prior = scipy_softmax(z_all / CANONICAL_ST["temperature"], axis=1)
        seeds_full["Background"] = {"features": [], "genes": [], "topic_index": K_seeded}
    else:
        prior_seeded = compute_topic_prior(a, seeds_full, temperature=CANONICAL_ST["temperature"])
        if n_unseeded > 0:
            unseeded_mass = np.full((a.n_obs, n_unseeded), 1.0 / K_total, dtype=np.float64)
            topic_prior = np.hstack([prior_seeded * (K_seeded / K_total), unseeded_mass])
            topic_prior = topic_prior / np.maximum(topic_prior.sum(axis=1, keepdims=True), 1e-12)
            for u in range(int(n_unseeded)):
                seeds_full[f"DeNovo_{u}"] = {"features": [], "genes": [], "topic_index": K_seeded + u}
        else:
            topic_prior = prior_seeded

    # Per-spot Dirichlet alpha (base_alpha=199, floor=0.8)
    per_spot_ent = scipy_entropy(topic_prior, axis=1)
    max_ent = np.log(K_model)
    confidence = np.clip(1.0 - per_spot_ent / max_ent, 0.0, 1.0)
    alpha_np = (
        CANONICAL_ST["base_alpha"]
        * (CANONICAL_ST["floor"] + (1.0 - CANONICAL_ST["floor"]) * confidence)
    ).astype(np.float32)

    early_stop = a.n_obs >= CANONICAL_ST["early_stop_min_cells"]
    run_device = "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    tmp = Path(tempfile.mkdtemp(prefix="st_gp_")) if work_dir is None else Path(work_dir)
    tmp.mkdir(parents=True, exist_ok=True)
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
            batch_size=CANONICAL_ST["batch_size"],
            seed=CANONICAL_ST["seed"],
        )
        theta_raw = df_topic.to_numpy(dtype=np.float32)
    finally:
        if work_dir is None:
            shutil.rmtree(tmp, ignore_errors=True)

    if gp_bg_alr:
        eps = 1e-6
        theta = (
            np.log(np.clip(theta_raw[:, :K_seeded], eps, None))
            - np.log(np.clip(theta_raw[:, K_seeded : K_seeded + 1], eps, None))
        ).astype(np.float32)
    else:
        theta = theta_raw

    # Full-genome program loadings (for held-out gene recovery without modifying wt_fusion_top_seed=1.0):
    # Compute correlation between each learned program usage theta[:, k] and log1p normalized expression
    lib = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense / lib * 1e4)
    X_c = X_log - X_log.mean(axis=0, keepdims=True)
    X_sd = np.maximum(np.sqrt((X_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    T_c = theta - theta.mean(axis=0, keepdims=True)
    T_sd = np.maximum(np.sqrt((T_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    beta = ((T_c / T_sd).T @ (X_c / X_sd) / max(a.n_obs, 1)).astype(np.float32)

    return GPResult(
        method="seedtopic",
        usage=theta,
        loadings=beta,
        program_names=all_names,
        runtime_s=round(time.time() - t0, 2),
        meta={"canonical": CANONICAL_ST, "n_epochs": int(n_epochs), "early_stop": early_stop, "gp_bg_alr": gp_bg_alr},
    )


# ---------------------------------------------------------------------------
# 2. ScoreGenes (scanpy.tl.score_genes / Seurat AddModuleScore)
# ---------------------------------------------------------------------------
def run_score_genes(adata: ad.AnnData, seeds_dict: dict[str, dict]) -> GPResult:
    t0 = time.time()
    names = validate_seeds(seeds_dict, list(adata.var_names.astype(str)))
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    cols = []
    for pname in names:
        sc.tl.score_genes(a, gene_list=seeds_dict[pname]["genes"], score_name=f"_gp_{pname}", random_state=0)
        cols.append(a.obs[f"_gp_{pname}"].to_numpy(dtype=np.float32))
    return GPResult(
        method="score_genes",
        usage=np.column_stack(cols),
        loadings=None,
        program_names=names,
        runtime_s=round(time.time() - t0, 2),
        meta={},
    )


# ---------------------------------------------------------------------------
# 3. AUCell (rank-based Area Under Recovery Curve, top 5% genes)
# ---------------------------------------------------------------------------
def run_aucell(adata: ad.AnnData, seeds_dict: dict[str, dict], auc_max_rank_frac: float = 0.05) -> GPResult:
    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    names = validate_seeds(seeds_dict, var_names)
    g2i = {g: i for i, g in enumerate(var_names)}

    X = _dense_float(adata.X)
    N, G = X.shape
    max_rank = max(int(round(auc_max_rank_frac * G)), 10)

    # Descending ranks per cell (1 = highest expressed gene)
    ranks = np.empty((N, G), dtype=np.float32)
    for i in range(N):
        ranks[i] = rankdata(-X[i], method="average")

    scores = np.zeros((N, len(names)), dtype=np.float32)
    for k, pname in enumerate(names):
        idx = np.array([g2i[g] for g in seeds_dict[pname]["genes"]], dtype=np.int64)
        r_sub = ranks[:, idx]  # [N, m]
        # Exact discrete AUC up to max_rank: sum(max(0, max_rank - r + 1)) / (m * max_rank)
        contrib = np.clip(max_rank - r_sub + 1.0, 0.0, max_rank)
        scores[:, k] = contrib.sum(axis=1) / (len(idx) * max_rank)

    return GPResult(
        method="aucell",
        usage=scores,
        loadings=None,
        program_names=names,
        runtime_s=round(time.time() - t0, 2),
        meta={"auc_max_rank": max_rank},
    )


# ---------------------------------------------------------------------------
# 4. UCell (Mann-Whitney U rank signature score)
# ---------------------------------------------------------------------------
def run_ucell(adata: ad.AnnData, seeds_dict: dict[str, dict], max_rank: int | None = None) -> GPResult:
    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    names = validate_seeds(seeds_dict, var_names)
    g2i = {g: i for i, g in enumerate(var_names)}

    X = _dense_float(adata.X)
    N, G = X.shape
    r_max = int(min(1500, G)) if max_rank is None else int(min(max_rank, G))

    ranks = np.empty((N, G), dtype=np.float32)
    for i in range(N):
        ranks[i] = np.minimum(rankdata(-X[i], method="average"), r_max + 1.0)

    scores = np.zeros((N, len(names)), dtype=np.float32)
    for k, pname in enumerate(names):
        idx = np.array([g2i[g] for g in seeds_dict[pname]["genes"]], dtype=np.int64)
        m = len(idx)
        r_sum = ranks[:, idx].sum(axis=1)
        u_min = m * (m + 1) / 2.0
        u_max = m * r_max
        u_stat = r_sum - u_min
        scores[:, k] = np.clip(1.0 - u_stat / max(u_max, 1.0), 0.0, 1.0)

    return GPResult(
        method="ucell",
        usage=scores,
        loadings=None,
        program_names=names,
        runtime_s=round(time.time() - t0, 2),
        meta={"max_rank": r_max},
    )


# ---------------------------------------------------------------------------
# 5. Unsupervised NMF (sklearn NMF on log1p-normalized counts)
# ---------------------------------------------------------------------------
def run_nmf(adata: ad.AnnData, n_components: int, seed: int = 0) -> GPResult:
    from sklearn.decomposition import NMF

    t0 = time.time()
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    X = _dense_float(a.X)
    model = NMF(n_components=int(n_components), init="nndsvda", random_state=seed, max_iter=400)
    W = model.fit_transform(np.maximum(X, 0.0)).astype(np.float32)
    H = model.components_.astype(np.float32)
    return GPResult(
        method="nmf",
        usage=W,
        loadings=H,
        program_names=[f"NMF_{i}" for i in range(int(n_components))],
        runtime_s=round(time.time() - t0, 2),
        meta={"n_components": int(n_components)},
    )


# ---------------------------------------------------------------------------
# 6. NicheCompass (Birk et al. Nature Genetics 2025) — spatial GNN-VAE
# ---------------------------------------------------------------------------
def run_nichecompass(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    n_unseeded: int = 0,
    n_epochs: int = 100,
    k_neighbors: int = 6,
) -> GPResult:
    """Run NicheCompass with exact same prior GP mask + optional de novo GPs.

    Requires `nichecompass` package (installed in dedicated `nichecompass` env or current env).
    """
    import squidpy as sq
    from nichecompass.models import NicheCompass

    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    names = validate_seeds(seeds_dict, var_names)
    g2i = {g: i for i, g in enumerate(var_names)}

    a = adata.copy()
    if sparse.issparse(a.X):
        a.X = a.X.tocsr().astype(np.float32)
    else:
        a.X = sparse.csr_matrix(np.asarray(a.X, dtype=np.float32))
    a.layers["counts"] = a.X.copy()

    # Build spatial kNN graph (per slide if present)
    if "slide" in a.obs.columns and a.obs["slide"].nunique() > 1:
        a.obs["slide"] = a.obs["slide"].astype("category")
        sq.gr.spatial_neighbors(a, coord_type="generic", n_neighs=k_neighbors, library_key="slide")
    else:
        sq.gr.spatial_neighbors(a, coord_type="generic", n_neighs=k_neighbors)

    # Build binary GP prior mask [G, K_seeded] for target genes (self-program mask)
    K_seeded = len(names)
    mask = np.zeros((a.n_vars, K_seeded), dtype=np.float32)
    for k, pname in enumerate(names):
        for g in seeds_dict[pname]["genes"]:
            mask[g2i[g], k] = 1.0
    a.varm["nichecompass_gp_targets"] = mask
    a.varm["nichecompass_gp_sources"] = mask.copy()
    a.uns["nichecompass_gp_names"] = np.array(names)
    masked_idx = np.where(mask.sum(axis=1) > 0)[0]
    a.uns["nichecompass_genes_idx"] = masked_idx
    a.uns["nichecompass_target_genes_idx"] = masked_idx
    a.uns["nichecompass_source_genes_idx"] = masked_idx.copy()

    model = NicheCompass(
        a,
        counts_key="counts",
        adj_key="spatial_connectivities",
        gp_names_key="nichecompass_gp_names",
        gp_targets_mask_key="nichecompass_gp_targets",
        gp_sources_mask_key="nichecompass_gp_sources",
        n_addon_gp=int(n_unseeded),
        seed=0,
    )
    model.train(n_epochs=int(n_epochs), n_epochs_all_gps=int(n_epochs // 2), batch_size=256)
    mu, _ = model.get_latent_representation(
        adata=a, only_active_gps=False, return_mu_std=True
    )
    usage = np.asarray(mu, dtype=np.float32)

    # Extract learned RNA decoder weights [2 * G, K_total] (first G = target/1-hop, second G = source/self)
    # and orient each GP's sign using its own learned decoder weights (NB decoder uses softmax(z @ W.T),
    # which is invariant to simultaneously flipping the sign of z_k and W_k).
    gp_w = model.model.get_gp_weights(
        only_masked_features=False, gp_type="all"
    )[0].detach().cpu().numpy().astype(np.float32)
    W_target = gp_w[: a.n_vars, :]
    W_source = gp_w[a.n_vars :, :]
    W_sign = W_source + W_target
    loadings = W_source.T.copy()  # [K_total, G]

    n_total = min(usage.shape[1], W_sign.shape[1], K_seeded + int(n_unseeded))
    for k in range(n_total):
        if k < K_seeded:
            s = float(W_sign[mask[:, k] > 0, k].sum())
        else:
            top = np.argsort(-np.abs(W_sign[:, k]))[:20]
            s = float(W_sign[top, k].sum())
        if s < 0.0:
            usage[:, k] *= -1.0
            loadings[k, :] *= -1.0

    all_names = names + [f"NC_DeNovo_{i}" for i in range(int(n_unseeded))]
    return GPResult(
        method="nichecompass",
        usage=usage[:, : len(all_names)],
        loadings=loadings[: len(all_names)],
        program_names=all_names,
        runtime_s=round(time.time() - t0, 2),
        meta={"n_epochs": int(n_epochs), "n_addon_gp": int(n_unseeded)},
    )


# ---------------------------------------------------------------------------
# 7. Spectra (Kunes et al. Nature Biotech 2023) — knowledge-guided factor analysis
# ---------------------------------------------------------------------------
def run_spectra(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    n_unseeded: int = 0,
    num_epochs: int = 2000,
) -> GPResult:
    """Run Spectra with global prior gene sets + optional unseeded factors."""
    import Spectra as spc

    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    names = validate_seeds(seeds_dict, var_names)

    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    annotations = {pname: list(seeds_dict[pname]["genes"]) for pname in names}
    model = spc.est_spectra(
        adata=a,
        gene_set_dictionary=annotations,
        use_cell_types=False,
        use_highly_variable=False,
        L=len(names) + int(n_unseeded),
        num_epochs=int(num_epochs),
        verbose=False,
    )
    usage = np.asarray(a.obsm["SPECTRA_cell_scores"], dtype=np.float32)
    loadings = np.asarray(a.uns["SPECTRA_factors"], dtype=np.float32)
    all_names = names + [f"Spectra_DeNovo_{i}" for i in range(int(n_unseeded))]
    return GPResult(
        method="spectra",
        usage=usage[:, : len(all_names)],
        loadings=loadings[: len(all_names)],
        program_names=all_names,
        runtime_s=round(time.time() - t0, 2),
        meta={"num_epochs": int(num_epochs)},
    )
