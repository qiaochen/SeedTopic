#!/usr/bin/env python3
"""Universal K + B Background-Topic Benchmark across BOTH Spatial Gene Programs (5 datasets)
and Signaling Pathways (3 cohorts).

Tests all 3 principled/heuristic ways to determine B (number of background topics):
  1. `leiden_seeded`     : Coarse Leiden (res=0.3) on non-seed genes -> B in [1, 8] seeded with top-20 cluster markers.
  2. `svd_unseeded`      : Truncated SVD effective rank (Gavish-Donoho threshold on residual non-seed matrix) -> B in [1, 8] unseeded.
  3. `fixed_b3_unseeded` : Universal fixed B = 3 unseeded background topics.
  4. `fixed_1hk_2unseeded`: Universal fixed B = 3 (1 canonical housekeeping topic + 2 unseeded background topics).

For each trained K + B model, evaluates zero-tuning compositional readouts using total background mass
theta_bg = sum_{b=1..B} theta_{K+b}: simplex, alr, alr_half, zmix, clr (and per-slide k=6 smoothed `_sp6`).
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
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
for p in (REPO, REPO / "experiments" / "gene_programs", REPO / "experiments" / "pathways"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb
import eval_gp_universal as gpu
import eval_gp_alr_all5 as alr5
import run_gbm_gp as gbm_gp
import run_hcc_gp as hcc_gp
import run_perturbmap_gp as pmap_gp
import run_vhd_crc_gp as vhd_gp
import run_xenium_pf_gp as xpf_gp
import run_real_pathways as rpw

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("eval_kb_universal")


def determine_b_leiden_seeded(
    X_log: np.ndarray, var_names: list[str], seeds_dict: dict[str, dict], b_max: int = 8, n_markers: int = 20
) -> tuple[int, list[list[str]]]:
    """Direction 1: Coarse Leiden clustering on non-seed genes -> B in [1, b_max] marker-seeded BG topics."""
    import igraph as ig
    from sklearn.decomposition import TruncatedSVD
    from sklearn.neighbors import NearestNeighbors

    seed_set = {g for info in seeds_dict.values() for g in info["genes"]}
    ns_idx = [i for i, g in enumerate(var_names) if g not in seed_set]
    if len(ns_idx) < 20:
        return 1, [[]]
    N = X_log.shape[0]
    rng = np.random.default_rng(0)
    sub = rng.choice(N, size=min(N, 15000), replace=False) if N > 15000 else np.arange(N)
    X_sub_ns = X_log[sub][:, ns_idx].astype(np.float32)
    X_c = X_sub_ns - X_sub_ns.mean(axis=0, keepdims=True)
    n_pcs = min(20, X_c.shape[0] - 1, X_c.shape[1] - 1)
    Z = TruncatedSVD(n_components=n_pcs, random_state=0).fit_transform(X_c)
    nn = NearestNeighbors(n_neighbors=min(15, len(Z)), n_jobs=1).fit(Z).kneighbors_graph(Z, mode="connectivity")
    src, dst = nn.nonzero()
    g = ig.Graph(n=len(Z), edges=list(zip(src.tolist(), dst.tolist())), directed=False)
    g.simplify()
    part = g.community_leiden(objective_function="modularity", resolution=0.3)
    labels = np.asarray(part.membership, dtype=int)
    vc = pd.Series(labels).value_counts()
    top_clusters = list(vc.index[:b_max])
    B = max(1, len(top_clusters))

    global_mu = X_sub_ns.mean(axis=0)
    global_sd = np.maximum(X_sub_ns.std(axis=0), 1e-6)
    bg_gene_lists: list[list[str]] = []
    for cl in top_clusters:
        m = labels == cl
        z_diff = (X_sub_ns[m].mean(axis=0) - global_mu) / global_sd
        top_local = np.argsort(-z_diff)[: min(n_markers, len(ns_idx))]
        bg_gene_lists.append([var_names[ns_idx[j]] for j in top_local])
    return B, bg_gene_lists


def determine_b_svd(
    X_log: np.ndarray, var_names: list[str], seeds_dict: dict[str, dict], b_max: int = 8
) -> int:
    """Direction 2: Residual-space truncated SVD effective rank (Gavish-Donoho hard threshold)."""
    seed_set = {g for info in seeds_dict.values() for g in info["genes"]}
    g2i = {g: i for i, g in enumerate(var_names)}
    ns_idx = [i for i, g in enumerate(var_names) if g not in seed_set]
    if len(ns_idx) < 20:
        return 1
    N = X_log.shape[0]
    rng = np.random.default_rng(0)
    sub = rng.choice(N, size=min(N, 10000), replace=False) if N > 10000 else np.arange(N)

    # Project out K seeded program mean profiles
    S = np.column_stack([X_log[sub][:, [g2i[g] for g in info["genes"]]].mean(axis=1) for info in seeds_dict.values()])
    S = np.column_stack([np.ones(len(sub)), S])
    Y = X_log[sub][:, ns_idx].astype(np.float64)
    Y = (Y - Y.mean(axis=0, keepdims=True)) / np.maximum(Y.std(axis=0, keepdims=True), 1e-6)
    coef, *_ = np.linalg.lstsq(S, Y, rcond=None)
    R = Y - S @ coef

    # Singular values via covariance eigen-decomposition (fast when G_ns <= 3000)
    m_dim, n_dim = min(R.shape), max(R.shape)
    gram = (R.T @ R) if R.shape[1] <= R.shape[0] else (R @ R.T)
    eigvals = np.maximum(np.linalg.eigvalsh(gram), 0.0)[::-1]
    sv = np.sqrt(eigvals[:m_dim])
    beta = m_dim / max(n_dim, 1)
    omega = 0.56 * (beta**3) - 0.95 * (beta**2) + 1.82 * beta + 1.43
    med_sv = float(np.median(sv)) if len(sv) else 0.0
    n_sig = int(np.sum(sv > omega * med_sv))
    return int(np.clip(n_sig, 1, b_max))


def select_constitutive_nonseed_genes(
    X_dense: np.ndarray,
    X_log: np.ndarray,
    var_names: list[str],
    seeds_dict: dict[str, dict],
    n_bg: int = 50,
) -> list[str]:
    """Select up to `n_bg` constitutively expressed, program-orthogonal non-seed genes.

    Purely data-driven (zero hardcoded gene lists, species- and panel-agnostic):
    ranks expressed non-seed genes by stability mu / (sd + 0.1) penalized by
    max |corr(gene, seeded_program_mean)| so proliferation/tumor-coupled genes
    (e.g. ribosomal RPL/RPS) are not selected as the background denominator.
    """
    seed_genes = {g for info in seeds_dict.values() for g in info["genes"]}
    non_seed = [i for i, g in enumerate(var_names) if g not in seed_genes]
    if len(non_seed) < 3:
        return []
    g2i = {g: i for i, g in enumerate(var_names)}
    N = X_log.shape[0]
    rng = np.random.default_rng(0)
    sub = rng.choice(N, size=min(N, 15000), replace=False) if N > 15000 else np.arange(N)

    X_ns = X_log[sub][:, non_seed].astype(np.float64)
    det_rate = (X_dense[sub][:, non_seed] > 0).mean(axis=0)
    mu = X_ns.mean(axis=0)
    sd = X_ns.std(axis=0)

    # Compute max |corr| between each non-seed gene and the K seeded program mean profiles
    S = np.column_stack([
        X_log[sub][:, [g2i[g] for g in info["genes"]]].mean(axis=1)
        for info in seeds_dict.values()
    ]).astype(np.float64)
    S_c = S - S.mean(axis=0, keepdims=True)
    S_n = S_c / np.maximum(np.linalg.norm(S_c, axis=0, keepdims=True), 1e-8)
    X_c = X_ns - mu[None, :]
    X_n = X_c / np.maximum(np.linalg.norm(X_c, axis=0, keepdims=True), 1e-8)
    max_abs_corr = np.max(np.abs(X_n.T @ S_n), axis=1)

    mask = det_rate >= 0.10
    if mask.sum() < min(n_bg, len(non_seed)):
        mask = np.ones(len(non_seed), dtype=bool)
    score = np.where(mask, (mu / (sd + 0.1)) / (1.0 + 3.0 * max_abs_corr), -1e9)
    order = np.argsort(-score)[: min(n_bg, len(non_seed))]
    return [var_names[non_seed[i]] for i in order]


def sgcn_aggregate_within_slide(
    X: np.ndarray, adata: ad.AnnData, k: int = 6, alpha: float = 0.5
) -> np.ndarray:
    """1-hop Simplified Graph Convolution (STAMP-style) strictly within each slide.

    Returns (1 - alpha) * X + alpha * mean_{j in kNN(i)} X_j with zero cross-slide edges.
    """
    from scipy.spatial import cKDTree

    X = np.asarray(X, dtype=np.float32)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    slide_col = "slide" if "slide" in adata.obs.columns else ("sample" if "sample" in adata.obs.columns else None)
    slides = adata.obs[slide_col].astype(str).to_numpy() if slide_col else np.zeros(adata.n_obs, dtype=str)
    out = np.empty_like(X)
    for s in np.unique(slides):
        idx = np.where(slides == s)[0]
        if len(idx) <= 1:
            out[idx] = X[idx]
            continue
        k_eff = min(k, len(idx) - 1)
        tree = cKDTree(coords[idx])
        _, nn = tree.query(coords[idx], k=k_eff + 1)
        nbr = X[idx[nn[:, 1:]]].mean(axis=1)
        out[idx] = (1.0 - alpha) * X[idx] + alpha * nbr
    return out


def _extract_logtheta_loc(
    exp_data, K_model: int, ckpt_path: Path, run_device: str, batch_size: int
) -> np.ndarray:
    """Extract unconstrained Logistic-Normal posterior mean logtheta_loc from saved model.ckpt."""
    import torch
    from torch.utils.data import DataLoader
    from seededntm.model import SeededNTM
    from experiments.benchmark_fair import run_rep_prior_ablation as rpa

    n_batches = 1 if exp_data.batch_labels is None else int(np.unique(exp_data.batch_labels).shape[0])
    model = SeededNTM(
        input_dim=exp_data.input_rep.shape[1],
        out_dim_rna=exp_data.out_counts.shape[1] if exp_data.out_counts is not None else 0,
        out_dim_normal=exp_data.out_normal.shape[1] if exp_data.out_normal is not None else 0,
        init_bg_count=exp_data.init_bg_rna,
        init_bg_normal=exp_data.init_bg_gau,
        condition_mask=exp_data.condition_mask,
        n_topics=K_model,
        enc_hid_dim=rpa.CANONICAL_PARAMS["enc_hid_dim"],
        clamp_logvar_max=None,
        scale_normal_feat=-1,
        wt_fusion_top_seed=rpa.CANONICAL_PARAMS["wt_fusion_top_seed"],
        is_group_mode=rpa.CANONICAL_PARAMS["is_group_mode"],
        pos_scale=rpa.CANONICAL_PARAMS["pos_scale"],
        device=run_device,
        n_batches=n_batches,
        use_nb_obs=rpa.CANONICAL_PARAMS["use_nb_obs"],
    )
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(run_device)
    model.eval()
    ds = rpa.MyDataset(
        input=exp_data.input_rep,
        out_counts=exp_data.out_counts,
        out_normal=exp_data.out_normal,
        batch_labels=exp_data.batch_labels,
        topic_prior=exp_data.topic_prior,
    )
    loader = DataLoader(dataset=ds, batch_size=batch_size, shuffle=False)
    chunks = []
    with torch.no_grad():
        for batch in loader:
            kw = {k: v.to(run_device) for k, v in batch.items() if k in {"input", "batch_labels"}}
            chunks.append(model.encode(**kw).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def resolve_bg_logit(
    bg_logit: float | str,
    z_s: np.ndarray,
    n_unseeded: int,
    temperature: float,
) -> float:
    """Resolve background prior logit offset for unseeded background topics.

    Supports:
      - float or numeric string (e.g. 0.0, 2.0): literal logit offset.
      - "auto" / "q75": T * log(Q_0.75(sum_k exp(z_{i,k} / T)) / B_unseeded),
        matching total unseeded background prior mass to the 75th-percentile
        seeded-topic mass (n_hvg-invariant, adapts to co-activation).
      - "analytic": T * log(K / B_unseeded) + 1 / (2 * T), closed-form
        Gaussian expectation E[sum_k exp(Z_k / T)] = K * exp(1 / (2 * T^2)).
    """
    if isinstance(bg_logit, (int, float)):
        return float(bg_logit)
    s = str(bg_logit).strip().lower()
    if s in ("auto", "q75"):
        B_eff = max(int(n_unseeded), 1)
        m_i = np.exp(z_s / float(temperature)).sum(axis=1)
        return float(temperature) * float(np.log(np.quantile(m_i, 0.75) / B_eff))
    if s == "analytic":
        B_eff = max(int(n_unseeded), 1)
        K = int(z_s.shape[1])
        return float(temperature) * float(np.log(K / B_eff)) + 1.0 / (2.0 * float(temperature))
    return float(s)


def fit_kb_and_readouts(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    mode: str,
    device: str = "cuda:0",
    n_epochs: int = gpb.CANONICAL_ST["n_epochs"],
    W_prior: np.ndarray | None = None,
    sgcn: bool = False,
    bg_logit: float | str = 0.0,
) -> tuple[int, list[gpb.GPResult], np.ndarray]:
    """Train ONE canonical SeedTopic (K + B) model under `mode` and return all readout variants."""
    import torch
    from seededntm.experiment import preprocess_ST
    from experiments.run_seedtopic import compute_representation
    from experiments.benchmark_fair import run_rep_prior_ablation as rpa

    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    seeded_names = gpb.validate_seeds(seeds_dict, var_names)
    K_seeded = len(seeded_names)

    a = adata.copy()
    if sparse.issparse(a.X):
        X_dense = np.asarray(a.X.todense(), dtype=np.float32)
        a.X = a.X.tocsr().astype(np.float32)
    else:
        X_dense = np.asarray(a.X, dtype=np.float32)
        a.X = X_dense.copy()
    a.obsm["rna_count"] = X_dense

    lib_p = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense / lib_p * 1e4)
    g2i = {g: i for i, g in enumerate(var_names)}

    if mode == "k_only":
        B = 0
        bg_lists = []
    elif mode == "leiden_seeded":
        B, bg_lists = determine_b_leiden_seeded(X_log, var_names, seeds_dict, b_max=8, n_markers=20)
    elif mode == "svd_unseeded":
        B = determine_b_svd(X_log, var_names, seeds_dict, b_max=8)
        bg_lists = [[] for _ in range(B)]
    elif mode == "fixed_b3_unseeded":
        B = 3
        bg_lists = [[], [], []]
    elif mode == "fixed_1hk_2unseeded":
        B = 3
        hk_genes = gpu.select_housekeeping_genes(X_dense, var_names, seeds_dict, n_hk=50)
        bg_lists = [hk_genes, [], []]
    elif mode == "auto_const_2unseeded":
        B = 3
        const_genes = select_constitutive_nonseed_genes(X_dense, X_log, var_names, seeds_dict, n_bg=50)
        bg_lists = [const_genes, [], []]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    K_model = K_seeded + B
    seeds_full: dict[str, dict] = {}
    for idx, pname in enumerate(seeded_names):
        genes = list(seeds_dict[pname]["genes"])
        seeds_full[pname] = {"features": genes, "genes": genes, "topic_index": idx}

    # Build seeded representation using topics that have genes, then attach empty unseeded BG topics
    seeded_only_dict = dict(seeds_full)
    for b_idx, b_genes in enumerate(bg_lists):
        if len(b_genes) >= 3:
            seeded_only_dict[f"Background_{b_idx}"] = {
                "features": b_genes, "genes": b_genes, "topic_index": K_seeded + b_idx
            }
    n_rep_topics = K_model if any(len(bg) >= 3 for bg in bg_lists) else K_seeded
    rep = compute_representation(
        a.X, np.array(var_names), seeded_only_dict, gpb.CANONICAL_ST["representation"], n_rep_topics
    )
    k_nn = int(gpb.CANONICAL_ST["k_neighbors"])
    if sgcn:
        rep = sgcn_aggregate_within_slide(rep, adata, k=k_nn, alpha=0.5)
        X_log_prior = sgcn_aggregate_within_slide(X_log, adata, k=k_nn, alpha=0.5)
    else:
        X_log_prior = X_log
    a.obsm["seedtopic_input_rep"] = rep

    # Complete seeds_full with all B background topics
    z_blocks = []
    if W_prior is not None:
        raw_s = X_log_prior.astype(np.float64) @ np.asarray(W_prior, dtype=np.float64)
    else:
        raw_s = np.zeros((a.n_obs, K_seeded), dtype=np.float64)
        for idx, pname in enumerate(seeded_names):
            raw_s[:, idx] = X_log_prior[:, [g2i[g] for g in seeds_full[pname]["genes"]]].mean(axis=1)
    z_s = (raw_s - raw_s.mean(axis=0, keepdims=True)) / np.maximum(raw_s.std(axis=0, keepdims=True), 1e-8)
    z_blocks.append(z_s)

    n_unseeded_bg = sum(1 for bg in bg_lists if len(bg) < 3)
    resolved_bg_logit = resolve_bg_logit(
        bg_logit, z_s, n_unseeded=n_unseeded_bg, temperature=float(gpb.CANONICAL_ST["temperature"])
    )
    if n_unseeded_bg > 0:
        logger.info("  resolved bg_logit=%s -> %.4f (K=%d, B_unseeded=%d)", bg_logit, resolved_bg_logit, K_seeded, n_unseeded_bg)

    for b_idx, b_genes in enumerate(bg_lists):
        seeds_full[f"Background_{b_idx}"] = {
            "features": list(b_genes), "genes": list(b_genes), "topic_index": K_seeded + b_idx
        }
        if len(b_genes) >= 3:
            b_raw = X_log_prior[:, [g2i[g] for g in b_genes]].mean(axis=1, keepdims=True)
            z_b = (b_raw - b_raw.mean(axis=0, keepdims=True)) / np.maximum(b_raw.std(axis=0, keepdims=True), 1e-8)
        else:
            z_b = np.full((a.n_obs, 1), resolved_bg_logit, dtype=np.float64)
        z_blocks.append(z_b)

    topic_prior = scipy_softmax(np.hstack(z_blocks) / gpb.CANONICAL_ST["temperature"], axis=1)
    per_spot_ent = scipy_entropy(topic_prior, axis=1)
    confidence = np.clip(1.0 - per_spot_ent / np.log(K_model), 0.0, 1.0)
    alpha_np = (
        gpb.CANONICAL_ST["base_alpha"]
        * (gpb.CANONICAL_ST["floor"] + (1.0 - gpb.CANONICAL_ST["floor"]) * confidence)
    ).astype(np.float32)

    early_stop = a.n_obs >= gpb.CANONICAL_ST["early_stop_min_cells"]
    run_device = "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    tmp = Path(tempfile.mkdtemp(prefix=f"st_kb_{mode}_"))
    try:
        seeds_json = tmp / "seeds.json"
        seeds_json.write_text(json.dumps(seeds_full))
        exp_data = preprocess_ST(
            adata=a, n_topics=K_model, input_rep=rep, out_counts=X_dense, out_normal=None,
            condition_feat_path=str(seeds_json), topic_prior=topic_prior.astype(np.float32),
        )
        df_topic = rpa.run_perspot_dirichlet(
            exp_data, K_model, str(tmp), alpha_np, run_device,
            early_stop=early_stop, n_epochs=int(n_epochs),
            batch_size=gpb.CANONICAL_ST["batch_size"], seed=gpb.CANONICAL_ST["seed"],
        )
        theta_raw = df_topic.to_numpy(dtype=np.float32)
        logtheta_loc = _extract_logtheta_loc(
            exp_data, K_model, tmp / "model.ckpt", run_device, gpb.CANONICAL_ST["batch_size"]
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rt = round(time.time() - t0, 2)
    eps = 1e-6
    u_simplex = theta_raw[:, :K_seeded].astype(np.float32)
    u_logtheta = logtheta_loc[:, :K_seeded].astype(np.float32)
    log_all = np.log(np.clip(theta_raw, eps, None))
    log_k = log_all[:, :K_seeded]
    u_clr = (log_k - log_all.mean(axis=1, keepdims=True)).astype(np.float32)

    if B == 0:
        raw_variants = [
            (f"{mode}_simplex", u_simplex),
            (f"{mode}_logtheta", u_logtheta),
            (f"{mode}_clr", u_clr),
            (f"{mode}_simplex_sp6", gpu.spatial_smooth_within_slide(u_simplex, adata, k=k_nn)),
            (f"{mode}_logtheta_sp6", gpu.spatial_smooth_within_slide(u_logtheta, adata, k=k_nn)),
            (f"{mode}_clr_sp6", gpu.spatial_smooth_within_slide(u_clr, adata, k=k_nn)),
        ]
    else:
        theta_bg_sum = theta_raw[:, K_seeded:].sum(axis=1, keepdims=True)
        log_bg = np.log(np.clip(theta_bg_sum, eps, None))
        mean_bg = float(np.mean(theta_bg_sum))
        med_bg = float(np.median(theta_bg_sum))
        q25_bg = float(np.quantile(theta_bg_sum, 0.25))
        u_alr = (log_k - log_bg).astype(np.float32)
        u_alr_half = (log_k - 0.5 * log_bg).astype(np.float32)
        u_alr_eb = (log_k - np.log(np.clip(theta_bg_sum + mean_bg, eps, None))).astype(np.float32)
        u_alr_med = (log_k - np.log(np.clip(theta_bg_sum + med_bg, eps, None))).astype(np.float32)
        u_alr_q25 = (log_k - np.log(np.clip(theta_bg_sum + q25_bg, eps, None))).astype(np.float32)
        u_alr_soft25 = (log_k - np.log(np.clip(theta_bg_sum + 0.25 * mean_bg, eps, None))).astype(np.float32)
        u_logit = (log_k - np.log(np.clip(1.0 - u_simplex, eps, None))).astype(np.float32)
        z_logk = (log_k - log_k.mean(axis=0, keepdims=True)) / np.maximum(log_k.std(axis=0, keepdims=True), 1e-8)
        z_alr = (u_alr - u_alr.mean(axis=0, keepdims=True)) / np.maximum(u_alr.std(axis=0, keepdims=True), 1e-8)
        u_zmix = (0.5 * z_logk + 0.5 * z_alr).astype(np.float32)
        raw_variants = [
            (f"{mode}_simplex", u_simplex),
            (f"{mode}_logtheta", u_logtheta),
            (f"{mode}_alr", u_alr),
            (f"{mode}_alr_half", u_alr_half),
            (f"{mode}_alr_eb", u_alr_eb),
            (f"{mode}_alr_med", u_alr_med),
            (f"{mode}_alr_q25", u_alr_q25),
            (f"{mode}_alr_soft25", u_alr_soft25),
            (f"{mode}_logit", u_logit),
            (f"{mode}_zmix", u_zmix),
            (f"{mode}_clr", u_clr),
            (f"{mode}_simplex_sp6", gpu.spatial_smooth_within_slide(u_simplex, adata, k=k_nn)),
            (f"{mode}_logtheta_sp6", gpu.spatial_smooth_within_slide(u_logtheta, adata, k=k_nn)),
            (f"{mode}_alr_sp6", gpu.spatial_smooth_within_slide(u_alr, adata, k=k_nn)),
            (f"{mode}_alr_half_sp6", gpu.spatial_smooth_within_slide(u_alr_half, adata, k=k_nn)),
            (f"{mode}_alr_eb_sp6", gpu.spatial_smooth_within_slide(u_alr_eb, adata, k=k_nn)),
            (f"{mode}_alr_med_sp6", gpu.spatial_smooth_within_slide(u_alr_med, adata, k=k_nn)),
            (f"{mode}_alr_q25_sp6", gpu.spatial_smooth_within_slide(u_alr_q25, adata, k=k_nn)),
            (f"{mode}_alr_soft25_sp6", gpu.spatial_smooth_within_slide(u_alr_soft25, adata, k=k_nn)),
            (f"{mode}_logit_sp6", gpu.spatial_smooth_within_slide(u_logit, adata, k=k_nn)),
            (f"{mode}_zmix_sp6", gpu.spatial_smooth_within_slide(u_zmix, adata, k=k_nn)),
            (f"{mode}_clr_sp6", gpu.spatial_smooth_within_slide(u_clr, adata, k=k_nn)),
        ]
    results = [
        gpb.GPResult(method=name, usage=U, loadings=None, program_names=seeded_names, runtime_s=rt, meta={"mode": mode, "B": B})
        for name, U in raw_variants
    ]
    return B, results, theta_raw


def _load_gp_bundle(ds: str):
    if ds == "perturbmap":
        adata, hm = pmap_gp.load_perturbmap_adata(n_hvg=2000)
        return adata, hm, pmap_gp.build_seeds, pmap_gp.evaluate_perturbmap
    if ds == "gbm":
        adata, hm = gbm_gp.load_gbm_adata(n_hvg=2000)
        return adata, hm, gbm_gp.build_seeds, gbm_gp.evaluate_gbm
    if ds == "hcc_pd1":
        adata, hm = hcc_gp.load_hcc_adata(n_hvg=2000)
        return adata, hm, hcc_gp.build_seeds, hcc_gp.evaluate_hcc
    if ds == "vhd_crc":
        adata, hm = vhd_gp.load_vhd_crc_adata(bins_per_sample=10_000, n_hvg=2000)
        return adata, hm, vhd_gp.build_seeds, vhd_gp.evaluate_vhd_crc
    if ds == "xenium_pf":
        adata, hm = xpf_gp.load_xenium_pf_adata(cells_per_sample=1500)
        return adata, hm, xpf_gp.build_seeds, xpf_gp.evaluate_xenium_pf
    raise ValueError(ds)


def write_kb_summary(out_dir: Path, track: str) -> Path:
    if track == "gp":
        specs = [
            ("perturbmap", "Perturb-map (KO)", "mean_ko_auroc"),
            ("gbm", "Human GBM (Core)", "mean_core_vs_inf_auroc"),
            ("hcc_pd1", "HCC anti-PD-1 (Slide)", "mean_r_vs_nr_slide_auroc"),
            ("vhd_crc", "Visium HD CRC (All)", "mean_all_crc_vs_nat_auroc"),
            ("xenium_pf", "Xenium PF (Slide)", "mean_pf_slide_auroc"),
        ]
    else:
        specs = [
            ("perturbmap", "Perturb-map (KO)", "mean_ko_auroc"),
            ("perturbmap", "Perturb-map (TN)", "mean_tn_auroc"),
            ("hcc_pd1", "HCC (Slide)", "mean_r_vs_nr_slide_auroc"),
            ("gbm", "GBM (Core)", "mean_core_vs_inf_auroc"),
            ("gbm", "GBM (IDH)", "mean_gbm_vs_idhm_slide_auroc"),
        ]
    lines = [f"# K + B Universal Background-Topic Benchmark ({track.upper()})\n"]
    for task in ("full", "drop50"):
        lines.append(f"## Task: `{task}`\n")
        by_ds = {}
        b_info = {}
        for ds, _, _ in specs:
            p = out_dir / f"{ds}_{task}.json"
            if p.exists():
                d = json.loads(p.read_text())
                by_ds[ds] = {r["method"]: r for r in d["rows"]}
                b_info[ds] = d.get("B_by_mode", {})
        if b_info:
            lines.append(f"*Selected B per dataset:* `{b_info}`\n")
        all_methods = sorted({m for rows in by_ds.values() for m in rows})
        ranks = {m: [] for m in all_methods}
        for ds, _, key in specs:
            if ds not in by_ds:
                continue
            vals = [(m, by_ds[ds][m].get(key, np.nan)) for m in all_methods if m in by_ds[ds]]
            vals = [(m, v) for m, v in vals if v is not None and not np.isnan(v)]
            vals.sort(key=lambda x: -x[1])
            for r_idx, (m, _) in enumerate(vals, 1):
                ranks[m].append(r_idx)
        mean_rank = {m: (float(np.mean(ranks[m])) if ranks[m] else 999.0) for m in all_methods}
        lines.append("| Variant | " + " | ".join(lbl for _, lbl, _ in specs) + " | Mean Rank |")
        lines.append("|---|" + "|".join(["---"] * (len(specs) + 1)) + "|")
        for m in sorted(all_methods, key=lambda x: mean_rank[x]):
            cells = []
            for ds, _, key in specs:
                v = by_ds.get(ds, {}).get(m, {}).get(key, np.nan)
                cells.append(f"{v:.3f}" if (v is not None and not np.isnan(v)) else "-")
            lines.append(f"| `{m}` | " + " | ".join(cells) + f" | {mean_rank[m]:.2f} |")
        lines.append("")
    md_path = out_dir / f"KB_UNIVERSAL_{track.upper()}.md"
    md_path.write_text("\n".join(lines))
    return md_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["gp", "pathways"], required=True)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--tasks", nargs="+", default=["full", "drop50"])
    ap.add_argument("--modes", nargs="+", default=["leiden_seeded", "svd_unseeded", "fixed_b3_unseeded", "fixed_1hk_2unseeded"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-epochs", type=int, default=gpb.CANONICAL_ST["n_epochs"])
    ap.add_argument("--save-theta", action="store_true")
    ap.add_argument("--signed-prior", action="store_true", help="Use signed footprint matrix W_obs for pathway topic prior")
    ap.add_argument("--sgcn", action="store_true", help="STAMP-style 1-hop per-slide k=6 SGCN aggregation on encoder input and prior")
    ap.add_argument(
        "--bg-logit", type=str, default="0.0",
        help="Prior logit offset for unseeded background topics (float e.g. '0.0', '2.0', or 'auto'/'analytic')",
    )
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    if a.save_theta:
        (a.out / "thetas").mkdir(parents=True, exist_ok=True)
    datasets = a.datasets or (
        ["perturbmap", "hcc_pd1", "gbm", "vhd_crc", "xenium_pf"] if a.track == "gp" else ["perturbmap", "hcc_pd1", "gbm"]
    )
    for ds in datasets:
        if a.track == "gp":
            adata, hm, build_fn, eval_fn = _load_gp_bundle(ds)
        else:
            adata, seeds_full, W_full, names = rpw.load_real_pathway_adata(ds, n_hvg=2000)

        for task in a.tasks:
            out_json = a.out / f"{ds}_{task}.json"
            if out_json.exists():
                logger.info("Skipping already completed %s", out_json)
                continue
            if a.track == "gp":
                seeds_obs, heldout = build_fn(hm, task=task, seed=0)
                W_obs = None
            else:
                seeds_obs, W_obs, heldout = rpw.apply_task_split(adata, seeds_full, W_full, names, task, seed=0)

            rows = []
            b_by_mode = {}
            for mode in a.modes:
                logger.info("[%s] ds=%s task=%s mode=%s signed_prior=%s sgcn=%s bg_logit=%s", a.track, ds, task, mode, a.signed_prior, a.sgcn, a.bg_logit)
                B, results, theta_raw = fit_kb_and_readouts(
                    adata, seeds_obs, mode=mode, device=a.device, n_epochs=a.n_epochs,
                    W_prior=(W_obs if (a.signed_prior and W_obs is not None) else None),
                    sgcn=a.sgcn,
                    bg_logit=a.bg_logit,
                )
                if a.save_theta:
                    np.save(a.out / "thetas" / f"theta_{mode}_{ds}_{task}.npy", theta_raw)
                b_by_mode[mode] = B
                logger.info("  -> selected B=%d", B)
                for res in results:
                    if a.track == "gp":
                        row = eval_fn(res, adata, seeds_obs, heldout, task=task)
                    else:
                        row = rpw.evaluate_real_pathways(ds, res, adata, seeds_obs, heldout, names, task)
                    row["B"] = B
                    rows.append(row)

            tmp = out_json.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"track": a.track, "dataset": ds, "task": task, "B_by_mode": b_by_mode, "rows": rows}, indent=2))
            tmp.replace(out_json)
            md = write_kb_summary(a.out, a.track)
            logger.info("Saved %s and %s", out_json, md)


if __name__ == "__main__":
    main()
