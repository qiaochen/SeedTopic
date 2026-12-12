#!/usr/bin/env python3
"""Unified Signaling Pathway Activity Method Runners (9 methods).

All methods receive the EXACT SAME raw-count AnnData (`adata.X` = raw counts,
`adata.obsm["spatial"]` = coordinates), the EXACT SAME positive pathway seed dictionary
(`{pathway: {"topic_index": int, "genes": list[str]}}`), and (for signed footprint methods
PROGENy ULM/MLM) the exact signed PROGENy weight matrix `W [G, P]`.

Methods (9):
  1. seedtopic_simplex — Canonical SeedTopic (CANONICAL_ST, log1p z-score prior + Background, simplex readout)
  2. seedtopic_alr     — Exact same trained SeedTopic model, Background-referenced ALR readout
  3. progeny_ulm       — PROGENy / decoupleR Univariate Linear Model (OLS t-stat on signed weights)
  4. progeny_mlm       — PROGENy / decoupleR Multivariate Linear Model (joint OLS t-stat on signed weights)
  5. ssgsea            — Single-sample GSEA (Barbie et al. Nature 2009; rank-weighted KS score)
  6. score_genes       — Scanpy / Seurat AddModuleScore
  7. aucell            — Rank-based AUCell recovery curve (top 5% genes)
  8. ucell             — Mann-Whitney U rank signature score
  9. nichecompass      — Spatially aware GNN-VAE with prior pathway mask
 10. spectra           — Knowledge-guided factor analysis
"""
from __future__ import annotations

import json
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
from scipy.stats import entropy as scipy_entropy, rankdata

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GP_DIR = REPO / "experiments" / "gene_programs"
for p in (REPO, GP_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb

PROGENY_HUMAN_CSV = HERE / "data" / "progeny_human.csv"
PROGENY_14 = [
    "Androgen", "EGFR", "Estrogen", "Hypoxia", "JAK-STAT", "MAPK", "NFkB",
    "PI3K", "TGFb", "TNFa", "Trail", "VEGF", "WNT", "p53",
]


def load_progeny_footprints(
    var_names: list[str],
    species: str = "human",
    top_n_signed: int = 100,
    top_n_pos: int = 50,
) -> tuple[dict[str, dict], np.ndarray, list[str]]:
    """Build (pos_seeds_dict, signed_W [G, P], pathway_names) from cached PROGENy footprints."""
    df = pd.read_csv(PROGENY_HUMAN_CSV)
    if species == "mouse":
        # Standard human->mouse symbol case mapping (e.g. STAT1 -> Stat1) matched against var_names
        upper_to_var = {g.upper(): g for g in var_names}
        df = df[df["target"].str.upper().isin(upper_to_var)].copy()
        df["gene"] = df["target"].str.upper().map(upper_to_var)
    else:
        vset = set(var_names)
        df = df[df["target"].isin(vset)].copy()
        df["gene"] = df["target"]

    df = df.sort_values(["source", "p_value"]).drop_duplicates(subset=["source", "gene"])
    g2i = {g: i for i, g in enumerate(var_names)}
    G = len(var_names)

    valid_pws = []
    pos_genes_map: dict[str, list[str]] = {}
    signed_rows: dict[str, pd.DataFrame] = {}
    for pw in PROGENY_14:
        sub = df[df["source"] == pw]
        sub_top = sub.head(top_n_signed)
        pos = sub_top[sub_top["weight"] > 0].sort_values("weight", ascending=False).head(top_n_pos)
        if len(pos) < 6:
            # Fallback to all positive targets in PROGENy for this pathway
            pos = sub[sub["weight"] > 0].sort_values("p_value").head(top_n_pos)
        if len(pos) >= 6:
            valid_pws.append(pw)
            pos_genes_map[pw] = list(pos["gene"])
            signed_rows[pw] = sub_top

    P = len(valid_pws)
    W = np.zeros((G, P), dtype=np.float64)
    seeds_dict: dict[str, dict] = {}
    for k, pw in enumerate(valid_pws):
        seeds_dict[pw] = {"topic_index": k, "genes": sorted(pos_genes_map[pw])}
        for _, r in signed_rows[pw].iterrows():
            W[g2i[r["gene"]], k] = float(r["weight"])
    return seeds_dict, W, valid_pws


def _log1p_norm(adata: ad.AnnData) -> np.ndarray:
    X = gpb._dense_float(adata.X)
    lib = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(X / lib * 1e4)


def _beta_corr(X_log: np.ndarray, usage: np.ndarray) -> np.ndarray:
    X_c = X_log - X_log.mean(axis=0, keepdims=True)
    X_sd = np.maximum(np.sqrt((X_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    T_c = usage - usage.mean(axis=0, keepdims=True)
    T_sd = np.maximum(np.sqrt((T_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    return ((T_c / T_sd).T @ (X_c / X_sd) / max(X_log.shape[0], 1)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1 & 2. Canonical SeedTopic (single train -> Simplex + ALR readouts)
# ---------------------------------------------------------------------------
def run_seedtopic_both(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    device: str = "cuda:0",
    n_epochs: int = gpb.CANONICAL_ST["n_epochs"],
) -> tuple[gpb.GPResult, gpb.GPResult]:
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

    seeds_full = {
        pname: {"features": list(seeds_dict[pname]["genes"]), "genes": list(seeds_dict[pname]["genes"]), "topic_index": idx}
        for idx, pname in enumerate(seeded_names)
    }

    rep = compute_representation(
        a.X, np.array(var_names), seeds_full, gpb.CANONICAL_ST["representation"], K_seeded
    )
    a.obsm["seedtopic_input_rep"] = rep

    lib_p = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense / lib_p * 1e4)
    g2i = {g: i for i, g in enumerate(var_names)}
    raw_s = np.zeros((a.n_obs, K_seeded), dtype=np.float64)
    for idx, pname in enumerate(seeded_names):
        fidx = [g2i[g] for g in seeds_full[pname]["genes"]]
        raw_s[:, idx] = X_log[:, fidx].mean(axis=1)
    z_s = (raw_s - raw_s.mean(axis=0, keepdims=True)) / np.maximum(raw_s.std(axis=0, keepdims=True), 1e-8)
    z_all = np.hstack([z_s, np.zeros((a.n_obs, 1), dtype=np.float64)])
    topic_prior = scipy_softmax(z_all / gpb.CANONICAL_ST["temperature"], axis=1)
    seeds_full["Background"] = {"features": [], "genes": [], "topic_index": K_seeded}

    per_spot_ent = scipy_entropy(topic_prior, axis=1)
    confidence = np.clip(1.0 - per_spot_ent / np.log(K_model), 0.0, 1.0)
    alpha_np = (
        gpb.CANONICAL_ST["base_alpha"]
        * (gpb.CANONICAL_ST["floor"] + (1.0 - gpb.CANONICAL_ST["floor"]) * confidence)
    ).astype(np.float32)

    early_stop = a.n_obs >= gpb.CANONICAL_ST["early_stop_min_cells"]
    run_device = "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    tmp = Path(tempfile.mkdtemp(prefix="st_pw_"))
    try:
        seeds_json = tmp / "seeds.json"
        seeds_json.write_text(json.dumps(seeds_full))
        exp_data = preprocess_ST(
            adata=a, n_topics=K_model, input_rep=rep, out_counts=X_dense,
            out_normal=None, condition_feat_path=str(seeds_json),
            topic_prior=topic_prior.astype(np.float32),
        )
        df_topic = rpa.run_perspot_dirichlet(
            exp_data, K_model, str(tmp), alpha_np, run_device,
            early_stop=early_stop, n_epochs=int(n_epochs),
            batch_size=gpb.CANONICAL_ST["batch_size"], seed=gpb.CANONICAL_ST["seed"],
        )
        theta_raw = df_topic.to_numpy(dtype=np.float32)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rt = round(time.time() - t0, 2)
    theta_s = theta_raw[:, :K_seeded].astype(np.float32)
    eps = 1e-6
    theta_a = (
        np.log(np.clip(theta_raw[:, :K_seeded], eps, None))
        - np.log(np.clip(theta_raw[:, K_seeded : K_seeded + 1], eps, None))
    ).astype(np.float32)

    res_s = gpb.GPResult("seedtopic_simplex", theta_s, _beta_corr(X_log, theta_s), seeded_names, rt, {"readout": "simplex", "n_topics": K_model})
    res_a = gpb.GPResult("seedtopic_alr", theta_a, _beta_corr(X_log, theta_a), seeded_names, rt, {"readout": "alr", "n_topics": K_model})
    return res_s, res_a


def run_seedtopic_k(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    device: str = "cuda:0",
    n_epochs: int = gpb.CANONICAL_ST["n_epochs"],
) -> gpb.GPResult:
    """Canonical SeedTopic with K topics (0 background topics) and scale-invariant log1p z-scored prior."""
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

    seeds_full = {
        pname: {"features": list(seeds_dict[pname]["genes"]), "genes": list(seeds_dict[pname]["genes"]), "topic_index": idx}
        for idx, pname in enumerate(seeded_names)
    }

    rep = compute_representation(
        a.X, np.array(var_names), seeds_full, gpb.CANONICAL_ST["representation"], K_seeded
    )
    a.obsm["seedtopic_input_rep"] = rep

    lib_p = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense / lib_p * 1e4)
    g2i = {g: i for i, g in enumerate(var_names)}
    raw_s = np.zeros((a.n_obs, K_seeded), dtype=np.float64)
    for idx, pname in enumerate(seeded_names):
        fidx = [g2i[g] for g in seeds_full[pname]["genes"]]
        raw_s[:, idx] = X_log[:, fidx].mean(axis=1)
    z_s = (raw_s - raw_s.mean(axis=0, keepdims=True)) / np.maximum(raw_s.std(axis=0, keepdims=True), 1e-8)
    topic_prior = scipy_softmax(z_s / gpb.CANONICAL_ST["temperature"], axis=1)

    per_spot_ent = scipy_entropy(topic_prior, axis=1)
    confidence = np.clip(1.0 - per_spot_ent / np.log(K_seeded), 0.0, 1.0)
    alpha_np = (
        gpb.CANONICAL_ST["base_alpha"]
        * (gpb.CANONICAL_ST["floor"] + (1.0 - gpb.CANONICAL_ST["floor"]) * confidence)
    ).astype(np.float32)

    early_stop = a.n_obs >= gpb.CANONICAL_ST["early_stop_min_cells"]
    run_device = "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    tmp = Path(tempfile.mkdtemp(prefix="st_pwk_"))
    try:
        seeds_json = tmp / "seeds.json"
        seeds_json.write_text(json.dumps(seeds_full))
        exp_data = preprocess_ST(
            adata=a, n_topics=K_seeded, input_rep=rep, out_counts=X_dense,
            out_normal=None, condition_feat_path=str(seeds_json),
            topic_prior=topic_prior.astype(np.float32),
        )
        df_topic = rpa.run_perspot_dirichlet(
            exp_data, K_seeded, str(tmp), alpha_np, run_device,
            early_stop=early_stop, n_epochs=int(n_epochs),
            batch_size=gpb.CANONICAL_ST["batch_size"], seed=gpb.CANONICAL_ST["seed"],
        )
        theta = df_topic.to_numpy(dtype=np.float32)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rt = round(time.time() - t0, 2)
    return gpb.GPResult("seedtopic_k", theta, _beta_corr(X_log, theta), seeded_names, rt, {"readout": "simplex_k", "n_topics": K_seeded})


def run_seedtopic_universal_candidates(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    device: str = "cuda:0",
    n_epochs: int = gpb.CANONICAL_ST["n_epochs"],
) -> list[gpb.GPResult]:
    """Evaluate single-setting universal SeedTopic candidates for signaling pathways:
    1) Unseeded BG + CLR (`seedtopic_clr`, `seedtopic_clr_sp6`)
    2) Housekeeping-Anchored BG (top 50 stable non-seed genes, label-free) + ALR/CLR
       (`seedtopic_hk_alr`, `seedtopic_hk_clr`, `seedtopic_hk_alr_sp6`, `seedtopic_hk_clr_sp6`).
    """
    import torch
    from scipy.spatial import cKDTree
    from seededntm.experiment import preprocess_ST
    from experiments.run_seedtopic import compute_representation
    from experiments.benchmark_fair import run_rep_prior_ablation as rpa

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

    lib_p = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense / lib_p * 1e4)
    g2i = {g: i for i, g in enumerate(var_names)}

    # Canonical housekeeping/ribosomal non-seed genes (fallback to stable non-seed if <10)
    canon_hk = {
        "ACTB", "GAPDH", "B2M", "EEF1A1", "TUBA1B", "TUBB", "H3F3B", "UBC",
        "PPIA", "OAZ1", "FTL", "FTH1", "HSP90AB1", "RACK1", "TMSB4X", "TMSB10",
        "EEF2", "EIF1", "FAU", "UBB", "UBA52", "HPRT1", "TBP", "GUSB", "YWHAZ",
    }
    seed_set = {g for info in seeds_dict.values() for g in info["genes"]}
    non_seed = [i for i, g in enumerate(var_names) if g not in seed_set]
    canon_idx = [i for i in non_seed if var_names[i].upper().startswith(("RPL", "RPS")) or var_names[i].upper() in canon_hk]
    cand_idx = canon_idx if len(canon_idx) >= 10 else non_seed
    det = (X_dense[:, cand_idx] > 0).mean(axis=0)
    mu = X_log[:, cand_idx].mean(axis=0)
    sd = X_log[:, cand_idx].std(axis=0)
    mask = det >= 0.10
    if mask.sum() < min(50, len(cand_idx)):
        mask = np.ones(len(cand_idx), dtype=bool)
    sc_hk = np.where(mask, mu / (sd + 0.1), -1e9)
    hk_genes = [var_names[cand_idx[i]] for i in np.argsort(-sc_hk)[: min(50, len(cand_idx))]]

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    k_nn = int(gpb.CANONICAL_ST["k_neighbors"])
    slide_col = next((c for c in ("slide", "sample", "sample_id", "library_id", "batch") if c in adata.obs.columns), None)

    def _sp6(U: np.ndarray) -> np.ndarray:
        out = np.empty_like(U, dtype=np.float32)
        if slide_col is not None:
            groups = adata.obs[slide_col].astype(str).to_numpy()
            for g in np.unique(groups):
                idx_g = np.where(groups == g)[0]
                c_g = coords[idx_g]
                _, nn = cKDTree(c_g).query(c_g, k=min(k_nn + 1, len(idx_g)), workers=1)
                if nn.ndim == 1:
                    nn = nn[:, None]
                out[idx_g] = U[idx_g][nn].mean(axis=1).astype(np.float32)
        else:
            _, nn = cKDTree(coords).query(coords, k=min(k_nn + 1, coords.shape[0]), workers=1)
            if nn.ndim == 1:
                nn = nn[:, None]
            out[:] = U[nn].mean(axis=1).astype(np.float32)
        return out

    out_results: list[gpb.GPResult] = []
    for anchor_hk in (False, True):
        t0 = time.time()
        seeds_full = {
            pname: {"features": list(seeds_dict[pname]["genes"]), "genes": list(seeds_dict[pname]["genes"]), "topic_index": idx}
            for idx, pname in enumerate(seeded_names)
        }
        raw_s = np.zeros((a.n_obs, K_seeded), dtype=np.float64)
        for idx, pname in enumerate(seeded_names):
            fidx = [g2i[g] for g in seeds_full[pname]["genes"]]
            raw_s[:, idx] = X_log[:, fidx].mean(axis=1)
        z_s = (raw_s - raw_s.mean(axis=0, keepdims=True)) / np.maximum(raw_s.std(axis=0, keepdims=True), 1e-8)

        if anchor_hk and len(hk_genes) >= 3:
            seeds_full["Background"] = {"features": hk_genes, "genes": hk_genes, "topic_index": K_seeded}
            rep = compute_representation(a.X, np.array(var_names), seeds_full, gpb.CANONICAL_ST["representation"], K_model)
            hk_raw = X_log[:, [g2i[g] for g in hk_genes]].mean(axis=1, keepdims=True)
            z_bg = (hk_raw - hk_raw.mean(axis=0, keepdims=True)) / np.maximum(hk_raw.std(axis=0, keepdims=True), 1e-8)
        else:
            rep = compute_representation(a.X, np.array(var_names), seeds_full, gpb.CANONICAL_ST["representation"], K_seeded)
            seeds_full["Background"] = {"features": [], "genes": [], "topic_index": K_seeded}
            z_bg = np.zeros((a.n_obs, 1), dtype=np.float64)

        a.obsm["seedtopic_input_rep"] = rep
        topic_prior = scipy_softmax(np.hstack([z_s, z_bg]) / gpb.CANONICAL_ST["temperature"], axis=1)
        per_spot_ent = scipy_entropy(topic_prior, axis=1)
        confidence = np.clip(1.0 - per_spot_ent / np.log(K_model), 0.0, 1.0)
        alpha_np = (
            gpb.CANONICAL_ST["base_alpha"]
            * (gpb.CANONICAL_ST["floor"] + (1.0 - gpb.CANONICAL_ST["floor"]) * confidence)
        ).astype(np.float32)

        early_stop = a.n_obs >= gpb.CANONICAL_ST["early_stop_min_cells"]
        run_device = "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        tmp = Path(tempfile.mkdtemp(prefix="st_pwu_"))
        try:
            seeds_json = tmp / "seeds.json"
            seeds_json.write_text(json.dumps(seeds_full))
            exp_data = preprocess_ST(
                adata=a, n_topics=K_model, input_rep=rep, out_counts=X_dense,
                out_normal=None, condition_feat_path=str(seeds_json),
                topic_prior=topic_prior.astype(np.float32),
            )
            df_topic = rpa.run_perspot_dirichlet(
                exp_data, K_model, str(tmp), alpha_np, run_device,
                early_stop=early_stop, n_epochs=int(n_epochs),
                batch_size=gpb.CANONICAL_ST["batch_size"], seed=gpb.CANONICAL_ST["seed"],
            )
            theta_raw = df_topic.to_numpy(dtype=np.float32)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        rt = round(time.time() - t0, 2)
        log_all = np.log(np.clip(theta_raw, 1e-6, None))
        log_k = log_all[:, :K_seeded]
        log_bg = log_all[:, K_seeded : K_seeded + 1]
        u_alr = (log_k - log_bg).astype(np.float32)
        u_alr_half = (log_k - 0.5 * log_bg).astype(np.float32)
        z_logk = (log_k - log_k.mean(axis=0, keepdims=True)) / np.maximum(log_k.std(axis=0, keepdims=True), 1e-8)
        z_alr = (u_alr - u_alr.mean(axis=0, keepdims=True)) / np.maximum(u_alr.std(axis=0, keepdims=True), 1e-8)
        u_zmix = (0.5 * z_logk + 0.5 * z_alr).astype(np.float32)
        u_clr = (log_k - log_all.mean(axis=1, keepdims=True)).astype(np.float32)

        if not anchor_hk:
            cands = [
                ("seedtopic_alr_half", u_alr_half),
                ("seedtopic_alr_half_sp6", _sp6(u_alr_half)),
                ("seedtopic_zmix", u_zmix),
                ("seedtopic_zmix_sp6", _sp6(u_zmix)),
                ("seedtopic_alr_sp6", _sp6(u_alr)),
                ("seedtopic_clr", u_clr),
                ("seedtopic_clr_sp6", _sp6(u_clr)),
            ]
        else:
            cands = [
                ("seedtopic_hk_alr", u_alr),
                ("seedtopic_hk_alr_sp6", _sp6(u_alr)),
                ("seedtopic_hk_alr_half", u_alr_half),
                ("seedtopic_hk_alr_half_sp6", _sp6(u_alr_half)),
                ("seedtopic_hk_zmix", u_zmix),
                ("seedtopic_hk_zmix_sp6", _sp6(u_zmix)),
                ("seedtopic_hk_clr", u_clr),
                ("seedtopic_hk_clr_sp6", _sp6(u_clr)),
            ]
        for cname, U in cands:
            out_results.append(gpb.GPResult(cname, U, None, seeded_names, rt, {"anchor_hk": anchor_hk}))
    return out_results


# ---------------------------------------------------------------------------
# 3. PROGENy / decoupleR ULM (exact closed-form OLS t-statistic per pathway)
# ---------------------------------------------------------------------------
def run_progeny_ulm(adata: ad.AnnData, W: np.ndarray, pathway_names: list[str]) -> gpb.GPResult:
    """Exact decoupleR Univariate Linear Model (t-statistic of regressing spot expression on W[:, k])."""
    t0 = time.time()
    X_log = _log1p_norm(adata)  # [N, G]
    N, G = X_log.shape
    P = W.shape[1]
    df = max(G - 2, 1)

    Xc = X_log - X_log.mean(axis=1, keepdims=True)
    X_ss = np.maximum(np.sum(Xc ** 2, axis=1, keepdims=True), 1e-12)  # [N, 1]

    Wc = W - W.mean(axis=0, keepdims=True)
    W_ss = np.maximum(np.sum(Wc ** 2, axis=0, keepdims=True), 1e-12)  # [1, P]

    r = (Xc @ Wc) / np.sqrt(X_ss * W_ss)
    r = np.clip(r, -0.999999, 0.999999)
    t_stat = r * np.sqrt(df / np.maximum(1.0 - r ** 2, 1e-12))

    return gpb.GPResult(
        method="progeny_ulm",
        usage=t_stat.astype(np.float32),
        loadings=None,
        program_names=list(pathway_names),
        runtime_s=round(time.time() - t0, 2),
        meta={"n_pathways": P},
    )


# ---------------------------------------------------------------------------
# 4. PROGENy / decoupleR MLM (exact joint Multivariate Linear Model t-stat)
# ---------------------------------------------------------------------------
def run_progeny_mlm(adata: ad.AnnData, W: np.ndarray, pathway_names: list[str]) -> gpb.GPResult:
    """Exact decoupleR Multivariate Linear Model (joint OLS t-statistic across all P pathways)."""
    t0 = time.time()
    X_log = _log1p_norm(adata)  # [N, G]
    N, G = X_log.shape
    P = W.shape[1]
    X_design = np.column_stack([np.ones((G, 1), dtype=np.float64), W])  # [G, P+1]
    df = max(G - P - 1, 1)

    # Ridge-stabilized pseudoinverse (1e-8) prevents singularity if pathways overlap heavily
    XtX = X_design.T @ X_design + 1e-8 * np.eye(P + 1)
    inv_XtX = np.linalg.inv(XtX)
    coef = (inv_XtX @ X_design.T) @ X_log.T  # [P+1, N]
    resid = X_log.T - X_design @ coef        # [G, N]
    s2 = np.sum(resid ** 2, axis=0) / df     # [N]
    diag_inv = np.maximum(np.diag(inv_XtX)[1:], 1e-12)[:, None]  # [P, 1]
    se = np.sqrt(np.maximum(diag_inv * s2[None, :], 1e-12))
    t_stat = (coef[1:] / se).T  # [N, P]

    return gpb.GPResult(
        method="progeny_mlm",
        usage=t_stat.astype(np.float32),
        loadings=None,
        program_names=list(pathway_names),
        runtime_s=round(time.time() - t0, 2),
        meta={"n_pathways": P},
    )


# ---------------------------------------------------------------------------
# 5. ssGSEA (Barbie et al. Nature 2009; vectorized rank-weighted KS enrichment)
# ---------------------------------------------------------------------------
def run_ssgsea(adata: ad.AnnData, seeds_dict: dict[str, dict], alpha: float = 0.25) -> gpb.GPResult:
    """Vectorized single-sample GSEA (Barbie et al., Nature 2009) with weight exponent alpha=0.25."""
    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    names = gpb.validate_seeds(seeds_dict, var_names)
    g2i = {g: i for i, g in enumerate(var_names)}
    X_log = _log1p_norm(adata)
    N, G = X_log.shape
    K = len(names)

    # Sort genes descending per spot; compute rank-weighted enrichment in chunks to keep RAM modest
    scores = np.zeros((N, K), dtype=np.float32)
    gene_masks = np.zeros((K, G), dtype=bool)
    for k, pname in enumerate(names):
        for g in seeds_dict[pname]["genes"]:
            gene_masks[k, g2i[g]] = True

    chunk = 2048
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        Xc = X_log[s0:s1]
        # Descending order of genes per cell
        order = np.argsort(-Xc, axis=1)  # [B, G]
        B = order.shape[0]
        ranks_w = (np.arange(G, 0, -1, dtype=np.float64) ** alpha)[None, :]  # [1, G]
        for k in range(K):
            in_set = gene_masks[k][order]  # [B, G]
            n_hit = int(gene_masks[k].sum())
            n_miss = max(G - n_hit, 1)
            hit_w = in_set * ranks_w
            hit_sum = np.maximum(hit_w.sum(axis=1, keepdims=True), 1e-12)
            p_hit = np.cumsum(hit_w / hit_sum, axis=1)
            p_miss = np.cumsum((~in_set).astype(np.float64) / n_miss, axis=1)
            es = (p_hit - p_miss).sum(axis=1)
            scores[s0:s1, k] = es.astype(np.float32)

    return gpb.GPResult(
        method="ssgsea",
        usage=scores,
        loadings=None,
        program_names=names,
        runtime_s=round(time.time() - t0, 2),
        meta={"alpha": alpha},
    )
