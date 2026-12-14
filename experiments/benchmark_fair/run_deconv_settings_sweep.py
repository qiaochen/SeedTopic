#!/usr/bin/env python3
"""Exhaustive SeedTopic deconvolution settings sweep across all 4 fair-benchmark datasets.

Evaluates whether Track 2/3 spatial settings improve standard cell-type deconvolution
across ALL 3 SeedTopic modes on all 4 canonical datasets (visium_NPC, xenium_BC,
visiumHD_CRC_I, visiumHD_CRC_II):
  - seedtopic         : ref-based topic-only (seeds.json)
  - seedtopic_blend   : hybrid SeedTopic + canonical dslevel_entgate NNLS blend
  - seedtopic_reffree : ref-free topic-only (seeds_leiden_chatgpt.json)

Factorial grid (18 trained models per dataset x seed_track; 36 evaluated settings via
zero-retraining post-hoc smoothing):
  1. prior_type  in {"raw_mean", "log1p_mean", "log1p_zscore"}
  2. sgcn_alpha  in {0.0, 0.2, 0.5}   (1-hop k=6 spatial neighbor aggregation)
  3. n_bg        in {0, 3}            (0 = exhaustive K topics; 3 = K+3 unseeded w/ bg_logit="auto")
  4. smooth_theta in {False, True}    (post-hoc 1-hop k=6 kNN smoothing of posterior theta)

Canonical SeedTopic hyperparameters and canonical NNLS dslevel_entgate blend parameters
are strictly immutable and verified by startup assertions. Zero modifications to seededntm/.

Usage (external compute node only):
    # Single dataset:
    python experiments/benchmark_fair/run_deconv_settings_sweep.py \\
        --dataset visium_NPC --clean --device cuda:0

    # All 4 datasets sequentially:
    python experiments/benchmark_fair/run_deconv_settings_sweep.py \\
        --dataset all --clean --device cuda:0

    # Summarize all completed dataset JSONs into full 10-metric tables + cross-dataset ranks:
    python experiments/benchmark_fair/run_deconv_settings_sweep.py --summarize
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import softmax as scipy_softmax
from scipy.stats import entropy as scipy_entropy

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("deconv_settings_sweep")

BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCHMARK_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.benchmark_fair.eval_correct_metrics import compute_metrics
from experiments.benchmark_fair.run_fair_benchmark import (
    DATASETS,
    EARLY_STOP_MIN_CELLS,
    SEEDTOPIC_CONFIG,
)
from experiments.benchmark_fair.run_seedtopic_blend_nosmooth import (
    BLEND_PARAMS,
    apply_dslevel_entgate_blend,
    compute_nnls_no_smoothing,
)

DEFAULT_OUT_DIR = BENCHMARK_DIR / "results_deconv_settings_sweep"
DATASET_ORDER = ["visium_NPC", "visiumHD_CRC_I", "visiumHD_CRC_II", "xenium_BC"]
PRIOR_TYPES = ["raw_mean", "log1p_mean", "log1p_zscore"]
SGCN_ALPHAS = [0.0, 0.2, 0.5]
N_BG_VALUES = [0, 3]
SMOOTH_VALUES = [False, True]
ALL_METRICS = [
    "F1", "Precision", "Recall", "AMI", "ARI",
    "AUPRC", "Pearson", "Spearman", "RMSE", "JSD",
]
LOWER_IS_BETTER = {"RMSE", "JSD"}
PRIMARY_METRICS = ["F1", "AMI", "AUPRC"]


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["/usr/bin/git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def validate_seeds_dict(seeds: dict, var_names: np.ndarray, expected_K: int) -> list[str]:
    """Verify all K types exist with >=3 genes each, unique topic_index in 0..K-1, and all genes in adata."""
    assert len(seeds) == expected_K, f"Expected K={expected_K} types, got {len(seeds)}"
    var_set = set(var_names.tolist())
    ct_names: list[str | None] = [None] * expected_K
    missing_genes: dict[str, list[str]] = {}
    collapsed: list[str] = []

    for ct_name, info in seeds.items():
        tidx = int(info["topic_index"])
        assert 0 <= tidx < expected_K, f"Invalid topic_index={tidx} for {ct_name}"
        assert ct_names[tidx] is None, f"Duplicate topic_index={tidx}"
        ct_names[tidx] = ct_name

        genes = list(info.get("features", info.get("genes", [])))
        if len(genes) < 3:
            collapsed.append(f"{ct_name}({len(genes)})")
        missing = [g for g in genes if g not in var_set]
        if missing:
            missing_genes[ct_name] = missing

    if collapsed:
        raise ValueError(f"FATAL: Type collapse (<3 genes): {collapsed}")
    if missing_genes:
        raise ValueError(f"FATAL: Seed genes missing from spatial_adata.var_names: {missing_genes}")
    assert all(c is not None for c in ct_names)
    return [c for c in ct_names if c is not None]


def build_knn_row_stochastic(coords: np.ndarray, k_neighbors: int = 6) -> sparse.csr_matrix:
    """Build row-stochastic kNN neighbor averaging matrix (excluding self)."""
    N = coords.shape[0]
    k_eff = min(k_neighbors, max(1, N - 1))
    tree = cKDTree(np.asarray(coords, dtype=np.float64))
    _, idx = tree.query(coords, k=k_eff + 1, workers=-1)
    nbrs = idx[:, 1 : k_eff + 1]
    rows = np.repeat(np.arange(N, dtype=np.int32), k_eff)
    cols = nbrs.ravel().astype(np.int32)
    vals = np.full(rows.shape[0], 1.0 / k_eff, dtype=np.float32)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(N, N))


def apply_sgcn(mat: np.ndarray, W_knn: sparse.csr_matrix | None, alpha: float) -> np.ndarray:
    """1-hop spatial neighbor aggregation: (1 - alpha) * self + alpha * mean(k neighbors)."""
    mat_f = np.asarray(mat, dtype=np.float32)
    if alpha <= 0.0 or W_knn is None:
        return mat_f.copy()
    return ((1.0 - alpha) * mat_f + alpha * (W_knn @ mat_f)).astype(np.float32)


def compute_log1p_cp10k(X_counts) -> np.ndarray:
    """Compute dense float32 log1p(CP10k) from raw counts."""
    if sparse.issparse(X_counts):
        lib = np.asarray(X_counts.sum(axis=1)).ravel().astype(np.float64)
        lib[lib <= 0] = 1.0
        X_cp = sparse.diags(1e4 / lib) @ X_counts
        X_dense = np.asarray(X_cp.todense(), dtype=np.float32)
    else:
        X_raw = np.asarray(X_counts, dtype=np.float64)
        lib = X_raw.sum(axis=1, keepdims=True)
        lib[lib <= 0] = 1.0
        X_dense = (X_raw / lib * 1e4).astype(np.float32)
    return np.log1p(np.maximum(X_dense, 0.0)).astype(np.float32)


def compute_sweep_topic_prior(
    X_raw_dense: np.ndarray,
    X_log1p_dense: np.ndarray,
    var_names: np.ndarray,
    seeds: dict,
    prior_type: str,
    n_bg: int,
    temperature: float,
    W_knn: sparse.csr_matrix | None = None,
    sgcn_alpha: float = 0.0,
) -> tuple[np.ndarray, float | None]:
    """Build per-spot topic prior indexed strictly by info['topic_index'].

    Supports:
      - prior_type in {"raw_mean", "log1p_mean", "log1p_zscore"}
      - n_bg in {0, 3} with parameter-free bg_logit="auto" when n_bg > 0
      - 1-hop SGCN aggregation on the per-type score matrix before softmax
    """
    K = len(seeds)
    N = X_raw_dense.shape[0]
    g2i = {g: i for i, g in enumerate(var_names.tolist())}

    src = X_raw_dense if prior_type == "raw_mean" else X_log1p_dense
    scores = np.zeros((N, K), dtype=np.float64)

    # CRITICAL: always index by info["topic_index"], NEVER by dict iteration order
    for ct_name, info in seeds.items():
        tidx = int(info["topic_index"])
        genes = info.get("features", info.get("genes", []))
        idx = [g2i[g] for g in genes]
        scores[:, tidx] = src[:, idx].mean(axis=1)

    if sgcn_alpha > 0.0 and W_knn is not None:
        scores = apply_sgcn(scores.astype(np.float32), W_knn, sgcn_alpha).astype(np.float64)

    if prior_type == "log1p_zscore":
        mu = scores.mean(axis=0, keepdims=True)
        sd = scores.std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        scores = (scores - mu) / sd

    b0_val: float | None = None
    if n_bg > 0:
        # Parameter-free bg_logit="auto" (invariant total prior background mass across B)
        scaled = scores / float(temperature)
        # Shift for numerical stability when raw counts are large
        row_max = scaled.max(axis=1, keepdims=True)
        log_sum_exp = row_max.ravel() + np.log(np.sum(np.exp(scaled - row_max), axis=1))
        q75_lse = float(np.quantile(log_sum_exp, 0.75))
        b0_val = float(temperature * (q75_lse - np.log(float(n_bg))))
        bg_cols = np.full((N, n_bg), b0_val, dtype=np.float64)
        full_scores = np.hstack([scores, bg_cols])
    else:
        full_scores = scores

    prior = scipy_softmax(full_scores / float(temperature), axis=1).astype(np.float32)
    prior = np.clip(prior, 1e-8, 1.0)
    prior = prior / prior.sum(axis=1, keepdims=True)
    return prior.astype(np.float32), b0_val


def augment_seeds_with_bg(seeds: dict, n_bg: int) -> dict:
    """Return a copy of seeds with n_bg unseeded background topics (features: [])."""
    K = len(seeds)
    out = {}
    for ct_name, info in seeds.items():
        genes = list(info.get("features", info.get("genes", [])))
        out[ct_name] = {"topic_index": int(info["topic_index"]), "features": genes}
    for b in range(n_bg):
        out[f"__bg_{b}"] = {"topic_index": K + b, "features": []}
    return out


def project_to_k_simplex(theta: np.ndarray, K: int) -> np.ndarray:
    """Extract first K seeded topic columns and renormalize rows to sum to 1."""
    sub = np.clip(np.asarray(theta[:, :K], dtype=np.float64), 1e-10, None)
    sub = sub / sub.sum(axis=1, keepdims=True)
    return sub.astype(np.float32)


def smooth_proportions_knn(props: np.ndarray, W_knn: sparse.csr_matrix) -> np.ndarray:
    """1-hop k=6 spatial smoothing: 0.5 * self + 0.5 * mean(k neighbors), renormalized."""
    sm = 0.5 * props + 0.5 * (W_knn @ props)
    sm = np.clip(sm, 1e-10, None)
    sm = sm / sm.sum(axis=1, keepdims=True)
    return sm.astype(np.float32)


def _verify_canonical_assertions() -> None:
    """Verify immutable canonical SeedTopic hyperparameters before any training."""
    from experiments.benchmark_fair import run_rep_prior_ablation as _trainer_mod

    assert SEEDTOPIC_CONFIG["use_nb_obs"] is True, "use_nb_obs must be True"
    assert SEEDTOPIC_CONFIG["n_epochs"] == 800, "n_epochs must be 800"
    assert SEEDTOPIC_CONFIG["batch_size"] == 8192, "batch_size must be 8192"
    assert SEEDTOPIC_CONFIG["alpha"] == 199, "alpha must be 199"
    assert SEEDTOPIC_CONFIG["floor"] == 0.8, "floor must be 0.8"
    assert SEEDTOPIC_CONFIG["temperature"] == 0.8, "temperature must be 0.8"
    assert SEEDTOPIC_CONFIG["representation"] == "idf_lev_seed_spec"
    assert SEEDTOPIC_CONFIG["seed"] == 0
    for k, v in _trainer_mod.CANONICAL_PARAMS.items():
        if k in SEEDTOPIC_CONFIG:
            assert SEEDTOPIC_CONFIG[k] == v, f"Mismatch CANONICAL_PARAMS[{k}]={v} vs {SEEDTOPIC_CONFIG[k]}"
    assert SEEDTOPIC_CONFIG["alpha"] == _trainer_mod.CANONICAL_PARAMS["base_alpha"]


def run_dataset_sweep(
    dataset_name: str,
    tracks: list[str],
    out_dir: Path,
    device: str,
    clean: bool,
    prior_types: list[str] | None = None,
    shard_tag: str | None = None,
) -> dict:
    """Run factorial configs x 2 smoothing readouts for one dataset (optionally sharded by track/prior)."""
    import scanpy as sc
    import torch

    from experiments.benchmark_fair.run_rep_prior_ablation import run_perspot_dirichlet
    from experiments.run_seedtopic import compute_representation
    from seededntm.experiment import preprocess_ST

    _verify_canonical_assertions()
    active_priors = prior_types if prior_types else PRIOR_TYPES

    ds_out = out_dir / dataset_name
    if clean and shard_tag is None and ds_out.exists():
        logger.info(f"[{dataset_name}] Cleaning {ds_out}")
        shutil.rmtree(ds_out)
    ds_out.mkdir(parents=True, exist_ok=True)
    if clean and shard_tag is not None:
        shard_json = ds_out / f"sweep_results_{shard_tag}.json"
        if shard_json.exists():
            shard_json.unlink()

    cfg = DATASETS[dataset_name]
    processed_dir = cfg["processed_dir"]
    K = cfg["K"]
    adata_path = processed_dir / "spatial_adata.h5ad"
    ref_path = processed_dir / "reference_subset.h5ad"
    gt_path = processed_dir / "ground_truth.csv"

    logger.info(f"=== [{dataset_name}] Start sweep | git={_git_hash()} | torch={torch.__version__} | device={device} ===")
    adata = sc.read_h5ad(str(adata_path))
    adata.var_names_make_unique()
    var_names = np.array(adata.var_names)
    logger.info(f"[{dataset_name}] spatial_adata: {adata.shape} from {adata_path}")

    gt_df = pd.read_csv(gt_path)
    gt_labels = gt_df["ground_truth"].values.astype(str)
    assert len(gt_labels) == adata.n_obs, f"GT length {len(gt_labels)} != n_obs {adata.n_obs}"

    assert "spatial" in adata.obsm, f"Missing spatial coordinates in {adata_path}"
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    W_knn = build_knn_row_stochastic(coords, k_neighbors=SEEDTOPIC_CONFIG["k_neighbors"])

    X_counts = adata.X
    if sparse.issparse(X_counts):
        X_raw_dense = np.asarray(X_counts.todense(), dtype=np.float32)
    else:
        X_raw_dense = np.asarray(X_counts, dtype=np.float32)
    X_log1p_dense = compute_log1p_cp10k(X_counts)

    early_stop = adata.n_obs >= EARLY_STOP_MIN_CELLS
    logger.info(f"[{dataset_name}] early_stop={early_stop} (n_obs={adata.n_obs}, thresh={EARLY_STOP_MIN_CELLS})")

    # Precompute NNLS once per dataset for hybrid SeedTopic+blend (strictly independent of NTM settings)
    nnls_cache = None
    if "ref_based" in tracks:
        t0_nnls = time.time()
        with open(processed_dir / "seeds.json") as f:
            ref_seeds = json.load(f)
        validate_seeds_dict(ref_seeds, var_names, K)
        adata_ref = sc.read_h5ad(str(ref_path))
        adata_ref.var_names_make_unique()
        nnls_aligned, nnls_stab, nnls_maxp, n_common = compute_nnls_no_smoothing(
            adata, adata_ref, cfg["ref_cell_type_key"], ref_seeds, n_splits=3
        )
        nnls_cache = {
            "nnls_aligned": nnls_aligned,
            "stability": nnls_stab,
            "max_prop": nnls_maxp,
            "n_common": n_common,
            "runtime_s": round(time.time() - t0_nnls, 2),
        }
        del adata_ref
        gc.collect()
        logger.info(
            f"[{dataset_name}] NNLS precomputed in {nnls_cache['runtime_s']}s "
            f"(stab={nnls_stab.mean():.4f}, maxp={nnls_maxp.mean():.4f})"
        )

    results_rows: list[dict] = []
    provenance = {
        "dataset": dataset_name,
        "git_hash": _git_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "spatial_adata": str(adata_path),
        "reference_subset": str(ref_path),
        "ground_truth": str(gt_path),
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "K": int(K),
        "early_stop": bool(early_stop),
        "canonical_config": SEEDTOPIC_CONFIG,
        "blend_params": BLEND_PARAMS,
        "seed_checksums": {},
    }

    for track in tracks:
        seeds_path = processed_dir / ("seeds.json" if track == "ref_based" else "seeds_leiden_chatgpt.json")
        provenance["seed_checksums"][track] = _file_sha256(seeds_path)
        with open(seeds_path) as f:
            seeds = json.load(f)
        ct_names = validate_seeds_dict(seeds, var_names, K)
        logger.info(f"[{dataset_name}][{track}] Validated K={K} types from {seeds_path.name} (sha={provenance['seed_checksums'][track]})")

        # Base representation (idf_lev_seed_spec) depends only on (X_counts, seeds)
        rep_base = compute_representation(X_counts, var_names, seeds, SEEDTOPIC_CONFIG["representation"], K)

        for prior_type in active_priors:
            for sgcn_alpha in SGCN_ALPHAS:
                rep_in = apply_sgcn(rep_base, W_knn, sgcn_alpha)
                for n_bg in N_BG_VALUES:
                    cfg_id = f"prior={prior_type}|sgcn={sgcn_alpha:.1f}|bg={n_bg}"
                    t0 = time.time()
                    logger.info(f"[{dataset_name}][{track}] Training {cfg_id} ...")

                    topic_prior, b0_val = compute_sweep_topic_prior(
                        X_raw_dense=X_raw_dense,
                        X_log1p_dense=X_log1p_dense,
                        var_names=var_names,
                        seeds=seeds,
                        prior_type=prior_type,
                        n_bg=n_bg,
                        temperature=SEEDTOPIC_CONFIG["temperature"],
                        W_knn=W_knn,
                        sgcn_alpha=sgcn_alpha,
                    )

                    n_topics_total = K + n_bg
                    per_spot_ent = scipy_entropy(topic_prior, axis=1)
                    max_ent = np.log(n_topics_total)
                    confidence = np.clip(1.0 - per_spot_ent / max_ent, 0.0, 1.0)
                    alpha_np = (
                        SEEDTOPIC_CONFIG["alpha"]
                        * (SEEDTOPIC_CONFIG["floor"] + (1.0 - SEEDTOPIC_CONFIG["floor"]) * confidence)
                    ).astype(np.float32)

                    seeds_aug = augment_seeds_with_bg(seeds, n_bg)
                    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, prefix="st_sweep_") as sf:
                        json.dump(seeds_aug, sf)
                        seeds_tmp = sf.name

                    try:
                        exp_data = preprocess_ST(
                            adata=adata,
                            n_topics=n_topics_total,
                            input_rep=rep_in,
                            out_counts=X_raw_dense,
                            out_normal=None,
                            condition_feat_path=seeds_tmp,
                            topic_prior=topic_prior.astype(np.float32),
                        )
                    finally:
                        os.unlink(seeds_tmp)

                    with tempfile.TemporaryDirectory(prefix="st_sweep_run_") as tmp_dir:
                        df_topic = run_perspot_dirichlet(
                            exp_data,
                            n_topics_total,
                            tmp_dir,
                            alpha_np,
                            device,
                            early_stop=early_stop,
                            n_epochs=SEEDTOPIC_CONFIG["n_epochs"],
                            batch_size=SEEDTOPIC_CONFIG["batch_size"],
                            seed=SEEDTOPIC_CONFIG["seed"],
                        )

                    theta_full = df_topic.values.astype(np.float32)
                    train_s = round(time.time() - t0, 2)
                    theta_k_raw = project_to_k_simplex(theta_full, K)
                    theta_k_sm = smooth_proportions_knn(theta_k_raw, W_knn)

                    # Save compact projected theta for auditability
                    np.save(
                        ds_out / f"theta_{track}_{prior_type}_sgcn{str(sgcn_alpha).replace('.', '')}_bg{n_bg}.npy",
                        theta_full,
                    )

                    for smooth_theta, props_k in [(False, theta_k_raw), (True, theta_k_sm)]:
                        setting_name = f"{prior_type}|sgcn={sgcn_alpha:.1f}|bg={n_bg}|sm={int(smooth_theta)}"
                        mode_name = "seedtopic" if track == "ref_based" else "seedtopic_reffree"
                        m_topic = compute_metrics(props_k, ct_names, gt_labels)
                        results_rows.append({
                            "dataset": dataset_name,
                            "mode": mode_name,
                            "setting": setting_name,
                            "prior_type": prior_type,
                            "sgcn_alpha": sgcn_alpha,
                            "n_bg": n_bg,
                            "smooth_theta": smooth_theta,
                            "bg_logit_resolved": b0_val,
                            "train_runtime_s": train_s,
                            "metrics": m_topic,
                        })
                        logger.info(
                            f"  [{mode_name}] {setting_name}: "
                            f"F1={m_topic['F1']:.4f} AMI={m_topic['AMI']:.4f} AUPRC={m_topic['AUPRC']:.4f} "
                            f"RMSE={m_topic['RMSE']:.4f} JSD={m_topic['JSD']:.4f}"
                        )

                        # Hybrid SeedTopic + canonical dslevel_entgate NNLS blend (ref_based only)
                        if track == "ref_based" and nnls_cache is not None:
                            blended, _, diag = apply_dslevel_entgate_blend(
                                props_k,
                                nnls_cache["nnls_aligned"],
                                nnls_cache["stability"],
                                nnls_cache["max_prop"],
                                K,
                            )
                            m_blend = compute_metrics(blended, ct_names, gt_labels)
                            results_rows.append({
                                "dataset": dataset_name,
                                "mode": "seedtopic_blend",
                                "setting": setting_name,
                                "prior_type": prior_type,
                                "sgcn_alpha": sgcn_alpha,
                                "n_bg": n_bg,
                                "smooth_theta": smooth_theta,
                                "bg_logit_resolved": b0_val,
                                "blend_w_scalar": diag["w_scalar"],
                                "blend_effective_w_mean": diag["effective_w_mean"],
                                "train_runtime_s": train_s,
                                "metrics": m_blend,
                            })
                            logger.info(
                                f"  [seedtopic_blend] {setting_name}: "
                                f"F1={m_blend['F1']:.4f} AMI={m_blend['AMI']:.4f} AUPRC={m_blend['AUPRC']:.4f} "
                                f"RMSE={m_blend['RMSE']:.4f} JSD={m_blend['JSD']:.4f}"
                            )

                    del exp_data, df_topic, theta_full
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

    payload = {"provenance": provenance, "results": results_rows}
    out_name = f"sweep_results_{shard_tag}.json" if shard_tag else "sweep_results.json"
    out_json = ds_out / out_name
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"=== [{dataset_name}] Saved {len(results_rows)} rows to {out_json} ===")
    return payload


def summarize_sweep(out_dir: Path) -> None:
    """Build full 10-metric per-dataset tables and cross-dataset average-rank leaderboards."""
    all_rows: list[dict] = []
    for ds in DATASET_ORDER:
        ds_dir = out_dir / ds
        full_p = ds_dir / "sweep_results.json"
        shard_ps = sorted(ds_dir.glob("sweep_results_*.json")) if ds_dir.exists() else []
        if full_p.exists():
            with open(full_p) as f:
                all_rows.extend(json.load(f)["results"])
        elif shard_ps:
            for sp in shard_ps:
                with open(sp) as f:
                    all_rows.extend(json.load(f)["results"])
        else:
            logger.warning(f"Missing sweep results in {ds_dir}; skipping {ds}")
            continue

    if not all_rows:
        raise FileNotFoundError(f"No sweep_results.json files found under {out_dir}")

    flat = []
    for r in all_rows:
        row = {k: r[k] for k in ["dataset", "mode", "setting", "prior_type", "sgcn_alpha", "n_bg", "smooth_theta"]}
        for m in ALL_METRICS:
            row[m] = r["metrics"][m]
        flat.append(row)
    df = pd.DataFrame(flat)
    df.to_csv(out_dir / "all_results_flat.csv", index=False)

    lines: list[str] = [
        "# SeedTopic Deconvolution Exhaustive Settings Sweep",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}` | Datasets: `{sorted(df['dataset'].unique().tolist())}`",
        "",
    ]

    # 1. Cross-dataset universal average-rank leaderboard per mode (mandatory universal selection rule)
    lines.append("## Universal Cross-Dataset Average-Rank Leaderboards (Top 15 per Mode)")
    lines.append("")
    for mode in ["seedtopic", "seedtopic_blend", "seedtopic_reffree"]:
        sub = df[df["mode"] == mode].copy()
        if sub.empty:
            continue
        rank_cols = []
        for ds in DATASET_ORDER:
            ds_sub = sub[sub["dataset"] == ds]
            if ds_sub.empty:
                continue
            for m in ALL_METRICS:
                asc = m in LOWER_IS_BETTER
                sub.loc[sub["dataset"] == ds, f"rank_{m}"] = ds_sub[m].rank(ascending=asc, method="average")
        for m in ALL_METRICS:
            rank_cols.append(f"rank_{m}")

        agg = sub.groupby("setting", as_index=False).agg(
            n_ds=("dataset", "nunique"),
            avg_rank_primary=("rank_F1", "mean"),
            rank_F1=("rank_F1", "mean"),
            rank_AMI=("rank_AMI", "mean"),
            rank_AUPRC=("rank_AUPRC", "mean"),
            avg_rank_all10=("rank_F1", "mean"),
        )
        # Compute exact primary (F1, AMI, AUPRC) and all-10 mean ranks across all datasets
        prim_means = sub.groupby("setting")[[f"rank_{m}" for m in PRIMARY_METRICS]].mean().mean(axis=1)
        all10_means = sub.groupby("setting")[rank_cols].mean().mean(axis=1)
        agg["avg_rank_primary"] = agg["setting"].map(prim_means)
        agg["avg_rank_all10"] = agg["setting"].map(all10_means)
        agg = agg.sort_values(["avg_rank_primary", "avg_rank_all10"]).reset_index(drop=True)

        lines.append(f"### Mode: `{mode}`")
        lines.append("")
        lines.append("| Rank | Setting | N_Datasets | AvgRank(F1,AMI,AUPRC)↓ | AvgRank(All 10)↓ | Rank(F1) | Rank(AMI) | Rank(AUPRC) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for idx, row in agg.head(15).iterrows():
            tag = " *(current baseline)*" if row["setting"] == "raw_mean|sgcn=0.0|bg=0|sm=0" else ""
            lines.append(
                f"| {idx + 1} | `{row['setting']}`{tag} | {int(row['n_ds'])} | "
                f"{row['avg_rank_primary']:.2f} | {row['avg_rank_all10']:.2f} | "
                f"{row['rank_F1']:.2f} | {row['rank_AMI']:.2f} | {row['rank_AUPRC']:.2f} |"
            )
        lines.append("")

    # 2. Full 10-metric raw tables per dataset x mode (no omission)
    lines.append("## Full Per-Dataset 10-Metric Tables (All Configurations)")
    lines.append("")
    for ds in DATASET_ORDER:
        for mode in ["seedtopic", "seedtopic_blend", "seedtopic_reffree"]:
            sub = df[(df["dataset"] == ds) & (df["mode"] == mode)].sort_values("F1", ascending=False)
            if sub.empty:
                continue
            lines.append(f"### `{ds}` — `{mode}`")
            lines.append("")
            lines.append("| Setting | " + " | ".join(ALL_METRICS) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(ALL_METRICS)) + "|")
            for _, row in sub.iterrows():
                vals = " | ".join(f"{row[m]:.4f}" for m in ALL_METRICS)
                lines.append(f"| `{row['setting']}` | {vals} |")
            lines.append("")

    report_path = out_dir / "SWEEP_SUMMARY.md"
    report_path.write_text("\n".join(lines))
    logger.info(f"Wrote summary report to {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exhaustive SeedTopic deconvolution settings sweep")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=DATASET_ORDER + ["all"],
        help="Dataset to run (or 'all')",
    )
    parser.add_argument(
        "--tracks",
        default="both",
        choices=["ref_based", "ref_free", "both"],
        help="Seed tracks to run (ref_based runs both topic-only and hybrid blend)",
    )
    parser.add_argument(
        "--prior-types",
        nargs="+",
        default=None,
        choices=PRIOR_TYPES,
        help="Optional subset of prior types to run (for sharded parallel execution)",
    )
    parser.add_argument(
        "--shard-tag",
        default=None,
        help="Optional shard suffix so parallel jobs write sweep_results_<tag>.json without colliding",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0)")
    parser.add_argument("--clean", action="store_true", help="Delete cached outputs for target dataset(s) first")
    parser.add_argument("--summarize", action="store_true", help="Only aggregate existing results into SWEEP_SUMMARY.md")
    args = parser.parse_args()

    if args.summarize:
        summarize_sweep(args.out)
        return

    tracks = ["ref_based", "ref_free"] if args.tracks == "both" else [args.tracks]
    datasets = DATASET_ORDER if args.dataset == "all" else [args.dataset]

    for ds in datasets:
        run_dataset_sweep(
            ds,
            tracks=tracks,
            out_dir=args.out,
            device=args.device,
            clean=args.clean,
            prior_types=args.prior_types,
            shard_tag=args.shard_tag,
        )

    if args.dataset == "all":
        summarize_sweep(args.out)


if __name__ == "__main__":
    main()
