#!/usr/bin/env python
"""SeedTopic + dslevel_entgate blend WITHOUT NNLS spatial smoothing.

Ablation experiment: identical to the current benchmark blend pipeline except
spatial smoothing (k=7, iter=3, alpha=0.7) is REMOVED from the NNLS step.

Pipeline per dataset:
  1. Train NTM with canonical hyperparameters (identical theta as before)
  2. Compute NNLS proportions WITHOUT spatial smoothing
  3. Apply dslevel_entgate blend (canonical params)
  4. Save intermediates and final blended proportions

Usage:
    python experiments/benchmark_fair/run_seedtopic_blend_nosmooth.py --device cuda
"""

import argparse
import gc
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse, diags
from scipy.optimize import nnls as scipy_nnls

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BENCHMARK_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BENCHMARK_DIR / "data" / "processed"
RAW_OUTPUT_DIR = BENCHMARK_DIR / "raw_outputs"

DATASETS = {
    "visium_NPC": {
        "processed_dir": PROCESSED_DIR / "visium_NPC",
        "ref_celltype_key": "Cluster",
        "K": 7,
    },
    "xenium_BC": {
        "processed_dir": PROCESSED_DIR / "xenium_BC",
        "ref_celltype_key": "Annotation",
        "K": 19,
    },
    "visiumHD_CRC_I": {
        "processed_dir": PROCESSED_DIR / "visiumHD_CRC_I",
        "ref_celltype_key": "Cluster",
        "K": 5,
    },
    "visiumHD_CRC_II": {
        "processed_dir": PROCESSED_DIR / "visiumHD_CRC_II",
        "ref_celltype_key": "Cluster",
        "K": 6,
    },
}

# Canonical blend parameters (immutable)
BLEND_PARAMS = {
    "g1": 20.0,
    "t1": 0.80,
    "g2": 10.0,
    "t2": 0.85,
    "w_min": 0.05,
    "w_max": 0.95,
    "gamma_ent": 5.0,
    "H_thresh": 0.5,
}

# Expected values from previous run (for consistency assertions)
EXPECTED_COMMON_GENES = {
    "visium_NPC": 4719,
    "xenium_BC": 310,
    "visiumHD_CRC_I": 4870,
    "visiumHD_CRC_II": 4854,
}

EXPECTED_STABILITY_MEAN = {
    "visium_NPC": 0.9475,
    "xenium_BC": 0.7264,
    "visiumHD_CRC_I": 0.9727,
    "visiumHD_CRC_II": 0.9833,
}


# ============================================================
# Gene selection (verbatim from run_v28_twofactor.py)
# ============================================================

def select_hvg(Y, n_top=2000):
    if issparse(Y):
        Y_dense = np.asarray(Y.todense(), dtype=np.float64)
    else:
        Y_dense = np.asarray(Y, dtype=np.float64)
    means = Y_dense.mean(axis=0)
    variances = Y_dense.var(axis=0)
    dispersions = np.zeros_like(means)
    valid = means > 0
    dispersions[valid] = variances[valid] / means[valid]
    return np.argsort(dispersions)[::-1][:n_top]


def select_markers(X_norm, n_markers=50):
    K_ref = X_norm.shape[0]
    all_markers = []
    for k in range(K_ref):
        if K_ref > 1:
            others = np.delete(X_norm, k, axis=0)
            fold = X_norm[k] / (others.max(axis=0) + 1e-10)
            markers_k = np.argsort(fold)[::-1][:n_markers]
        else:
            markers_k = np.argsort(X_norm[k])[::-1][:n_markers]
        all_markers.extend(markers_k)
    return np.unique(all_markers)


# ============================================================
# NNLS WITHOUT spatial smoothing
# ============================================================

def compute_nnls_no_smoothing(adata, adata_ref, ref_celltype_key, seeds, n_splits=3):
    """Compute NNLS proportions, split-half stability, and max_prop.

    IDENTICAL to compute_nnls_with_stability_and_sharpness from run_v28_twofactor.py
    EXCEPT: spatial smoothing (lines 273-286) is removed.

    Returns (nnls_aligned, stability, max_prop).
    """
    spatial_genes = np.array(adata.var_names)
    ref_genes = np.array(adata_ref.var_names)
    common_genes = np.intersect1d(spatial_genes, ref_genes)
    logger.info(f"  NNLS blend: {len(common_genes)} common genes")

    spatial_lookup = {g: i for i, g in enumerate(spatial_genes)}
    ref_lookup = {g: i for i, g in enumerate(ref_genes)}
    spatial_idx = np.array([spatial_lookup[g] for g in common_genes])
    ref_idx = np.array([ref_lookup[g] for g in common_genes])

    Y_raw = adata.X[:, spatial_idx]
    expr_ref = adata_ref.X[:, ref_idx]

    cell_types = np.array(adata_ref.obs[ref_celltype_key])
    unique_types = sorted(np.unique(cell_types).tolist())
    K_ref = len(unique_types)
    n_common = len(common_genes)

    missing = [ct for ct in seeds.keys() if ct not in unique_types]
    assert not missing, f"Seed types missing from reference: {missing}"

    X_sig = np.zeros((K_ref, n_common), dtype=np.float64)
    for i, ct in enumerate(unique_types):
        mask = cell_types == ct
        subset = expr_ref[mask]
        if issparse(subset):
            X_sig[i] = np.asarray(subset.mean(axis=0)).ravel()
        else:
            X_sig[i] = np.mean(subset, axis=0)

    gene_idx = np.union1d(select_hvg(Y_raw, n_top=2000), select_markers(X_sig, n_markers=50))

    Y_sub = Y_raw[:, gene_idx]
    X_sub = X_sig[:, gene_idx]
    G = len(gene_idx)
    logger.info(f"  NNLS blend: {G} informative genes selected")

    # log-CPM preprocessing
    if issparse(Y_sub):
        lib_size = np.array(Y_sub.sum(axis=1)).flatten()
        lib_size[lib_size == 0] = 1.0
        Y_norm = np.asarray((diags(1e4 / lib_size) @ Y_sub).todense())
        Y_norm = np.log1p(Y_norm)
    else:
        Y_dense = np.asarray(Y_sub, dtype=np.float64)
        ls = Y_dense.sum(axis=1, keepdims=True)
        ls[ls == 0] = 1.0
        Y_norm = np.log1p(Y_dense / ls * 1e4)

    X_norm = np.log1p(X_sub / (X_sub.sum(axis=1, keepdims=True) + 1e-10) * 1e4)

    # Full NNLS solve
    N = Y_norm.shape[0]
    beta = np.zeros((N, K_ref), dtype=np.float64)
    A_full = X_norm.T

    for i in range(N):
        x, _ = scipy_nnls(A_full, Y_norm[i])
        beta[i] = x
        if i % 10000 == 0 and i > 0:
            logger.info(f"    NNLS solve progress: {i}/{N}")

    # Split-half stability
    rng = np.random.RandomState(42)
    stability_accum = np.zeros(N, dtype=np.float64)

    for split_idx in range(n_splits):
        perm = rng.permutation(G)
        half1 = perm[:G // 2]
        half2 = perm[G // 2:]
        A1 = X_norm[:, half1].T
        A2 = X_norm[:, half2].T

        for i in range(N):
            x1, _ = scipy_nnls(A1, Y_norm[i, half1])
            x2, _ = scipy_nnls(A2, Y_norm[i, half2])
            s1, s2 = x1.sum(), x2.sum()
            p1 = x1 / s1 if s1 > 1e-10 else np.ones(K_ref) / K_ref
            p2 = x2 / s2 if s2 > 1e-10 else np.ones(K_ref) / K_ref
            dot = np.dot(p1, p2)
            norm1 = np.sqrt(np.dot(p1, p1))
            norm2 = np.sqrt(np.dot(p2, p2))
            stability_accum[i] += dot / (norm1 * norm2 + 1e-10)

        logger.info(f"    Split-half {split_idx+1}/{n_splits} done")

    stability = (stability_accum / n_splits).astype(np.float64)
    logger.info(f"  NNLS stability: mean={stability.mean():.4f}")

    # NO SPATIAL SMOOTHING — this is the ablation change

    # Normalize to proportions
    row_sums = np.maximum(beta.sum(axis=1, keepdims=True), 1e-10)
    nnls_props = beta / row_sums

    # Reorder to seed topic indices
    K_total = len(seeds)
    nnls_aligned = np.full((N, K_total), 1.0 / K_total, dtype=np.float32)
    for ct_name, record in seeds.items():
        topic_idx = record["topic_index"]
        if ct_name in unique_types:
            src_idx = unique_types.index(ct_name)
            nnls_aligned[:, topic_idx] = nnls_props[:, src_idx]
    row_sums = nnls_aligned.sum(axis=1, keepdims=True)
    mask_valid = (row_sums.squeeze() > 1e-10)
    nnls_aligned[mask_valid] = nnls_aligned[mask_valid] / row_sums[mask_valid]
    nnls_aligned[~mask_valid] = 1.0 / K_total

    # max_prop from FINAL normalized aligned proportions
    max_prop = np.max(nnls_aligned, axis=1).astype(np.float64)
    logger.info(f"  NNLS max_prop: mean={max_prop.mean():.4f}")

    return nnls_aligned, stability, max_prop, n_common


# ============================================================
# Blend: dslevel_entgate
# ============================================================

def compute_adaptive_weights_twofactor(stability, max_prop, g1, t1, g2, t2,
                                       w_min=0.05, w_max=0.95):
    """Two-factor dataset-level weight: stability x max_prop sigmoids."""
    logit1 = g1 * (stability - t1)
    logit2 = g2 * (max_prop - t2)
    sig1 = 1.0 / (1.0 + np.exp(-np.clip(logit1, -50, 50)))
    sig2 = 1.0 / (1.0 + np.exp(-np.clip(logit2, -50, 50)))
    return (w_min + (w_max - w_min) * sig1 * sig2).astype(np.float32)


def apply_dslevel_entgate_blend(theta, nnls_prior, stability, max_prop, K):
    """Apply dslevel_entgate blend with canonical parameters.

    Returns (blended_proportions, diagnostics_dict).
    """
    p = BLEND_PARAMS
    mean_stab = float(np.mean(stability))
    mean_maxp = float(np.mean(max_prop))

    w_scalar = float(compute_adaptive_weights_twofactor(
        np.array([mean_stab]), np.array([mean_maxp]),
        p["g1"], p["t1"], p["g2"], p["t2"],
        w_min=p["w_min"], w_max=p["w_max"]
    )[0])

    logger.info(f"  dslevel weight: w={w_scalar:.4f} (stab={mean_stab:.4f}, maxp={mean_maxp:.4f})")

    # Entropy gating
    H = -np.sum(theta * np.log(theta + 1e-10), axis=1)
    H_norm = H / np.log(K)
    gate = 1.0 / (1.0 + np.exp(-p["gamma_ent"] * (H_norm - p["H_thresh"])))
    w_per_spot = (w_scalar * gate).astype(np.float32)

    logger.info(f"  Entropy gate: mean_gate={gate.mean():.3f}, "
                f"effective_w_mean={w_per_spot.mean():.4f}")

    w_2d = w_per_spot[:, None]
    proportions = (1.0 - w_2d) * theta + w_2d * nnls_prior

    diagnostics = {
        "w_scalar": w_scalar,
        "mean_stab": mean_stab,
        "mean_maxp": mean_maxp,
        "gate_mean": float(gate.mean()),
        "effective_w_mean": float(w_per_spot.mean()),
        "blend_params": p,
    }

    return proportions.astype(np.float32), w_per_spot, diagnostics


# ============================================================
# Startup logging
# ============================================================

def log_startup_info():
    """Log provenance information."""
    logger.info("=" * 70)
    logger.info("ABLATION: SeedTopic+blend WITHOUT NNLS spatial smoothing")
    logger.info("=" * 70)

    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL
        ).decode().strip()
        logger.info(f"  Git commit: {git_hash}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.info("  Git commit: UNKNOWN")

    logger.info(f"  Blend params: {json.dumps(BLEND_PARAMS)}")
    logger.info(f"  Ablation: spatial_smoothing=DISABLED")
    logger.info("=" * 70)


# ============================================================
# Main
# ============================================================

def run_dataset(ds_name, device="cuda"):
    """Run full blend pipeline for one dataset."""
    import scanpy as sc

    cfg = DATASETS[ds_name]
    processed_dir = cfg["processed_dir"]
    K = cfg["K"]

    logger.info(f"\n{'='*70}")
    logger.info(f"Dataset: {ds_name} (K={K})")
    logger.info(f"{'='*70}")

    # --- Step 1: Get NTM theta using universal hybrid winner (log1p_mean | sgcn=0.2 | bg=3 | sm=0) ---
    from experiments.benchmark_fair.run_fair_benchmark import (
        DECONV_MODE_DEFAULTS,
        SEEDTOPIC_CONFIG,
        run_seedtopic,
    )
    logger.info(f"  SeedTopic config: {json.dumps(SEEDTOPIC_CONFIG)}")
    logger.info(f"  SeedTopic blend mode defaults: {json.dumps(DECONV_MODE_DEFAULTS['seedtopic_blend'])}")

    seeds_path = processed_dir / "seeds.json"
    theta, ct_names = run_seedtopic(ds_name, device, seeds_path=seeds_path, mode="seedtopic_blend")
    logger.info(f"  Theta: shape={theta.shape}")

    assert theta.shape[1] == K, f"Theta K mismatch: {theta.shape[1]} vs {K}"
    row_sums = theta.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-3), f"Theta rows don't sum to 1: {row_sums[:5]}"

    # --- Step 2: Compute NNLS WITHOUT spatial smoothing ---
    logger.info("  Computing NNLS (NO spatial smoothing)...")
    adata = sc.read_h5ad(str(processed_dir / "spatial_adata.h5ad"))
    adata.var_names_make_unique()
    adata_ref = sc.read_h5ad(str(processed_dir / "reference_subset.h5ad"))
    logger.info(f"  Reference for blend: {adata_ref.shape}")

    with open(seeds_path) as f:
        seeds = json.load(f)

    # Verify all seed genes exist in spatial adata
    for ct_name, info in seeds.items():
        for gene in info.get("features", []):
            assert gene in adata.var_names, f"Seed gene {gene} ({ct_name}) missing from adata"

    nnls_prior, stability, max_prop, n_common = compute_nnls_no_smoothing(
        adata, adata_ref, cfg["ref_celltype_key"], seeds
    )

    # Consistency assertions
    expected_genes = EXPECTED_COMMON_GENES.get(ds_name)
    if expected_genes is not None:
        assert n_common == expected_genes, (
            f"Common gene count mismatch for {ds_name}: got {n_common}, expected {expected_genes}"
        )

    expected_stab = EXPECTED_STABILITY_MEAN.get(ds_name)
    if expected_stab is not None:
        stab_diff = abs(stability.mean() - expected_stab)
        assert stab_diff < 0.01, (
            f"Stability mean mismatch for {ds_name}: got {stability.mean():.4f}, "
            f"expected ~{expected_stab:.4f} (diff={stab_diff:.4f})"
        )

    del adata_ref
    gc.collect()

    # --- Step 3: Apply dslevel_entgate blend ---
    logger.info("  Applying dslevel_entgate blend...")
    blended, w_per_spot, diagnostics = apply_dslevel_entgate_blend(
        theta, nnls_prior, stability, max_prop, K
    )
    logger.info(f"  Blend done: {blended.shape}")

    # --- Step 4: Save all outputs ---
    out_dir = RAW_OUTPUT_DIR / ds_name
    out_dir.mkdir(parents=True, exist_ok=True)

    ablation_dir = out_dir / "ablation_nosmooth"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    # Intermediates
    pd.DataFrame(theta, columns=ct_names).to_csv(
        ablation_dir / "theta_proportions.csv", index=False)
    pd.DataFrame(nnls_prior, columns=ct_names).to_csv(
        ablation_dir / "nnls_proportions.csv", index=False)
    np.save(ablation_dir / "stability.npy", stability)
    np.save(ablation_dir / "max_prop.npy", max_prop)
    np.save(ablation_dir / "blend_weights.npy", w_per_spot)
    with open(ablation_dir / "blend_diagnostics.json", "w") as f:
        json.dump(diagnostics, f, indent=2)

    logger.info(f"  Intermediates saved: {ablation_dir}")

    # Final blended output (overwrites old smoothed blend)
    pd.DataFrame(blended, columns=ct_names).to_csv(
        out_dir / "seedtopic_proportions.csv", index=False)
    logger.info(f"  Saved: {out_dir / 'seedtopic_proportions.csv'}")

    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", default="all",
                        help="Dataset name or 'all'")
    args = parser.parse_args()

    import torch
    device = args.device
    if not torch.cuda.is_available():
        device = "cpu"
        logger.warning("CUDA not available, using CPU")

    log_startup_info()

    datasets = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]

    for ds_name in datasets:
        if ds_name not in DATASETS:
            logger.error(f"Unknown dataset: {ds_name}")
            continue
        t0 = time.time()
        try:
            run_dataset(ds_name, device)
        except Exception as e:
            logger.error(f"FAILED on {ds_name}: {e}", exc_info=True)
            continue
        elapsed = time.time() - t0
        logger.info(f"  Elapsed: {elapsed:.1f}s")
        gc.collect()
        torch.cuda.empty_cache()

    logger.info("\nAll datasets complete.")


if __name__ == "__main__":
    main()
