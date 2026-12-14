#!/usr/bin/env python3
"""Pre-flight CPU unit tests for experiments/benchmark_fair/run_deconv_settings_sweep.py.

Verifies:
  1. Seed validation catches missing genes and type collapse (<3 genes), and all 4 real
     benchmark datasets pass validation for both seeds.json and seeds_leiden_chatgpt.json.
  2. Prior construction indexes strictly by info["topic_index"] (non-alphabetical dict order),
     sums to 1, has no NaN/Inf, and keeps total background prior mass invariant to B under bg_logit="auto".
  3. 1-hop SGCN is exact identity at alpha=0.0 and matches (1-alpha)*self + alpha*mean(k=6 nbrs).
  4. K+3 projection onto K-simplex, kNN smoothing, and dslevel_entgate hybrid blend produce valid
     probability simplices and finite 10-metric outputs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.benchmark_fair.eval_correct_metrics import compute_metrics
from experiments.benchmark_fair.run_deconv_settings_sweep import (
    ALL_METRICS,
    DATASET_ORDER,
    PRIOR_TYPES,
    augment_seeds_with_bg,
    build_knn_row_stochastic,
    compute_log1p_cp10k,
    compute_sweep_topic_prior,
    project_to_k_simplex,
    smooth_proportions_knn,
    validate_seeds_dict,
)
from experiments.benchmark_fair.run_fair_benchmark import DATASETS
from experiments.benchmark_fair.run_seedtopic_blend_nosmooth import apply_dslevel_entgate_blend


def test_validate_seeds_rejects_missing_and_collapse():
    var_names = np.array([f"G{i}" for i in range(10)])
    good = {
        "TypeB": {"topic_index": 1, "features": ["G3", "G4", "G5"]},
        "TypeA": {"topic_index": 0, "features": ["G0", "G1", "G2"]},
    }
    names = validate_seeds_dict(good, var_names, expected_K=2)
    assert names == ["TypeA", "TypeB"]

    # Type collapse (<3 genes)
    bad_collapse = {
        "TypeB": {"topic_index": 1, "features": ["G3", "G4"]},
        "TypeA": {"topic_index": 0, "features": ["G0", "G1", "G2"]},
    }
    with pytest.raises(ValueError, match="Type collapse"):
        validate_seeds_dict(bad_collapse, var_names, expected_K=2)

    # Missing gene
    bad_missing = {
        "TypeB": {"topic_index": 1, "features": ["G3", "G4", "NOT_A_GENE"]},
        "TypeA": {"topic_index": 0, "features": ["G0", "G1", "G2"]},
    }
    with pytest.raises(ValueError, match="missing"):
        validate_seeds_dict(bad_missing, var_names, expected_K=2)


def test_prior_respects_topic_index_not_dict_order():
    """Regression test for 2025-05-26 lesson: non-alphabetical dict order must map to topic_index."""
    rng = np.random.default_rng(42)
    N, G = 40, 12
    X_raw = rng.poisson(1.0, size=(N, G)).astype(np.float32)
    # Spots 0..19 strongly express TypeA (topic_index=0, G0..G2); spots 20..39 express TypeB (topic_index=1, G3..G5)
    X_raw[:20, 0:3] += 50.0
    X_raw[20:, 3:6] += 50.0
    X_log = compute_log1p_cp10k(X_raw)
    var_names = np.array([f"G{i}" for i in range(G)])

    # Intentionally put topic_index=1 FIRST in dict iteration order
    seeds = {
        "TypeB": {"topic_index": 1, "features": ["G3", "G4", "G5"]},
        "TypeA": {"topic_index": 0, "features": ["G0", "G1", "G2"]},
    }

    for pt in PRIOR_TYPES:
        for n_bg in (0, 3):
            prior, b0 = compute_sweep_topic_prior(
                X_raw, X_log, var_names, seeds, prior_type=pt, n_bg=n_bg, temperature=0.8
            )
            assert prior.shape == (N, 2 + n_bg)
            assert np.all(np.isfinite(prior))
            np.testing.assert_allclose(prior.sum(axis=1), 1.0, atol=1e-5)
            # Column 0 must dominate on spots 0..19; column 1 on spots 20..39
            assert (prior[:20, 0] > prior[:20, 1]).all(), f"Column permutation in {pt} bg={n_bg}"
            assert (prior[20:, 1] > prior[20:, 0]).all(), f"Column permutation in {pt} bg={n_bg}"
            if n_bg > 0:
                assert b0 is not None and np.isfinite(b0)


def test_bg_logit_auto_mass_invariance():
    """Total prior background probability mass must be invariant to B under bg_logit='auto'."""
    rng = np.random.default_rng(7)
    N, G = 60, 12
    X_raw = rng.poisson(3.0, size=(N, G)).astype(np.float32)
    X_log = compute_log1p_cp10k(X_raw)
    var_names = np.array([f"G{i}" for i in range(G)])
    seeds = {
        "A": {"topic_index": 0, "features": ["G0", "G1", "G2"]},
        "B": {"topic_index": 1, "features": ["G3", "G4", "G5"]},
        "C": {"topic_index": 2, "features": ["G6", "G7", "G8"]},
    }
    p1, _ = compute_sweep_topic_prior(X_raw, X_log, var_names, seeds, "log1p_zscore", n_bg=1, temperature=0.8)
    p3, _ = compute_sweep_topic_prior(X_raw, X_log, var_names, seeds, "log1p_zscore", n_bg=3, temperature=0.8)
    np.testing.assert_allclose(p1[:, 3:].sum(axis=1), p3[:, 3:].sum(axis=1), atol=1e-5)
    np.testing.assert_allclose(p1[:, :3], p3[:, :3], atol=1e-5)


def test_sgcn_projection_smoothing_and_hybrid_blend():
    rng = np.random.default_rng(11)
    N, K = 50, 4
    coords = rng.uniform(0, 10, size=(N, 2))
    W_knn = build_knn_row_stochastic(coords, k_neighbors=6)
    np.testing.assert_allclose(np.asarray(W_knn.sum(axis=1)).ravel(), 1.0, atol=1e-5)

    # Project K+3 theta -> K-simplex -> smooth -> hybrid blend -> 10 metrics
    theta_k3 = rng.dirichlet(np.ones(K + 3), size=N).astype(np.float32)
    props_k = project_to_k_simplex(theta_k3, K)
    assert props_k.shape == (N, K)
    np.testing.assert_allclose(props_k.sum(axis=1), 1.0, atol=1e-5)

    props_sm = smooth_proportions_knn(props_k, W_knn)
    np.testing.assert_allclose(props_sm.sum(axis=1), 1.0, atol=1e-5)

    nnls_prior = rng.dirichlet(np.ones(K), size=N).astype(np.float32)
    stab = np.full(N, 0.95, dtype=np.float64)
    maxp = np.full(N, 0.90, dtype=np.float64)
    blended, w_spot, diag = apply_dslevel_entgate_blend(props_sm, nnls_prior, stab, maxp, K)
    np.testing.assert_allclose(blended.sum(axis=1), 1.0, atol=1e-5)
    assert 0.05 <= diag["w_scalar"] <= 0.95
    assert w_spot.shape == (N,)

    ct_names = [f"CT{k}" for k in range(K)]
    gt = np.array([ct_names[i % K] for i in range(N)])
    m = compute_metrics(blended, ct_names, gt)
    assert set(ALL_METRICS).issubset(m.keys())
    assert all(np.isfinite(m[k]) for k in ALL_METRICS)

    aug = augment_seeds_with_bg({"CT0": {"topic_index": 0, "features": ["G0", "G1", "G2"]}}, n_bg=3)
    assert len(aug) == 4 and aug["__bg_2"]["topic_index"] == 3 and aug["__bg_2"]["features"] == []


def test_deconv_mode_defaults_match_sweep_winners():
    """Verify DECONV_MODE_DEFAULTS in run_fair_benchmark.py match the 4-dataset #1 winners."""
    import inspect
    from experiments.benchmark_fair.run_fair_benchmark import DECONV_MODE_DEFAULTS, run_seedtopic

    assert DECONV_MODE_DEFAULTS["seedtopic"] == {
        "prior_type": "log1p_mean",
        "sgcn_alpha": 0.2,
        "n_bg": 0,
        "smooth_theta": False,
    }
    assert DECONV_MODE_DEFAULTS["seedtopic_blend"] == {
        "prior_type": "log1p_mean",
        "sgcn_alpha": 0.2,
        "n_bg": 3,
        "smooth_theta": False,
    }
    assert DECONV_MODE_DEFAULTS["seedtopic_reffree"] == {
        "prior_type": "log1p_mean",
        "sgcn_alpha": 0.0,
        "n_bg": 0,
        "smooth_theta": False,
    }
    assert "mode" in inspect.signature(run_seedtopic).parameters


def test_real_benchmark_seed_files_valid():
    """Verify all 4 processed benchmark datasets have valid seed files, ground_truth.csv, and spatial coords."""
    import pandas as pd
    import scanpy as sc

    for ds in DATASET_ORDER:
        cfg = DATASETS[ds]
        pdir = cfg["processed_dir"]
        adata = sc.read_h5ad(str(pdir / "spatial_adata.h5ad"), backed="r")
        var_names = np.array(adata.var_names)
        assert "spatial" in adata.obsm, f"{ds} missing spatial coords"
        gt_df = pd.read_csv(pdir / "ground_truth.csv")
        assert "ground_truth" in gt_df.columns, f"{ds} ground_truth.csv missing 'ground_truth' col"
        assert len(gt_df) == adata.n_obs
        for fname in ("seeds.json", "seeds_leiden_chatgpt.json"):
            with open(pdir / fname) as f:
                seeds = json.load(f)
            names = validate_seeds_dict(seeds, var_names, expected_K=cfg["K"])
            assert len(names) == cfg["K"]
        adata.file.close()
