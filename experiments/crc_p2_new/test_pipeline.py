#!/usr/bin/env python
"""Unit tests for the CRC P2 whole-section pipeline (env: seededntm).

Synthetic tests always run. Processed-data tests run only after prepare_data.py has produced
data/processed/crc_p2_cells/ (run_all.sh calls this file right after prepare_data.py).

Usage:
    python -m pytest -q experiments/crc_p2_new/test_pipeline.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import evaluate as E

sys.path.insert(0, str(C.PROJECT_ROOT))

needs_processed = pytest.mark.skipif(not C.SEEDS_PATH.exists(), reason="processed data not built yet")


# ---------------------------------------------------------------- synthetic

def test_target_types_follow_topic_index_not_dict_order():
    seeds = {"Zeta": {"features": ["a"], "topic_index": 0},
             "Alpha": {"features": ["b"], "topic_index": 2},
             "Mid": {"features": ["c"], "topic_index": 1}}
    assert C.target_types_from_seeds(seeds) == ["Zeta", "Mid", "Alpha"]


def test_type_collapse_detection():
    tt = ["A", "B"]
    good = {"A": {"features": ["g1", "g2", "g3"], "topic_index": 0},
            "B": {"features": ["g4", "g5", "g6"], "topic_index": 1}}
    var = ["g1", "g2", "g3", "g4", "g5", "g6"]
    assert C.type_collapse_problems(good, tt, var) == []
    assert C.type_collapse_problems({"A": good["A"]}, tt, var)
    short = {"A": good["A"], "B": {"features": ["g4", "g5"], "topic_index": 1}}
    assert C.type_collapse_problems(short, tt, var)
    assert C.type_collapse_problems(good, tt, var[:-1])


def test_reorder_and_validate():
    P = np.array([[0.2, 0.8], [0.6, 0.4]])
    out = C.reorder_columns(P, ["B", "A"], ["A", "B"])
    np.testing.assert_allclose(out, P[:, ::-1])
    C.validate_proportions("x", out, ["A", "B"], 2, ["A", "B"])
    with pytest.raises(AssertionError):
        C.validate_proportions("x", out, ["B", "A"], 2, ["A", "B"])
    with pytest.raises(AssertionError):
        C.reorder_columns(P, ["B", "C"], ["A", "B"])


def test_hungarian_recovers_permutation():
    rng = np.random.default_rng(0)
    K = 6
    true_perm = rng.permutation(K)
    score = rng.uniform(0, 0.2, size=(K, K))
    score[true_perm, np.arange(K)] = 1.0
    np.testing.assert_array_equal(E.hungarian_map(score), true_perm)


def test_spearman_matrix_matches_scipy():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1)
    P = rng.random((300, 3))
    P[:50, 0] = 0.0
    S = rng.random((300, 2))
    M = E.spearman_matrix(P, S)
    for i in range(3):
        for j in range(2):
            assert M[i, j] == pytest.approx(spearmanr(P[:, i], S[:, j]).statistic, abs=1e-10)


def test_morans_i_signs():
    side = 30
    xx, yy = np.meshgrid(np.arange(side), np.arange(side))
    coords = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    W, _ = E.knn_weights(coords, 4)
    smooth = coords[:, 0].copy()
    checker = ((xx + yy) % 2).ravel().astype(float)
    rng = np.random.default_rng(2)
    assert E.morans_i(smooth, W) > 0.8
    assert E.morans_i(checker, W) < -0.5
    assert abs(E.morans_i(rng.random(side * side), W)) < 0.1


def test_jsd_and_entropy_bounds():
    P = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert E.mean_jsd(P, P) == pytest.approx(0.0, abs=1e-9)
    assert E.mean_jsd(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])) == pytest.approx(1.0, abs=1e-6)
    H = E.normalised_entropy(P)
    assert H[0] == pytest.approx(0.0, abs=1e-6) and H[1] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------- processed data

@needs_processed
def test_seeds_and_reference_consistent():
    import anndata as ad
    seeds = C.load_seeds(C.SEEDS_PATH)
    tt = C.target_types_from_seeds(seeds)
    assert tt == sorted(tt), "topic_index must follow alphabetical order (canonical CRC recipe)"
    assert tt == ["Epithelial", "Immune", "Stromal"]
    assert all(len(info["features"]) == C.N_SEED_GENES for info in seeds.values())
    st = ad.read_h5ad(C.SPATIAL_PATH, backed="r")
    assert C.type_collapse_problems(seeds, tt, st.var_names) == []
    assert st.n_vars == C.N_HVG
    assert st.obs_names.is_unique
    assert "spatial" in st.obsm
    ref = ad.read_h5ad(C.REFERENCE_PATH, backed="r")
    assert sorted(ref.obs[C.CELL_TYPE_KEY].astype(str).unique()) == tt
    assert ref.obs[C.CELL_TYPE_KEY].value_counts().min() >= C.MIN_TYPE_CELLS
    assert not set(ref.obs[C.CELL_TYPE_KEY].astype(str)) & set(C.EXCLUDED_TYPES)
    prov = json.load(open(C.PROVENANCE_PATH))
    assert prov["target_types"] == tt and prov["K"] == len(tt)


@needs_processed
def test_prior_and_representation_on_subsample():
    import anndata as ad
    from experiments.benchmark_fair.run_fair_benchmark import SEEDTOPIC_CONFIG
    from experiments.run_seedtopic import compute_representation
    from seededntm.util import compute_topic_prior

    assert SEEDTOPIC_CONFIG["representation"] == "idf_lev_seed_spec"
    assert SEEDTOPIC_CONFIG["prior_mode"] == "standard"
    seeds = C.load_seeds(C.SEEDS_PATH)
    K = len(seeds)
    st = ad.read_h5ad(C.SPATIAL_PATH, backed="r")
    idx = np.sort(np.random.default_rng(0).choice(st.n_obs, size=min(3000, st.n_obs), replace=False))
    sub = st[idx].to_memory()
    assert np.asarray(sub.X.sum(axis=1)).min() > 0, "zero-count cells should have been dropped"

    prior = compute_topic_prior(sub, seeds, temperature=SEEDTOPIC_CONFIG["temperature"])
    assert prior.shape == (sub.n_obs, K)
    # compute_topic_prior rounds each entry to 4 decimals, so a row can deviate by up to K * 5e-5
    np.testing.assert_allclose(prior.sum(axis=1), 1.0, atol=K * 5e-5 + 1e-9)
    # column k must be built from the seeds of the type with topic_index k
    from scipy.special import softmax
    scores = np.zeros((sub.n_obs, K))
    for ct, info in seeds.items():
        scores[:, info["topic_index"]] = np.asarray(sub[:, info["features"]].X.sum(axis=1)).ravel() / len(info["features"])
    expected = softmax(scores / SEEDTOPIC_CONFIG["temperature"], axis=1)
    np.testing.assert_allclose(prior, expected, atol=5e-5 + 1e-9)

    rep = compute_representation(sub.X, np.array(sub.var_names), seeds, SEEDTOPIC_CONFIG["representation"], K)
    assert rep.shape[0] == sub.n_obs
    assert np.isfinite(np.asarray(rep)).all()


@needs_processed
def test_reffree_seeds_if_present():
    if not C.SEEDS_REFFREE_PATH.exists():
        pytest.skip("reference-free seeds not derived")
    import anndata as ad
    seeds = C.load_seeds(C.SEEDS_REFFREE_PATH)
    tt = C.load_target_types()
    assert C.target_types_from_seeds(seeds) == tt
    st = ad.read_h5ad(C.SPATIAL_PATH, backed="r")
    assert C.type_collapse_problems(seeds, tt, st.var_names) == []
