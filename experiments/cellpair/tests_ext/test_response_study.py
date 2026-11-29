"""Unit tests for response_study (pre-registered receiver-response estimator)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import response_study as rs  # noqa: E402
from nichenet_targets import gene_moments, log_norm  # noqa: E402


def test_demeaned_ols_equals_dummy_ols_and_cluster_se():
    rng = np.random.default_rng(0)
    n, G = 600, 5
    g = rng.integers(0, G, n)
    X = rng.normal(size=(n, 3))
    y = X @ [0.5, -1.0, 2.0] + g * 0.7 + rng.normal(size=n)
    b, se, _ = rs.ols_cluster(rs.demean(X, g), rs.demean(y, g), cl := rng.integers(0, 30, n), 2)
    D = np.eye(G)[g]
    full = np.column_stack([X, D])
    coef = np.linalg.lstsq(full, y, rcond=None)[0]
    np.testing.assert_allclose(b[0], coef[2], rtol=1e-8)
    # CR1 sandwich on the demeaned regression, written out
    Xd, yd = rs.demean(X, g), rs.demean(y, g)
    inv = np.linalg.inv(Xd.T @ Xd)
    e = yd - Xd @ (inv @ Xd.T @ yd)
    meat = sum(np.outer(Xd[cl == c].T @ e[cl == c], Xd[cl == c].T @ e[cl == c])
               for c in np.unique(cl))
    Gc = len(np.unique(cl))
    V = inv @ meat @ inv * Gc / (Gc - 1) * (n - 1) / (n - 3)
    np.testing.assert_allclose(se[0], np.sqrt(V[2, 2]), rtol=1e-8)
    bc, sec, _ = rs.ols_cluster(Xd, yd, cl, [1.0, 0.0, 1.0])
    c = np.array([1.0, 0.0, 1.0])
    np.testing.assert_allclose(bc[0], c @ (inv @ Xd.T @ yd), rtol=1e-8)
    np.testing.assert_allclose(sec[0], np.sqrt(c @ V @ c), rtol=1e-8)


def test_exposure_and_niche():
    src = np.array([0, 0, 1, 1, 2])
    dst = np.array([1, 2, 0, 2, 0])
    Lb = np.array([1.0, 0.0, 1.0])
    np.testing.assert_allclose(rs.exposure(Lb, src, dst, 3), [0.5, 1.0, 1.0])
    ct = np.array([0, 1, 1])
    np.testing.assert_allclose(rs.niche_shares(ct, src, dst, 3, 2), [[0, 1], [.5, .5], [1, 0]])


def test_matched_sets_swaps_bh():
    rng = np.random.default_rng(1)
    decile = np.repeat(np.arange(10), 20)
    pool = np.arange(200)
    genes = np.array([0, 1, 25, 199])
    for s in rs.matched_gene_sets(genes, decile, pool, 5, rng):
        assert sorted(decile[s]) == sorted(decile[genes]) and len(set(s)) == 4
    A_L = np.zeros((4, 3)); A_R = np.zeros((2, 3))
    A_L[0, 0] = A_R[0, 0] = 1        # pair 0: l0-r0
    A_L[1, 1] = A_R[0, 1] = 1        # pair 1: l1-r0 (cognate to r0 -> excluded)
    A_L[2, 2] = A_R[1, 2] = 1
    lg = [{"A"}, {"B"}, {"C"}, {"A", "D"}]   # l3 shares gene A with l0 -> excluded
    det = np.array([.1, .1, .2, .1])
    assert rs.swap_ligands(0, 0, A_L, A_R, lg, det, 5).tolist() == [2]
    np.testing.assert_allclose(rs.bh(np.array([0.01, 0.04, 0.03, np.nan])),
                               [0.03, 0.04, 0.04, np.nan])


def test_placebo_preserves_neighbour_type_sample_block():
    rng = np.random.default_rng(2)
    n = 400
    coords = rng.uniform(0, 10, (n, 2))
    ct = rng.integers(0, 3, n)
    sample = (coords[:, 0] > 5).astype(int)
    src = np.repeat(np.arange(n), 3)
    dst = rng.integers(0, n, len(src))
    st, blocks, s_codes = rs.strata_and_blocks(ct, sample, coords, src, dst, 3)
    pl = rs.placebo_dst(src, dst, s_codes, ct, blocks, 0)
    np.testing.assert_array_equal(ct[pl], ct[dst])
    np.testing.assert_array_equal(s_codes[pl], s_codes[dst])
    np.testing.assert_array_equal(blocks[pl], blocks[dst])
    assert (pl != dst).mean() > 0.5


def _toy_units(effect: float, seed: int):
    """Receivers with receptor r0; targets t0..t11 rise with ligand exposure only in R+."""
    rng = np.random.default_rng(seed)
    n, n_g = 6000, 60
    coords = rng.uniform(0, 60, (n, 2))
    from sklearn.neighbors import NearestNeighbors
    idx = NearestNeighbors(n_neighbors=7).fit(coords).kneighbors(coords)[1][:, 1:]
    src, dst = np.repeat(np.arange(n), 6), idx.ravel()
    ct = rng.integers(0, 3, n)
    L = rng.poisson(0.4, (n, 4)).astype(np.float32)
    R = rng.poisson(0.5, (n, 2)).astype(np.float32)
    E = rs.exposure((L[:, 0] >= 1).astype(float), src, dst, n)
    rate = np.ones((n, n_g))
    rate[:, :12] *= np.exp(effect * E * (R[:, 0] >= 1))[:, None]
    T = rng.poisson(rate * 2.0).astype(np.float32)
    X = log_norm(sparse.csr_matrix(T))
    mu, sd = gene_moments(X)
    decile = pd.qcut(np.argsort(np.argsort(mu)), 10, labels=False)
    A_L = np.eye(4)[:, :2]
    A_R = np.eye(2)
    strata, blocks, s_codes = rs.strata_and_blocks(ct, np.zeros(n, int), coords, src, dst, 3)
    return SimpleNamespace(
        X=X, mu=mu, sd=sd, decile=decile, pool=np.arange(12, n_g), L=L, R=R, A_L=A_L, A_R=A_R,
        lig=np.array([0, 1]), rec=np.array([0, 1]), pairs=np.array([0, 1]),
        pair_names=["l0_r0", "l1_r1"], targets=[np.arange(12), np.arange(12, 24)], ct=ct,
        n_types=3, strata=strata, clusters=blocks, loglib=np.log1p(T.sum(1)), nb_src=src,
        nb_dst=dst, pl_dst=rs.placebo_dst(src, dst, s_codes, ct, blocks, 7),
        lig_genes=[{"a"}, {"b"}, {"c"}, {"d"}], label=np.array([True, False]), controls=None,
        sender_ratio=None)


def test_analyse_detects_planted_and_not_null(monkeypatch):
    monkeypatch.setattr(rs, "N_GENESET", 40)
    monkeypatch.setattr(rs, "N_LIGSWAP", 2)
    monkeypatch.setattr(rs, "MIN_RPOS", 50)
    monkeypatch.setattr(rs, "MIN_EXPOSED", 50)
    rng = np.random.default_rng(0)
    df, _, pl = rs.analyse(_toy_units(1.0, 0), rng)
    assert df.loc[0, "eligible"] and df.loc[0, "z"] > 5
    assert df.loc[0, "p_nc1"] < 0.05
    assert abs(df.loc[1, "z"]) < 3                       # targets of pair 1 do not respond
    assert df.loc[0, "z_nc3"] < df.loc[0, "z"] - 3        # placebo neighbours lose the signal
    assert pl["nc1"].shape == (2, 40)
    zs = [rs.analyse(_toy_units(0.0, s), rng)[0].loc[0, "z"] for s in range(1, 4)]
    assert max(abs(z) for z in zs) < 3.5
