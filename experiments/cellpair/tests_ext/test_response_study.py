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
    sw = rs.swap_ligand_sets(np.array([0]), np.array([0]), A_L, A_R, lg, det, 5)
    assert [x.tolist() for x in sw] == [[2]]
    # set {l0, l2} with receptors {r0}: candidates exclude l0, l2 (members), l1 (cognate to
    # r0), l3 (shares gene A); a fifth ligand l4 is the only candidate for both members
    A_L5 = np.vstack([A_L, np.zeros((1, 3))])
    lg5 = lg + [{"E"}]
    sw = rs.swap_ligand_sets(np.array([0, 2]), np.array([0]), A_L5, A_R, lg5,
                             np.append(det, .3), 5)
    assert [x.tolist() for x in sw] == [[4, 4]]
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


def test_nichenet_targets_pool_all_program_ligands():
    nn = pd.DataFrame({"ligand": ["A", "A", "B", "C", "B"], "target": ["t1", "t2", "t2", "t3", "R1"],
                       "weight": [0.5, 0.1, 0.3, 0.9, 5.0]})
    got = rs.nichenet_targets_for(np.array(["A", "B_C"]), nn, {"t1", "t2", "t3", "R1"}, {"R1"})
    assert got == ["t3", "t1", "t2"]                     # t2 = 0.1 + 0.3; R1 is an LR gene
    assert rs.nichenet_targets_for("A", nn, {"t1", "t2"}, set()) == ["t1", "t2"]


def _toy_units(effect: float, seed: int, program: bool = False):
    """Receivers with receptor r0; targets t0..t11 rise with exposure to l0 (or, for the
    program, to l0 or l2) only in R+ receivers."""
    rng = np.random.default_rng(seed)
    n, n_g = 6000, 60
    coords = rng.uniform(0, 60, (n, 2))
    from sklearn.neighbors import NearestNeighbors
    idx = NearestNeighbors(n_neighbors=7).fit(coords).kneighbors(coords)[1][:, 1:]
    src, dst = np.repeat(np.arange(n), 6), idx.ravel()
    ct = rng.integers(0, 3, n)
    L = rng.poisson(0.4 if not program else 0.15, (n, 4)).astype(np.float32)
    R = rng.poisson(0.5, (n, 2)).astype(np.float32)
    drive = (L[:, [0, 2]] >= 1).any(1) if program else L[:, 0] >= 1
    E = rs.exposure(drive.astype(float), src, dst, n)
    rate = np.ones((n, n_g))
    rate[:, :12] *= np.exp(effect * E * (R[:, 0] >= 1))[:, None]
    T = rng.poisson(rate * 2.0).astype(np.float32)
    X = log_norm(sparse.csr_matrix(T))
    mu, sd = gene_moments(X)
    decile = pd.qcut(np.argsort(np.argsort(mu)), 10, labels=False)
    A_L = np.zeros((4, 3)); A_R = np.zeros((2, 3))
    A_L[0, 0] = A_R[0, 0] = 1           # l0-r0
    A_L[1, 1] = A_R[1, 1] = 1           # l1-r1
    A_L[2, 2] = A_R[0, 2] = 1           # l2-r0
    strata, blocks, s_codes = rs.strata_and_blocks(ct, np.zeros(n, int), coords, src, dst, 3)
    u = SimpleNamespace(
        X=X, mu=mu, sd=sd, decile=decile, pool=np.arange(12, n_g), L=L, R=R, A_L=A_L, A_R=A_R,
        ct=ct, n_types=3, strata=strata, clusters=blocks, loglib=np.log1p(T.sum(1)),
        nb_src=src, nb_dst=dst, pl_dst=rs.placebo_dst(src, dst, s_codes, ct, blocks, 7),
        lig_genes=[{"a"}, {"b"}, {"c"}, {"d"}], sender_ratio=None)
    if program:
        tests = [rs.make_test("prog0", [0, 2], [0, 0], np.arange(12), label=True),
                 rs.make_test("prog1", [1], [1], np.arange(12, 24), label=False)]
    else:
        tests = [rs.make_test("l0_r0", 0, 0, np.arange(12), label=True),
                 rs.make_test("l1_r1", 1, 1, np.arange(12, 24), label=False)]
    return u, tests


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(rs, "N_GENESET", 40)
    monkeypatch.setattr(rs, "N_LIGSWAP", 2)
    monkeypatch.setattr(rs, "MIN_RPOS", 50)
    monkeypatch.setattr(rs, "MIN_EXPOSED", 50)


def test_analyse_detects_planted_and_not_null(small):
    rng = np.random.default_rng(0)
    df, _, pl = rs.analyse(*_toy_units(1.0, 0), rng)
    assert df.loc[0, "eligible"] and df.loc[0, "z"] > 5
    assert df.loc[0, "p_nc1"] < 0.05
    assert abs(df.loc[1, "z"]) < 3                       # targets of pair 1 do not respond
    assert df.loc[0, "z_nc3"] < df.loc[0, "z"] - 3        # placebo neighbours lose the signal
    assert pl["nc1"].shape == (2, 40)
    assert df["label"].tolist() == [True, False]
    zs = [rs.analyse(*_toy_units(0.0, s), rng)[0].loc[0, "z"] for s in range(1, 4)]
    assert max(abs(z) for z in zs) < 3.5


def test_program_exposure_pools_ligands(small):
    """Response driven by l0 OR l2: the program test (ligand set {l0, l2}) recovers more
    signal than the single pair l0-r0 on the same data."""
    rng = np.random.default_rng(0)
    u, tests = _toy_units(1.0, 0, program=True)
    df, _, _ = rs.analyse(u, tests + [rs.make_test("l0_r0", 0, 0, np.arange(12))], rng)
    assert df.loc[0, "n_ligands"] == 2 and df.loc[0, "n_receptors"] == 1
    assert df.loc[0, "z"] > 5 and df.loc[0, "z"] > df.loc[2, "z"] + 1
    assert abs(df.loc[1, "z"]) < 3
    u.R[:, 1] = 1.0                                       # receptor r1 everywhere: no R- units
    df, _, _ = rs.analyse(u, tests, rng)
    assert df.loc[0, "eligible"] and not df.loc[1, "eligible"] and df.loc[1, "n_rneg"] == 0


def test_run_writes_both_levels(small, tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "git_commit", lambda: "test")
    u, tests = _toy_units(1.0, 0)
    rs.run("toy", u, {"program": tests, "pair": tests}, {"x": 1}, tmp_path)
    import json
    s = json.loads((tmp_path / "toy" / "summary.json").read_text())
    assert s["design_revision"] == 1 and s["primary_level"] == "program"
    assert set(s) >= {"program", "pair"} and s["program"]["n_eligible"] == 2
    assert sorted(f.name for f in (tmp_path / "toy").iterdir()) == [
        "pairs.csv", "placebo_pairs.npz", "placebo_programs.npz", "programs.csv",
        "summary.json"]
