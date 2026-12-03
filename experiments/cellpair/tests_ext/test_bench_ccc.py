"""Unit tests for the published-method benchmark (bench_ccc_*.py); seededntm environment."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import bench_ccc as bc  # noqa: E402
import bench_ccc_analyse as ba  # noqa: E402
import bench_ccc_tools as bt  # noqa: E402


def test_program_sum_case_insensitive_and_program_index():
    lr = pd.DataFrame({"ligand": ["L.l0", "L.l1", "L.l2"], "receptor": ["R.r0", "R.r1", "R.r2"],
                       "program": [1, 0, 1]})
    ps = pd.DataFrame({"source": ["a", "a", "b"], "target": ["b", "b", "a"],
                       "ligand": ["L.L0", "L.L2", "L.L1"], "receptor": ["R.R0", "R.R2", "R.R1"],
                       "score": [1.0, 2.0, 5.0]})
    V = bt.program_sum(ps, lr, {"a": 0, "b": 1}, 2, 2)
    assert V[0, 1, 1] == 3.0 and V[1, 0, 0] == 5.0 and V.sum() == 8.0


def test_program_sum_rejects_case_collision():
    lr = pd.DataFrame({"ligand": ["L.a", "L.A"], "receptor": ["R.x", "R.x"], "program": [0, 0]})
    with pytest.raises(ValueError):
        bt.program_sum(pd.DataFrame(columns=["source", "target", "ligand", "receptor", "score"]),
                       lr, {}, 1, 1)


def test_commot_cluster_matches_brute_force():
    rng = np.random.default_rng(0)
    n, S = 30, 3
    M = sparse.random(n, n, density=0.3, random_state=1, format="csr")
    ct = rng.integers(0, S, n)
    m = rng.random(n) < 0.7
    got = bt.commot_cluster(M, ct, m, S)
    D = M.toarray()
    for s in range(S):
        for r in range(S):
            i = np.flatnonzero(m & (ct == s))
            j = np.flatnonzero(m & (ct == r))
            want = D[np.ix_(i, j)].mean() if len(i) and len(j) else np.nan
            assert np.isclose(got[s, r], want, equal_nan=True)


def test_type_mask_min_cells():
    ct = np.array([0] * bt.MIN_CELLS + [1] * (bt.MIN_CELLS - 1))
    m = bt.type_mask(ct, 3)
    assert m[0, 0] and not m[0, 1] and not m[1, 0] and not m[2, 2]


def test_normalised_zero_lib():
    import anndata as ad
    a = ad.AnnData(sparse.csr_matrix(np.array([[2.0, 0.0], [0.0, 0.0]], np.float32)))
    a.obs["lib"] = [4.0, 0.0]
    b = bt.normalised(a, log=False)
    assert np.allclose(b.X.toarray(), [[5000.0, 0.0], [0.0, 0.0]])
    a.X = sparse.csr_matrix(np.array([[2.0, 0.0], [1.0, 0.0]], np.float32))
    with pytest.raises(ValueError):
        bt.normalised(a, log=False)


def test_collect_cellchat(tmp_path):
    meta = {"n_units": 2, "n_groups": 2, "type_names": ["a", "b"], "program_names": ["P0"]}
    pd.DataFrame({"u": [1, 1], "g": [0, 0], "s": [0, 1], "r": [1, 1], "d": [0, 0],
                  "value": [0.5, 0.0]}).to_csv(tmp_path / "native_long.csv.gz", index=False)
    V = bt.collect_cellchat(meta, tmp_path)
    assert V.shape == (2, 2, 2, 2, 1) and V[1, 0, 0, 1, 0] == 0.5 and V[1, 0, 1, 1, 0] == 0.0
    assert np.isnan(V[0]).all() and np.isfinite(V).sum() == 2


def test_native_tests_planted_difference():
    rng = np.random.default_rng(0)
    U, G, S, D = 8, 2, 2, 2
    meta = {"n_units": U, "n_groups": G, "type_names": ["a", "b"], "program_names": ["P0", "P1"],
            "niches": [0], "ref": 1}
    V = rng.uniform(1.0, 1.1, (U, G, S, S, D))
    V[:, 0, 0, 1, 1] *= 3.0
    V[:, :, 1, 1, 0] = np.nan
    df = ba.native_tests(meta, V)
    assert len(df) == S * S * D - 1
    best = df.sort_values("p").iloc[0]
    assert (best.s, best.r, best.d) == (0, 1, 1) and best.effect > 0
    assert np.isclose(best.effect, np.log(3.0), atol=0.1)


def test_native_tests_rejects_wrong_shape():
    meta = {"n_units": 2, "n_groups": 2, "type_names": ["a"], "program_names": ["P0"],
            "niches": [0], "ref": 1}
    with pytest.raises(ValueError):
        ba.native_tests(meta, np.ones((2, 2, 1, 1, 2)))


MODES_BY_LENGTH = sorted(ba.MODES, key=len, reverse=True)


def _summary(root, est, sc, seed, n_calls, n_false, true_called):
    mode = next(m for m in MODES_BY_LENGTH if est.endswith("_" + m))
    tool = est[: -len(mode) - 1]
    d = root / f"sim_{sc}_s{seed}" / est
    d.mkdir(parents=True)
    d.joinpath("summary.json").write_text(json.dumps({
        "tool": tool, "mode": mode, "info": {"scenario": sc, "seed": seed},
        "tool_info": {"runtime_s": 1.0},
        "evaluation": {"n_tests": 10, "n_calls": n_calls, "n_false": n_false,
                       "fdp": n_false / max(n_calls, 1), "n_true": 1, "n_true_tested": 1,
                       "n_true_called": true_called, "t_true": 1.0, "C_nc_tests": 0,
                       "C_nc_calls": 0}}))


def test_futility_ignores_model_free_plugin(tmp_path):
    for est in bc.FUTILITY_ESTIMATORS:
        for seed in bc.SEEDS[:2]:
            _summary(tmp_path, est, "null", seed, 3, 3, 0)
    for seed in bc.SEEDS:
        _summary(tmp_path, "model_free_plugin", "null", seed, 0, 0, 0)
    assert bc.futility(tmp_path)


def test_futility_continues_while_one_estimator_open(tmp_path):
    for est in bc.FUTILITY_ESTIMATORS[1:]:
        for seed in bc.SEEDS[:2]:
            _summary(tmp_path, est, "null", seed, 3, 3, 0)
    _summary(tmp_path, bc.FUTILITY_ESTIMATORS[0], "null", bc.SEEDS[0], 3, 3, 0)
    assert not bc.futility(tmp_path)


def test_runs_parses_estimator_names(tmp_path):
    for est in bc.ESTIMATORS:
        _summary(tmp_path, est, "contact_16", 10, 2, 0, 1)
    assert set(bc.runs(tmp_path).estimator) == set(bc.ESTIMATORS)


META_TRUTH = {"type_names": ["a", "b", "c", "d"], "program_names": ["P0", "P1"],
              "truth_C": {"true": [[2, 0, 1]], "affected": []}}


def test_recv_truth():
    t, aff = ba.recv_truth(META_TRUTH, "truth_C")
    assert t == {(-1, 0, 1)}
    assert aff == {(-1, r, d) for r in (0, 2) for d in (0, 1)} - t


def test_adjacency_truth_unordered():
    t, aff = ba.adjacency_truth(META_TRUTH, "truth_C")
    assert t == {(2, 0, -1)}
    assert (3, 2, -1) in aff and (1, 0, -1) in aff and (3, 1, -1) not in aff and t.isdisjoint(aff)


def test_native_recv_tests_shape_and_rows():
    rng = np.random.default_rng(1)
    meta = {"n_units": 8, "n_groups": 2, "type_names": ["a", "b", "c"],
            "program_names": ["P0", "P1"], "niches": [0], "ref": 1}
    V = rng.uniform(1.0, 1.1, (8, 2, 3, 2))
    V[:, 0, 2, 1] *= 2.0
    df = ba.native_recv_tests(meta, V)
    assert len(df) == 6 and (df.s == -1).all()
    best = df.sort_values("p").iloc[0]
    assert (best.r, best.d) == (2, 1)
    with pytest.raises(ValueError):
        ba.native_recv_tests(meta, np.ones((8, 2, 3, 3, 2)))


def test_adjacency_tests_maps_names_and_keeps_disease_niches():
    meta = {"type_names": ["a", "b", "c"], "group_names": ["N1", "reference", "other"],
            "niches": [0]}
    adj = pd.DataFrame({"niche": ["N1", "reference", "N1"], "ct1": ["a", "c", "c"],
                        "ct2": ["c", "a", "b"], "p-value": [0.01, 0.02, 0.5],
                        "q-value": [0.03, 0.04, 0.9], "log2fc": [1.5, 2.0, 0.1],
                        "enrichment": [True, True, False]})
    df = ba.adjacency_tests(meta, adj)
    assert len(df) == 2 and set(df.niche) == {0}
    assert list(zip(df.s, df.r)) == [(2, 0), (2, 1)] and list(df.call) == [True, False]
    adj.loc[0, "ct1"] = "zzz"
    with pytest.raises(ValueError):
        ba.adjacency_tests(meta, adj)
