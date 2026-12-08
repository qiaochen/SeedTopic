import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ttest_1samp

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import crc_response_topic_study as rt  # noqa: E402

USED_SEEDS = (
    set(range(0, 15)) | set(range(20, 25)) | set(range(30, 35)) | set(range(40, 55))
    | set(range(60, 65)) | set(range(70, 75)) | set(range(80, 85))
    | set(range(95, 105)) | set(range(110, 115))
)


def test_seeds_fresh_and_canonical_constants():
    assert not set(rt.SEEDS) & USED_SEEDS
    assert rt.SMOKE_SEED not in USED_SEEDS | set(rt.SEEDS)
    assert rt.EARLY_STOP_MIN_CELLS == 50_000
    assert rt.FDR_CALL == 0.05
    assert rt.POWER_SCENARIO in rt.SIGNAL_SCENARIOS


def test_ols_interaction_matches_explicit_dummies():
    rng = np.random.default_rng(0)
    n = 600
    fe = rng.integers(0, 8, size=n)
    E = rng.normal(0, 1, size=n)
    R = rng.normal(0, 1, size=n)
    covs = rng.normal(0, 1, size=(n, 3))
    fe_eff = rng.normal(0, 2, size=8)[fe]
    # True standardized interaction ~ 0.35
    y = 0.5 * E - 0.4 * R + 0.35 * E * R + covs @ np.array([0.2, -0.3, 0.1]) + fe_eff + rng.normal(0, 0.5, size=n)

    g = rt.ols_interaction_gamma(y, E, R, covs, fe)

    # Compare against explicit dummy-variable OLS on standardized y, E, R
    ez = (E - E.mean()) / E.std()
    rz = (R - R.mean()) / R.std()
    yz = (y - y.mean()) / y.std()
    dummies = np.column_stack([(fe == k).astype(float) for k in range(8)])
    X = np.column_stack([ez * rz, ez, rz, covs, dummies])
    beta, *_ = np.linalg.lstsq(X, yz, rcond=None)
    assert np.isclose(g, beta[0], atol=1e-10)
    assert g > 0.15


def test_ols_interaction_zero_under_niche_and_intrinsic_confounding():
    rng = np.random.default_rng(1)
    n = 5000
    fe = rng.integers(0, 10, size=n)
    field = rng.normal(0, 1, size=n)
    state = rng.normal(0, 1, size=n)
    E = 1.5 * field + rng.normal(0, 0.5, size=n)
    R = 1.5 * state + rng.normal(0, 0.5, size=n)
    y = 1.2 * field + 1.2 * state + rng.normal(0, 0.5, size=n)
    g = rt.ols_interaction_gamma(y, E, R, np.zeros((n, 0)), fe)
    assert abs(g) < 0.05


def test_patient_t_test_matches_scipy():
    vals = np.array([0.08, 0.12, 0.05, 0.15, 0.09, 0.11, np.nan])
    r = rt.patient_t_test(vals, min_patients=6)
    ref = ttest_1samp(vals[:6], 0.0, alternative="greater")
    assert r["tested"] and r["n_patients"] == 6 and r["n_pos"] == 6
    assert np.isclose(r["t"], ref.statistic) and np.isclose(r["p"], ref.pvalue)
    # Below min_patients -> not tested
    r2 = rt.patient_t_test(vals[:5], min_patients=6)
    assert not r2["tested"]


def test_paracrine_graphs_exclude_self_and_respect_ring():
    coords = np.array([[0.0, 0.0], [10.0, 0.0], [30.0, 0.0], [100.0, 0.0],
                       [0.0, 0.0], [20.0, 0.0]])
    sample = np.array(["s1", "s1", "s1", "s1", "s2", "s2"])
    Wp, Wr = rt.build_paracrine_graphs(coords, sample, r_max=50.0, r_ring_min=15.0)
    assert (Wp.diagonal() == 0).all() and (Wr.diagonal() == 0).all()
    # Cell 0 in s1: within 50 um are cells 1 (10 um) and 2 (30 um); in ring (15, 50] only cell 2
    assert np.isclose(Wp[0, 1], 0.5) and np.isclose(Wp[0, 2], 0.5) and Wp[0, 3] == 0.0
    assert Wr[0, 1] == 0.0 and np.isclose(Wr[0, 2], 1.0)
    # Cross-sample edge forbidden
    assert Wp[0, 4] == 0.0 and Wp[4, 5] == 1.0


def test_permute_within_group_preserves_multiset():
    rng = np.random.default_rng(2)
    E = rng.normal(size=(100, 4))
    grp = np.repeat(np.arange(5), 20)
    Ep = rt.permute_within_group(E, grp, seed=7)
    for g in range(5):
        m = grp == g
        assert np.allclose(np.sort(E[m, 0]), np.sort(Ep[m, 0]))
    assert not np.allclose(E, Ep)


def test_model_free_target_scoring_recovers_signal():
    rng = np.random.default_rng(3)
    N, G = 400, 40
    Y = rng.poisson(2.0, size=(N, G)).astype(np.float32)
    Y[:200, :20] += rng.poisson(6.0, size=(200, 20)).astype(np.float32)
    lib = Y.sum(1) + 100.0
    vocab = [f"G{i}" for i in range(G)]
    seeds = {
        "PW0": {"topic_index": 0, "features": vocab[:20]},
        "PW1": {"topic_index": 1, "features": vocab[20:40]},
    }
    sc = rt.score_model_free_targets(sparse.csr_matrix(Y), lib, vocab, seeds)
    assert sc.shape == (N, 2)
    assert sc[:200, 0].mean() > sc[200:, 0].mean() + 1.0


def test_verdicts_pass_and_futility():
    def _mk(rows):
        base = {"n_tests": 100, "n_calls": 0, "n_false": 0, "fdp": 0.0,
                "n_true": 0, "n_true_tested": 0, "n_true_called": 0,
                "power": None, "perm_calls": 0}
        return pd.DataFrame([{**base, **r} for r in rows])

    ok = []
    for sc in rt.SCENARIOS:
        for s in rt.SEEDS:
            for e in rt.ESTIMATORS:
                r = {"scenario": sc, "seed": s, "estimator": e}
                if sc in rt.SIGNAL_SCENARIOS:
                    r.update({"n_calls": 3, "n_true": 3, "n_true_tested": 3,
                              "n_true_called": 3, "power": 1.0})
                ok.append(r)
    v = rt.verdicts(_mk(ok))
    assert all(x["usable"] and not x["futile"] for x in v.values())

    # 2 null seeds with calls -> futile for that estimator
    bad = [{"scenario": "spillover", "seed": s, "estimator": "seedtopic", "n_calls": 1}
           for s in rt.SEEDS[:2]]
    v2 = rt.verdicts(_mk(bad))
    assert v2["seedtopic"]["futile"] and not v2["model_free"]["futile"]

    # 3 signal_med seeds with 0 power -> max reachable = 2/5 = 0.4 < 0.5 -> futile
    low = [{"scenario": "signal_med", "seed": s, "estimator": e, "power": 0.0, "n_true": 3}
           for s in rt.SEEDS[:3] for e in rt.ESTIMATORS]
    v3 = rt.verdicts(_mk(low))
    assert all(x["futile"] for x in v3.values())


def test_eb_moderated_patient_t_calibrated_and_boosts_power():
    rng = np.random.default_rng(42)
    M, P = 200, 7
    # Pure null: 7 patients x 200 tests, true sigma = 0.05
    G = rng.normal(0.0, 0.05, size=(P, M))
    t_mod, p_mod, d0 = rt.eb_moderated_patient_t(G.mean(0), G.std(0, ddof=1), np.full(M, P))
    assert d0 > 5.0
    assert (p_mod < 0.05).mean() < 0.10
    # Add signal on first 3 tests
    G[:, :3] += 0.14
    t_m, p_m, _ = rt.eb_moderated_patient_t(G.mean(0), G.std(0, ddof=1), np.full(M, P))
    assert (p_m[:3] < 1e-4).all()

