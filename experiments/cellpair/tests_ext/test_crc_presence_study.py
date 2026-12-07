import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import condition_study as cs  # noqa: E402
import crc_fov_study as cf  # noqa: E402
import crc_presence_study as cp  # noqa: E402

USED_SEEDS = set(range(0, 15)) | set(range(20, 25)) | set(range(30, 35)) | set(range(40, 55)) \
    | set(range(60, 65)) | set(range(70, 75)) | set(range(80, 85)) | {96, 97, 98, 99}


def test_seeds_fresh_and_design_shared():
    assert not set(cp.SEEDS) & USED_SEEDS
    assert cp.SMOKE_SEED not in USED_SEEDS | set(cp.SEEDS)
    assert cp.ESTIMATORS == cf.ESTIMATORS
    assert (cp.MIN_PATIENTS, cp.MAX_DISCORDANT, cp.LOPO_P) == \
        (cf.MIN_PATIENTS, cf.MAX_DISCORDANT, cf.LOPO_P)
    assert set(cp.TRAPS) <= set(cp.SCENARIOS) and cp.POWER_SCENARIO in cp.SCENARIOS
    assert cp.FDR_CALL == 0.05


def test_presence_test_matches_scipy_one_sided():
    rng = np.random.default_rng(0)
    pat = np.repeat(np.arange(7), 10)
    Y = rng.normal(0.3, 1.0, (70, 4))
    Y[[1, 2, 40], 2] = np.nan
    r = cp.presence_test(Y, pat, min_patients=6, max_discordant=10 ** 6)
    for j in range(4):
        y = Y[np.isfinite(Y[:, j]), j]
        ref = ttest_1samp(y, 0.0, alternative="greater")
        assert np.isclose(r["t"][j], ref.statistic) and np.isclose(r["p"][j], ref.pvalue)
        assert r["df"][j] == len(y) - 1 and r["n"][j] == len(y)
    assert (r["n_inf"] == 7).all() and r["tested"].all()


def test_presence_test_negative_mean_not_significant():
    rng = np.random.default_rng(1)
    pat = np.repeat(np.arange(7), 10)
    r = cp.presence_test(rng.normal(-1.0, 0.5, (70, 1)), pat, max_discordant=10 ** 6)
    assert r["p"][0] > 0.99


def test_presence_test_gate_and_min_patients():
    pat = np.repeat(np.arange(7), 10)
    rng = np.random.default_rng(2)
    Y = rng.normal(0, 0.1, (70, 3))
    Y[:, 0] += 1.0
    Y[:, 1] += np.where(pat < 5, 1.0, -0.5)
    Y[pat >= 5, 2] = np.nan
    Y[:, 2] += 1.0
    r = cp.presence_test(Y, pat, min_patients=6, max_discordant=1)
    assert r["p"][0] < 1e-10
    assert r["n_pos"][1] == 5 and r["p"][1] == 1.0
    assert r["n_inf"][2] == 5 and not r["tested"][2]


def tiny_data(rng, U=14, S=2, D=3):
    n_cells = 400
    unit = rng.integers(0, U, n_cells)
    ct = rng.integers(0, S, n_cells)
    src = rng.integers(0, n_cells, 4000)
    dst = rng.integers(0, n_cells, 4000)
    return SimpleNamespace(unit=unit, unit_mask=np.ones(U, bool), n_units=U, ct=ct, src=src,
                           dst=dst, n_types=S, tile_patient=np.arange(U) % 7)


def test_both_rule_is_max_of_sides_and_only_on_both():
    rng = np.random.default_rng(3)
    data = tiny_data(rng)
    E, D = len(data.src), 3
    base = rng.gamma(2.0, 1.0, (E, D))
    sc = {k: base * rng.lognormal(0, 0.05, (E, D)) for k in ("os0", "os1", "ss0", "ss1")}
    sc["real"] = base * 1.5
    tabs = cp.presence_tables(data, sc, "seedtopic")
    b = tabs["both"]
    assert len(b) and np.allclose(b.p, np.maximum(b.p_R, b.p_S))
    assert np.allclose(b.t, np.minimum(b.t_R, b.t_S))
    c = b[b.component == "C"]
    assert c.call.all()
    for side, nm in (("R", "receiver"), ("S", "sender")):
        t = tabs[nm]
        assert set(map(tuple, c[["s", "r", "d"]].to_numpy())) <= \
            set(map(tuple, t[t.component == "C"][["s", "r", "d"]].to_numpy()))
    sc1 = dict(sc, ss0=sc["real"], ss1=sc["real"] * rng.lognormal(0, 0.05, (E, D)))
    assert not cp.presence_tables(data, sc1, "seedtopic")["both"].query(
        "component == 'C'").call.any()


def test_side_components_match_components():
    rng = np.random.default_rng(4)
    data = tiny_data(rng)
    E, D = len(data.src), 3
    sc = {k: rng.gamma(2.0, 1.0, (E, D)) for k in ("real", "os0", "os1")}
    out = cp.side_components(data, sc, "os0", "os1")
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    ref = cs.components(sc["real"], sc["os0"], sc["os1"], data.src, data.dst, data.ct,
                        data.unit, 2, data.n_units, eps)
    assert np.array_equal(np.isnan(out["C"]), np.isnan(ref["C"].reshape(data.n_units, -1)))
    assert np.allclose(np.nan_to_num(out["C"]), np.nan_to_num(ref["C"].reshape(14, -1)))


def fake_sim(scenario):
    lig = np.array([0, 1, 2, 3, 4, 0])
    rec = np.array([0, 1, 2, 3, 4, 5])
    programs = [np.array([0]), np.array([1]), np.array([2]), np.array([3]), np.array([4, 5])]
    return SimpleNamespace(scenario=scenario, lig=lig, rec=rec, programs=programs,
                           type_pairs=[(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)])


def test_truth_planted_shared_genes_and_traps():
    true, aff, trap, cc = cp.presence_truth(fake_sim("null"))
    assert true == {(0, 1, 0), (1, 2, 1), (2, 3, 2)} and trap == set() and cc == set()
    assert aff == {(0, 1, 4)}
    true, aff, trap, cc = cp.presence_truth(fake_sim("contact_16"))
    assert (3, 4, 3) in true and cc == {(3, 4, 3)} and trap == set()
    true, aff, trap, cc = cp.presence_truth(fake_sim("recvonly_16"))
    assert trap == {(3, 4, 3)} and (3, 4, 3) not in true | aff and cc == set()


def test_evaluate_counts():
    truth = ({(0, 1, 0), (1, 2, 1), (3, 4, 3)}, {(0, 1, 4)}, set(), {(3, 4, 3)})
    tb = pd.DataFrame({"component": ["C"] * 5 + ["C_nc"], "s": [0, 1, 0, 3, 2, 0],
                       "r": [1, 2, 1, 4, 2, 1], "d": [0, 1, 4, 3, 0, 0],
                       "t": [5.0, 1.0, 4.0, 7.5, 3.0, 2.0],
                       "call": [True, False, True, True, True, True]})
    e = cp.evaluate(tb, truth)
    assert e["n_calls"] == 4 and e["n_false"] == 1 and e["n_true_called"] == 2
    assert e["contact_called"] == 1 and e["t_contact_cell"] == 7.5 and e["trap_called"] == 0
    assert e["C_nc_calls"] == 1 and np.isclose(e["fdp"], 0.25)
    trap = ({(0, 1, 0)}, set(), {(3, 4, 3)}, set())
    e = cp.evaluate(tb, trap)
    assert e["trap_called"] == 1 and e["contact_called"] == 0 and e["n_false"] == 3


def runs_frame(rows):
    base = {"rule": "both", "n_tests": 10, "n_calls": 3, "n_false": 0, "fdp": 0.0, "n_true": 3,
            "n_true_tested": 3, "n_true_called": 3, "power": 1.0, "trap_called": 0,
            "contact_called": 1, "C_nc_calls": 0}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_verdicts_pass_and_futility():
    ok = [{"scenario": sc, "seed": s, "estimator": e} for sc in cp.SCENARIOS
          for s in cp.SEEDS for e in cp.ESTIMATORS]
    v = cp.verdicts(runs_frame(ok))
    assert all(x["usable"] and not x["futile"] for x in v.values())
    bad = [{"scenario": "recvonly_16", "seed": s, "estimator": "seedtopic", "trap_called": 1}
           for s in cp.SEEDS[:2]]
    v = cp.verdicts(runs_frame(bad))
    assert v["seedtopic"]["futile"] and not v["model_free"]["futile"]
    low = [{"scenario": "contact_16", "seed": s, "estimator": e, "contact_called": 0}
           for s in cp.SEEDS[:3] for e in cp.ESTIMATORS]
    v = cp.verdicts(runs_frame(low))
    assert all(x["futile"] for x in v.values())
    assert not v["seedtopic"]["criteria"]["P2_power"]["reachable"]
    fdp = [{"scenario": "expr", "seed": 100, "estimator": e, "fdp": 0.6, "n_false": 2}
           for e in cp.ESTIMATORS]
    assert all(x["futile"] for x in cp.verdicts(runs_frame(fdp)).values())
    part = [{"scenario": "expr", "seed": 100, "estimator": e, "fdp": 0.4} for e in cp.ESTIMATORS]
    assert not any(x["futile"] for x in cp.verdicts(runs_frame(part)).values())


def test_lopo_check_and_spillover():
    rng = np.random.default_rng(5)
    U, S, D = 70, 2, 1
    n_cells = 140 * U
    unit = np.repeat(np.arange(U), n_cells // U)
    ct = np.tile([0, 1], n_cells // 2)
    src = np.flatnonzero(ct == 0)
    dst = src + 1
    E = len(src)
    base = rng.gamma(5.0, 1.0, (E, D))
    sc = {k: base * rng.lognormal(0, 0.05, (E, D)) for k in ("os0", "os1", "ss0", "ss1")}
    sc["real"] = base * 1.4
    L = sparse_counts(rng, n_cells, ct, high=0)
    R = sparse_counts(rng, n_cells, ct, high=1)
    data = SimpleNamespace(unit=unit, unit_mask=np.ones(U, bool), n_units=U, ct=ct, src=src,
                           dst=dst, n_types=S, tile_patient=np.arange(U) % 7,
                           lib=np.full(n_cells, 100.0), L=L, R=R, lig=np.array([0]),
                           rec=np.array([0]), programs=[np.array([0])],
                           program_names=["MHC-II"], type_names=["DC", "T_CD4"])
    both = cp.presence_tables(data, sc, "seedtopic")["both"]
    ck = cp.call_checks(data, sc, both)
    assert len(ck) == 1 and ck.lopo_holds.iloc[0] and not ck.spillover_risk.iloc[0]
    assert ck.finding.iloc[0] and ck.known_biology.iloc[0] == "MHC-II"
    data.L = sparse_counts(rng, n_cells, ct, high=1)
    assert cp.call_checks(data, sc, both).spillover_risk.iloc[0]


def sparse_counts(rng, n, ct, high):
    from scipy import sparse
    lam = np.where(ct == high, 20.0, 2.0)
    return sparse.csr_matrix(rng.poisson(lam)[:, None].astype(np.float32))
