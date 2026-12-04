"""Unit tests for condition_study (pre-registered condition-level decomposition)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import condition_study as cs  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
import seedtopic_ccc as st  # noqa: E402


def test_welch_matches_scipy_with_missing_values():
    rng = np.random.default_rng(0)
    V = rng.normal(size=(20, 5))
    V[:, 1] += np.r_[np.zeros(8), np.ones(12)]
    V[[0, 3, 15], 2] = np.nan
    V[:, 4] = np.nan
    V[:7, 4] = rng.normal(size=7)
    case = np.r_[np.zeros(8, bool), np.ones(12, bool)]
    w = cs.welch(V, case, min_units=3)
    for j in range(4):
        a, b = V[~case, j], V[case, j]
        ref = ttest_ind(b[np.isfinite(b)], a[np.isfinite(a)], equal_var=False)
        np.testing.assert_allclose(w["t"][j], ref.statistic, rtol=1e-10)
        np.testing.assert_allclose(w["p"][j], ref.pvalue, rtol=1e-8)
    assert not w["tested"][4] and np.isnan(w["p"][4])        # no case unit
    assert w["n_ctrl"][2] == 6 and w["n_case"][2] == 11


def test_bh():
    np.testing.assert_allclose(cs.bh(np.array([0.01, 0.04, 0.03, np.nan])),
                               [0.03, 0.04, 0.04, np.nan])


def test_mf_scores_brute_force():
    rng = np.random.default_rng(1)
    Ln, Rn = rng.random((10, 4)), rng.random((10, 3))
    src, dst = rng.integers(0, 10, 30), rng.integers(0, 10, 30)
    lig, rec = np.array([0, 1, 3, 2]), np.array([0, 2, 1, 1])
    progs = [np.array([0, 1]), np.array([2, 3]), np.array([1])]
    got = cs.mf_edge_scores(Ln, Rn, src, dst, lig, rec, progs, chunk=7)
    for e in range(30):
        for k, P in enumerate(progs):
            ref = sum(Ln[src[e], lig[p]] * Rn[dst[e], rec[p]] for p in P)
            np.testing.assert_allclose(got[e, k], ref, rtol=1e-5)


def test_components_hand_computed(monkeypatch):
    monkeypatch.setattr(cs, "MIN_EDGES", 2)
    # unit 0: cells 0 (type 0), 1, 2 (type 1); edges 0->1, 0->2 (s0 r1), 1->0 (s1 r0)
    ct = np.array([0, 1, 1])
    unit = np.zeros(3, int)
    src, dst = np.array([0, 0, 1]), np.array([1, 2, 0])
    real = np.array([[1.0], [3.0], [5.0]])
    nl = np.array([[0.5], [0.5], [5.0]])
    nl2 = np.array([[1.0], [0.0], [5.0]])
    eps = np.array([0.1])
    c = cs.components(real, nl, nl2, src, dst, ct, unit, 2, 1, eps)
    np.testing.assert_allclose(c["n"][0], [[0, 2], [1, 0]])
    np.testing.assert_allclose(c["A"][0, 0, 1], np.log(2.5 / 2.5))     # all of r1's inputs
    np.testing.assert_allclose(c["A"][0, 1, 0], np.nan)                # n_.r0 = 1 < 2
    np.testing.assert_allclose(c["X"][0, 0, 1, 0], np.log(0.5 + 0.1))
    np.testing.assert_allclose(c["C"][0, 0, 1, 0], np.log(2.1) - np.log(0.6))
    np.testing.assert_allclose(c["C_nc"][0, 0, 1, 0], np.log(0.6) - np.log(0.6))
    assert np.isnan(c["C"][0, 1, 0, 0])                                # one edge


def test_test_table_family_bh_and_negative_control_separate():
    rng = np.random.default_rng(2)
    U, S, D = 16, 2, 2
    case = np.r_[np.zeros(8, bool), np.ones(8, bool)]
    comp = {"A": rng.normal(size=(U, S, S)), "X": rng.normal(size=(U, S, S, D)),
            "C": rng.normal(size=(U, S, S, D)), "C_nc": rng.normal(size=(U, S, S, D))}
    comp["C"][case, 0, 1, 1] += 5.0
    comp["C_nc"][case, 0, 0, 0] += 5.0
    df = cs.test_table(comp, case, min_units=6)
    fam = df[df.component.isin(cs.COMPONENTS)]
    assert len(fam) == S * S + 2 * S * S * D
    np.testing.assert_allclose(fam["q"], cs.bh(fam["p"].to_numpy()))
    nc = df[df.component == "C_nc"]
    np.testing.assert_allclose(nc["q"], cs.bh(nc["p"].to_numpy()))
    hit = df[(df.component == "C") & (df.s == 0) & (df.r == 1) & (df.d == 1)]
    assert bool(hit["call"].iloc[0])
    comp["X"][:3] = np.nan                                             # only 5 ctrl units left
    assert not (cs.test_table(comp, case, 6).component == "X").any()


def test_evaluate_truth_and_family_fdp():
    df = pd.DataFrame({"component": ["C", "C", "X", "X", "A", "C_nc"],
                       "s": [1, 2, 1, 0, 0, 0], "r": [3, 3, 3, 0, 1, 0], "d": [5, 5, 0, 1, -1, 0],
                       "call": [True, True, True, True, False, True]})
    truth = {"A": (set(), set()), "X": (set(), {(1, 3, 0)}), "C": ({(1, 3, 5)}, set())}
    ev = cs.evaluate(df, truth)
    assert ev["C"]["n_true_called"] == 1 and ev["C"]["n_false"] == 1 and ev["C"]["power"] == 1
    assert ev["X"]["n_false"] == 1                                     # (0, 0, 1); (1, 3, 0) affected
    assert ev["family"] == {"n_calls": 4, "n_false": 2, "fdp": 0.5}
    assert ev["C_nc"]["n_calls"] == 1


@pytest.fixture(scope="module")
def small_sims():
    out = {}
    for sc in ("null", "comp", "expr", "contact_64"):
        out[sc] = cs.CondSim(sc, 7, n_ctrl=2, n_case=2)
    return out


def test_sim_structure_and_condition_effects(small_sims):
    null, comp, expr = small_sims["null"], small_sims["comp"], small_sims["expr"]
    again = cs.CondSim("null", 7, n_ctrl=2, n_case=2)
    np.testing.assert_array_equal(null.L, again.L)                     # deterministic
    for s in small_sims.values():
        assert s.n_units == 4 and s.case.tolist() == [False, False, True, True]
        np.testing.assert_array_equal(s.ct[s.dst], s.ct[s.nl_dst])
        np.testing.assert_array_equal(s.ct[s.dst], s.ct[s.nl2_dst])
        assert (s.nl_dst != s.nl2_dst).mean() > 0.3
        assert (s.unit[s.src] == s.unit[s.dst]).all() and (s.unit[s.src] == s.unit[s.nl_dst]).all()
    # layouts and controls are identical across scenarios; only case patients differ
    ctrl = null.unit < 2
    np.testing.assert_array_equal(null.L[ctrl], expr.L[ctrl])
    np.testing.assert_array_equal(null.ct[ctrl], comp.ct[ctrl])
    donor, target = comp.comp_types
    case = ~ctrl
    for u in (2, 3):
        cu = null.unit == u
        n_donor = int((null.ct[cu] == donor).sum())
        moved = int(((null.ct[cu] == donor) & (comp.ct[cu] == target)).sum())
        assert moved == int(round(cs.COMP_FRAC * n_donor)) and n_donor > 0
    assert ((null.ct != comp.ct) <= (case & (null.ct == donor))).all()
    s_e = expr.type_pairs[cs.EXPR_PROGRAM][0]
    cells = case & (expr.ct == s_e)
    raised = expr.L[cells][:, expr.raised_ligands].sum() / expr.lib[cells].sum()
    base = null.L[cells][:, expr.raised_ligands].sum() / null.lib[cells].sum()
    assert raised > 1.5 * base


def test_sim_truth_sets(small_sims):
    t = small_sims["contact_64"].truth()
    s_c, r_c = small_sims["contact_64"].type_pairs[cs.CONTACT_PROGRAM]
    assert t["C"][0] == {(s_c, r_c, cs.CONTACT_PROGRAM)} and not t["A"][0] and not t["X"][0]
    assert (s_c, 0, 0) in t["C"][1] and (s_c, r_c, cs.CONTACT_PROGRAM) not in t["C"][1]
    tc = small_sims["comp"].truth()
    donor, target = small_sims["comp"].comp_types
    assert (donor, 0, -1) in tc["A"][0] and (0, target, -1) in tc["A"][0]
    assert (0, 1, -1) not in tc["A"][0] or {0, 1} & {donor, target}
    te = small_sims["expr"].truth()
    assert te["X"][0] and all(k[0] == small_sims["expr"].type_pairs[cs.EXPR_PROGRAM][0]
                              for k in te["X"][0] | te["X"][1])
    assert not small_sims["null"].truth()["C"][0]


def test_seedtopic_scores_shapes_and_zero_documents(tmp_path, small_sims):
    s = small_sims["null"]
    keep = np.flatnonzero(s.unit[s.src] == 0)[:3000]
    sets = {"real": s.dst[keep], "null_local": s.nl_dst[keep], "null_local2": s.nl2_dst[keep]}
    scores, info = cs.seedtopic_scores(s.L, s.R, s.src[keep], sets, s.feats, s.seeds,
                                       tmp_path, device="cpu", n_epochs=2)
    K = len(s.seeds)
    for es, d in sets.items():
        Y = np.concatenate([s.L[s.src[keep]], s.R[d]], 1)
        zero = Y.sum(1) == 0
        assert scores[es].shape == (len(keep), K)
        assert (scores[es][zero] == 0).all()
        np.testing.assert_allclose(scores[es][~zero].sum(1), 1.0, atol=1e-4)
    assert info["n_train"] == info["n_modelled"]["real"]
    assert info["early_stop"] is st.CANONICAL["early_stop"] and info["n_epochs_run"] == 2
    _, info = cs.seedtopic_scores(s.L, s.R, s.src[keep], sets, s.feats, s.seeds,
                                  tmp_path / "es", device="cpu", n_epochs=2, early_stop=True)
    assert info["early_stop"] is True and info["n_epochs_run"] == 2


def test_end_to_end_model_free(tmp_path, small_sims, monkeypatch):
    monkeypatch.setattr(cs, "MIN_UNITS", 2)
    monkeypatch.setattr(cs, "git_commit", lambda: "test")
    s = small_sims["contact_64"]
    cs.run("toy", s, {"x": 1}, ["model_free"], tmp_path, "cpu", 2, 2, truth=s.truth())
    import json
    summ = json.loads((tmp_path / "toy" / "summary.json").read_text())
    ev = summ["estimators"]["model_free"]["evaluation"]
    assert set(ev) == {"A", "X", "C", "family", "C_nc"} and ev["C"]["n_true_tested"] == 1
    df = pd.read_csv(tmp_path / "toy" / "tests.csv.gz")
    assert set(df.component) <= {"A", "X", "C", "C_nc"} and (df.estimator == "model_free").all()
    u = np.load(tmp_path / "toy" / "units.npz")
    assert u["model_free_C"].shape == (4, s.n_types, s.n_types, len(s.seeds))
