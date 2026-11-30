"""Unit tests for niche_study (within-slide niche contrast and pathology dose-response)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import linregress, ttest_1samp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import condition_study as cs  # noqa: E402
import niche_study as ns  # noqa: E402


def test_one_sample_and_slope_match_scipy():
    rng = np.random.default_rng(0)
    D = rng.normal(0.3, 1, (15, 4))
    D[[1, 4], 2] = np.nan
    D[:, 3] = np.nan
    D[:3, 3] = 1.0
    r = ns.one_sample(D, 6)
    for j in range(3):
        x = D[np.isfinite(D[:, j]), j]
        ref = ttest_1samp(x, 0.0)
        np.testing.assert_allclose([r["t"][j], r["p"][j]], [ref.statistic, ref.pvalue], rtol=1e-8)
    assert not r["tested"][3]
    x = rng.uniform(0, 1, 15)
    V = 2 * x[:, None] + rng.normal(0, 1, (15, 3))
    V[[0, 7], 1] = np.nan
    s = ns.slope(V, x, 6)
    for j in range(3):
        m = np.isfinite(V[:, j])
        ref = linregress(x[m], V[m, j])
        np.testing.assert_allclose([s["effect"][j], s["p"][j]], [ref.slope, ref.pvalue], rtol=1e-8)


def test_niche_tests_delta_and_family():
    rng = np.random.default_rng(1)
    U, G, S, D = 10, 3, 2, 2
    comp = {c: rng.normal(size=(U * G, S, S, D)) for c in ("X", "C", "C_nc")}
    comp["A"] = rng.normal(size=(U * G, S, S))
    V = comp["C"].reshape(U, G, S, S, D)
    V[:, 0, 1, 0, 1] += 3.0                     # niche 0 higher than reference (group 2)
    df = ns.niche_tests(comp, U, G, [0, 1], 2, 6)
    assert set(df.component) == {"X", "C", "C_nc"} and set(df.niche) == {0, 1}
    hit = df[(df.component == "C") & (df.niche == 0) & (df.s == 1) & (df.r == 0) & (df.d == 1)]
    assert bool(hit.call.iloc[0]) and hit.effect.iloc[0] > 2
    fam = df[df.component.isin(["X", "C"])]
    np.testing.assert_allclose(fam.q, cs.bh(fam.p.to_numpy()))
    Vx = comp["X"].reshape(U, G, S, S, D)
    row = df[(df.component == "X") & (df.niche == 1) & (df.s == 0) & (df.r == 1) & (df.d == 0)]
    np.testing.assert_allclose(row.effect.iloc[0], (Vx[:, 1, 0, 1, 0] - Vx[:, 2, 0, 1, 0]).mean())


def test_niche_roles():
    niche = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 80 + ["a"] * 50 + ["b"] * 2 + ["c"] * 48)
    cond = np.array(["Control"] * 100 + ["Disease"] * 100)
    r = ns.niche_roles(niche, cond)
    assert r.loc["a", "role"] == "disease" and r.loc["b", "role"] == "reference"
    assert r.loc["c", "role"] == "other"
    np.testing.assert_allclose(r.loc["a", "ratio"], 0.5 / 0.1)


@pytest.fixture(scope="module")
def sims():
    return {sc: ns.NicheSim(sc, 3, pathology=(20, 60, 100, 100)) for sc in
            ("null", "expr", "contact_64", "comp")}


def test_sim_structure(sims):
    null, expr = sims["null"], sims["expr"]
    for s in sims.values():
        assert s.n_units == 4 and s.unit_mask.all() and s.n_groups == 2
        assert set(np.unique(s.group)) == {0, 1} and len(s.group) == len(s.ct)
        np.testing.assert_array_equal(s.ct[s.dst], s.ct[s.nl_dst])
        assert 0.05 < np.mean(s.niche_frac) < 0.6
    np.testing.assert_array_equal(null.group, expr.group)          # niche chosen before effects
    s_e = expr.type_pairs[cs.EXPR_PROGRAM][0]
    u = expr.unit == 3                                               # pathology 1.0
    inn = u & (expr.group == 0) & (expr.ct == s_e)
    out = u & (expr.group == 1) & (expr.ct == s_e)
    frac = lambda S, m: S.L[m][:, S.raised_ligands].sum() / S.lib[m].sum()  # noqa: E731
    assert frac(expr, inn) > 1.4 * frac(null, inn)
    assert 0.9 < frac(expr, out) / frac(null, out) < 1.1
    donor, target = sims["comp"].comp_types
    moved = (null.ct == donor) & (sims["comp"].ct == target)
    assert (null.group[moved] == 0).all()
    for u, p in enumerate(null.pathology):
        n_donor = ((null.ct == donor) & (null.group == 0) & (null.unit == u)).sum()
        assert moved[null.unit == u].sum() == int(round(cs.COMP_FRAC * p * n_donor))


def test_sim_truth(sims):
    t = sims["contact_64"].truth()
    assert t["N"]["C"][0] == t["P"]["C"][0] and len(t["N"]["C"][0]) == 1
    assert not t["N"]["A"][0] and t["P"]["A"] == (set(), set())
    tc = sims["comp"].truth()
    assert tc["P"]["A"][0] and not tc["N"]["X"][0] and not tc["N"]["C"][0]


def test_end_to_end_model_free(tmp_path, sims, monkeypatch):
    monkeypatch.setattr(cs, "MIN_UNITS", 3)
    monkeypatch.setattr(ns, "git_commit", lambda: "test")
    s = sims["contact_64"]
    ns.run("toy", s, {"x": 1}, ["model_free"], tmp_path, "cpu", 2, truth=s.truth())
    summ = json.loads((tmp_path / "toy" / "summary.json").read_text())
    ev = summ["estimators"]["model_free"]["evaluation"]
    assert set(ev) == {"N", "P"} and set(ev["N"]) == {"X", "C", "family", "C_nc"}
    assert set(ev["P"]) == {"A", "X", "C", "family", "C_nc"}
    df = pd.read_csv(tmp_path / "toy" / "tests.csv.gz")
    assert set(df.analysis) == {"N", "P"}
    assert not ((df.analysis == "N") & (df.component == "A")).any()
