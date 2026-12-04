"""Unit tests for split_contact_study and summarize_split_contact (seededntm environment)."""
import json
import sys
import types
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_1samp, ttest_ind

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import comm_niche_study as cns  # noqa: E402
import condition_study as cs  # noqa: E402
import explore_split_localise as ex  # noqa: E402
import niche_contact_study as ncs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import split_contact_study as scs  # noqa: E402
import summarize_split_contact as ssc  # noqa: E402

S, D, U, N = 3, 4, 35, 500
TYPE_PAIRS = np.array([[1, 2], [2, 0], [2, 1], [0, 1]])


def test_design():
    used = set(v3.SEEDS) | set(ncs.SEEDS) | set(cns.SEEDS) | {cns.SMOKE_SEED,
                                                               scs.EXPLORATORY_SEED}
    assert not set(scs.SEEDS) & used and scs.SMOKE_SEED not in used | set(scs.SEEDS)
    assert scs.N_CASE + scs.N_CTRL == len(cns.pathology()) and scs.N_CASE == cns.N_CASE
    assert scs.SCENARIOS == cs.SCENARIOS and scs.ESTIMATORS == cs.ESTIMATORS
    assert (scs.K_NEIGH, scs.FRAC, scs.FDR_CALL) == (100, 0.1, 0.05)
    assert ssc.POWER_SCENARIO == "contact_16" and ssc.FDR == 0.1


def test_split_counts():
    rng = np.random.default_rng(0)
    L, R = rng.poisson(5, (2000, 6)), rng.poisson(3, (2000, 5))
    (L1, R1), (L2, R2) = scs.split_counts(L, R, 30)
    np.testing.assert_array_equal(L1 + L2, L)
    np.testing.assert_array_equal(R1 + R2, R)
    assert (L1 >= 0).all() and (L2 >= 0).all()
    assert abs(L1.sum() / L.sum() - 0.5) < 0.01
    again = scs.split_counts(L, R, 30)
    np.testing.assert_array_equal(again[0][0], L1)
    assert not np.array_equal(scs.split_counts(L, R, 31)[0][0], L1)
    with pytest.raises(ValueError):
        scs.split_counts(-L, R, 30)


def toy(seed=0, effect=2.0, effect_ctrl=0.0):
    """U units of N cells; random coords; 6 random within-unit out-edges per cell. Real score of
    (0 -> 1, program 3) multiplied by 1 + effect for edges whose sender has x < 0.3 (the planted
    region), in case units; 1 + effect_ctrl in control units."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(U), N)
    coords = rng.uniform(0, 1, (U * N, 2))
    ct = rng.integers(0, S, U * N)
    src = np.repeat(np.arange(U * N), 6)
    dst = np.concatenate([u * N + rng.integers(0, N, N * 6) for u in range(U)])
    planted = coords[:, 0] < 0.3
    sc = [{k: rng.gamma(20.0, 0.05, (len(src), D)) for k in ("real", "null_local",
                                                               "null_local2")}
          for _ in range(2)]
    a = planted[src] & (ct[src] == 0) & (ct[dst] == 1)
    f = np.where(unit[src] < scs.N_CASE, 1 + effect, 1 + effect_ctrl)
    for h in sc:
        h["real"][a, 3] *= f[a]
    return types.SimpleNamespace(unit=unit, coords=coords, ct=ct, src=src, dst=dst,
                                 planted=planted, sc=sc)


def test_locate_test_matches_exploratory():
    t = toy(1)
    z = {"ct": t.ct, "src": t.src, "dst": t.dst, "unit": t.unit, "coords": t.coords,
         "type_pairs": TYPE_PAIRS, "group": np.where(t.planted, 0, 1)}
    s1 = {"real": t.sc[0]["real"], "nl": t.sc[0]["null_local"]}
    s2 = {"real": t.sc[1]["real"], "nl": t.sc[1]["null_local"]}
    for k, frac in ((25, 0.2), (100, 0.1)):
        V_ex, loc_ex = ex.contrasts(z, S, D, s1, s2, k, frac)
        eps = cs.EPS_FRAC * s2["real"].mean(0)
        V, loc = scs.locate_test(s1["real"], s1["nl"], s2["real"], s2["nl"], eps, t.ct, t.src,
                                 t.dst, t.unit, t.coords, S, k, frac, t.planted, (0, 1, 3))
        np.testing.assert_allclose(V, V_ex, equal_nan=True)
        np.testing.assert_allclose(loc, loc_ex)


def test_locate_test_finds_planted_region_and_skips_small_groups():
    t = toy(2, effect=3.0)
    eps = cs.EPS_FRAC * t.sc[1]["real"].mean(0)
    V, loc = scs.locate_test(t.sc[0]["real"], t.sc[0]["null_local"], t.sc[1]["real"],
                             t.sc[1]["null_local"], eps, t.ct, t.src, t.dst, t.unit, t.coords,
                             S, 100, 0.1, t.planted, (0, 1, 3))
    j = (0 * S + 1) * D + 3
    assert (V[:scs.N_CASE, j] > 0.3).all() and np.abs(np.nanmean(V[scs.N_CASE:, j])) < 0.1
    assert len(loc) == scs.N_CASE and np.median(loc[:, 0]) > 0.8
    assert (loc[:, 1] > loc[:, 2]).all()
    small = np.flatnonzero((t.ct[t.src] == 2) & (t.ct[t.dst] == 2) & (t.unit[t.src] == 0))
    keep = np.ones(len(t.src), bool)
    keep[small[2 * cs.MIN_EDGES - 1:]] = False  # 99 edges left: n - m = 49 < MIN_EDGES
    V2, _ = scs.locate_test(*(x[keep] for x in (t.sc[0]["real"], t.sc[0]["null_local"],
                                                t.sc[1]["real"], t.sc[1]["null_local"])),
                            eps, t.ct, t.src[keep], t.dst[keep], t.unit, t.coords, S, 100, 0.1)
    assert np.isnan(V2[0, (2 * S + 2) * D:(2 * S + 2) * D + D]).all()
    assert np.isfinite(V2[1, (2 * S + 2) * D:(2 * S + 2) * D + D]).all()


def test_test_table_matches_scipy_and_bh_per_question():
    rng = np.random.default_rng(3)
    V = rng.normal(0, 1, (U, S * S * D))
    V[:scs.N_CASE, 5] += 3.0
    V[:, 7] = np.nan
    V[:4, 8] = np.nan
    V[scs.N_CASE:scs.N_CASE + 5, 9] = np.nan
    case = np.arange(U) < scs.N_CASE
    df = scs.test_table(V, case, S, D, "e", "C")
    assert list(df.columns) == scs.TEST_COLUMNS
    h, w = df[df.question == "H"].set_index(["s", "r", "d"]), df[df.question == "DvC"]
    assert len(h) == S * S * D - 1 and 7 not in [s * S * D + r * D + d for s, r, d in h.index]
    for j in (0, 5, 8):
        x = V[case, j]
        ref = ttest_1samp(x[np.isfinite(x)], 0.0)
        row = h.loc[(j // (S * D), (j // D) % S, j % D)]
        assert row.t == pytest.approx(ref.statistic) and row.p == pytest.approx(ref.pvalue)
    w = w.set_index(["s", "r", "d"])
    assert (w.index.map(lambda k: k[0] * S * D + k[1] * D + k[2]) != 9).all()
    for j in (0, 5):
        ref = ttest_ind(V[case, j], V[~case, j], equal_var=False)
        row = w.loc[(j // (S * D), (j // D) % S, j % D)]
        assert row.t == pytest.approx(ref.statistic) and row.p == pytest.approx(ref.pvalue)
    for qn in scs.QUESTIONS:
        g = df[df.question == qn]
        np.testing.assert_allclose(g.q, cs.bh(g.p.to_numpy()))
        assert (g.call == (g.q < scs.FDR_CALL)).all()
    assert h.loc[(0, 1, 1)].call


def table(rows):
    d = pd.DataFrame(rows, columns=["question", "component", "s", "r", "d", "t", "q", "call"])
    return d


def test_evaluate_background_rules():
    true, aff, base = {(0, 1, 3)}, {(0, 2, 0)}, {(1, 2, 0)}
    df = table([("H", "C", 0, 1, 3, 5.0, 0.01, True), ("H", "C", 1, 2, 0, 4.0, 0.02, True),
                ("H", "C", 0, 2, 0, 4.0, 0.02, True), ("H", "C", 2, 2, 1, 4.0, 0.03, True),
                ("H", "C", 2, 1, 1, 1.0, 0.9, False), ("H", "C_nc", 0, 1, 3, 4.0, 0.01, True),
                ("DvC", "C", 0, 1, 3, 2.0, 0.3, False), ("DvC", "C", 1, 2, 0, 4.0, 0.02, True)])
    ev = scs.evaluate(df, true, aff, base)
    assert ev["H"]["n_calls"] == 4 and ev["H"]["n_false"] == 1 and ev["H"]["fdp"] == 0.25
    assert ev["H"]["n_background_calls"] == 1 and ev["H"]["n_true_called"] == 1
    assert ev["H"]["t_true"] == 5.0 and ev["H"]["C_nc_calls"] == 1 and ev["H"]["n_tests"] == 5
    assert ev["DvC"]["n_calls"] == 1 and ev["DvC"]["n_false"] == 1
    assert ev["DvC"]["n_true_called"] == 0 and ev["DvC"]["q_true"] == 0.3
    empty = scs.evaluate(table([]), set(), set(), base)
    assert empty["H"]["n_calls"] == 0 and empty["H"]["t_true"] is None


def write_summary(root: Path, scenario: str, seed: int, n_calls=0, n_false=0, true_called=0):
    ev = {"n_tests": 10, "n_calls": n_calls, "n_false": n_false,
          "fdp": n_false / max(n_calls, 1), "n_true": 1, "n_true_tested": 1,
          "n_true_called": true_called, "n_background_calls": 0, "t_true": 1.0,
          "q_true": 0.5, "C_nc_tests": 10, "C_nc_calls": 0}
    est = {e: {"evaluation": ev, "evaluation_dvc": ev, "fits": [{"n_epochs_run": 150}] * 2,
               "localisation": {"auroc_median": 0.9, "region_share_in_niche": 0.5,
                                "overall_share_in_niche": 0.1}, "runtime_s": 1.0}
           for e in scs.ESTIMATORS}
    d = root / scs.run_name(scenario, seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({"info": {"scenario": scenario, "seed": seed},
                                                "estimators": est}))


def test_verdict_pass_and_trap_background_calls(tmp_path):
    for seed in scs.SEEDS:
        for sc in scs.SCENARIOS:
            contact = sc.startswith("contact_")
            write_summary(tmp_path, sc, seed, n_calls=2, n_false=0,
                          true_called=int(contact))
    d = ssc.runs(tmp_path)
    assert len(d) == 70
    for est in scs.ESTIMATORS:
        v = ssc.verdict(d[d.estimator == est])
        assert v["interpretable"] and v["V2"]["seeds_called"] == 5
    assert not ssc.futility(tmp_path)
    ssc.stage1(tmp_path, tmp_path)
    assert "interpretable on real data: yes" in (tmp_path / "STAGE1.md").read_text()


def test_futility_trap_false_calls(tmp_path):
    for seed in scs.SEEDS[:2]:
        write_summary(tmp_path, "null", seed, n_calls=1, n_false=1)
    assert ssc.futility(tmp_path)
    v = ssc.verdict(ssc.runs(tmp_path).query("estimator == 'seedtopic'"))
    assert not v["V1"]["null"]["possible"] and v["V2"]["possible"]


def test_futility_power_and_fdp(tmp_path):
    for seed in scs.SEEDS[:3]:
        write_summary(tmp_path, "contact_16", seed, n_calls=0)
    assert ssc.futility(tmp_path)
    tmp2 = tmp_path / "b"
    write_summary(tmp2, "contact_64", 30, n_calls=2, n_false=1)
    assert not ssc.futility(tmp2)
    write_summary(tmp2, "contact_64", 31, n_calls=1, n_false=1)
    assert ssc.futility(tmp2)


def test_half_scores_early_stop_rule(monkeypatch):
    rng = np.random.default_rng(0)
    seen = []

    def fake(L, R, src, sets, feats, seeds, out_dir, device, n_epochs, early_stop=None):
        el = (L.sum(1)[src] + R.sum(1)[sets["real"]]) > 0
        seen.append(early_stop)
        return {}, {"n_train": int(min(el.sum(), cs.MAX_TRAIN_DOCS)), "early_stop": early_stop,
                    "n_epochs_run": 3}

    monkeypatch.setattr(cs, "seedtopic_scores", fake)
    for n, expected in ((1000, False), (40000, True)):
        L, R = rng.poisson(0.3, (n, 4)), rng.poisson(0.3, (n, 4))
        src, dst = rng.integers(0, n, 3 * n), rng.integers(0, n, 3 * n)
        sim = types.SimpleNamespace(src=src, dst=dst, nl_dst=dst, nl2_dst=dst, feats=None,
                                    seeds=None)
        scs.half_scores(sim, L, R, "seedtopic", None, "cpu", 800)
        assert seen[-1] is expected


def test_cli_guards(tmp_path):
    for argv in (["--scenario", "null", "--seed", "20"],
                 ["--scenario", "null", "--seed", str(scs.SMOKE_SEED)],
                 ["--scenario", "null", "--seed", "30", "--n_epochs", "10",
                  "--out_root", str(tmp_path)],
                 ["--scenario", "null", "--seed", "30", "--estimators", "model_free",
                  "--out_root", str(tmp_path)]):
        with pytest.raises(SystemExit):
            scs.main(argv)


def test_run_end_to_end_model_free(tmp_path, monkeypatch):
    import niche_study as ns

    monkeypatch.setattr(ns, "NicheSim", partial(ns.NicheSim, cells_per_patient=3000))
    scs.run("contact_64", scs.SMOKE_SEED, tmp_path, "cpu", 800, ["model_free"])
    out = tmp_path / scs.run_name("contact_64", scs.SMOKE_SEED)
    s = json.loads((out / "summary.json").read_text())
    e = s["estimators"]["model_free"]
    assert set(e["evaluation"]) == set(e["evaluation_dvc"])
    assert e["evaluation"]["n_true_tested"] == 1 and e["localisation"]["n_patients"] > 0
    assert len(s["truth"]["background"]) == len(cs.BASE_PROGRAMS)
    t = pd.read_csv(out / "tests.csv.gz")
    assert set(t.question) == {"H", "DvC"} and set(t.component) == {"C", "C_nc"}
    assert (t[t.question == "H"].n_units <= scs.N_CASE).all()
    assert not (tmp_path / "work").joinpath(scs.run_name("contact_64", scs.SMOKE_SEED)).exists()
    assert len(ssc.runs(tmp_path)) == 1
