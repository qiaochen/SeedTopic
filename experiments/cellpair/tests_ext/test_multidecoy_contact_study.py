"""Unit tests for multidecoy_contact_study and summarize_multidecoy_contact (seededntm env)."""
import json
import sys
import types
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import comm_niche_study as cns  # noqa: E402
import condition_study as cs  # noqa: E402
import multidecoy_contact_study as mcs  # noqa: E402
import niche_contact_study as ncs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import split_contact_study as scs  # noqa: E402
import summarize_multidecoy_contact as smc  # noqa: E402
import test_tile_contact_study as ttc  # noqa: E402
import tile_contact_study as tcs  # noqa: E402


def test_design():
    used = (set(v3.SEEDS) | set(ncs.SEEDS) | set(cns.SEEDS) | set(scs.SEEDS) | set(tcs.SEEDS)
            | set(range(cs.N_SEEDS)) | {cns.SMOKE_SEED, scs.SMOKE_SEED, tcs.SMOKE_SEED,
                                        tcs.EXPLORATORY_SEED, 31})
    assert not set(mcs.SEEDS) & used and mcs.SMOKE_SEED not in used | set(mcs.SEEDS)
    assert mcs.EXPLORATORY_SEED == 20 and len(mcs.SEEDS) == 5
    assert mcs.N_DRAWS == 2 * mcs.N_DENOM == 4 and mcs.ARMS == {"two_draws": 2, "one_draw": 1}
    assert mcs.ESTIMATORS == tcs.ESTIMATORS and mcs.SCENARIOS == tcs.SCENARIOS
    c = mcs.constants()
    for k in ("K_NEIGH", "FRAC", "BLOCK_FACTOR", "MIN_SIDE", "FDR_CALL", "MIN_EDGES", "EPS_FRAC"):
        assert c[k] == tcs.constants()[k]
    assert c["SEEDS"] == mcs.SEEDS and c["SMOKE_SEED"] == 96


def toy_sim(seed=3, n_units=3, n=1500):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    coords, ct, src, dst, nl, nl2, unit = [], [], [], [], [], [], []
    off = 0
    for u in range(n_units):
        xy = rng.uniform(0, 1000, (n, 2))
        t = rng.integers(0, 3, n)
        nb = cKDTree(xy).query(xy, k=7)[1][:, 1:]
        s, d = np.repeat(np.arange(n), 6), nb.ravel()
        a, b = cs.null_edges(xy, t, s, d, seed * 1000 + u)
        coords.append(xy)
        ct.append(t)
        unit.append(np.full(n, u))
        for lst, x in ((src, s), (dst, d), (nl, a), (nl2, b)):
            lst.append(x + off)
        off += n
    cat = np.concatenate
    return types.SimpleNamespace(coords=cat(coords), ct=cat(ct), src=cat(src), dst=cat(dst),
                                 nl_dst=cat(nl), nl2_dst=cat(nl2), unit=cat(unit))


def test_decoy_draws_reproduce_and_extend():
    sim = toy_sim()
    dr = mcs.decoy_draws(sim, 3)
    assert dr.shape == (4, len(sim.src))
    np.testing.assert_array_equal(dr[0], sim.nl_dst)
    np.testing.assert_array_equal(dr[1], sim.nl2_dst)
    assert (sim.ct[dr] == sim.ct[sim.dst][None]).all()
    assert (sim.unit[dr] == sim.unit[sim.src][None]).all()
    for i in range(4):
        for j in range(i + 1, 4):
            assert (dr[i] != dr[j]).mean() > 0.3
    col = tcs.tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    assert (col[dr] == col[sim.dst][None]).mean() > 0.99
    np.testing.assert_array_equal(mcs.decoy_draws(sim, 3), dr)


def test_decoy_draws_check_the_simulator_draws():
    sim = toy_sim()
    sim.nl2_dst = sim.nl2_dst.copy()
    sim.nl2_dst[:5] = sim.nl2_dst[5:10]
    with pytest.raises(ValueError):
        mcs.decoy_draws(sim, 3)
    with pytest.raises(ValueError):
        mcs.decoy_draws(toy_sim(), 4)


def test_contrasts_use_disjoint_draws():
    rng = np.random.default_rng(0)
    real = rng.random((10, 2))
    dr = [np.full((10, 2), float(j)) for j in range(4)]
    c = mcs.contrasts(real, dr, 2)
    np.testing.assert_array_equal(c["C"][0], real)
    np.testing.assert_allclose(c["C"][1], 0.5)
    np.testing.assert_allclose(c["C_nc"][0], 2.5)
    np.testing.assert_allclose(c["C_nc"][1], 0.5)
    c1 = mcs.contrasts(real, dr, 1)
    np.testing.assert_allclose(c1["C"][1], 0.0)
    np.testing.assert_allclose(c1["C_nc"][0], 1.0)
    with pytest.raises(ValueError):
        mcs.contrasts(real, dr, 3)


def test_two_draws_shrink_decoy_noise_and_keep_the_signal():
    t = ttc.toy(6, effect=1.0)
    rng = np.random.default_rng(1)
    dr = [t.sc["null_local"], t.sc["null_local2"]] + [rng.gamma(20.0, 0.05, t.sc["real"].shape)
                                                     for _ in range(2)]
    col = tcs.tile_colour(t.coords, t.src, t.dst, t.unit)
    eps = cs.EPS_FRAC * t.sc["real"].mean(0)
    out = {}
    for m in (1, 2):
        num, den = mcs.contrasts(t.sc["real"], dr, m)["C"]
        out[m] = tcs.locate_test(num, den, eps, t.ct, t.src, t.dst, t.nl, t.nl2, t.unit,
                                 t.coords, col, ttc.S, 100, 0.05)[0]
    j = (0 * ttc.S + 1) * ttc.D + 3
    other = [x for x in range(out[1].shape[1]) if x != j]
    assert np.nanstd(out[2][:, other]) < np.nanstd(out[1][:, other])
    assert np.nanmean(out[2][:tcs.N_CASE, j]) > 0.2


def write_summary(root: Path, scenario: str, seed: int, n_calls=0, n_false=0, true_called=0,
                  nc_calls=0):
    ev = {"n_tests": 10, "n_calls": n_calls, "n_false": n_false,
          "fdp": n_false / max(n_calls, 1), "n_true": 1, "n_true_tested": 1,
          "n_true_called": true_called, "n_background_calls": 0, "t_true": 1.0,
          "q_true": 0.5, "C_nc_tests": 10, "C_nc_calls": nc_calls}
    est = {e: {"evaluation": ev, "evaluation_dvc": ev, "evaluation_one_draw": ev,
               "evaluation_dvc_one_draw": ev, "fits": [{"n_epochs_run": 150}],
               "localisation": {"purity_median": 0.9, "recall_median": 0.5}, "runtime_s": 1.0}
           for e in mcs.ESTIMATORS}
    d = root / mcs.run_name(scenario, seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({"info": {"scenario": scenario, "seed": seed},
                                                "estimators": est}))


def full(root, contact_4_called=1, nc_null=(0,) * 5):
    for i, seed in enumerate(mcs.SEEDS):
        for sc in mcs.SCENARIOS:
            hit = int(sc.startswith("contact_")) if sc != "contact_4" else contact_4_called
            write_summary(root, sc, seed, n_calls=2, true_called=hit,
                          nc_calls=nc_null[i] if sc == "null" else 0)


def test_verdict_pass(tmp_path):
    full(tmp_path)
    d = smc.runs(tmp_path)
    assert len(d) == 70 and set(d.seed) == set(mcs.SEEDS)
    assert {"one_n_calls", "one_dvc_n_calls", "dvc_n_calls"} <= set(d.columns)
    for est in mcs.ESTIMATORS:
        v = smc.verdict(d[d.estimator == est])
        assert v["interpretable"] and v["gain_shown"]
    assert not smc.futility(tmp_path)
    smc.stage1(tmp_path, tmp_path)
    txt = (tmp_path / "STAGE1.md").read_text()
    assert "interpretable on real data (V1, V2, V4): yes" in txt and "one draw" in txt


def test_verdict_without_gain_or_with_control_calls(tmp_path):
    full(tmp_path / "a", contact_4_called=0)
    v = smc.verdict(smc.runs(tmp_path / "a").query("estimator == 'seedtopic'"))
    assert v["interpretable"] and not v["gain_shown"] and not v["V3"]["possible"]
    full(tmp_path / "b", nc_null=(1, 1, 0, 0, 0))
    v = smc.verdict(smc.runs(tmp_path / "b").query("estimator == 'seedtopic'"))
    assert not v["interpretable"] and not v["V4"]["null"]["possible"]
    full(tmp_path / "c", nc_null=(1, 0, 0, 0, 0))
    assert smc.verdict(smc.runs(tmp_path / "c").query("estimator == 'seedtopic'"))["interpretable"]


def test_futility(tmp_path):
    for seed in mcs.SEEDS[:2]:
        write_summary(tmp_path, "null", seed, n_calls=1, n_false=1)
    assert smc.futility(tmp_path)
    b = tmp_path / "b"
    for seed in mcs.SEEDS[:2]:
        write_summary(b, "contact_4", seed, n_calls=1)
    assert not smc.futility(b)
    write_summary(b, "contact_4", mcs.SEEDS[2], n_calls=1)
    assert smc.futility(b)
    c = tmp_path / "c"
    for seed in mcs.SEEDS[:2]:
        write_summary(c, "depth", seed, nc_calls=1)
    assert smc.futility(c)


def test_cli_guards(tmp_path):
    for argv in (["--scenario", "null", "--seed", "20"],
                 ["--scenario", "null", "--seed", "40"],
                 ["--scenario", "null", "--seed", "97", "--out_root", str(tmp_path)],
                 ["--scenario", "null", "--seed", str(mcs.SMOKE_SEED)],
                 ["--scenario", "null", "--seed", "45", "--n_epochs", "10",
                  "--out_root", str(tmp_path)],
                 ["--scenario", "null", "--seed", "45", "--estimators", "model_free",
                  "--out_root", str(tmp_path)]):
        with pytest.raises(SystemExit):
            mcs.main(argv)


def test_run_end_to_end_model_free(tmp_path, monkeypatch):
    import niche_study as ns

    monkeypatch.setattr(ns, "NicheSim", partial(ns.NicheSim, cells_per_patient=3000))
    mcs.run("contact_64", mcs.SMOKE_SEED, tmp_path, "cpu", 800, ["model_free"])
    out = tmp_path / mcs.run_name("contact_64", mcs.SMOKE_SEED)
    s = json.loads((out / "summary.json").read_text())
    e = s["estimators"]["model_free"]
    assert set(e["evaluation"]) == set(e["evaluation_one_draw"]) == set(e["evaluation_dvc"])
    assert e["evaluation"]["n_true_tested"] == 1 and e["evaluation_one_draw"]["n_true_tested"] == 1
    assert e["localisation"]["n_patient_directions"] > 0 and 0.7 < s["info"]["usable_share"] < 1
    assert s["constants"]["N_DRAWS"] == 4
    t = pd.read_csv(out / "tests.csv.gz")
    assert set(t.question) == {"H", "DvC"} and set(t.component) == {"C", "C_nc"}
    assert set(t.arm) == {"two_draws", "one_draw"}
    assert not (tmp_path / "work").joinpath(mcs.run_name("contact_64", mcs.SMOKE_SEED)).exists()
    assert len(smc.runs(tmp_path)) == 1
