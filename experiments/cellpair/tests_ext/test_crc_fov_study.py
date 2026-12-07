import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import bothends_contact_study as bcs  # noqa: E402
import condition_study as cs  # noqa: E402
import crc_fov_study as cf  # noqa: E402
import explore_bothends as eb  # noqa: E402
import niche_study as ns  # noqa: E402
import summarize_bothends_contact as sbc  # noqa: E402

USED_SEEDS = set(range(0, 15)) | set(range(20, 25)) | set(range(30, 35)) | set(range(40, 55)) \
    | set(range(60, 65)) | set(range(70, 75)) | {97, 98, 99}


def test_seeds_fresh_and_criteria_shared():
    assert not set(cf.SEEDS) & USED_SEEDS
    assert cf.SMOKE_SEED not in cf.SEEDS
    for k in ("SCENARIOS", "NO_TRUTH", "CONTACT", "TRAPS", "POWER_SCENARIO", "MIN_SEEDS_CALLED",
              "MAX_SEEDS_WITH_CALLS", "FDP_BAR", "RULES", "ESTIMATORS"):
        assert getattr(cf, k) == getattr(bcs, k)


def ols_dummy(y, x, pat):
    P = np.unique(pat)
    Xm = np.column_stack([x] + [(pat == p).astype(float) for p in P])
    b, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    res = y - Xm @ b
    df = len(y) - Xm.shape[1]
    cov = res @ res / df * np.linalg.inv(Xm.T @ Xm)
    t = b[0] / np.sqrt(cov[0, 0])
    return b[0], t, df


def test_fe_test_matches_dummy_regression():
    rng = np.random.default_rng(0)
    pat = np.repeat(np.arange(7), 12)
    x = np.tile(np.r_[np.ones(6), np.zeros(6)], 7)
    Y = (0.4 * x + rng.normal(0, 1, 7)[pat])[:, None] + rng.normal(0, 0.5, (len(x), 3))
    Y[[0, 5, 30], 1] = np.nan
    r = cf.fe_test(Y, x, pat, min_patients=6, max_discordant=10 ** 6)
    for j in range(3):
        f = np.isfinite(Y[:, j])
        b, t, df = ols_dummy(Y[f, j], x[f], pat[f])
        assert np.isclose(r["effect"][j], b) and np.isclose(r["t"][j], t) and r["df"][j] == df
        assert np.isclose(r["p"][j], 2 * t_dist.sf(abs(t), df))
    assert (r["n_inf"] == 7).all() and r["tested"].all()


def test_fe_test_consistency_gate_and_min_patients():
    rng = np.random.default_rng(1)
    pat = np.repeat(np.arange(7), 10)
    x = np.tile(np.r_[np.ones(5), np.zeros(5)], 7)
    eff = np.r_[2.0, 2.0, 2.0, 2.0, 2.0, -0.5, -0.5][pat]
    Y = (eff * x)[:, None] + rng.normal(0, 0.3, (len(x), 1))
    r = cf.fe_test(Y, x, pat)
    assert r["n_cons"][0] == 5 and r["n_inf"][0] == 7 and r["p"][0] == 1.0
    r1 = cf.fe_test(Y, x, pat, max_discordant=2)
    assert r1["p"][0] < 1e-6
    Y2 = Y.copy()
    Y2[(pat >= 5) & (x == 0)] = np.nan
    r2 = cf.fe_test(Y2, x, pat)
    assert r2["n_inf"][0] == 5 and not r2["tested"][0]


def test_fov_niche_tests_shapes():
    U, G, S, D = 12, 4, 2, 3
    rng = np.random.default_rng(2)
    pat = np.repeat(np.arange(6), 2)
    comp = {}
    for c in ("X", "C", "C_nc"):
        v = np.full((U, G, S, S, D), np.nan)
        v[0::2, 0] = 1 + 0.1 * rng.standard_normal((6, S, S, D))
        v[1::2, 2] = 0.1 * rng.standard_normal((6, S, S, D))
        comp[c] = v.reshape(U * G, S, S, D)
    cf.UNIT_PATIENT.append(pat)
    df = cf.fov_niche_tests(comp, U, G, [0, 1], 2, cs.MIN_UNITS)
    c = df[df.component == "C"]
    assert set(c.niche) == {0} and len(c) == S * S * D
    assert (c.t > 0).all() and (c.n_patients == 6).all() and c.call.all()
    cf.UNIT_PATIENT.append(pat[:5])
    with pytest.raises(ValueError):
        cf.fov_niche_tests(comp, U, G, [0], 2, cs.MIN_UNITS)


def test_fov_units():
    niche = np.array(["REF", "CRC", "none", "TVA", "REF", "CRC"])
    patient = np.array(["b", "b", "a", "a", "b", "b"])
    fov = np.array(["s|1", "s|1", "t|2", "t|2", "s|3", "s|3"])
    unit, names, up, group, tested = cf.fov_units(niche, patient, fov)
    assert tested == ["CRC", "TVA"] and list(group) == [2, 0, 3, 1, 2, 0]
    assert len(names) == 6 and list(up[unit]) == list(patient)
    assert unit[0] != unit[1] and unit[1] != unit[5]


@pytest.fixture(scope="module")
def small_sims():
    kw = dict(n_patients=3, crop_cells=12000, n_blocks=2)
    return {sc: cf.make_sim(sc, cf.SMOKE_SEED, **kw) for sc in ("contact_16", "recvonly_16", "null")}


def test_fov_sim_structure(small_sims):
    sim = small_sims["contact_16"]
    assert sim.n_units == 3 * (2 * 2 + 1) and len(sim.tile_patient) == sim.n_units
    assert len(sim.ct) == 3 * 12000
    expect = {"niche": {0}, "ref": {1}, "other": {2}}
    for u in range(sim.n_units):
        cells = sim.unit == u
        assert set(sim.group[cells].tolist()) == expect[sim.unit_kind[u]]
        assert (sim.crop[cells] == sim.tile_patient[u]).all()
    for p in range(3):
        m = sim.crop == p
        assert (sim.group[m] == 0).sum() == 2 * cf.FOV_CELLS
        assert (sim.group[m] == 1).sum() == 2 * cf.FOV_CELLS
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    pl = (sim.ct[sim.src] == s_c) & (sim.ct[sim.dst] == r_c)
    n = np.bincount(sim.unit[sim.src[pl]], minlength=sim.n_units)
    for p in range(3):
        for kind in ("niche", "ref"):
            us = np.flatnonzero((sim.tile_patient == p) & (sim.unit_kind == kind))
            assert (n[us] >= cs.MIN_EDGES).any()
    assert sim.truth()["N"]["C"][0] == {(s_c, r_c, cs.CONTACT_PROGRAM)}


def test_one_end_fov_sim(small_sims):
    a, b = small_sims["contact_16"], small_sims["recvonly_16"]
    assert isinstance(b, cf.FovSim) and isinstance(b, eb.OneEndSim)
    assert np.array_equal(a.ct, b.ct) and np.array_equal(a.unit, b.unit)
    assert b.truth()["N"]["C"] == (set(), set())


def test_sender_draws_per_crop(small_sims):
    sim = small_sims["null"]
    u0 = sim.unit.copy()
    sd = cf.sim_sender_draws(sim, cf.SMOKE_SEED)
    assert np.array_equal(sim.unit, u0)
    assert (sim.crop[sd] == sim.crop[sim.src][None]).all()


def test_install_routes_fov_test(monkeypatch):
    monkeypatch.setattr(ns, "niche_tests", ns.niche_tests)
    monkeypatch.setattr(bcs, "rule_tables", bcs.rule_tables)
    monkeypatch.setattr(bcs, "constants", bcs.constants)
    cf.install()
    assert ns.niche_tests is cf.fov_niche_tests and bcs.constants is cf.constants


def test_run_real_path_end_to_end(small_sims, tmp_path, monkeypatch):
    sim = copy.copy(small_sims["contact_16"])
    sd = cf.sim_sender_draws(sim, cf.SMOKE_SEED)
    sim.tile_patient = np.array([f"P{p}" for p in sim.tile_patient])
    sim.is_real = True
    sim.type_names = sim.ct_names
    sim.program_names = [f"p{d}" for d in range(len(sim.programs))]
    monkeypatch.setattr(ns, "niche_tests", ns.niche_tests)
    monkeypatch.setattr(bcs, "rule_tables", bcs.rule_tables)
    monkeypatch.setattr(bcs, "constants", bcs.constants)
    monkeypatch.setattr(cf, "MIN_PATIENTS", 2)
    info = {"disease_niches": ["N"], "type_names": sim.ct_names,
            "program_names": sim.program_names}
    cf.run_real(sim, info, ["model_free"], tmp_path, "cpu", 1, sd, name="real_fake_fov")
    d = tmp_path / "real_fake_fov"
    t = pd.read_csv(d / "tests.csv.gz")
    assert set(t.rule) == set(cf.RULES) and len(t)
    s = json.loads((d / "summary.json").read_text())
    assert s["constants"]["N_BLOCKS"] == cf.N_BLOCKS
    pc = pd.read_csv(d / "patient_check.csv")
    nb = int(t[(t.rule == "both") & (t.component == "C")].call.sum())
    assert len(pc) == nb and "known_biology" in pc.columns
    sbc.use_study("crcfov")
    try:
        (tmp_path / "summary").mkdir()
        sbc.stage2(tmp_path, tmp_path / "summary")
        assert "Patient check" in (tmp_path / "summary" / "STAGE2.md").read_text()
    finally:
        sbc.use_study("bothends")


def test_summariser_study_switch():
    sbc.use_study("crcfov")
    try:
        assert sbc.bcs is cf and sbc.bcs.OUT == cf.OUT
        rows = [{"estimator": "seedtopic", "rule": "both", "scenario": sc, "seed": s,
                 "n_tests": 10, "n_false": 0, "true_called": int(sc in cf.CONTACT),
                 "contact_cell_called": int(sc in cf.CONTACT), "t_contact_cell": 6.0,
                 "C_nc_calls": 0, "n_calls": int(sc in cf.CONTACT), "fdp": 0.0}
                for s in cf.SEEDS for sc in cf.SCENARIOS]
        assert sbc.verdict(pd.DataFrame(rows))["usable"]
    finally:
        sbc.use_study("bothends")


def test_main_guards(tmp_path):
    with pytest.raises(SystemExit):
        cf.main(["--sim", "--scenario", "null", "--seed", "70"])
    with pytest.raises(SystemExit):
        cf.main(["--sim", "--scenario", "null", "--seed", str(cf.SMOKE_SEED)])
    with pytest.raises(SystemExit):
        cf.main(["--sim", "--scenario", "null", "--seed", "80", "--n_epochs", "30",
                 "--out_root", str(tmp_path)])
    with pytest.raises(SystemExit):
        cf.main(["--real", "--out_root", str(tmp_path)])
