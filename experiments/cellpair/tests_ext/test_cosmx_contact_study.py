import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import bothends_contact_study as bcs  # noqa: E402
import condition_study as cs  # noqa: E402
import cosmx_contact_study as cc  # noqa: E402
import explore_bothends as eb  # noqa: E402
import summarize_bothends_contact as sbc  # noqa: E402

USED_SEEDS = set(range(0, 15)) | set(range(20, 25)) | set(range(30, 35)) | set(range(40, 55)) \
    | {96, 98, 99}


def test_seeds_fresh_and_criteria_shared():
    assert not set(cc.SEEDS) & USED_SEEDS
    assert cc.SMOKE_SEED not in cc.SEEDS
    for k in ("SCENARIOS", "NO_TRUTH", "CONTACT", "TRAPS", "POWER_SCENARIO", "MIN_SEEDS_CALLED",
              "MAX_SEEDS_WITH_CALLS", "FDP_BAR", "RULES", "ESTIMATORS"):
        assert getattr(cc, k) == getattr(bcs, k)


def test_tile_groups():
    niche = np.array(["tumor interior", "stroma", "immune", "stroma", "tumor interior"])
    sample = np.array(["A", "A", "B", "B", "B"])
    fov = np.array([1, 1, 1, 2, 2])
    unit, names, group, tested = cc.tile_groups(niche, sample, fov)
    assert tested == ["immune", "stroma"]
    assert list(group) == [2, 1, 0, 1, 2]
    assert names == ["A|1", "B|1", "B|2"] and list(unit) == [0, 0, 1, 2, 2]
    with pytest.raises(ValueError):
        cc.tile_groups(np.array(["stroma"]), np.array(["A"]), np.array([1]))


@pytest.fixture(scope="module")
def small_sims():
    return {sc: cc.make_sim(sc, cc.SMOKE_SEED, n_tiles=4)
            for sc in ("contact_16", "recvonly_16", "null")}


def test_tile_sim_structure(small_sims):
    sim = small_sims["contact_16"]
    assert sim.n_units == 4 and list(sim.tile_patient) == [0, 1, 2, 0]
    assert len(sim.ct) == 4 * cc.TILE_CELLS
    assert (sim.unit[sim.src] == sim.unit[sim.dst]).all()
    assert (sim.unit[sim.nl_dst] == sim.unit[sim.src]).all()
    assert (sim.ct[sim.nl_dst] == sim.ct[sim.dst]).all()
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    for u in range(4):
        g = sim.group[sim.unit == u]
        assert abs((g == 0).mean() - cc.NICHE_SHARE) < 1e-3
        assert abs((g == 1).mean() - cc.REF_SHARE) < 1e-3
        e = (sim.unit[sim.src] == u) & (sim.ct[sim.src] == s_c) & (sim.ct[sim.dst] == r_c)
        for grp in (0, 1):
            assert (e & (sim.group[sim.src] == grp)).sum() >= cs.MIN_EDGES
    assert sim.truth()["N"]["C"][0] == {(s_c, r_c, cs.CONTACT_PROGRAM)}
    assert sim.n_groups == 3 and sim.niches == [0] and sim.ref == 1


def test_one_end_tile_sim(small_sims):
    a, b = small_sims["contact_16"], small_sims["recvonly_16"]
    assert isinstance(b, cc.TileSim) and isinstance(b, eb.OneEndSim)
    assert np.array_equal(a.ct, b.ct) and np.array_equal(a.group, b.group)
    assert b.truth()["N"]["C"] == (set(), set())
    assert b.contact_cell == a.contact_cell
    s_c, r_c = a.type_pairs[cs.CONTACT_PROGRAM]
    lig = a.lig[a.programs[cs.CONTACT_PROGRAM]]
    rec = a.rec[a.programs[cs.CONTACT_PROGRAM]]
    sn = (a.ct == s_c) & (a.group == 0)
    rn = (a.ct == r_c) & (a.group == 0)
    fl = lambda s, M, cols, m: (M[m][:, cols].sum(1) / s.lib[m]).mean()  # noqa: E731
    assert fl(b, b.L, lig, sn) < fl(a, a.L, lig, sn)
    assert fl(b, b.R, rec, rn) > 0.8 * fl(a, a.R, rec, rn)


def test_sender_draws_per_tile(small_sims):
    sim = small_sims["null"]
    sd = eb.receiver_kept_sender_draws(sim, cc.SMOKE_SEED)
    bcs.check_sender_draws(sd, sim.src, sim.dst, sim.ct)
    assert (sim.unit[sd] == sim.unit[sim.src][None]).all()


def test_patient_check_lopo():
    U, G, S, D = 9, 2, 1, 1
    rng = np.random.default_rng(0)
    data = SimpleNamespace(unit_mask=np.ones(U, bool), ref=1,
                           tile_patient=np.repeat(["p0", "p1", "p2"], 3))
    CR = np.zeros((U, G, S, S, D))
    CS = np.zeros((U, G, S, S, D))
    CR[:, 0, 0, 0, 0] = 1.0 + 0.05 * rng.standard_normal(U)
    CS[:, 0, 0, 0, 0] = 0.8 + 0.05 * rng.standard_normal(U)
    both = pd.DataFrame({"estimator": ["seedtopic"], "component": ["C"], "niche": [0], "s": [0],
                         "r": [0], "d": [0], "t_R": [9.0], "t_S": [8.0], "q": [1e-4],
                         "call": [True]})
    orig = cc.side_contrast
    try:
        cc.side_contrast = lambda data, sc, den, nc: CR if den == "os0" else CS
        pc = cc.patient_check(data, {}, both)
        assert bool(pc.lopo_holds.iloc[0]) and pc.n_patients.iloc[0] == 3
        CS[:3, 0, 0, 0, 0] = 5.0
        CS[3:, 0, 0, 0, 0] = -0.1 + 0.05 * rng.standard_normal(6)
        pc = cc.patient_check(data, {}, both)
        assert not bool(pc.lopo_holds.iloc[0])
    finally:
        cc.side_contrast = orig
    assert cc.patient_check(data, {}, both.assign(call=False)).empty


def test_run_real_path_end_to_end(small_sims, tmp_path, monkeypatch):
    sim = copy.copy(small_sims["contact_16"])
    sim.tile_patient = np.array([f"P{p}" for p in sim.tile_patient])
    sim.is_real = True
    sd = eb.receiver_kept_sender_draws(sim, cc.SMOKE_SEED)
    monkeypatch.setattr(bcs, "rule_tables", bcs.rule_tables)
    monkeypatch.setattr(bcs, "constants", bcs.constants)
    monkeypatch.setattr(cs, "MIN_UNITS", 2)
    info = {"disease_niches": ["N"], "type_names": sim.ct_names,
            "program_names": [f"p{d}" for d in range(len(sim.programs))]}
    cc.run_real(sim, info, ["model_free"], tmp_path, "cpu", 1, sd, name="real_fake_niche")
    d = tmp_path / "real_fake_niche"
    t = pd.read_csv(d / "tests.csv.gz")
    assert set(t.rule) == set(cc.RULES) and len(t)
    s = __import__("json").loads((d / "summary.json").read_text())
    assert s["constants"]["N_TILES"] == cc.N_TILES
    pc = pd.read_csv(d / "patient_check.csv")
    nb = int(t[(t.rule == "both") & (t.component == "C")].call.sum())
    assert len(pc) == nb
    sbc.use_study("cosmx")
    try:
        (tmp_path / "summary").mkdir()
        sbc.stage2(tmp_path, tmp_path / "summary")
        assert "Patient check" in (tmp_path / "summary" / "STAGE2.md").read_text()
    finally:
        sbc.use_study("bothends")


def test_summariser_study_switch():
    sbc.use_study("cosmx")
    try:
        assert sbc.bcs is cc
        rows = [{"estimator": "seedtopic", "rule": "both", "scenario": sc, "seed": s,
                 "n_tests": 10, "n_false": 0, "true_called": int(sc in cc.CONTACT),
                 "contact_cell_called": int(sc in cc.CONTACT), "t_contact_cell": 6.0,
                 "C_nc_calls": 0, "n_calls": int(sc in cc.CONTACT), "fdp": 0.0}
                for s in cc.SEEDS for sc in cc.SCENARIOS]
        assert sbc.verdict(pd.DataFrame(rows))["usable"]
    finally:
        sbc.use_study("bothends")


def test_main_guards(tmp_path):
    with pytest.raises(SystemExit):
        cc.main(["--sim", "--scenario", "null", "--seed", "50"])
    with pytest.raises(SystemExit):
        cc.main(["--sim", "--scenario", "null", "--seed", str(cc.SMOKE_SEED)])
    with pytest.raises(SystemExit):
        cc.main(["--sim", "--scenario", "null", "--seed", "60", "--n_tiles", "4",
                 "--out_root", str(tmp_path)])
    with pytest.raises(SystemExit):
        cc.main(["--real", "--out_root", str(tmp_path)])
