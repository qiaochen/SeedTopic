import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import bothends_contact_study as bcs  # noqa: E402
import condition_study as cs  # noqa: E402
import crc_contact_study as cc  # noqa: E402
import explore_bothends as eb  # noqa: E402
import summarize_bothends_contact as sbc  # noqa: E402

USED_SEEDS = set(range(0, 15)) | set(range(20, 25)) | set(range(30, 35)) | set(range(40, 55)) \
    | set(range(60, 65)) | {96, 97, 98, 99}


def test_seeds_fresh_and_criteria_shared():
    assert not set(cc.SEEDS) & USED_SEEDS
    assert cc.SMOKE_SEED not in cc.SEEDS
    for k in ("SCENARIOS", "NO_TRUTH", "CONTACT", "TRAPS", "POWER_SCENARIO", "MIN_SEEDS_CALLED",
              "MAX_SEEDS_WITH_CALLS", "FDP_BAR", "RULES", "ESTIMATORS"):
        assert getattr(cc, k) == getattr(bcs, k)


def test_patient_groups():
    niche = np.array(["REF", "CRC", "none", "TVA", "REF", "CRC"])
    patient = np.array(["b", "b", "a", "a", "c", "c"])
    unit, names, group, tested = cc.patient_groups(niche, patient)
    assert tested == ["CRC", "TVA"]
    assert list(group) == [2, 0, 3, 1, 2, 0]
    assert names == ["a", "b", "c"] and list(unit) == [1, 1, 0, 0, 2, 2]
    with pytest.raises(ValueError):
        cc.patient_groups(np.array(["REF", "CRC"]), np.array(["a", "a"]))


@pytest.fixture(scope="module")
def small_sims():
    return {sc: cc.make_sim(sc, cc.SMOKE_SEED, n_units=3, unit_cells=8000)
            for sc in ("contact_16", "recvonly_16", "null")}


def test_patient_sim_structure(small_sims):
    sim = small_sims["contact_16"]
    assert sim.n_units == 3 and list(sim.tile_patient) == [0, 1, 2]
    assert len(sim.ct) == 3 * 8000
    assert (sim.unit[sim.src] == sim.unit[sim.dst]).all()
    assert (sim.unit[sim.nl_dst] == sim.unit[sim.src]).all()
    assert (sim.ct[sim.nl_dst] == sim.ct[sim.dst]).all()
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    for u in range(3):
        g = sim.group[sim.unit == u]
        assert abs((g == 0).mean() - cc.NICHE_SHARE) < 1e-3
        assert abs((g == 1).mean() - cc.REF_SHARE) < 1e-3
        e = (sim.unit[sim.src] == u) & (sim.ct[sim.src] == s_c) & (sim.ct[sim.dst] == r_c)
        assert (e & (sim.group[sim.src] == 0) & (sim.group[sim.dst] == 0)).sum() >= cs.MIN_EDGES
        assert (e & (sim.group[sim.src] == 1)).sum() >= cs.MIN_EDGES
    assert sim.truth()["N"]["C"][0] == {(s_c, r_c, cs.CONTACT_PROGRAM)}
    assert sim.n_groups == 3 and sim.niches == [0] and sim.ref == 1


def test_default_size_is_anchor():
    import inspect
    p = inspect.signature(cc.PatientSim.__init__).parameters
    assert p["n_units"].default == cc.N_UNITS == 6
    assert p["unit_cells"].default == cc.UNIT_CELLS == 20000


def test_one_end_patient_sim(small_sims):
    a, b = small_sims["contact_16"], small_sims["recvonly_16"]
    assert isinstance(b, cc.PatientSim) and isinstance(b, eb.OneEndSim)
    assert np.array_equal(a.ct, b.ct) and np.array_equal(a.group, b.group)
    assert b.truth()["N"]["C"] == (set(), set())
    assert b.contact_cell == a.contact_cell


def test_sender_draws_per_unit(small_sims):
    sim = small_sims["null"]
    sd = eb.receiver_kept_sender_draws(sim, cc.SMOKE_SEED)
    bcs.check_sender_draws(sd, sim.src, sim.dst, sim.ct)
    assert (sim.unit[sd] == sim.unit[sim.src][None]).all()


def test_known_biology():
    assert cc.known_biology("COLLAGEN", "CAF", "epi_prolif", 3.0) == "ECM"
    assert cc.known_biology("COLLAGEN", "CAF", "epi_prolif", -3.0) == ""
    assert cc.known_biology("COLLAGEN", "T_CD4", "CAF", 3.0) == ""
    assert cc.known_biology("MIF", "epi_stem", "macrophage", 2.0) == "MIF"
    assert cc.known_biology("CXCL", "CAF", "T_CD8", -2.0) == "CHEMO"
    assert cc.known_biology("CXCL", "CAF", "epi_stem", 2.0) == ""
    assert cc.known_biology("MHC-II", "DC", "T_CD4", -1.0) == "MHC-II"
    assert cc.known_biology("MK", "CAF", "T_CD4", 5.0) == ""


def test_run_real_path_end_to_end(small_sims, tmp_path, monkeypatch):
    sim = copy.copy(small_sims["contact_16"])
    sim.tile_patient = np.array([f"P{p}" for p in sim.tile_patient])
    sim.is_real = True
    sim.type_names = sim.ct_names
    sim.program_names = [f"p{d}" for d in range(len(sim.programs))]
    sd = eb.receiver_kept_sender_draws(sim, cc.SMOKE_SEED)
    monkeypatch.setattr(bcs, "rule_tables", bcs.rule_tables)
    monkeypatch.setattr(bcs, "constants", bcs.constants)
    monkeypatch.setattr(cs, "MIN_UNITS", 2)
    info = {"disease_niches": ["N"], "type_names": sim.ct_names,
            "program_names": sim.program_names}
    cc.run_real(sim, info, ["model_free"], tmp_path, "cpu", 1, sd, name="real_fake_niche")
    d = tmp_path / "real_fake_niche"
    t = pd.read_csv(d / "tests.csv.gz")
    assert set(t.rule) == set(cc.RULES) and len(t)
    s = json.loads((d / "summary.json").read_text())
    assert s["constants"]["UNIT_CELLS"] == cc.UNIT_CELLS
    assert s["constants"]["TESTED"] == list(cc.TESTED)
    pc = pd.read_csv(d / "patient_check.csv")
    nb = int(t[(t.rule == "both") & (t.component == "C")].call.sum())
    assert len(pc) == nb and "known_biology" in pc.columns
    sbc.use_study("crc")
    try:
        (tmp_path / "summary").mkdir()
        sbc.stage2(tmp_path, tmp_path / "summary")
        assert "Patient check" in (tmp_path / "summary" / "STAGE2.md").read_text()
    finally:
        sbc.use_study("bothends")


def test_summariser_study_switch():
    sbc.use_study("crc")
    try:
        assert sbc.bcs is cc and sbc.bcs.OUT == cc.OUT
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
        cc.main(["--sim", "--scenario", "null", "--seed", "60"])
    with pytest.raises(SystemExit):
        cc.main(["--sim", "--scenario", "null", "--seed", str(cc.SMOKE_SEED)])
    with pytest.raises(SystemExit):
        cc.main(["--sim", "--scenario", "null", "--seed", "70", "--unit_cells", "4000",
                 "--out_root", str(tmp_path)])
    with pytest.raises(SystemExit):
        cc.main(["--real", "--out_root", str(tmp_path)])
