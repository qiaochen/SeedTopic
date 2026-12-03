"""Unit tests for comm_niche_study and summarize_comm_niche (seededntm environment).
The Harmonics step is checked by tests_ext/check_comm_niche_harmonics.py (harmonics env)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import comm_niche_study as cns  # noqa: E402
import condition_study as cs  # noqa: E402
import niche_contact_study as ncs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import niche_study as ns  # noqa: E402
import summarize_comm_niche as scn  # noqa: E402
import summarize_niche_contact_study as snc  # noqa: E402


def test_design():
    p = cns.pathology()
    assert p[:cns.N_CASE] == tuple(ns.SIM_PATHOLOGY) and p[cns.N_CASE:] == (0,) * 9
    assert len(cns.DISCOVERY) == len(cns.TEST) == 13 and len(cns.CONTROLS) == 9
    assert sorted(cns.DISCOVERY + cns.TEST) == list(range(cns.N_CASE))
    assert not set(cns.CONTROLS) & set(cns.DISCOVERY + cns.TEST)
    patho = np.asarray(ns.SIM_PATHOLOGY, float)
    assert abs(patho[list(cns.DISCOVERY)].mean() - patho[list(cns.TEST)].mean()) < 5
    used = set(v3.SEEDS) | set(snc.SEEDS) | {cns.SMOKE_SEED}
    assert not set(cns.SEEDS) & used and len(cns.SEEDS) == len(snc.SEEDS)
    assert cns.SCENARIOS == snc.SCENARIOS == cs.SCENARIOS and cns.ESTIMATORS == cs.ESTIMATORS
    scn.check_constants()
    r = cns.roles(np.array([0, 1, 26, 34, 25]))
    np.testing.assert_array_equal(r, [1, 2, 0, 0, 2])


def test_profiles_by_hand():
    ct = np.array([0, 1, 1, 0])
    src, dst = np.array([0, 1, 2]), np.array([1, 2, 0])
    w = np.array([[1.0, 3.0], [2.0, 2.0], [0.0, 0.0]])
    P = cns.comm_profiles(src, dst, ct, w, 4, 2).toarray()
    exp = np.zeros((4, 8))
    exp[0, [2, 3]] = [0.25, 0.75]
    exp[1, [2, 3]] = [0.25, 0.25]
    exp[1, [4, 5]] = [0.125, 0.375]
    exp[2, [6, 7]] = [0.5, 0.5]
    exp[3] = 1 / 8
    np.testing.assert_allclose(P, exp)
    np.testing.assert_allclose(P.sum(1), 1)


def test_profiles_reject_negative():
    try:
        cns.comm_profiles(np.array([0]), np.array([1]), np.array([0, 0]),
                          np.array([[-1.0, 1.0]]), 2, 1)
    except ValueError:
        return
    raise AssertionError("negative scores accepted")


def synthetic(seed=0, n=600, effect_test=1.0, effect_other=3.0):
    """35 units; cells 0..n/2-1 of each unit in group 0 (the 'CSN'), rest basic. Types alternate.
    Real score of (0 -> 1, program 0) raised inside group 0 of test units by effect_test, and of
    (1 -> 0, program 1) inside group 0 of non-test units by effect_other."""
    rng = np.random.default_rng(seed)
    U = cns.N_CASE + cns.N_CTRL
    unit = np.repeat(np.arange(U), n)
    ct = np.tile(np.arange(n) % 2, U)
    grp = np.tile((np.arange(n) >= n // 2).astype(int), U)
    src, dst = [], []
    for u in range(U):
        for half in (0, 1):
            cells = u * n + half * n // 2 + np.arange(n // 2)
            for _ in range(4):
                src.append(cells)
                dst.append(rng.permutation(cells))
    src, dst = np.concatenate(src), np.concatenate(dst)
    E = len(src)
    sc = {k: rng.gamma(20.0, 0.05, (E, 2)) for k in ("real", "null_local", "null_local2")}
    in0 = grp[src] == 0
    is_test = np.isin(unit[src], cns.TEST)
    a = in0 & is_test & (ct[src] == 0) & (ct[dst] == 1)
    sc["real"][a, 0] *= 1 + effect_test
    b = in0 & ~is_test & (ct[src] == 1) & (ct[dst] == 0)
    sc["real"][b, 1] *= 1 + effect_other
    return unit, ct, grp, src, dst, sc


def test_contrast_uses_test_patients_only():
    unit, ct, grp, src, dst, sc = synthetic()
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    tu = np.zeros(35, bool)
    tu[list(cns.TEST)] = True
    df = cns.contrast(sc, eps, src, dst, ct, unit, grp, tu, 2, [0], 1, 2, "e")
    assert set(df.component) == {"C", "C_nc"} and (df.n_units == 13).all()
    calls = set(map(tuple, df.loc[df.call & (df.component == "C"), ["s", "r", "d"]].to_numpy()))
    assert (0, 1, 0) in calls and (1, 0, 1) not in calls
    ev = ncs.evaluate(df, ({(0, 1, 0)}, set()))
    assert ev["n_true_called"] == 1 and ev["n_tests"] == 8


def test_contrast_without_csn():
    unit, ct, grp, src, dst, sc = synthetic()
    tu = np.zeros(35, bool)
    tu[list(cns.TEST)] = True
    df = cns.contrast(sc, np.ones(2), src, dst, ct, unit, grp, tu, 1, [], 0, 2, "e")
    assert df.empty and list(df.columns) == cns.TEST_COLUMNS
    ev = ncs.evaluate(df, ({(0, 1, 0)}, set()))
    assert ev["n_calls"] == 0 and ev["n_true_called"] == 0 and ev["t_true"] is None


def test_recovery():
    p = np.array([1, 1, 1, 0, 0, 0], bool)
    c = np.array([1, 1, 0, 1, 0, 0], bool)
    r = cns.recovery(p, c)
    assert r["recall"] == 2 / 3 and r["precision"] == 2 / 3 and r["jaccard"] == 0.5
    assert cns.recovery(p, np.zeros(6, bool))["precision"] == 0


def write_work(root: Path, scenario="contact_16", seed=20, csn=True):
    unit, ct, grp, src, dst, sc = synthetic()
    work = root / "work" / cns.run_name(scenario, seed)
    work.mkdir(parents=True)
    np.savez(work / "sim.npz", coords=np.zeros((len(ct), 2)), ct=ct, unit=unit,
             planted=grp == 0, src=src, dst=dst, nl_dst=dst, nl2_dst=dst)
    meta = {"info": {"scenario": scenario, "seed": seed, "n_types": 2},
            "truth": {"true": [[0, 1, 0]], "affected": []},
            "estimators": {}, "seeds_md5": "x", "canonical": {}, "n_epochs": 800,
            "git_commit": "x", "packages": {}}
    for est in cns.ESTIMATORS:
        np.savez(work / f"scores_{est}.npz", eps=cs.EPS_FRAC * sc["real"].mean(0), **sc)
        meta["estimators"][est] = {"runtime_score_s": 1.0}
        lab = np.where(grp == 0, "R0", "B0") if csn else np.full(len(ct), "B0")
        pd.DataFrame({"niche": lab}).to_csv(work / f"labels_{est}.csv.gz", index=False)
        (work / f"niches_{est}.json").write_text(json.dumps({
            "status": "ok", "niches": ["B0", "R0"] if csn else ["B0"], "n_basic": 1,
            "csns": ["R0"] if csn else [], "runtime_niches_s": 1.0}))
    (work / "score.json").write_text(json.dumps(meta))


def test_test_step_and_summary(tmp_path):
    write_work(tmp_path)
    cns.test("contact_16", 20, tmp_path, cns.ESTIMATORS)
    s = json.loads((tmp_path / "sim_contact_16_s20" / "summary.json").read_text())
    for est in cns.ESTIMATORS:
        e = s["estimators"][est]
        assert e["n_csn"] == 1 and e["evaluation"]["n_true_called"] == 1
        d = s["descriptive"][est]
        assert d["niche_recovery"]["test"]["recall"] == 1.0
        assert d["oracle_planted_niche"]["n_true_called"] == 1
    t = pd.read_csv(tmp_path / "sim_contact_16_s20" / "tests.csv.gz")
    assert set(t.niche_name) == {"R0"} and (t.n_units <= 13).all()
    d = snc.runs(tmp_path)
    assert len(d) == 2 and set(d.estimator) == set(cns.ESTIMATORS)
    assert not snc.futility(tmp_path)
    assert len(scn.descriptive(tmp_path)) == 2


def test_test_step_without_csn(tmp_path):
    write_work(tmp_path, scenario="null", csn=False)
    cns.test("null", 20, tmp_path, cns.ESTIMATORS)
    s = json.loads((tmp_path / "sim_null_s20" / "summary.json").read_text())
    for est in cns.ESTIMATORS:
        assert s["estimators"][est]["evaluation"]["n_tests"] == 0
        assert s["estimators"][est]["n_csn"] == 0


def test_futility_closes_on_trap_calls(tmp_path):
    for seed in (20, 21):
        write_work(tmp_path, scenario="null", seed=seed)
        cns.test("null", seed, tmp_path, cns.ESTIMATORS)
    d = snc.runs(tmp_path)
    assert (d.n_calls > 0).all()
    assert snc.futility(tmp_path)
