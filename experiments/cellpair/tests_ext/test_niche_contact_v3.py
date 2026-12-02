"""Unit tests for niche_contact_v3 and its summariser."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import condition_study as cs  # noqa: E402
import niche_contact_study as ncs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import summarize_niche_contact_study as snc  # noqa: E402
import summarize_niche_contact_v3 as s3  # noqa: E402


def test_constants():
    assert not set(v3.SEEDS) & set(range(10)) and len(v3.SEEDS) == len(snc.SEEDS)
    assert v3.FDR_CALL < v3.FDP_BAR == snc.FDR == v3.DESCRIPTIVE_FDR
    assert s3.RES == v3.OUT and v3.OUT != ncs.HERE / "results_niche_contact_study"


def test_contact_table_threshold():
    p = np.r_[np.full(5, 1e-4), 0.0045, np.linspace(0.05, 1, 94)]
    df = pd.DataFrame({"estimator": "e", "analysis": "N", "component": "C", "niche": 0,
                       "s": np.arange(100), "r": 0, "d": 0, "p": p})
    df = pd.concat([df, df.assign(analysis="P"), df.assign(component="C_nc")],
                   ignore_index=True)
    t = v3.contact_table(df)
    assert len(t) == 200 and "analysis" not in t
    for c in ("C", "C_nc"):
        g = t[t.component == c]
        np.testing.assert_allclose(g.q, cs.bh(g.p.to_numpy()))
        np.testing.assert_array_equal(g.call, g.q < 0.05)
    assert (t.q < 0.1).sum() > t.call.sum()


def test_install_routes_v2_run():
    orig = (ncs.contact_table, ncs.constants, ncs.SEEDS, ncs.OUT)
    try:
        v3.install()
        assert ncs.contact_table is v3.contact_table
        c = ncs.constants()
        assert c["FDR_CALL"] == 0.05 and c["SEEDS"] == v3.SEEDS and c["version"] == 3
        assert "niche_study" in c and c["MIN_SEEDS_CALLED"] == snc.MIN_SEEDS_CALLED
    finally:
        ncs.contact_table, ncs.constants, ncs.SEEDS, ncs.OUT = orig


def _run(res, sc, seed, q_true, q_aff, q_false):
    d = res / f"sim_{sc}_s{seed}"
    d.mkdir(parents=True)
    tp = [[0, 1]] * 8
    tp[cs.CONTACT_PROGRAM] = [2, 3]
    (d / "summary.json").write_text(json.dumps({"info": {"scenario": sc, "seed": seed,
                                                         "type_pairs": tp}}))
    rows = [(2, 3, cs.CONTACT_PROGRAM, q_true), (2, 5, 1, q_aff), (6, 7, 1, q_false),
            (6, 7, 2, 0.9)]
    pd.DataFrame([{"estimator": "seedtopic", "component": c, "s": s, "r": r, "d": dd, "q": q}
                  for s, r, dd, q in rows for c in ("C", "C_nc")]).to_csv(
        d / "tests.csv.gz", index=False)


def test_rescored(tmp_path):
    _run(tmp_path, "contact_16", 10, 0.01, 0.06, 0.08)
    _run(tmp_path, "null", 10, 0.5, 0.06, 0.08)
    r = s3.rescored(tmp_path, 0.1).set_index("scenario")
    assert r.loc["contact_16", ["n_calls", "n_false", "n_true_called"]].tolist() == [3, 1, 1]
    assert r.loc["null", ["n_calls", "n_false", "n_true_called"]].tolist() == [2, 2, 0]
    r5 = s3.rescored(tmp_path, 0.05).set_index("scenario")
    assert r5.loc["contact_16", ["n_calls", "n_false"]].tolist() == [1, 0]
    assert r5.loc["null", "n_calls"] == 0


def test_futility_uses_v3_results(tmp_path):
    for seed in v3.SEEDS[:2]:
        d = tmp_path / f"sim_null_s{seed}"
        d.mkdir()
        ev = {"n_tests": 1, "n_calls": 1, "n_false": 1, "fdp": 1.0, "n_true": 0,
              "n_true_tested": 0, "n_true_called": 0, "t_true": None, "C_nc_tests": 1,
              "C_nc_calls": 0}
        (d / "summary.json").write_text(json.dumps({"info": {"scenario": "null", "seed": seed},
            "estimators": {e: {"evaluation": ev, "runtime_s": 1} for e in snc.ESTIMATORS}}))
    assert s3.futility(tmp_path)
