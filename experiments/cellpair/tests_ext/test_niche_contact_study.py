"""Unit tests for niche_contact_study and its summariser (verdicts and futility bounds)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import condition_study as cs  # noqa: E402
import niche_contact_study as ncs  # noqa: E402
import niche_study as ns  # noqa: E402
import summarize_niche_contact_study as snc  # noqa: E402


def test_constants_agree():
    assert tuple(snc.SEEDS) == ncs.SEEDS and tuple(snc.NO_TRUTH) == ncs.NO_TRUTH
    assert snc.POWER_SCENARIO == ncs.POWER_SCENARIO and set(snc.SCENARIOS) == set(cs.SCENARIOS)
    assert not set(ncs.SEEDS) & {0, 1}


def test_contact_table_bh_on_c_only():
    rng = np.random.default_rng(0)
    rows = []
    for est in ("e1", "e2"):
        for a, comp in [("N", "C"), ("N", "X"), ("N", "C_nc"), ("P", "C")]:
            for i in range(50):
                rows.append({"estimator": est, "analysis": a, "component": comp, "niche": 0,
                             "s": i, "r": 0, "d": 0,
                             "p": rng.uniform() * (0.001 if i < 5 else 1)})
    t = ncs.contact_table(pd.DataFrame(rows))
    assert set(t.component) == {"C", "C_nc"} and len(t) == 200 and "analysis" not in t
    for est in ("e1", "e2"):
        for c in ("C", "C_nc"):
            g = t[(t.estimator == est) & (t.component == c)]
            np.testing.assert_allclose(g.q, cs.bh(g.p.to_numpy()))


def test_evaluate():
    df = pd.DataFrame({"component": ["C"] * 4 + ["C_nc"], "s": [0, 0, 1, 2, 0],
                       "r": [1, 2, 1, 3, 1], "d": [3, 3, 3, 0, 3], "t": [6.0, 1, 2, 5, 0],
                       "call": [True, True, False, True, True]})
    ev = ncs.evaluate(df, ({(0, 1, 3)}, {(0, 2, 3), (1, 1, 3)}))
    assert (ev["n_calls"], ev["n_false"], ev["n_true_called"], ev["t_true"]) == (3, 1, 1, 6.0)
    assert ev["fdp"] == pytest.approx(1 / 3) and ev["C_nc_calls"] == 1


def _rows(spec):
    return pd.DataFrame([{"scenario": sc, "seed": s, "n_calls": c, "fdp": f, "n_true_called": h}
                         for sc, s, c, f, h in spec])


def test_verdict_pass_and_futility_bounds():
    full = [(sc, s, 0, 0.0, 0) for sc in snc.NO_TRUTH for s in snc.SEEDS]
    full += [(sc, s, 2, 0.0, 1) for sc in ("contact_4", "contact_16", "contact_64")
             for s in snc.SEEDS]
    v = snc.verdict(_rows(full))
    assert v["interpretable"] and v["possible"]
    two_null = _rows([("null", 5, 1, 1.0, 0), ("null", 6, 3, 1.0, 0)])
    assert not snc.verdict(two_null)["possible"]
    one_null = _rows([("null", 5, 1, 1.0, 0)])
    assert snc.verdict(one_null)["possible"] and not snc.verdict(one_null)["V1_pass"]
    misses = _rows([("contact_16", s, 0, 0.0, 0) for s in (5, 6, 7)])
    assert not snc.verdict(misses)["V2"]["possible"]
    two_miss = _rows([("contact_16", s, 0, 0.0, 0) for s in (5, 6)])
    assert snc.verdict(two_miss)["V2"]["possible"]
    fdp = _rows([("contact_64", 5, 2, 0.5, 1), ("contact_64", 6, 2, 0.05, 1)])
    assert not snc.verdict(fdp)["possible"]


def _write(res, est_rows):
    for (sc, seed), evs in est_rows.items():
        d = res / f"sim_{sc}_s{seed}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"info": {"scenario": sc, "seed": seed},
            "estimators": {e: {"evaluation": ev, "runtime_s": 1} for e, ev in evs.items()}}))


def test_futility_needs_all_estimators_closed(tmp_path):
    ev = lambda c: {"n_calls": c, "fdp": 1.0 if c else 0.0, "n_true_called": 0,  # noqa: E731
                    "n_false": c}
    _write(tmp_path, {("null", 5): {"seedtopic": ev(1), "model_free": ev(1)},
                      ("null", 6): {"seedtopic": ev(2), "model_free": ev(0)}})
    assert not snc.futility(tmp_path)
    _write(tmp_path, {("null", 7): {"seedtopic": ev(0), "model_free": ev(4)}})
    assert snc.futility(tmp_path)


def test_end_to_end_model_free(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "MIN_UNITS", 3)
    monkeypatch.setattr(ncs, "git_commit", lambda: "test")
    sim = ns.NicheSim("contact_64", 5, pathology=(60, 80, 100, 100))
    ncs.run("toy", sim, {"x": 1}, ["model_free"], tmp_path, "cpu", 2,
            truth=sim.truth()["N"]["C"])
    s = json.loads((tmp_path / "toy" / "summary.json").read_text())
    ev = s["estimators"]["model_free"]["evaluation"]
    assert ev["n_true"] == 1 and set(ev) >= {"fdp", "t_true", "C_nc_calls"}
    df = pd.read_csv(tmp_path / "toy" / "tests.csv.gz")
    assert set(df.component) == {"C", "C_nc"}
