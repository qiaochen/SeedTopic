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
import explore_bothends as eb  # noqa: E402
import summarize_bothends_contact as sbc  # noqa: E402


def side(t, p, comp="C"):
    n = len(t)
    return pd.DataFrame({"estimator": "seedtopic", "component": comp, "niche": 0,
                         "s": np.arange(n), "r": 0, "d": 0, "t": t, "p": p,
                         "effect": np.sign(t) * 0.1})


def test_both_table_intersection_union():
    tR = side([5.0, 5.0, -4.0, 0.5], [1e-6, 1e-6, 1e-5, 0.6])
    tS = side([6.0, -6.0, -3.0, 0.4], [1e-7, 1e-7, 1e-3, 0.7])
    b = eb.both_table(tR, tS).sort_values("s")
    assert np.allclose(b.p, [1e-6, 1.0, 1e-3, 0.7])
    assert np.allclose(b.t, [5.0, 0.0, -3.0, 0.4])
    assert list(b.call) == [True, False, True, False]


def test_both_table_needs_both_sides_tested():
    tR = side([5.0, 5.0], [1e-6, 1e-6])
    tS = side([5.0], [1e-6])
    assert len(eb.both_table(tR, tS)) == 1


class IdentityRng:
    def poisson(self, mu):
        return mu


@pytest.mark.parametrize("end", ["R", "L"])
def test_one_end_counts(end):
    obj = SimpleNamespace(one_end=end, member=np.eye(cs.CONTACT_PROGRAM + 1, dtype=bool),
                          A_L=np.eye(cs.CONTACT_PROGRAM + 1), A_R=np.eye(cs.CONTACT_PROGRAM + 1))
    D = cs.CONTACT_PROGRAM + 1
    base = np.ones((3, D))
    lib = np.full(3, 100.0)
    src, dst = np.array([0, 0]), np.array([1, 2])
    rates = {cs.CONTACT_PROGRAM: (12.0, np.array([True, True]))}
    L, R = eb.OneEndSim._counts_cells(obj, src, dst, rates, base.copy(), base.copy(), lib,
                                      IdentityRng())
    flat = np.full(D, 100.0 / D)
    if end == "R":
        assert np.allclose(L, flat)
        assert (R[1:, cs.CONTACT_PROGRAM] > flat[0]).all() and np.allclose(R[0], flat)
    else:
        assert np.allclose(R, flat)
        assert L[0, cs.CONTACT_PROGRAM] > flat[0] and np.allclose(L[1:], flat)


def test_check_sender_draws():
    ct = np.array([0, 0, 1, 1])
    src, dst = np.array([0, 1]), np.array([2, 3])
    bcs.check_sender_draws(np.array([[1, 0], [0, 1]]), src, dst, ct)
    with pytest.raises(ValueError):
        bcs.check_sender_draws(np.array([[2, 0], [0, 1]]), src, dst, ct)
    with pytest.raises(ValueError):
        bcs.check_sender_draws(np.array([[1, 0], [0, 1]]), src, np.array([1, 3]), ct)


def test_real_sender_draws(tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    coords = rng.uniform(0, 100, (n, 2))
    sample = np.repeat([0, 1], n // 2)
    ct = rng.integers(0, 3, n)
    src, dst = [], []
    for s in (0, 1):
        idx = np.flatnonzero(sample == s)
        for i in idx:
            d = np.linalg.norm(coords[idx] - coords[i], axis=1)
            for j in idx[np.argsort(d)[1:4]]:
                src.append(i)
                dst.append(j)
    src, dst = np.array(src), np.array(dst)
    dist = np.linalg.norm(coords[src] - coords[dst], axis=1)
    p = tmp_path / "edges.npz"
    np.savez(p, src=src, dst=dst, coords=coords, sample=sample, dist=dist)
    data = SimpleNamespace(edges_path=str(p), src=src, dst=dst, ct=ct)
    sd = bcs.real_sender_draws(data)
    assert sd.shape == (2, len(src))
    assert (ct[sd] == ct[src][None]).all() and (sample[sd] == sample[src][None]).all()
    assert not (sd == dst[None]).any()
    assert not np.array_equal(sd[0], sd[1])


def runs_df(rows):
    base = {"estimator": "seedtopic", "rule": "both", "n_tests": 100, "n_false": 0,
            "true_called": 0, "contact_cell_called": 0, "t_contact_cell": None, "C_nc_calls": 0,
            "n_calls": 0, "fdp": 0.0}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_verdict_trap_closes_and_futility(tmp_path, monkeypatch):
    d = runs_df([{"scenario": "recvonly_16", "seed": s, "n_calls": 2, "n_false": 2, "fdp": 1.0}
                 for s in (50, 51)])
    v = sbc.verdict(d)
    assert "V3 recvonly_16" in v["closed"] and not v["possible"] and not v["usable"]
    monkeypatch.setattr(sbc, "runs", lambda res: pd.concat(
        [d, d.assign(estimator="model_free")], ignore_index=True))
    assert sbc.futility(tmp_path)


def test_verdict_open_and_usable():
    rows = []
    for s in bcs.SEEDS:
        for sc in bcs.SCENARIOS:
            r = {"scenario": sc, "seed": s}
            if sc in bcs.CONTACT:
                r.update(n_calls=1, true_called=1, contact_cell_called=1, t_contact_cell=6.0)
            rows.append(r)
    v = sbc.verdict(runs_df(rows))
    assert v["usable"] and not v["closed"]
    v2 = sbc.verdict(runs_df(rows[:9]))
    assert v2["possible"] and not v2["usable"]


def test_v2_closes_when_power_cannot_reach():
    rows = [{"scenario": "contact_16", "seed": s} for s in (50, 51, 52)]
    v = sbc.verdict(runs_df(rows))
    assert "V2" in v["closed"]


def test_main_guards(tmp_path):
    with pytest.raises(SystemExit):
        bcs.main(["--sim", "--scenario", "null", "--seed", "10"])
    with pytest.raises(SystemExit):
        bcs.main(["--sim", "--scenario", "null", "--seed", str(bcs.SMOKE_SEED)])
    with pytest.raises(SystemExit):
        bcs.main(["--sim", "--scenario", "null", "--seed", "50", "--n_epochs", "2",
                  "--out_root", str(tmp_path)])
    with pytest.raises(SystemExit):
        bcs.main(["--real", "--out_root", str(tmp_path)])
