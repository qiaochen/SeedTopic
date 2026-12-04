"""Unit tests for tile_contact_study and summarize_tile_contact (seededntm environment)."""
import json
import sys
import types
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import comm_niche_study as cns  # noqa: E402
import condition_study as cs  # noqa: E402
import explore_locate_diag as eld  # noqa: E402
import explore_tile_split as ets  # noqa: E402
import niche_contact_study as ncs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import split_contact_study as scs  # noqa: E402
import summarize_tile_contact as stc  # noqa: E402
import tile_contact_study as tcs  # noqa: E402

S, D, U, N = 3, 4, 35, 1200


def test_design():
    used = (set(v3.SEEDS) | set(ncs.SEEDS) | set(cns.SEEDS) | set(scs.SEEDS)
            | set(range(cs.N_SEEDS)) | {cns.SMOKE_SEED, scs.SMOKE_SEED, scs.EXPLORATORY_SEED})
    assert not set(tcs.SEEDS) & used and tcs.SMOKE_SEED not in used | set(tcs.SEEDS)
    assert tcs.EXPLORATORY_SEED == 20 and len(tcs.SEEDS) == 5
    assert tcs.N_CASE + tcs.N_CTRL == len(cns.pathology())
    assert tcs.SCENARIOS == cs.SCENARIOS and tcs.ESTIMATORS == cs.ESTIMATORS
    assert (tcs.K_NEIGH, tcs.FRAC, tcs.FDR_CALL) == (100, 0.05, 0.05)
    assert (tcs.BLOCK_FACTOR, tcs.MIN_SIDE) == (ets.BLOCK_FACTOR, ets.MIN_SIDE)


def toy(seed=0, effect=2.0, common=0.0):
    """U units of N cells on a 10 x 10 square; 6 nearest-neighbour out-edges per cell; null
    receivers are random same-type cells among the receiver's 39 nearest neighbours. Real score of (0 -> 1, program 3) multiplied by
    1 + effect for edges whose sender has x < 3 (planted), in case units. With common > 0 both
    real and null scores of every edge with sender x < 3 are multiplied by 1 + common (a regional
    shift that is not communication)."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(U), N)
    coords = rng.uniform(0, 10, (U * N, 2))
    ct = rng.integers(0, S, U * N)
    src, dst, nl, nl2 = [], [], [], []
    for u in range(U):
        idx = np.arange(u * N, (u + 1) * N)
        _, nb = cKDTree(coords[idx]).query(coords[idx], k=40)
        s, d = np.repeat(idx, 6), idx[nb[:, 1:7].ravel()]
        src.append(s)
        dst.append(d)
        near = idx[nb[d - u * N, 1:]]
        for out in (nl, nl2):
            out.append(np.array([rng.choice(row[ct[row] == ct[x]]) if (ct[row] == ct[x]).any()
                                 else x for x, row in zip(d, near)]))
    src, dst, nl, nl2 = map(np.concatenate, (src, dst, nl, nl2))
    planted = coords[:, 0] < 3
    sc = {k: rng.gamma(20.0, 0.05, (len(src), D)) for k in ("real", "null_local", "null_local2")}
    a = planted[src] & (ct[src] == 0) & (ct[dst] == 1) & (unit[src] < tcs.N_CASE)
    sc["real"][a, 3] *= 1 + effect
    if common:
        for k in sc:
            sc[k][planted[src]] *= 1 + common
    return types.SimpleNamespace(unit=unit, coords=coords, ct=ct, src=src, dst=dst, nl=nl,
                                 nl2=nl2, planted=planted, sc=sc)


def test_tile_colour_checkerboard():
    t = toy(0)
    col = tcs.tile_colour(t.coords, t.src, t.dst, t.unit)
    np.testing.assert_array_equal(col, ets.tile_colour(t.coords, t.src, t.dst, t.unit))
    u0 = t.unit == 0
    e = t.unit[t.src] == 0
    side = tcs.BLOCK_FACTOR * np.median(np.linalg.norm(t.coords[t.src[e]] - t.coords[t.dst[e]],
                                                       axis=1))
    c = t.coords[u0]
    g = np.floor((c - c.min(0)) / side).astype(int)
    np.testing.assert_array_equal(col[u0], (g[:, 0] + g[:, 1]) % 2)
    assert 0.3 < col.mean() < 0.7


def test_locate_test_matches_exploratory():
    t = toy(1)
    col = tcs.tile_colour(t.coords, t.src, t.dst, t.unit)
    eps = cs.EPS_FRAC * t.sc["real"].mean(0)
    for rk, nk in (("real", "null_local"), ("null_local2", "null_local")):
        for k, frac in ((25, 0.1), (100, 0.05)):
            V, loc = tcs.locate_test(t.sc[rk], t.sc[nk], eps, t.ct, t.src, t.dst, t.nl, t.nl2,
                                     t.unit, t.coords, col, S, k, frac, t.planted, (0, 1, 3))
            V_ex, pr = eld.cross_fit("knn", k, frac, t.sc[rk], t.sc[nk], eps, t.ct, t.src, t.nl,
                                     t.nl2, t.dst, t.unit, t.coords, col, t.planted, S,
                                     (0, 1, 3), t.sc[rk], t.sc[nk], "real")
            np.testing.assert_allclose(V, V_ex, equal_nan=True)
            np.testing.assert_array_equal(loc, np.array(pr).reshape(-1, 6))


def test_locate_test_finds_planted_region():
    t = toy(2, effect=3.0)
    col = tcs.tile_colour(t.coords, t.src, t.dst, t.unit)
    eps = cs.EPS_FRAC * t.sc["real"].mean(0)
    V, loc = tcs.locate_test(t.sc["real"], t.sc["null_local"], eps, t.ct, t.src, t.dst, t.nl,
                             t.nl2, t.unit, t.coords, col, S, 100, 0.05, t.planted, (0, 1, 3))
    j = (0 * S + 1) * D + 3
    x = V[:tcs.N_CASE, j]
    assert np.isfinite(x).sum() >= tcs.N_CASE - 3 and np.nanmin(x) > 0.3
    assert np.abs(np.nanmean(V[tcs.N_CASE:, j])) < 0.15
    lo = tcs.localisation(loc)
    assert lo["purity_median"] > 0.8 and lo["n_patient_directions"] >= 2 * tcs.N_CASE - 6


def test_regional_shift_without_communication_is_not_called():
    t = toy(3, effect=0.0, common=2.0)
    col = tcs.tile_colour(t.coords, t.src, t.dst, t.unit)
    eps = cs.EPS_FRAC * t.sc["real"].mean(0)
    V, _ = tcs.locate_test(t.sc["real"], t.sc["null_local"], eps, t.ct, t.src, t.dst, t.nl,
                           t.nl2, t.unit, t.coords, col, S, 100, 0.05)
    df = scs.test_table(V, np.arange(U) < tcs.N_CASE, S, D, "e", "C")
    assert not df[df.question == "H"].call.any()


def test_region_ignores_test_colour_scores():
    """The region located on colour 0 (rows with colour 0) must not depend on colour-1 scores:
    a huge program-3 real score on half of the colour-1 edges leaves those rows unchanged, while
    the rows located on colour 1 do change."""
    t = toy(4, effect=0.0)
    col = tcs.tile_colour(t.coords, t.src, t.dst, t.unit)
    eps = cs.EPS_FRAC * t.sc["real"].mean(0)
    base = tcs.locate_test(t.sc["real"], t.sc["null_local"], eps, t.ct, t.src, t.dst, t.nl,
                           t.nl2, t.unit, t.coords, col, S, 100, 0.05, t.planted, (0, 1, 3))[1]
    r = t.sc["real"].copy()
    usable = (col[t.src] == col[t.dst]) & (col[t.dst] == col[t.nl]) & (col[t.nl] == col[t.nl2])
    r[usable & (col[t.src] == 1) & (t.coords[t.src, 0] > 5), 3] *= 50
    pert = tcs.locate_test(r, t.sc["null_local"], eps, t.ct, t.src, t.dst, t.nl, t.nl2, t.unit,
                           t.coords, col, S, 100, 0.05, t.planted, (0, 1, 3))[1]
    np.testing.assert_array_equal(base[base[:, 1] == 0], pert[pert[:, 1] == 0])
    assert not np.array_equal(base[base[:, 1] == 1], pert[pert[:, 1] == 1])


def test_skips_small_groups():
    t = toy(5)
    col = tcs.tile_colour(t.coords, t.src, t.dst, t.unit)
    eps = cs.EPS_FRAC * t.sc["real"].mean(0)
    pick = np.flatnonzero((t.ct[t.src] == 2) & (t.ct[t.dst] == 2) & (t.unit[t.src] == 0))
    keep = np.ones(len(t.src), bool)
    keep[pick[60:]] = False
    V, _ = tcs.locate_test(t.sc["real"][keep], t.sc["null_local"][keep], eps, t.ct, t.src[keep],
                           t.dst[keep], t.nl[keep], t.nl2[keep], t.unit, t.coords, col, S, 100,
                           0.05)
    j = (2 * S + 2) * D
    assert np.isnan(V[0, j:j + D]).all() and np.isfinite(V[1, j:j + D]).all()


def test_background_cells_include_spillover():
    tp = np.array([[1, 2], [2, 0], [0, 0], [0, 1]])
    b = tcs.background_cells(tp, S)
    assert (1, 2, 0) in b and (1, 0, 0) in b and (0, 2, 0) in b and (2, 2, 0) in b
    assert (2, 1, 1) in b and (0, 0, 1) in b and (0, 2, 2) in b
    assert (0, 1, 3) not in b and (1, 1, 1) not in b and (2, 1, 0) not in b
    assert len(b) == 3 * (2 * S - 1)
    assert scs.background_cells(tp) < b


def write_summary(root: Path, scenario: str, seed: int, n_calls=0, n_false=0, true_called=0):
    ev = {"n_tests": 10, "n_calls": n_calls, "n_false": n_false,
          "fdp": n_false / max(n_calls, 1), "n_true": 1, "n_true_tested": 1,
          "n_true_called": true_called, "n_background_calls": 0, "t_true": 1.0,
          "q_true": 0.5, "C_nc_tests": 10, "C_nc_calls": 0}
    est = {e: {"evaluation": ev, "evaluation_dvc": ev, "fits": [{"n_epochs_run": 150}],
               "localisation": {"purity_median": 0.9, "recall_median": 0.5}, "runtime_s": 1.0}
           for e in tcs.ESTIMATORS}
    d = root / tcs.run_name(scenario, seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({"info": {"scenario": scenario, "seed": seed},
                                                "estimators": est}))


def test_verdict_pass(tmp_path):
    for seed in tcs.SEEDS:
        for sc in tcs.SCENARIOS:
            write_summary(tmp_path, sc, seed, n_calls=2, true_called=int(sc.startswith("contact_")))
    d = stc.runs(tmp_path)
    assert len(d) == 70 and set(d.seed) == set(tcs.SEEDS)
    for est in tcs.ESTIMATORS:
        assert stc.verdict(d[d.estimator == est])["interpretable"]
    assert not stc.futility(tmp_path)
    stc.stage1(tmp_path, tmp_path)
    assert "interpretable on real data: yes" in (tmp_path / "STAGE1.md").read_text()


def test_futility(tmp_path):
    for seed in tcs.SEEDS[:2]:
        write_summary(tmp_path, "null", seed, n_calls=1, n_false=1)
    assert stc.futility(tmp_path)
    tmp2 = tmp_path / "b"
    for seed in tcs.SEEDS[:2]:
        write_summary(tmp2, "contact_16", seed)
    assert not stc.futility(tmp2)
    write_summary(tmp2, "contact_16", tcs.SEEDS[2])
    assert stc.futility(tmp2)


def test_cli_guards(tmp_path):
    for argv in (["--scenario", "null", "--seed", "20"],
                 ["--scenario", "null", "--seed", "30"],
                 ["--scenario", "null", "--seed", str(tcs.SMOKE_SEED)],
                 ["--scenario", "null", "--seed", "40", "--n_epochs", "10",
                  "--out_root", str(tmp_path)],
                 ["--scenario", "null", "--seed", "40", "--estimators", "model_free",
                  "--out_root", str(tmp_path)]):
        with pytest.raises(SystemExit):
            tcs.main(argv)


def test_run_end_to_end_model_free(tmp_path, monkeypatch):
    import niche_study as ns

    monkeypatch.setattr(ns, "NicheSim", partial(ns.NicheSim, cells_per_patient=3000))
    tcs.run("contact_64", tcs.SMOKE_SEED, tmp_path, "cpu", 800, ["model_free"])
    out = tmp_path / tcs.run_name("contact_64", tcs.SMOKE_SEED)
    s = json.loads((out / "summary.json").read_text())
    e = s["estimators"]["model_free"]
    assert set(e["evaluation"]) == set(e["evaluation_dvc"])
    assert e["evaluation"]["n_true_tested"] == 1
    assert e["localisation"]["n_patient_directions"] > 0 and 0.7 < s["info"]["usable_share"] < 1
    t = pd.read_csv(out / "tests.csv.gz")
    assert set(t.question) == {"H", "DvC"} and set(t.component) == {"C", "C_nc"}
    assert not (tmp_path / "work").joinpath(tcs.run_name("contact_64", tcs.SMOKE_SEED)).exists()
    assert len(stc.runs(tmp_path)) == 1
