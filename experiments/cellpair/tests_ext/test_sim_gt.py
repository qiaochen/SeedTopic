import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import run_sim_gt_benchmark as rb  # noqa: E402
import sim_gt_generator as gen  # noqa: E402
import summarize_sim_gt as ssg  # noqa: E402

SMALL = {"n_patients": 3, "cells_per_slice": 300}


@pytest.fixture(scope="module")
def sims():
    return {s: gen.simulate(s, 0, **SMALL) for s in gen.SCENARIOS}


def test_truth_shapes_types_and_no_nan(sims):
    K, P = len(gen.TYPE_NAMES), gen.N_PATHWAYS
    for s, sim in sims.items():
        N, E = len(sim.ct), len(sim.src)
        t = sim.truth
        assert N == 2 * SMALL["n_patients"] * SMALL["cells_per_slice"]
        assert E == N * gen.K_NN
        assert t["y_pw"].shape == (P,) and t["y_srp"].shape == (K, K, P)
        assert t["y_edge"].shape == (E, P) and t["y_niche"].shape == (N,)
        for a in (sim.L, sim.R, sim.lib, sim.coords, t["log_effect"]):
            assert np.isfinite(a).all()
        assert (sim.L >= 0).all() and (sim.R >= 0).all()
        assert np.issubdtype(sim.L.dtype, np.integer)
        assert (sim.lib >= sim.L.sum(1) + sim.R.sum(1)).all()
        assert set(np.unique(sim.ct)) == set(range(K)), s
        assert (sim.slide[sim.src] == sim.slide[sim.dst]).all()
        assert (sim.src != sim.dst).all()


def test_truth_consistency(sims):
    for s, sim in sims.items():
        t = sim.truth
        pw = np.flatnonzero(t["y_pw"])
        assert set(pw) == set(np.flatnonzero(np.abs(t["y_srp"]).sum((0, 1))))
        assert set(np.flatnonzero(np.abs(t["y_edge"]).sum(0))) <= set(pw)
        # positive edges and niche cells only in Case slices
        e_pos = np.abs(t["y_edge"]).sum(1) > 0
        assert (sim.group[sim.src[e_pos]] == 1).all()
        assert (sim.group[t["y_niche"]] == 1).all()
        for d in pw:
            assert np.all(np.sign(t["y_edge"][:, d][t["y_edge"][:, d] != 0]) == t["y_pw"][d])
            if "territory" not in gen.SCENARIO_SPEC[s]:
                pm = t["y_srp"][:, :, d] != 0
                m = t["y_edge"][:, d] != 0
                assert pm[sim.ct[sim.src[m]], sim.ct[sim.dst[m]]].all()
        if s in ("null", "depth_shift", "comp_shift", "niche_null"):
            assert not t["y_pw"].any() and not t["y_edge"].any() and not t["y_niche"].any()
    assert sims["niche_pure_comm"].truth["y_niche"].any()
    assert set(np.flatnonzero(sims["planted_4pw_mixed"].truth["y_pw"] < 0)) == {10, 13}


def test_seed_features_present_and_no_collapse(sims):
    import seedtopic_ccc as st

    for s, sim in sims.items():
        feats = sim.feature_names()
        names = st.check_seeds(sim.seeds(), feats)
        assert names == sim.program_names
        for d, P in enumerate(sim.programs):
            assert len(P) >= 1, (s, d)
            assert (sim.lig[P] < len(sim.lig_names)).all()
            assert (sim.rec[P] < len(sim.rec_names)).all()
        pairs = list(zip(sim.lig.tolist(), sim.rec.tolist()))
        assert len(pairs) == len(set(pairs))


def test_gene_drop_fraction_and_constraints(sims):
    full = len(gen.make_design().lig_names) + len(gen.make_design().rec_names)
    for s, target in (("gene_drop_30", 0.30), ("gene_drop_50", 0.50)):
        sim = sims[s]
        kept = len(sim.lig_names) + len(sim.rec_names)
        frac = 1 - kept / full
        assert 0.2 <= frac <= target + 1e-9
        assert len(sim.params["dropped_genes"]) == full - kept


def test_shared_receptors_exist():
    d = gen.make_design()
    owners = {}
    for k, P in enumerate(d.programs):
        for r in np.unique(d.rec[P]):
            owners.setdefault(int(r), set()).add(k)
    assert sum(len(v) > 1 for v in owners.values()) == gen.N_PATHWAYS // 2


def test_determinism():
    a = gen.simulate("planted_2pw_med", 3, **SMALL)
    b = gen.simulate("planted_2pw_med", 3, **SMALL)
    c = gen.simulate("planted_2pw_med", 4, **SMALL)
    assert a.checksum() == b.checksum()
    assert a.checksum() != c.checksum()


def test_pillar2_identical_layout(sims):
    for s in gen.PILLARS[2]:
        sim = sims[s]
        for u in range(SMALL["n_patients"]):
            c = (sim.unit == u) & (sim.group == 0)
            k = (sim.unit == u) & (sim.group == 1)
            assert np.array_equal(sim.coords[c], sim.coords[k])
            assert np.array_equal(sim.ct[c], sim.ct[k])
    frac = sims["niche_pure_comm"].truth["y_niche"][sims["niche_pure_comm"].group == 1].mean()
    assert 0.15 < frac < 0.35


def test_comp_shift_changes_composition():
    sim = gen.simulate("comp_shift", 0, n_patients=4, cells_per_slice=1000)
    f0 = (sim.ct[sim.group == 0] == 0).mean()
    f1 = (sim.ct[sim.group == 1] == 0).mean()
    assert f1 > 1.3 * f0


def test_planted_signal_detectable_by_model_free():
    import condition_study as cs

    sim = gen.simulate("planted_4pw_mixed", 0, n_patients=6, cells_per_slice=1000)
    Ln, Rn = cs.normalise(sim.L, sim.lib), cs.normalise(sim.R, sim.lib)
    mf = cs.mf_edge_scores(Ln, Rn, sim.src, sim.dst, sim.lig, sim.rec, sim.programs)
    V = rb.edge_V(mf, sim)
    W = np.log(V + rb.eps_of(V))
    for d in np.flatnonzero(sim.truth["y_pw"]):
        s, r = np.argwhere(sim.truth["y_srp"][:, :, d] != 0)[0]
        diff = np.nanmean(W[:, 1, s, r, d] - W[:, 0, s, r, d])
        assert np.sign(diff) == sim.truth["y_pw"][d], (d, diff)


def test_edge_V_matches_brute_force(sims):
    sim = sims["planted_2pw_med"]
    rng = np.random.default_rng(0)
    sc = rng.random((len(sim.src), 3))
    V = rb.edge_V(sc, sim, min_edges=1)
    u, g, s, r = 1, 1, 2, 4
    m = (sim.unit[sim.src] == u) & (sim.group[sim.src] == g) & (sim.ct[sim.src] == s) & \
        (sim.ct[sim.dst] == r)
    assert np.allclose(V[u, g, s, r], sc[m].mean(0))


def test_call_metrics_wrong_sign_is_false():
    y = np.array([1, -1, 0, 0])
    mean = np.array([0.5, 0.5, 0.1, -0.1])
    called = np.array([True, True, True, False])
    m = rb.call_metrics(y, mean, called, "pw")
    assert m["pw_power"] == 0.5
    assert np.isclose(m["pw_fdp"], 2 / 3)
    assert m["pw_null_call_rate"] == 0.5
    m0 = rb.call_metrics(np.zeros(4, int), mean, np.zeros(4, bool), "pw")
    assert m0["pw_fdp"] == 0 and np.isnan(m0["pw_power"])


def _df(rows):
    return pd.DataFrame(rows)


def test_futility_bounds_and_stop_only_for_futility():
    assert np.isclose(ssg.bound([1.0, 1.0], "<=", 5), 0.4)
    assert np.isclose(ssg.bound([0.0, 0.0], ">=", 5), 0.6)
    assert np.isclose(ssg.bound([0.0, 0.0, 0.0], ">=", 5), 0.4)
    rows = []
    for est in ssg.FUTILITY_PATHS[1]:
        for seed in (0, 1):
            rows.append({"scenario": "null", "seed": seed, "pillar": 1, "estimator": est,
                         "pw_fdp": 1.0})
    done = {s: [] for s in gen.SCENARIOS}
    done["null"] = [0, 1]
    f = ssg.futility(_df(rows), done)
    assert f["pillar1"]["status"] == "futile"
    assert f["pillar2"]["status"] == "open" and f["pillar3"]["status"] == "open"
    assert not f["all_futile"]
    # one path still alive keeps the pillar open
    rows2 = [r if r["estimator"] != "seedtopic_rate" else {**r, "pw_fdp": 0.0} for r in rows]
    assert ssg.futility(_df(rows2), done)["pillar1"]["status"] == "open"
    # a baseline that passes never keeps a pillar open
    rows3 = rows + [{"scenario": "null", "seed": s, "pillar": 1, "estimator": "model_free",
                     "pw_fdp": 0.0} for s in (0, 1)]
    assert ssg.futility(_df(rows3), done)["pillar1"]["status"] == "futile"


def test_futility_missing_row_counts_as_worst():
    done = {s: [] for s in gen.SCENARIOS}
    done["niche_pure_comm"] = [0, 1, 2]
    f = ssg.futility(pd.DataFrame(columns=["scenario", "seed", "pillar", "estimator"]), done)
    x = f["pillar2"]["paths"]["harmonics_seedtopic"]
    assert not x["possible"]
    assert x["failed"][0]["criterion"] == "P2.pure_f1"
    assert np.isclose(x["failed"][0]["best_reachable_mean"], 0.4)


def test_all_futile_exit_code(tmp_path):
    runs = tmp_path / "runs"
    for scen, est_rows in (("null", [("seedtopic_mclr_z", {"pw_fdp": 1.0}),
                                     ("seedtopic_mclr", {"pw_fdp": 1.0}),
                                     ("seedtopic_rate", {"pw_fdp": 1.0})]),
                           ("niche_null", [("harmonics_seedtopic", {"csn_cell_frac": 1.0})]),
                           ("sparse_03x", [("seedtopic_mclr_z", {"pw_power": 0.0, "pw_fdp": 1.0}),
                                           ("seedtopic_mclr", {"pw_power": 0.0, "pw_fdp": 1.0}),
                                           ("seedtopic_rate", {"pw_power": 0.0, "pw_fdp": 1.0})])):
        for seed in (0, 1):
            rd = runs / f"{scen}_s{seed}"
            rd.mkdir(parents=True)
            rows = [{"scenario": scen, "seed": seed, "pillar": gen.PILLAR_OF[scen],
                     "estimator": e, **m} for e, m in est_rows]
            (rd / "metrics.json").write_text(json.dumps({"rows": rows, "smoke": False}))
            (rd / "DONE").write_text("x")
    (runs / "null_s2").mkdir()  # incomplete run: ignored
    assert ssg.main(["--res", str(tmp_path), "--futility"]) == ssg.FUTILE_EXIT
    f = json.loads((tmp_path / "futility.json").read_text())
    assert f["all_futile"]
    assert ssg.main(["--res", str(tmp_path)]) == 0
    assert (tmp_path / "STAGE1.md").exists()


def test_smoke_runs_refused(tmp_path):
    rd = tmp_path / "runs" / "null_s0"
    rd.mkdir(parents=True)
    (rd / "metrics.json").write_text(json.dumps({"rows": [], "smoke": True}))
    (rd / "DONE").write_text("x")
    with pytest.raises(RuntimeError):
        ssg.load_rows(tmp_path / "runs")


def test_single_epoch_seedtopic_smoke(tmp_path):
    rd = rb.stage_prepare("planted_2pw_med", 0, tmp_path / "runs", tmp_path / "cache",
                          tmp_path / "scores", n_patients=3, cells_per_slice=300)
    assert (tmp_path / "cache" / rb.run_name("planted_2pw_med", 0) / "meta.json").exists()
    rb.stage_seedtopic(rd, "cpu", 1)
    z = np.load(rd / "edge_scores.npz")
    theta = z["seedtopic_prop"]
    assert theta.shape == (len(gen.simulate("planted_2pw_med", 0, **SMALL).src), gen.N_PATHWAYS)
    nz = theta.sum(1) > 0
    assert np.allclose(theta[nz].sum(1), 1.0, atol=1e-4)
    with pytest.raises(RuntimeError):
        rb.stage_evaluate(rd, ["seedtopic", "model_free"], tmp_path / "scores", tmp_path / "cache")
    rb.stage_evaluate(rd, ["seedtopic", "model_free"], tmp_path / "scores", tmp_path / "cache",
                      allow_smoke=True)
    m = json.loads((rd / "metrics.json").read_text())
    assert m["smoke"] is True
    assert {r["estimator"] for r in m["rows"]} == {"seedtopic_prop", "seedtopic_mclr",
                                                   "seedtopic_mclr_z", "seedtopic_rate",
                                                   "model_free", "model_free_mclr"}


def test_closure_trap_unshared_genes_and_tissue_wide():
    d = gen.make_design()
    for pw in (4, 11):
        own_l, own_r = set(d.own_ligands(pw)), set(d.own_receptors(pw))
        assert own_l and own_r
        for other in range(gen.N_PATHWAYS):
            if other == pw:
                continue
            assert not (own_l & set(d.pathway_ligands(other)))
            assert not (own_r & set(d.pathway_receptors(other)))
    sim = gen.simulate("closure_trap", 0, **SMALL)
    assert (sim.truth["y_srp"][:, :, 4] == 1).all()
    assert (sim.truth["y_srp"][:, :, 11] == 1).all()
    assert set(np.flatnonzero(sim.truth["y_pw"])) == {4, 11}


def test_mclr_z_location_and_scale_invariance():
    rng = np.random.default_rng(7)
    O = rng.normal(-2.5, 0.3, size=(6, 2, 16))
    O_shift_scale = O.copy()
    O_shift_scale[:, 1, :] = 1.25 * O[:, 1, :] - 0.4
    Z0 = rb.mclr_z_transform(O)
    Z1 = rb.mclr_z_transform(O_shift_scale)
    assert np.allclose(Z0, Z1, atol=1e-6)
