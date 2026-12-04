"""Unit tests for ccc_ext_real (train-subset ext fit) and run_ext_real."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import ccc_directions as cd  # noqa: E402
import ccc_ext as ce  # noqa: E402
import ccc_ext_real as cer  # noqa: E402
import seedtopic_ccc as st  # noqa: E402

LU = [f"l{i}" for i in range(4)]
RU = [f"r{i}" for i in range(4)]
FEATS = st.feature_names(LU, RU)


@pytest.fixture
def seeds():
    return {"PW_B": {"topic_index": 1, "features": ["L:l2", "L:l3", "R:r2", "R:r3"]},
            "PW_A": {"topic_index": 0, "features": ["L:l0", "L:l1", "R:r0", "R:r1"]}}


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    Y = rng.poisson(1.0, (300, 8)).astype(np.float32)
    Y[:80, [0, 1, 4, 5]] += rng.poisson(4, (80, 4))
    Y[Y.sum(1) == 0, 0] = 1
    return Y


def _bg_prior(seeds, Y, B=2):
    return cd.background_prior(st.topic_prior(Y, FEATS, seeds), np.arange(len(Y)) % 2 == 0, B)


@pytest.mark.parametrize("ext", [{}, {"alpha": "libcap"}])
def test_all_docs_equals_fit_ext(seeds, toy, tmp_path, ext):
    ref = ce.fit_ext(toy, FEATS, seeds, tmp_path / "a", ext=ext, device="cpu", n_epochs=3)
    out = cer.fit_ext_subset(toy, FEATS, seeds, tmp_path / "b", ext=ext, device="cpu",
                             n_epochs=3)
    np.testing.assert_allclose(out["theta"], ref["theta"], atol=1e-5)
    np.testing.assert_allclose(out["vocab"], ref["vocab"], atol=1e-6)
    np.testing.assert_array_equal(out["alpha"], ref["alpha"])
    assert out["alpha_stats"] == ref["alpha_stats"]


def test_all_docs_contrastive_equals_fit_ext(seeds, toy, tmp_path):
    rng = np.random.default_rng(1)
    Yp = rng.permutation(toy)
    partner = rng.permutation(300)
    partner[::7] = -1
    kw = dict(ext={"alpha": "libcap", "loss": "contrastive"}, prior=_bg_prior(seeds, toy),
              n_background=2, Y_partner=Yp, partner=partner, device="cpu", n_epochs=3)
    ref = ce.fit_ext(toy, FEATS, seeds, tmp_path / "a", **kw)
    out = cer.fit_ext_subset(toy, FEATS, seeds, tmp_path / "b", **kw)
    np.testing.assert_allclose(out["theta"], ref["theta"], atol=1e-5)
    np.testing.assert_allclose(out["final_losses"]["extra"], ref["final_losses"]["extra"],
                               rtol=1e-5)


def test_subset_canonical_equals_cd_fit_subset(seeds, toy, tmp_path):
    tr = np.sort(np.random.default_rng(2).choice(300, 200, replace=False))
    ref = cd.fit(toy, FEATS, seeds, tmp_path / "a", device="cpu", n_epochs=3, train_idx=tr)
    out = cer.fit_ext_subset(toy, FEATS, seeds, tmp_path / "b", device="cpu", n_epochs=3,
                             train_idx=tr)
    assert out["theta"].shape == (300, 2) and out["n_train"] == 200
    np.testing.assert_allclose(out["theta"], ref["theta"], atol=1e-5)
    np.testing.assert_allclose(out["vocab"], ref["vocab"], atol=1e-6)


@pytest.mark.parametrize("override,expected", [(None, st.CANONICAL["early_stop"]),
                                               (True, True), (False, False)])
def test_early_stop_override_reaches_trainer(seeds, toy, tmp_path, monkeypatch, override,
                                             expected):
    _, trainer = st._canonical_modules()
    seen = []
    orig = trainer.run_perspot_dirichlet

    def spy(*a, **kw):
        seen.append(kw["early_stop"])
        return orig(*a, **kw)

    monkeypatch.setattr(trainer, "run_perspot_dirichlet", spy)
    out = cer.fit_ext_subset(toy, FEATS, seeds, tmp_path, device="cpu", n_epochs=3,
                             early_stop=override)
    assert seen == [expected] and out["early_stop"] is expected
    assert out["n_epochs_run"] == 3


def test_subset_contrastive_runs_and_infers_all(seeds, toy, tmp_path):
    rng = np.random.default_rng(3)
    Yp = rng.permutation(toy)[:250]
    partner = rng.integers(-1, 250, 300)
    tr = np.sort(rng.choice(300, 150, replace=False))
    out = cer.fit_ext_subset(toy, FEATS, seeds, tmp_path, ext={"alpha": "libcap",
                                                               "loss": "contrastive"},
                             prior=_bg_prior(seeds, toy), n_background=2, Y_partner=Yp,
                             partner=partner, train_idx=tr, device="cpu", n_epochs=2)
    assert out["theta"].shape == (300, 4)
    assert np.isfinite(out["final_losses"]["extra"])
    np.testing.assert_allclose(out["theta"].sum(1), 1, atol=1e-5)


def test_subset_partners_remap():
    rng = np.random.default_rng(4)
    partner = rng.integers(-1, 40, 100)
    tr = np.sort(rng.choice(100, 60, replace=False))
    rep = rng.normal(size=(40, 3))
    p_tr, used = cer.subset_partners(partner, tr, 40)
    assert len(p_tr) == 60 and (np.diff(used) > 0).all()
    ok = partner[tr] >= 0
    np.testing.assert_array_equal(p_tr < 0, ~ok)
    np.testing.assert_array_equal(rep[used][p_tr[ok]], rep[partner[tr][ok]])
    assert set(used) == set(partner[tr][ok])


def _fake_data():
    from types import SimpleNamespace
    # 3 cells, ligand units l0 l1, receptor units r0 r1; pairs 0:l0-r0 1:l1-r1 2:l0-r1
    A_L = np.array([[1, 0, 1], [0, 1, 0]])
    A_R = np.array([[1, 0, 0], [0, 1, 1]])
    L = np.array([[2, 0], [0, 3], [1, 1]], dtype=np.float32)
    R = np.array([[0, 1], [4, 0], [1, 2]], dtype=np.float32)
    seeds = {"B": {"topic_index": 1, "pairs": [1, 2], "features": ["L:l1", "L:l0", "R:r1"]},
             "A": {"topic_index": 0, "pairs": [0], "features": ["L:l0", "R:r0"]}}
    return SimpleNamespace(L=L, R=R, A_L=A_L, A_R=A_R, lig=A_L.argmax(0), rec=A_R.argmax(0),
                           src=np.array([0, 0, 1, 2]), seeds=seeds, topic_names=["A", "B"],
                           z={"ligand_units": np.array(["l0", "l1"]),
                              "receptor_units": np.array(["r0", "r1"])})


def test_real_pair_scores_parts():
    import real_pair_scores as rps
    d = _fake_data()
    feats = st.feature_names(["l0", "l1"], ["r0", "r1"])   # L:l0 L:l1 R:r0 R:r1
    vocab = np.array([[0.4, 0.1, 0.4, 0.1], [0.2, 0.3, 0.1, 0.4]])
    pairs = np.array([0, 1, 2])
    W = rps.pair_topic_weights(d, vocab, feats, pairs)
    np.testing.assert_allclose(W, [[np.sqrt(.16), 0, 0], [0, np.sqrt(.12), np.sqrt(.08)]])
    dst = np.array([1, 2, 2, 0])
    ev = list(rps.pair_events(d, dst, pairs))
    # pair 0 (l0 in src, r0 in dst): L[src,0]=[2,2,0,1], R[dst,0]=[4,1,1,0]
    np.testing.assert_array_equal(ev[0][0], [True, True, False, False])
    np.testing.assert_array_equal(ev[0][1], [2, 1, 0, 0])
    theta = np.array([[.9, .1], [.5, .5], [.2, .8], [.1, .9]], dtype=np.float32)
    s = rps.edge_set_scores(d, dst, pairs, {"c": (theta, W)})
    np.testing.assert_allclose(s[("_", "coexpr")][0], 0.75)
    np.testing.assert_allclose(s[("_", "coexpr_gated")][0], 0.5)
    np.testing.assert_allclose(s[("c", "pair_gated")][0], 0.7 * W[0, 0], rtol=1e-6)
    np.testing.assert_allclose(s[("c", "original")], theta.mean(0) @ W, rtol=1e-6)
    G = rps.program_gates(d, dst)
    np.testing.assert_array_equal(G[:, 0], ev[0][0])
    np.testing.assert_array_equal(G[:, 1], ev[1][0] | ev[2][0])


def test_run_ext_real_partner_and_configs():
    import run_ext_real as rer
    from simulate_ccc_ext import EXTENSIONS
    m = np.array([1, 0, 1, 1, 0, 1], bool)
    mc = np.array([1, 1, 0, 1, 1, 1], bool)
    # modelled contrast rows: edge 0->0, 1->1, 3->2, 4->3, 5->4
    np.testing.assert_array_equal(rer.contrast_partner(m, mc), [0, -1, 2, 4])
    assert rer.CONFIGS["canonical"] == {"B": 0, "ext": {}}
    for k in ("libcap", "libcap_contrastive"):
        assert rer.CONFIGS[k]["ext"] == EXTENSIONS[k]["ext"]
        assert rer.CONFIGS[k]["B"] == EXTENSIONS[k]["B"]
    assert ce.resolve_ext(rer.CONFIGS["canonical"]["ext"]) == ce.DEFAULT_EXT
