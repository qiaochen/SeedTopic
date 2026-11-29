"""Unit tests for ccc_ext (SeedTopic-CCC extensions, NOT canonical) and simulate_ccc_ext."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import ccc_directions as cd  # noqa: E402
import ccc_ext as ce  # noqa: E402
import seedtopic_ccc as st  # noqa: E402

LU = [f"l{i}" for i in range(4)]
RU = [f"r{i}" for i in range(4)]
FEATS = st.feature_names(LU, RU)


@pytest.fixture
def seeds():
    # topic 1 listed first on purpose (columns must follow topic_index)
    return {"PW_B": {"topic_index": 1, "features": ["L:l2", "L:l3", "R:r2", "R:r3"]},
            "PW_A": {"topic_index": 0, "features": ["L:l0", "L:l1", "R:r0", "R:r1"]}}


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    Y = rng.poisson(1.0, (300, 8)).astype(np.float32)
    Y[:80, [0, 1, 4, 5]] += rng.poisson(4, (80, 4))
    Y[Y.sum(1) == 0, 0] = 1
    return Y


def test_resolve_ext_validates():
    assert ce.resolve_ext(None) == ce.DEFAULT_EXT
    with pytest.raises(ValueError, match="unknown"):
        ce.resolve_ext({"alfa": "libcap"})
    with pytest.raises(ValueError, match="not in"):
        ce.resolve_ext({"alpha": "cap"})
    with pytest.raises(ValueError, match="lam"):
        ce.resolve_ext({"lam": 0})


def test_libcap_alpha_is_min_of_canonical_and_counts(seeds, toy):
    from scipy import sparse
    prior = st.topic_prior(toy, FEATS, seeds)
    n = ce.likelihood_counts(sparse.csr_matrix(toy), FEATS, seeds)
    np.testing.assert_array_equal(n, toy.sum(1))      # every feature seeded here
    a0 = ce.document_alpha(prior, n, "canonical")
    np.testing.assert_array_equal(a0, cd.per_document_alpha(prior))
    a1 = ce.document_alpha(prior, n, "libcap")
    np.testing.assert_allclose(a1, np.minimum(a0, n))
    assert (a1 < a0).all()                             # toy documents have < 160 counts
    # only seeded features count
    s2 = {k: {**v, "features": v["features"][:3]} for k, v in seeds.items()}
    n2 = ce.likelihood_counts(sparse.csr_matrix(toy), FEATS, s2)
    np.testing.assert_array_equal(n2, toy[:, [0, 1, 2, 3, 4, 6]].sum(1))


def test_default_ext_reproduces_canonical_fit(seeds, toy, tmp_path):
    ref = cd.fit(toy, FEATS, seeds, tmp_path / "ref", device="cpu", n_epochs=3)
    out = ce.fit_ext(toy, FEATS, seeds, tmp_path / "ext", device="cpu", n_epochs=3)
    np.testing.assert_allclose(out["theta"], ref["theta"], atol=1e-6)
    np.testing.assert_allclose(out["vocab"], ref["vocab"], atol=1e-6)
    np.testing.assert_array_equal(out["alpha"], ref["alpha"])
    assert out["alpha_stats"]["frac_capped"] == 0.0


def test_libcap_changes_fit_and_records(seeds, toy, tmp_path):
    ref = ce.fit_ext(toy, FEATS, seeds, tmp_path / "a", device="cpu", n_epochs=3)
    out = ce.fit_ext(toy, FEATS, seeds, tmp_path / "b", ext={"alpha": "libcap"},
                     device="cpu", n_epochs=3)
    assert out["alpha_stats"]["frac_capped"] == 1.0
    assert out["alpha"].max() <= toy.sum(1).max()
    assert not np.allclose(out["theta"], ref["theta"])
    np.testing.assert_allclose(out["theta"].sum(1), 1, atol=1e-4)


def test_log1p_representation(seeds, toy):
    from scipy import sparse
    r = ce.representation(sparse.csr_matrix(toy), FEATS, seeds, 2, "log1p_pca")
    assert r.shape == (300, 7) and np.isfinite(r).all()


def test_poe_encoder_sums_expert_locs(seeds, toy, tmp_path):
    blocks = [np.arange(4), np.arange(4, 8)]
    out = ce.fit_ext(toy, FEATS, seeds, tmp_path, ext={"alpha": "libcap", "encoder": "poe"},
                     blocks=blocks, device="cpu", n_epochs=2)
    a, b = out["poe_splits"]
    assert a[0] == 0 and a[1] == b[0] and b[1] == out["rep_shape"][1]
    # PoE encoder semantics on a fresh instance
    from seededntm.model import SeededNTM
    cls, built = ce.make_model_cls(SeededNTM, [(0, 3), (3, 5)])
    m = cls(input_dim=5, out_dim_rna=8, init_bg_count=np.zeros(8), n_topics=2, enc_hid_dim=4,
            condition_mask=np.ones((2, 8), bool), device="cpu")
    m.encoder.eval()
    x = torch.randn(6, 5)
    loc, scale = m.encoder(x)
    l0, s0 = m.encoder.experts[0](x[:, :3])
    l1, s1 = m.encoder.experts[1](x[:, 3:])
    torch.testing.assert_close(loc, l0 + l1)
    torch.testing.assert_close(scale, (s0 ** 2 + s1 ** 2).sqrt())
    assert len(built) == 1
    with pytest.raises(ValueError, match="blocks"):
        ce.fit_ext(toy, FEATS, seeds, tmp_path, ext={"encoder": "poe"}, device="cpu",
                   n_epochs=1)


def test_combine_scales_exact_and_underflow_safe():
    a = torch.tensor([0.3, 2.0, 1e-3, 5.0])
    b = torch.tensor([0.4, 1e-4, 1e-3, 12.0])
    torch.testing.assert_close(ce.combine_scales([a, b]), (a ** 2 + b ** 2).sqrt())
    # softplus outputs of very negative logvars: squares underflow to 0 in float32
    tiny = torch.nn.functional.softplus(torch.tensor([-60.0, -90.0, -100.0], requires_grad=True))
    assert ((tiny ** 2 + tiny ** 2).sqrt() == 0).any()
    x = tiny.detach().clone().requires_grad_(True)
    s = ce.combine_scales([x, x.clone()])
    assert (s > 0).all() and torch.isfinite(s).all()
    torch.testing.assert_close(s, x.detach() * np.sqrt(2), rtol=1e-5, atol=0)
    s.sum().backward()
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2 / np.sqrt(2)))
    # gradient matches autograd of the naive formula where that is finite
    a2, b2 = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    ce.combine_scales([a2, b2]).sum().backward()
    a3, b3 = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    (a3 ** 2 + b3 ** 2).sqrt().sum().backward()
    torch.testing.assert_close(a2.grad, a3.grad)
    torch.testing.assert_close(b2.grad, b3.grad)


def test_poe_block_without_seeds_fails(seeds, toy, tmp_path):
    s = {k: {**v, "features": [f for f in v["features"] if f.startswith("L:")] + ["R:r0"]}
         for k, v in seeds.items()}
    s["PW_B"]["features"] = ["L:l2", "L:l3", "L:l1"]
    with pytest.raises(ValueError, match="every PoE block"):
        ce.fit_ext(toy, FEATS, s, tmp_path, ext={"encoder": "poe"},
                   blocks=[np.arange(4), np.arange(4, 8)], device="cpu", n_epochs=1)


def _bg_prior(seeds, Y, B=2):
    prior = st.topic_prior(Y, FEATS, seeds)
    return cd.background_prior(prior, np.arange(len(Y)) % 2 == 0, B)


def test_contrastive_and_sparse_gate_train(seeds, toy, tmp_path):
    rng = np.random.default_rng(1)
    Yp = rng.permutation(toy)
    partner = np.arange(300)
    partner[::7] = -1
    out = ce.fit_ext(toy, FEATS, seeds, tmp_path / "c", ext={"alpha": "libcap",
                                                             "loss": "contrastive"},
                     prior=_bg_prior(seeds, toy), n_background=2, Y_partner=Yp,
                     partner=partner, device="cpu", n_epochs=2)
    assert "extra" in out["final_losses"] and np.isfinite(out["final_losses"]["extra"])
    assert out["theta"].shape == (300, 4)
    out = ce.fit_ext(toy, FEATS, seeds, tmp_path / "g", ext={"alpha": "libcap",
                                                             "loss": "sparse_gate"},
                     prior=_bg_prior(seeds, toy), n_background=2, device="cpu", n_epochs=2)
    assert out["final_losses"]["extra"] > 0
    with pytest.raises(ValueError, match="background"):
        ce.fit_ext(toy, FEATS, seeds, tmp_path, ext={"loss": "sparse_gate"}, device="cpu",
                   n_epochs=1)
    with pytest.raises(ValueError, match="partner"):
        ce.fit_ext(toy, FEATS, seeds, tmp_path, ext={"loss": "contrastive"},
                   prior=_bg_prior(seeds, toy), n_background=2, device="cpu", n_epochs=1)


def test_combined_loss_is_sum_and_lam_scales(seeds, toy, tmp_path):
    """One epoch = one batch (300 docs < batch_size), so the logged extra loss is computed
    before any update: combined == contrastive + sparse_gate, and lam scales it linearly."""
    rng = np.random.default_rng(1)
    Yp = rng.permutation(toy)
    partner = np.arange(300)
    partner[::7] = -1
    kw = dict(prior=_bg_prior(seeds, toy), n_background=2, device="cpu", n_epochs=1)
    ckw = dict(Y_partner=Yp, partner=partner)

    def extra(tag, loss, lam=1.0, contrast=True):
        out = ce.fit_ext(toy, FEATS, seeds, tmp_path / tag,
                         ext={"alpha": "libcap", "loss": loss, "lam": lam},
                         **kw, **(ckw if contrast else {}))
        return out["final_losses"]["extra"]

    c, g = extra("c", "contrastive"), extra("g", "sparse_gate", contrast=False)
    both = extra("b", "contrastive_sparse_gate")
    # the contrastive representation is fit on real + contrast documents, so the gate-only
    # run's theta (representation of real documents only) differs slightly
    np.testing.assert_allclose(both, c + g, rtol=2e-3)
    assert both > c
    np.testing.assert_allclose(extra("b3", "contrastive_sparse_gate", lam=3.0), 3 * both,
                               rtol=1e-5)
    np.testing.assert_allclose(extra("c03", "contrastive", lam=0.3), 0.3 * c, rtol=1e-5)
    with pytest.raises(ValueError, match="partner"):
        extra("x", "contrastive_sparse_gate", contrast=False)
    with pytest.raises(ValueError, match="background"):
        ce.fit_ext(toy, FEATS, seeds, tmp_path, ext={"loss": "contrastive_sparse_gate"},
                   Y_partner=Yp, partner=partner, device="cpu", n_epochs=1)
    assert ce.uses_contrast({"loss": "contrastive_sparse_gate"})
    assert ce.uses_sparse_gate({"loss": "contrastive_sparse_gate"})
    assert not ce.uses_contrast({"loss": "sparse_gate"})
    assert not ce.uses_sparse_gate({"loss": "contrastive"})


def test_extra_loss_values():
    """The extra terms match their formulas on a hand-made batch."""
    import torch.nn.functional as F
    loc_r = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
    loc_p = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    K = 2
    s = lambda l: torch.logsumexp(l[:, :K], -1) - torch.logsumexp(l[:, K:], -1)  # noqa: E731
    v = F.softplus(s(loc_p) - s(loc_r))
    s_r = np.log(np.exp(2) + 1) - np.log(2)
    s_p = np.log(2) - np.log(2 * np.e)
    np.testing.assert_allclose(float(v), np.log1p(np.exp(s_p - s_r)), rtol=1e-6)


def test_frozen_bn_stats_keeps_running_stats():
    bn = torch.nn.BatchNorm1d(3)
    bn.train()
    before = bn.running_mean.clone()
    with ce.frozen_bn_stats(bn):
        bn(torch.randn(16, 3) + 5)
    torch.testing.assert_close(bn.running_mean, before)
    assert bn.momentum == 0.1
    bn(torch.randn(16, 3) + 5)
    assert not torch.allclose(bn.running_mean, before)


def test_extension_table_consistent():
    import simulate_ccc_ext as sx
    for name, spec in sx.EXTENSIONS.items():
        e = ce.resolve_ext(spec["ext"])
        assert e["alpha"] == "libcap", name
        if e["loss"] != "none":
            assert spec["B"] >= 1, name
        assert spec["docs"] in ("canonical", "hybrid", "response")


@pytest.fixture(scope="module")
def sim_args():
    from simulate_ccc import LAYOUT_PATH
    if not LAYOUT_PATH.exists():
        pytest.skip("layout file not available")
    from types import SimpleNamespace
    return SimpleNamespace(seed=0, scenario="clean", prog_rate=16.0, disk_radius=0.3,
                           lib_mean=3.0, realistic=False, edge_frac=1.0, target_rate=None,
                           target_lib=None)


def test_build_docs_hybrid_and_poe_blocks(sim_args):
    import simulate_ccc_directions as sd
    import simulate_ccc_ext as sx
    sim = sd.Sim(sim_args)
    base, kept = sx.build_docs(sim, None, sim.dst, "canonical")
    hyb, kept_h = sx.build_docs(sim, None, sim.dst, "hybrid")
    np.testing.assert_array_equal(kept, kept_h)
    n_g, n_p = len(base["feats"]), sim.A_L.shape[1]
    assert hyb["Y"].shape == (base["n_kept"], n_g + n_p)
    np.testing.assert_array_equal(hyb["Y"][:, :n_g], base["Y"])
    # pair count = min(ligand, receptor) of the pair's units
    p = 0
    li, ri = sim.lig[p], sim.rec[p]
    np.testing.assert_array_equal(hyb["Y"][:, n_g + p],
                                  np.minimum(base["Y"][:, li], base["Y"][:, sim.A_L.shape[0] + ri]))
    for n, r in hyb["seeds"].items():
        assert set(base["seeds"][n]["features"]) < set(r["features"])
        assert all(f in hyb["feats"] for f in r["features"])
    send, recv = sx.poe_blocks(base)
    assert all(base["feats"][i].startswith("L:") for i in send)
    assert all(base["feats"][i].startswith("R:") for i in recv)
    # the active-document script regenerates the same kept documents for ext results
    assert int(len(kept)) == base["n_kept"]


def test_contrast_partner_alignment(sim_args):
    import simulate_ccc_directions as sd
    import simulate_ccc_ext as sx
    from simulate_ccc import null_local_edges
    sim = sd.Sim(sim_args)
    _, kept = sx.build_docs(sim, None, sim.dst, "canonical")
    c_dst, _, _ = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst, 1000)
    cdocs, c_kept = sx.build_docs(sim, None, c_dst, "canonical")
    row = np.full(len(sim.src), -1)
    row[c_kept] = np.arange(len(c_kept))
    partner = row[kept]
    ok = partner >= 0
    assert ok.mean() > 0.9
    # matched partner = same sender (same edge index), within-type permuted receiver
    np.testing.assert_array_equal(cdocs["src"][partner[ok]], sim.src[kept[ok]])
    assert (sim.ct[c_dst[kept[ok]]] == sim.ct[sim.dst[kept[ok]]]).all()


def test_contrast_partner_alignment_response(sim_args):
    """libcap_contrastive_response: contrast documents are response documents of the
    further-null edges, in the same feature space; the 2b prior builds from their gate."""
    import simulate_ccc_ext as sx
    import simulate_response as sr
    from simulate_ccc import null_local_edges
    rs = sr.ResponseSim(sim_args)
    sim = rs.base
    docs, kept = sx.build_docs(sim, rs, sim.dst, "response")
    c_dst, _, _ = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst, 1000)
    cdocs, c_kept = sx.build_docs(sim, rs, c_dst, "response")
    assert cdocs["feats"] == docs["feats"]
    assert any(f.startswith("T:") for f in docs["feats"]) or docs["Y"].shape[1] > len(sim.gene_feats)
    row = np.full(len(sim.src), -1)
    row[c_kept] = np.arange(len(c_kept))
    partner = row[kept]
    ok = partner >= 0
    assert ok.mean() > 0.9
    np.testing.assert_array_equal(cdocs["src"][partner[ok]], sim.src[kept[ok]])
    assert (sim.ct[c_dst[kept[ok]]] == sim.ct[sim.dst[kept[ok]]]).all()
    prior = cd.background_prior(st.topic_prior(docs["Y"], docs["feats"], docs["seeds"]),
                                docs["gate"], 2)
    assert prior.shape == (docs["n_kept"], len(docs["seeds"]) + 2)
    np.testing.assert_allclose(prior.sum(1), 1.0, atol=1e-3)
    assert (prior[~docs["gate"], :-2] == 0).all() and (prior[docs["gate"], -2:] == 0).all()
    spec = sx.EXTENSIONS["libcap_contrastive_response"]
    assert spec["docs"] == "response" and spec["B"] == 2
    assert ce.resolve_ext(spec["ext"])["loss"] == "contrastive"


def test_gated_pair_score_parts():
    from types import SimpleNamespace
    import gated_pair_score as gp
    # 2 ligand units, 2 receptor units, 3 pairs; program 0 seeds pairs 0, 1; program 1 pair 2
    sim = SimpleNamespace(A_L=np.zeros((2, 3)), lig=np.array([0, 1, 1]), rec=np.array([0, 0, 1]),
                          mask=np.zeros((gp.N_PROGRAMS, 3), bool), gene_feats=["a"] * 4)
    sim.mask[0, [0, 1]] = True
    sim.mask[1, 2] = True
    vocab = np.zeros((gp.N_PROGRAMS + 2, 5))
    vocab[0, :4] = [0.4, 0.1, 0.4, 0.1]
    vocab[1, :4] = [0.1, 0.4, 0.1, 0.4]
    vocab[:, 4] = 0.5  # a target column, dropped and renormalised away for response runs
    W = gp.pair_weights(sim, vocab, "genes", False)
    np.testing.assert_allclose(W[0, :2], [np.sqrt(0.4 * 0.4), np.sqrt(0.1 * 0.4)])
    np.testing.assert_allclose(W[1, 2], np.sqrt(0.4 * 0.4))
    assert W[0, 2] == 0 and W[1, 0] == 0
    Wr = gp.pair_weights(sim, vocab, "genes", True)
    np.testing.assert_allclose(Wr, W)  # LR part already sums to 1 for programs 0 and 1
    theta = np.zeros((4, gp.N_PROGRAMS + 2))
    theta[:, 0] = [0.9, 0.1, 0.5, 0.3]
    theta[:, 1] = [0.0, 0.2, 0.4, 0.6]
    gates = {0: np.array([1, 0, 1, 0], bool), 1: np.zeros(4, bool), 2: np.array([0, 1, 1, 1], bool)}
    U = gp.gated_usage(theta[:, :gp.N_PROGRAMS], gates, sim.mask)
    np.testing.assert_allclose(U[0], [0.7, 0.0, 0.0])
    np.testing.assert_allclose(U[1], [0.0, 0.0, 0.4])


def test_summary_c4_rule():
    import summarize_directions as sm
    mk = lambda a: {"pair_base_rate": 0.25, "x": a}  # noqa: E731
    rs = [mk(0.30), mk(0.31), mk(0.32)]
    key = lambda r: r["x"]  # noqa: E731
    assert sm.c4(rs, [mk(0.28)] * 3, "d", key)[0] is True
    assert sm.c4(rs, [mk(0.35)] * 3, "d", key)[0] is False   # does not beat canonical
    assert sm.c4([mk(0.2), mk(0.3), mk(0.4)], [mk(0.1)] * 3, "d", key)[0] is False  # 2 sd
    assert sm.c4(rs, [], "d", key)[0] is None
    assert sm.c4(rs, [], "canonical", key)[0] is True


def test_pair_scorers_attributed_and_events():
    from types import SimpleNamespace
    import pair_scorers as ps
    sim = SimpleNamespace(L=np.array([[2, 0], [1, 3]], np.float32),
                          R=np.array([[0, 1], [4, 2]], np.float32),
                          lig=np.array([0, 1]), rec=np.array([0, 1]))
    c = ps.pair_events(sim, np.array([0, 1]), np.array([1, 0]), np.array([0, 1]))
    np.testing.assert_array_equal(c, [[2, 0], [0, 1]])  # min(L[src, lig], R[dst, rec])
    theta = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])  # 2 programs + 1 background topic
    Wall = np.array([[0.4, 0.1], [0.1, 0.3], [0.2, 0.2]])
    mask = np.array([[True, False], [False, True]])
    out = ps.attributed(theta, Wall, mask, c, np.array([0, 1]))
    r0 = theta[:, 0] * 0.4 / (theta @ Wall[:, 0])
    r1 = theta[:, 1] * 0.3 / (theta @ Wall[:, 1])
    np.testing.assert_allclose(out, [(c[:, 0] * r0).mean(), (c[:, 1] * r1).mean()])
