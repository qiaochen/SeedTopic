"""SeedTopic for cell-cell communication: the canonical SeedTopic pipeline on edge documents.

Only the documents, the features and the seeds differ from SeedTopic cell typing:
  documents  directed kNN edges i -> j within a sample; optionally only edges on which a
             seeded cognate pair is detected (coexpressed_edges), applied identically to
             real and null edges
  features   [ligand units of i ; receptor units of j], raw counts, named "L:<unit>" / "R:<unit>"
  seeds      CellChat pathways: topic d seeds the ligand and receptor units of pathway d
             (build_edges.seeds_for_variant("F1", ...))

Every other step is the canonical SeedTopic code path of
experiments/benchmark_fair/run_fair_benchmark.py::run_seedtopic, called, not copied:
  representation  idf_lev_seed_spec   experiments.run_seedtopic.compute_representation
  topic prior     standard, T = 0.8   seededntm.util.compute_topic_prior
  per-document Dirichlet weight       alpha = 199 * (0.8 + 0.2 * confidence)
  data / model                        seededntm.experiment.preprocess_ST, SeededNTM
  trainer                             benchmark_fair/run_rep_prior_ablation.run_perspot_dirichlet
  hyperparameters                     CANONICAL (asserted against the trainer's own table)
(run_fair_benchmark imports the trainer from v3_reffree_leverage/
run_ablation_v21d_universal_prior.py, which is no longer in the repository;
run_rep_prior_ablation.run_perspot_dirichlet is the same per-spot Dirichlet trainer with
the same canonical values.)

The trained SeededNTM instance is read back (for its topic x feature matrix) by
substituting a subclass that only records the instance; training is unchanged.
"""
from __future__ import annotations

import importlib
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from build_edges import seeds_for_variant  # noqa: E402
from lr_db import check_seed_collapse  # noqa: E402

logger = logging.getLogger("seedtopic_ccc")

CANONICAL = {
    "representation": "idf_lev_seed_spec",
    "prior_mode": "standard",
    "temperature": 0.8,
    "base_alpha": 199,
    "floor": 0.8,
    "use_nb_obs": True,
    "enc_hid_dim": 64,
    "n_epochs": 800,
    "batch_size": 8192,
    "lr": 0.01,
    "wt_fusion_top_seed": 1.0,
    "pos_scale": 0.5,
    "dropout": 0.2,
    "is_group_mode": False,
    "seed": 0,
    "clip_norm": 5.0,
    "early_stop": False,
}
MIN_COUNT = 1  # document filter: a unit counts as detected at >= 1 count


def edge_documents(L: np.ndarray, R: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """(E, n_L + n_R) counts: sender ligand units, then receiver receptor units."""
    if np.any(src == dst):
        raise ValueError(f"{int((src == dst).sum())} self-loop edges")
    return np.concatenate([L[src], R[dst]], axis=1).astype(np.float32)


def coexpressed_edges(L, R, src: np.ndarray, dst: np.ndarray, A_L: np.ndarray, A_R: np.ndarray,
                      pairs, min_count: int = MIN_COUNT) -> np.ndarray:
    """Edges i -> j on which at least one seeded cognate pair is detected: the pair's ligand
    unit has >= min_count counts in i and its receptor unit >= min_count counts in j.
    L, R: cells x units (dense or sparse); A_L, A_R: units x pairs incidence."""
    from scipy import sparse

    pairs = np.asarray(sorted(set(int(p) for p in pairs)))
    if (A_L[:, pairs].sum(0) != 1).any() or (A_R[:, pairs].sum(0) != 1).any():
        raise ValueError("each seeded pair needs exactly one ligand unit and one receptor unit")
    lig, rec = A_L[:, pairs].argmax(0), A_R[:, pairs].argmax(0)

    def detected(M, cols):
        M = sparse.csc_matrix(M)[:, cols]
        return (M >= min_count).toarray()

    lu, li = np.unique(lig, return_inverse=True)
    ru, ri = np.unique(rec, return_inverse=True)
    Ld, Rd = detected(L, lu), detected(R, ru)
    keep = np.zeros(len(src), bool)
    for a, b in set(zip(li.tolist(), ri.tolist())):
        keep |= Ld[src, a] & Rd[dst, b]
    return keep


def feature_names(ligand_units, receptor_units) -> list[str]:
    return [f"L:{u}" for u in ligand_units] + [f"R:{u}" for u in receptor_units]


def pathway_seeds(seed_list: list[dict], ligand_units, receptor_units) -> dict:
    """SeedTopic seeds.json format from lr_db.pathway_seeds output."""
    return seeds_for_variant("F1", seed_list, list(ligand_units), list(receptor_units))


def check_seeds(seeds: dict, feats: list[str]) -> list[str]:
    """Fail loudly on missing seed features, bad topic_index or collapsed seeds; topic names."""
    pos = set(feats)
    missing = {n: [f for f in r["features"] if f not in pos] for n, r in seeds.items()}
    missing = {n: m for n, m in missing.items() if m}
    if missing:
        raise ValueError(f"seed features missing from the feature space: {missing}")
    idx = sorted(r["topic_index"] for r in seeds.values())
    if idx != list(range(len(seeds))):
        raise ValueError(f"topic_index values must be 0..{len(seeds) - 1}, got {idx}")
    check_seed_collapse(seeds)
    names = [None] * len(seeds)
    for n, r in seeds.items():
        names[r["topic_index"]] = n
    return names


def _canonical_modules():
    from experiments.run_seedtopic import compute_representation
    trainer = importlib.import_module("experiments.benchmark_fair.run_rep_prior_ablation")
    for k, v in trainer.CANONICAL_PARAMS.items():
        if k in CANONICAL and CANONICAL[k] != v:
            raise AssertionError(f"trainer CANONICAL_PARAMS[{k}]={v} != {CANONICAL[k]}")
    return compute_representation, trainer


def topic_prior(Y: np.ndarray, feats: list[str], seeds: dict) -> np.ndarray:
    """Canonical standard prior: softmax over topics of mean seed-feature counts / 0.8."""
    import anndata as ad
    from scipy import sparse
    from seededntm.util import compute_topic_prior

    adata = ad.AnnData(X=sparse.csr_matrix(Y))
    adata.var_names = list(feats)
    return compute_topic_prior(adata, seeds, temperature=CANONICAL["temperature"])


def per_document_alpha(prior: np.ndarray) -> np.ndarray:
    from scipy.stats import entropy

    conf = np.clip(1.0 - entropy(prior, axis=1) / np.log(prior.shape[1]), 0.0, 1.0)
    a = CANONICAL["base_alpha"] * (CANONICAL["floor"] + (1.0 - CANONICAL["floor"]) * conf)
    return a.astype(np.float32)


def run_seedtopic(Y: np.ndarray, feats: list[str], seeds: dict, out_dir: Path,
                  device="cuda:0", n_epochs: int = CANONICAL["n_epochs"]) -> dict:
    """Canonical SeedTopic on documents Y (raw counts). Returns theta (docs x topics,
    columns by topic_index), vocab (topics x features), prior, alpha, rep shape."""
    import anndata as ad
    import torch
    from scipy import sparse
    from seededntm.experiment import preprocess_ST

    names = check_seeds(seeds, feats)
    K = len(names)
    if Y.shape[1] != len(feats):
        raise ValueError(f"{Y.shape[1]} columns vs {len(feats)} feature names")
    if not np.allclose(Y, np.round(Y)) or (Y < 0).any():
        raise ValueError("documents must be non-negative integer counts")
    compute_representation, trainer = _canonical_modules()

    Ys = sparse.csr_matrix(Y)
    rep = compute_representation(Ys, np.asarray(feats), seeds, CANONICAL["representation"], K)
    prior = topic_prior(Y, feats, seeds)
    alpha = per_document_alpha(prior)
    adata = ad.AnnData(X=Ys)
    adata.var_names = list(feats)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(seeds, fh)
        seeds_tmp = fh.name
    try:
        exp_data = preprocess_ST(adata=adata, n_topics=K, input_rep=rep,
                                 out_counts=np.asarray(Y, dtype=np.float32), out_normal=None,
                                 condition_feat_path=seeds_tmp,
                                 topic_prior=prior.astype(np.float32))
    finally:
        Path(seeds_tmp).unlink()

    built = []
    base = trainer.SeededNTM

    class _Recorded(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            built.append(self)

    trainer.SeededNTM = _Recorded
    try:
        df = trainer.run_perspot_dirichlet(exp_data, K, str(out_dir), alpha,
                                           torch.device(device),
                                           early_stop=CANONICAL["early_stop"],
                                           n_epochs=n_epochs,
                                           batch_size=CANONICAL["batch_size"],
                                           seed=CANONICAL["seed"])
    finally:
        trainer.SeededNTM = base
    if len(built) != 1:
        raise RuntimeError(f"expected one SeededNTM instance, got {len(built)}")
    vocab = built[0].beta(return_beta_rna=True).detach().cpu().numpy()
    theta = df.to_numpy()
    if theta.shape != (Y.shape[0], K) or vocab.shape != (K, Y.shape[1]):
        raise RuntimeError(f"unexpected output shapes theta={theta.shape} vocab={vocab.shape}")
    return {"theta": theta, "vocab": vocab, "prior": prior, "alpha": alpha,
            "topic_names": names, "rep_shape": list(rep.shape)}
