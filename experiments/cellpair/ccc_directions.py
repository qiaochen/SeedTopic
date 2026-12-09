"""Improvement directions for SeedTopic-CCC (plan: SeedTopic-CCC improvement directions).

Every direction changes only the documents, the features, the per-document topic prior,
the batch labels or the number of topics. The SeedTopic model, trainer, representation and
canonical hyperparameters are those of seedtopic_ccc (asserted there).

  1a cognate_prior   prior score of pathway d = mean over its pairs of sqrt(L_i[l] * R_j[r])
                     (needs both sides) instead of the mean count over all its seed features
  1b pair_features   documents over LR pairs: count of pair p = min(L_i[l], R_j[r])
  1c gated_prior     prior row = 0 (no prior pull) for edges without a detected seeded pair
  1d cell_docs       one document per sender cell: [L_i ; sum of R_j over its kNN receivers]
  2a typepair_batch  cell-type pair (x sample) as SeedTopic batch label -- BLOCKED: the
                     SeededNTM batch path fails with seeds (core bug, see fit()); only the
                     label construction (typepair_batch) is provided
  2b background      B extra topics allowed on all features; prior: pathway prior on edges
                     with a detected seeded pair, uniform over background topics otherwise
  3b joint_null      real and contrast (null) documents fitted together; contrast documents
                     get a background-only prior, real documents the 2b prior

SeedTopic constraints this module works within (seededntm/model.py, wt_fusion_top_seed=1):
  - a topic's vocab is a softmax over its own seed features plus the unseeded features,
    which share one logit across topics (bg_seed);
  - the hard seed mask is only applied if at least one output feature is unseeded;
  - documents with zero total count make the background initialisation 0/0 = NaN.
  - a topic whose seed row covers every output feature gives NaN: seed_mask shares memory
    with condition_mask, so the row becomes all True and the (zero-weighted) "bg" softmax
    over an all -inf row is NaN, and 0 * NaN = NaN.
Hence: background topics are seeded with every real feature (so they can explain seed
genes); whenever every feature is seeded, an all-zero unseeded dummy output feature keeps
the hard mask active; with background topics, a second all-zero dummy seeded only by the
pathway topics keeps background rows from covering every feature. Dummies are dropped from
the returned vocab (their mass is recorded). All-zero documents are rejected (callers drop
them and record how many).
Background topics are excluded from the representation's seed leverage and the pathway prior.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import softmax

import seedtopic_ccc as st

BG_PREFIX = "BG_"
DUMMY_FEATURE = "__unseeded__"


def pair_units(A_L: np.ndarray, A_R: np.ndarray, pairs) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.asarray(pairs, dtype=int)
    if (A_L[:, pairs].sum(0) != 1).any() or (A_R[:, pairs].sum(0) != 1).any():
        raise ValueError("each pair needs exactly one ligand unit and one receptor unit")
    return A_L[:, pairs].argmax(0), A_R[:, pairs].argmax(0)


def _cols(M, idx) -> np.ndarray:
    """Dense float32 copy of columns idx of a cells x units matrix (dense or sparse)."""
    if sparse.issparse(M):
        return np.asarray(sparse.csc_matrix(M)[:, idx].toarray(), dtype=np.float32)
    return np.asarray(M[:, idx], dtype=np.float32)


def topic_order(seeds: dict) -> list[str]:
    names = [None] * len(seeds)
    for n, r in seeds.items():
        names[r["topic_index"]] = n
    return names


# ---------------------------------------------------------------- 1a cognate prior
def cognate_prior(L, R, src, dst, A_L, A_R, seeds: dict) -> np.ndarray:
    names = topic_order(seeds)
    scores = np.zeros((len(src), len(names)), dtype=np.float64)
    for d, n in enumerate(names):
        lig, rec = pair_units(A_L, A_R, seeds[n]["pairs"])
        Lc, Rc = _cols(L, lig), _cols(R, rec)
        scores[:, d] = np.sqrt(Lc[src] * Rc[dst]).mean(1)
    return softmax(scores / st.CANONICAL["temperature"], axis=1).round(4)


# ---------------------------------------------------------------- 1b pair features
def pair_documents(L, R, src, dst, A_L, A_R, pairs) -> sparse.csr_matrix:
    """(E, n_pairs) counts min(L_src[l], R_dst[r]) for the given pairs (column order)."""
    lig, rec = pair_units(A_L, A_R, pairs)
    lu, li = np.unique(lig, return_inverse=True)
    ru, ri = np.unique(rec, return_inverse=True)
    Lc, Rc = _cols(L, lu), _cols(R, ru)
    cols = []
    for a, b in zip(li, ri):
        cols.append(sparse.csc_matrix(np.minimum(Lc[src, a], Rc[dst, b])[:, None]))
    return sparse.hstack(cols).tocsr().astype(np.float32)


def pair_feature_names(pair_names, pairs) -> list[str]:
    return [f"P:{pair_names[p]}" for p in pairs]


def pair_seeds(seeds: dict, pair_names) -> dict:
    return {n: {"topic_index": r["topic_index"], "pairs": list(r["pairs"]),
                "features": [f"P:{pair_names[p]}" for p in r["pairs"]]}
            for n, r in seeds.items()}


# ---------------------------------------------------------------- 1c / 2b priors
def gated_prior(prior: np.ndarray, gate: np.ndarray) -> np.ndarray:
    out = prior.copy()
    out[~gate] = 0.0
    return out


def background_prior(prior: np.ndarray, gate: np.ndarray, n_background: int) -> np.ndarray:
    """Pathway prior on gated documents, uniform over background topics on the others."""
    E, K = prior.shape
    out = np.zeros((E, K + n_background), dtype=np.float64)
    out[gate, :K] = prior[gate]
    out[~gate, K:] = 1.0 / n_background
    return out


def background_only_prior(n_docs: int, K: int, n_background: int) -> np.ndarray:
    out = np.zeros((n_docs, K + n_background), dtype=np.float64)
    out[:, K:] = 1.0 / n_background
    return out


# ---------------------------------------------------------------- 1d cell documents
def cell_documents(L, R, src, dst, n_cells: int) -> np.ndarray:
    """(n_cells, n_L + n_R): sender ligands, then receptors summed over its kNN receivers."""
    if np.any(src == dst):
        raise ValueError("self-loop edges")
    M = sparse.csr_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(n_cells, n_cells))
    Ragg = M @ (R if sparse.issparse(R) else sparse.csr_matrix(R))
    Ld = L.toarray() if sparse.issparse(L) else np.asarray(L)
    return np.concatenate([Ld, Ragg.toarray()], axis=1).astype(np.float32)


# ---------------------------------------------------------------- 2a batch labels
def typepair_batch(ct_src: np.ndarray, ct_dst: np.ndarray, sample: np.ndarray | None = None):
    key = ct_src.astype(np.int64) * (int(ct_dst.max()) + 1) + ct_dst
    if sample is not None:
        key = key * (int(sample.max()) + 1) + sample
    return np.unique(key, return_inverse=True)[1].astype(np.int64)


# ---------------------------------------------------------------- 3b joint documents
def stack_documents(Y_real, Y_contrast):
    if sparse.issparse(Y_real) or sparse.issparse(Y_contrast):
        return sparse.vstack([sparse.csr_matrix(Y_real), sparse.csr_matrix(Y_contrast)]).tocsr()
    return np.concatenate([Y_real, Y_contrast], axis=0)


# ---------------------------------------------------------------- fitting
def per_document_alpha(prior: np.ndarray) -> np.ndarray:
    """Canonical 199 * (0.8 + 0.2 * confidence) on rows with a prior; 0 on zero rows
    (the trainer skips rows whose prior sums to <= 0.5)."""
    a = np.zeros(prior.shape[0], dtype=np.float32)
    valid = prior.sum(1) > 0.5
    if valid.any():
        a[valid] = st.per_document_alpha(prior[valid])
    return a


def check_pathway_seeds(seeds: dict, feats: list[str], kind: str) -> list[str]:
    if kind == "genes":
        return st.check_seeds(seeds, feats)
    if kind != "pairs":
        raise ValueError(kind)
    pos = set(feats)
    missing = {n: [f for f in r["features"] if f not in pos] for n, r in seeds.items()}
    missing = {n: m for n, m in missing.items() if m}
    if missing:
        raise ValueError(f"seed features missing from the feature space: {missing}")
    if sorted(r["topic_index"] for r in seeds.values()) != list(range(len(seeds))):
        raise ValueError("topic_index values must be 0..K-1")
    bad = {n: len(r["features"]) for n, r in seeds.items() if len(r["features"]) < 3}
    if bad:
        raise ValueError(f"Seed collapse (total failure) for topics: {bad}")
    return topic_order(seeds)


def infer_theta(model, rep: np.ndarray, batch: int = 65536) -> np.ndarray:
    """Theta for every document from a trained SeededNTM encoder (eval mode)."""
    import torch

    model.eval()
    dev = next(model.encoder.parameters()).device
    out = []
    for i in range(0, len(rep), batch):
        x = torch.from_numpy(np.ascontiguousarray(rep[i:i + batch], dtype=np.float32)).to(dev)
        out.append(model.infer_topic(x).cpu().numpy())
    return np.concatenate(out)


def fit(Y, feats: list[str], seeds: dict, out_dir: Path, *, kind: str = "genes",
        prior: np.ndarray | None = None, n_background: int = 0, device="cuda:0",
        n_epochs: int = st.CANONICAL["n_epochs"], train_idx: np.ndarray | None = None) -> dict:
    """SeedTopic (seedtopic_ccc canonical path) with optional prior and background topics.
    Y: documents x features raw counts (dense or sparse); training documents must not be
    all-zero. train_idx: train on these documents only (representation, prior and alpha
    are computed on all documents); theta is then inferred for every document with the
    trained encoder.
    (Batch labels are not offered: SeededNTM's batch path fails with seeds,
    seededntm/model.py: bg_seed undefined and an unexpected softmax= argument.)"""
    import anndata as ad
    import torch
    from seededntm.experiment import preprocess_ST

    names = check_pathway_seeds(seeds, feats, kind)
    K, T = len(names), len(names) + n_background
    Ys = sparse.csr_matrix(Y, dtype=np.float32)
    if Ys.shape[1] != len(feats):
        raise ValueError(f"{Ys.shape[1]} columns vs {len(feats)} feature names")
    if not np.allclose(Ys.data, np.round(Ys.data)) or (Ys.data < 0).any():
        raise ValueError("documents must be non-negative integer counts")
    tr = np.arange(Ys.shape[0]) if train_idx is None else np.asarray(train_idx)
    if len(np.unique(tr)) != len(tr) or tr.min() < 0 or tr.max() >= Ys.shape[0]:
        raise ValueError("train_idx must be unique document indices")
    n_empty = int((np.asarray(Ys[tr].sum(1)).ravel() == 0).sum())
    if n_empty:
        raise ValueError(f"{n_empty} training documents with zero total count; drop them first")
    if prior is None:
        if n_background:
            raise ValueError("background topics need an explicit prior")
        prior = st.topic_prior(Ys.toarray(), feats, seeds)
    if prior.shape != (Ys.shape[0], T):
        raise ValueError(f"prior shape {prior.shape} != {(Ys.shape[0], T)}")

    compute_representation, trainer = st._canonical_modules()
    rep = compute_representation(Ys, np.asarray(feats), seeds, st.CANONICAL["representation"], K)
    alpha = per_document_alpha(prior)
    dummies = []
    model_seeds = {n: {"topic_index": r["topic_index"], "features": list(r["features"])}
                   for n, r in seeds.items()}
    for b in range(n_background):
        model_seeds[f"{BG_PREFIX}{b}"] = {"topic_index": K + b, "features": list(feats)}
    seeded = {f for r in model_seeds.values() for f in r["features"]}
    if seeded >= set(feats):
        dummies.append(DUMMY_FEATURE)
    out_feats = list(feats) + dummies
    Yout = Ys
    if dummies:
        Yout = sparse.hstack([Ys, sparse.csr_matrix((Ys.shape[0], len(dummies)),
                                                    dtype=np.float32)]).tocsr()
    Ytr = Yout[tr]
    adata = ad.AnnData(X=Ytr)
    adata.var_names = out_feats
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(model_seeds, fh)
        seeds_tmp = fh.name
    try:
        exp_data = preprocess_ST(adata=adata, n_topics=T, input_rep=rep[tr],
                                 out_counts=Ytr.toarray(), out_normal=None,
                                 condition_feat_path=seeds_tmp,
                                 topic_prior=prior[tr].astype(np.float32))
    finally:
        Path(seeds_tmp).unlink()

    built = []
    base = trainer.SeededNTM

    class _Recorded(base):
        def __init__(self, *a, **kw):
            # seededntm/model.py builds seed_mask and condition_mask from one array, then sets
            # unseeded columns of condition_mask True; on CPU the two tensors share memory, so
            # seed_mask is altered too (on GPU .to(device) copies). Rebuild seed_mask from the
            # original mask so CPU matches the GPU semantics.
            cm = kw.get("condition_mask")
            cm = None if cm is None else np.array(cm, dtype=bool, copy=True)
            super().__init__(*a, **kw)
            if cm is not None:
                self.seed_mask = torch.BoolTensor(cm).to(self.device)
            built.append(self)

    trainer.SeededNTM = _Recorded
    try:
        df = trainer.run_perspot_dirichlet(exp_data, T, str(out_dir), alpha[tr],
                                           torch.device(device),
                                           early_stop=st.CANONICAL["early_stop"],
                                           n_epochs=n_epochs,
                                           batch_size=st.CANONICAL["batch_size"],
                                           seed=st.CANONICAL["seed"])
    finally:
        trainer.SeededNTM = base
    if len(built) != 1:
        raise RuntimeError(f"expected one SeededNTM instance, got {len(built)}")
    vocab = built[0].beta(return_beta_rna=True).detach().cpu().numpy()
    nd = len(dummies)
    dummy_mass = vocab[:, len(feats):].sum(1).tolist() if nd else None
    vocab = vocab[:, :len(feats)]
    theta = df.to_numpy()
    if train_idx is not None:
        theta_tr = theta
        theta = infer_theta(built[0], rep)
        if not np.allclose(theta[tr], theta_tr, atol=1e-4):
            raise RuntimeError("encoder inference differs from the trainer's theta")
    if theta.shape != (Ys.shape[0], T) or vocab.shape != (T, Ys.shape[1]):
        raise RuntimeError(f"unexpected output shapes theta={theta.shape} vocab={vocab.shape}")
    if not (np.isfinite(theta).all() and np.isfinite(vocab).all()):
        raise RuntimeError("non-finite theta or vocab")
    return {"theta": theta, "vocab": vocab, "prior": prior, "alpha": alpha,
            "topic_names": names + [f"{BG_PREFIX}{b}" for b in range(n_background)],
            "n_pathway_topics": K, "rep_shape": list(rep.shape),
            "dummy_features": dummies, "dummy_vocab_mass": dummy_mass,
            "likelihood_features": [f for f, v in zip(out_feats, built[0].valid_condition_genes.tolist())
                                    if v]}
