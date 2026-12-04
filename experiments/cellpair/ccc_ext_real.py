"""ccc_ext.fit_ext with a training subset, for real datasets (NOT canonical SeedTopic).

Same options, representation, prior, alpha, model and train step as ccc_ext.fit_ext; the
difference is ccc_directions.fit's train_idx protocol: representation, prior and alpha are
computed on ALL documents, the model is trained on the documents in train_idx only, and theta
is then inferred for every document with the trained encoder (checked against the trainer's
theta on the training documents). With train_idx = all documents this is ccc_ext.fit_ext
(tested). Kept separate from ccc_ext.py so that sweeps importing ccc_ext are unaffected.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import sparse

import ccc_directions as cd
import ccc_ext as ce
import seedtopic_ccc as st


def subset_partners(partner: np.ndarray, tr: np.ndarray, n_partner: int):
    """Training documents' partners re-indexed into the used contrast rows only:
    returns (partner_tr, used) with rep_partner[used][partner_tr[i]] == rep_partner[partner[tr[i]]]."""
    p_tr = np.asarray(partner)[tr]
    used = np.unique(p_tr[p_tr >= 0])
    remap = np.full(n_partner, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return np.where(p_tr >= 0, remap[np.maximum(p_tr, 0)], -1), used


def fit_ext_subset(Y, feats: list[str], seeds: dict, out_dir: Path, *, ext: dict | None = None,
                   prior: np.ndarray | None = None, n_background: int = 0,
                   Y_partner=None, partner: np.ndarray | None = None,
                   train_idx: np.ndarray | None = None, device="cuda:0",
                   n_epochs: int = st.CANONICAL["n_epochs"],
                   early_stop: bool | None = None) -> dict:
    """partner: per document of Y, the row of its matched contrast document in Y_partner
    (-1: none); only the training documents' partners enter the contrastive loss.
    early_stop: None uses st.CANONICAL["early_stop"] (the setting of all earlier studies)."""
    import anndata as ad
    import torch
    from seededntm.experiment import preprocess_ST

    e = ce.resolve_ext(ext)
    if e["encoder"] != "canonical":
        raise ValueError("fit_ext_subset supports the canonical encoder only")
    names = ce.check_seeds_any(seeds, feats)
    K, T = len(names), len(names) + n_background
    if ce.uses_contrast(e) and n_background < 1:
        raise ValueError("contrastive loss needs background topics")
    if ce.uses_sparse_gate(e) and n_background < 1:
        raise ValueError("sparse_gate needs background topics")
    if ce.uses_contrast(e) != (Y_partner is not None and partner is not None):
        raise ValueError("Y_partner and partner must be given exactly for the contrastive loss")
    Ys = sparse.csr_matrix(Y, dtype=np.float32)
    n = Ys.shape[0]
    if Ys.shape[1] != len(feats):
        raise ValueError(f"{Ys.shape[1]} columns vs {len(feats)} feature names")
    if not np.allclose(Ys.data, np.round(Ys.data)) or (Ys.data < 0).any():
        raise ValueError("documents must be non-negative integer counts")
    tr = np.arange(n) if train_idx is None else np.asarray(train_idx)
    if len(np.unique(tr)) != len(tr) or tr.min() < 0 or tr.max() >= n:
        raise ValueError("train_idx must be unique document indices")
    if (np.asarray(Ys[tr].sum(1)).ravel() == 0).any():
        raise ValueError("training documents with zero total count; drop them first")
    if prior is None:
        if n_background:
            raise ValueError("background topics need an explicit prior")
        prior = st.topic_prior(Ys.toarray(), feats, seeds)
    if prior.shape != (n, T):
        raise ValueError(f"prior shape {prior.shape} != {(n, T)}")

    Yrep = Ys
    if ce.uses_contrast(e):
        Yp = sparse.csr_matrix(Y_partner, dtype=np.float32)
        if Yp.shape[1] != len(feats) or len(partner) != n:
            raise ValueError("contrast documents / partner index do not match")
        if partner.max() >= Yp.shape[0] or partner.min() < -1:
            raise ValueError("partner index out of range")
        Yrep = sparse.vstack([Ys, Yp]).tocsr()
    rep_all = ce.representation(Yrep, feats, seeds, K, e["rep"])
    rep, rep_partner = rep_all[:n], (rep_all[n:] if ce.uses_contrast(e) else None)
    n_lik = ce.likelihood_counts(Ys, feats, seeds)
    alpha = ce.document_alpha(prior, n_lik, e["alpha"])

    model_seeds = {nm: {"topic_index": r["topic_index"], "features": list(r["features"])}
                   for nm, r in seeds.items()}
    for b in range(n_background):
        model_seeds[f"{cd.BG_PREFIX}{b}"] = {"topic_index": K + b, "features": list(feats)}
    dummies = []
    if {f for r in model_seeds.values() for f in r["features"]} >= set(feats):
        dummies.append(cd.DUMMY_FEATURE)
    out_feats = list(feats) + dummies
    Yout = Ys
    if dummies:
        Yout = sparse.hstack([Ys, sparse.csr_matrix((n, len(dummies)), dtype=np.float32)]).tocsr()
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

    _, trainer = st._canonical_modules()
    cls, built = ce.make_model_cls(trainer.SeededNTM, None)
    log: dict = {}
    partner_tr = rep_partner_tr = None
    if ce.uses_contrast(e):
        partner_tr, used = subset_partners(partner, tr, rep_partner.shape[0])
        rep_partner_tr = rep_partner[used]
    step = ce.make_train_step(alpha[tr], torch.device(device), e, K, n_background,
                              rep_partner_tr, partner_tr, log)
    es_flag = st.CANONICAL["early_stop"] if early_stop is None else bool(early_stop)
    orig_cls, orig_step = trainer.SeededNTM, trainer.make_perspot_train_step
    trainer.SeededNTM = cls
    trainer.make_perspot_train_step = lambda alpha_np, dev: step
    try:
        df = trainer.run_perspot_dirichlet(exp_data, T, str(out_dir), alpha[tr],
                                           torch.device(device),
                                           early_stop=es_flag,
                                           n_epochs=n_epochs,
                                           batch_size=st.CANONICAL["batch_size"],
                                           seed=st.CANONICAL["seed"])
    finally:
        trainer.SeededNTM, trainer.make_perspot_train_step = orig_cls, orig_step
    if len(built) != 1:
        raise RuntimeError(f"expected one SeededNTM instance, got {len(built)}")
    vocab = built[0].beta(return_beta_rna=True).detach().cpu().numpy()
    dummy_mass = vocab[:, len(feats):].sum(1).tolist() if dummies else None
    vocab = vocab[:, :len(feats)]
    theta_tr = df.to_numpy()
    theta = cd.infer_theta(built[0], rep)
    if not np.allclose(theta[tr], theta_tr, atol=1e-4):
        raise RuntimeError("encoder inference differs from the trainer's theta")
    if theta.shape != (n, T) or vocab.shape != (T, len(feats)):
        raise RuntimeError(f"unexpected output shapes theta={theta.shape} vocab={vocab.shape}")
    if not (np.isfinite(theta).all() and np.isfinite(vocab).all()):
        raise RuntimeError("non-finite theta or vocab")
    last = log["epochs"][-1] if log.get("epochs") else {}
    return {"theta": theta, "vocab": vocab, "prior": prior, "alpha": alpha,
            "topic_names": names + [f"{cd.BG_PREFIX}{b}" for b in range(n_background)],
            "n_pathway_topics": K, "rep_shape": list(rep.shape), "ext": e,
            "dummy_features": dummies, "dummy_vocab_mass": dummy_mass,
            "alpha_stats": {"mean": float(alpha.mean()), "min": float(alpha.min()),
                            "max": float(alpha.max()),
                            "frac_capped": float((alpha < cd.per_document_alpha(prior) - 1e-6).mean())},
            "final_losses": last, "n_train": int(len(tr)), "early_stop": es_flag,
            "n_epochs_run": len(log.get("epochs", []))}
