"""SeedTopic-CCC extensions: prior weight, representation, encoder and training-loss options.

NOT canonical SeedTopic. Every option is off by default; with all options at their defaults
fit_ext reproduces ccc_directions.fit (same representation, prior, alpha, trainer, model and
canonical hyperparameters; tested). Nothing in seededntm/ or in the canonical cellpair code is
modified: the model is a subclass, the per-document train step a replacement closure, both
installed into the canonical trainer module only for the duration of one fit.

Why: the canonical trainer's loss per document is
    ELBO_i / batch + alpha_i * CE(prior_i, softmax(logtheta_loc_i)),  alpha_i ~ 160-199,
a prior pull calibrated on spots with hundreds to thousands of counts. Edge documents carry
~6 counts, so the likelihood is a few nats against ~400 for the prior term and theta equals
the prior (results_sim_directions: theta range 0.10-0.19 at K = 8).

Options (ext dict):
  alpha     "canonical"  alpha_i = 199 * (0.8 + 0.2 * confidence_i)
            "libcap"     alpha_i = min(canonical alpha_i, n_i), n_i = the document's counts on
                         the likelihood features (seeded features; wt_fusion_top_seed = 1):
                         the prior never weighs more pseudo-counts than the document observes
  rep       "canonical"  experiments.run_seedtopic.compute_representation (idf_lev_seed_spec)
            "log1p_pca"  PCA(log1p(counts)), same number of components
  encoder   "canonical"  seededntm Encoder on the whole document
            "poe"        product of experts: one canonical Encoder per feature block (e.g.
                         sender ligands | receiver receptors [+ targets]), each on its own
                         block representation; logtheta_loc = sum of expert locs, scale =
                         sqrt(sum of expert scale^2). softmax(sum of locs) is the normalised
                         product of the experts' topic distributions: a topic is high only if
                         every block supports it.
  loss      "none"
            "contrastive"  lam * mean softplus(s(null partner) - s(real)) with
                         s = logsumexp(loc[pathway]) - logsumexp(loc[background]) on the
                         matched null document (same sender, permuted receiver); needs
                         background topics and contrast documents
            "sparse_gate"  lam * mean(-(b - 1) * log(1 - g)), g = pathway mass of theta: the
                         negative log density of a Beta(1, b) prior on g (b = 9, mean 0.1),
                         up to a constant; needs background topics
            "contrastive_sparse_gate"  both terms above, each weighted by lam
  lam       weight of each extra loss term (default 1.0)
Contrastive / encoder forward passes for the extra loss run with BatchNorm momentum 0, so the
encoder's running statistics (used for inference) see only real training documents.
"""
from __future__ import annotations

import contextlib
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import sparse

import ccc_directions as cd
import seedtopic_ccc as st

DEFAULT_EXT = {"alpha": "canonical", "rep": "canonical", "encoder": "canonical",
               "loss": "none", "lam": 1.0}
SPARSE_GATE_B = 9.0
CHOICES = {"alpha": ("canonical", "libcap"), "rep": ("canonical", "log1p_pca"),
           "encoder": ("canonical", "poe"),
           "loss": ("none", "contrastive", "sparse_gate", "contrastive_sparse_gate")}


def uses_contrast(e: dict) -> bool:
    return e["loss"] in ("contrastive", "contrastive_sparse_gate")


def uses_sparse_gate(e: dict) -> bool:
    return e["loss"] in ("sparse_gate", "contrastive_sparse_gate")


def resolve_ext(ext: dict | None) -> dict:
    e = {**DEFAULT_EXT, **(ext or {})}
    unknown = set(e) - set(DEFAULT_EXT)
    if unknown:
        raise ValueError(f"unknown ext keys {unknown}")
    for k, ok in CHOICES.items():
        if e[k] not in ok:
            raise ValueError(f"ext[{k}]={e[k]!r} not in {ok}")
    if not float(e["lam"]) > 0:
        raise ValueError("lam must be > 0")
    return e


# ---------------------------------------------------------------- prior weight
def likelihood_counts(Ys: sparse.csr_matrix, feats: list[str], seeds: dict) -> np.ndarray:
    seeded = {f for r in seeds.values() for f in r["features"]}
    cols = np.array([f in seeded for f in feats])
    return np.asarray(Ys[:, cols].sum(1)).ravel().astype(np.float32)


def document_alpha(prior: np.ndarray, n_lik: np.ndarray, mode: str) -> np.ndarray:
    a = cd.per_document_alpha(prior)
    if mode == "libcap":
        a = np.minimum(a, n_lik).astype(np.float32)
    return a


# ---------------------------------------------------------------- representation
def representation(Ys: sparse.csr_matrix, feats: list[str], seeds: dict, K: int,
                   mode: str) -> np.ndarray:
    if mode == "canonical":
        compute_representation, _ = st._canonical_modules()
        return compute_representation(Ys, np.asarray(feats), seeds,
                                      st.CANONICAL["representation"], K)
    from sklearn.decomposition import PCA
    X = np.log1p(Ys.toarray().astype(np.float32))
    n_comp = min(100, X.shape[0] - 1, X.shape[1] - 1)
    return PCA(n_components=n_comp).fit_transform(X).astype(np.float32)


def block_seeds(seeds: dict, feats_block: list[str]) -> dict:
    """Seeds restricted to one feature block (for the block's seed leverage)."""
    pos = set(feats_block)
    return {n: {"topic_index": r["topic_index"],
                "features": [f for f in r["features"] if f in pos]}
            for n, r in seeds.items()}


def block_representations(Ys, feats, seeds, K, mode, blocks) -> tuple[np.ndarray, list]:
    reps, splits, start = [], [], 0
    for b in blocks:
        b = np.asarray(b)
        fb = [feats[i] for i in b]
        sb = block_seeds(seeds, fb)
        if mode == "canonical" and any(len(r["features"]) == 0 for r in sb.values()):
            raise ValueError("every topic needs seed features in every PoE block")
        r = representation(Ys[:, b], fb, sb, K, mode)
        reps.append(r)
        splits.append((start, start + r.shape[1]))
        start += r.shape[1]
    return np.concatenate(reps, axis=1), splits


# ---------------------------------------------------------------- model
def combine_scales(scales):
    """S = sqrt(sum_i s_i^2), computed as m * sqrt(sum_i (s_i / m)^2) with m = max_i s_i, and
    dS/ds_i = (s_i / m) / (S / m). The expert scales are softplus outputs that reach ~1e-44 in
    float32: their squares underflow to 0 and 1/m overflows, so neither the naive formula nor
    autograd through the rescaling stays finite."""
    import torch

    class _Combine(torch.autograd.Function):
        @staticmethod
        def forward(ctx, s):
            m = s.max(0).values
            r = s / m
            n = (r ** 2).sum(0).sqrt()
            ctx.save_for_backward(r, n)
            return m * n

        @staticmethod
        def backward(ctx, g):
            r, n = ctx.saved_tensors
            return g * r / n

    return _Combine.apply(torch.stack(scales))


def make_model_cls(base, splits=None):
    """SeededNTM subclass: CPU seed_mask fix of ccc_directions.fit, optional PoE encoder,
    records its instances."""
    import torch
    from torch import nn
    from seededntm.model import Encoder

    built = []

    class PoEEncoder(nn.Module):
        def __init__(self, hid, K, n_batches, dropout):
            super().__init__()
            self.splits = list(splits)
            self.experts = nn.ModuleList([Encoder(b - a, hid, K, n_batches=n_batches,
                                                  dropout=dropout) for a, b in self.splits])

        def forward(self, X, batch_labels=None):
            outs = [e(X[:, a:b], batch_labels) for e, (a, b) in zip(self.experts, self.splits)]
            loc = torch.stack([o[0] for o in outs]).sum(0)
            return loc, combine_scales([o[1] for o in outs])

    class ExtSeededNTM(base):
        def __init__(self, *a, **kw):
            cm = kw.get("condition_mask")
            cm = None if cm is None else np.array(cm, dtype=bool, copy=True)
            super().__init__(*a, **kw)
            if cm is not None:
                self.seed_mask = torch.BoolTensor(cm).to(self.device)
            if splits is not None:
                if splits[-1][1] != kw["input_dim"]:
                    raise ValueError(f"PoE splits end at {splits[-1][1]}, input_dim "
                                     f"{kw['input_dim']}")
                self.encoder = PoEEncoder(kw.get("enc_hid_dim", 32), kw["n_topics"],
                                          kw.get("n_batches", 1),
                                          kw.get("dropout", 0.2)).to(self.device)
            built.append(self)

    return ExtSeededNTM, built


@contextlib.contextmanager
def frozen_bn_stats(module):
    """BatchNorm layers keep using batch statistics but do not update running stats."""
    import torch
    bns = [m for m in module.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, s in zip(bns, saved):
            m.momentum = s


def make_train_step(alpha_np, device, e: dict, K: int, n_background: int,
                    rep_partner: np.ndarray | None, partner: np.ndarray | None,
                    log: dict):
    """Replacement for run_rep_prior_ablation.make_perspot_train_step: identical loss when
    e["loss"] == "none", plus the extra loss term otherwise."""
    import torch
    import torch.nn.functional as F

    alpha_tensor = torch.FloatTensor(alpha_np).to(device)
    lam = float(e["lam"])
    if uses_contrast(e):
        rep_p = torch.from_numpy(np.ascontiguousarray(rep_partner, dtype=np.float32)).to(device)
        partner_t = torch.from_numpy(partner.astype(np.int64)).to(device)

    def train_step(dataloader, model, elbo, adam, clip_norm, params, reg_topic_prior, epoch):
        losses, elbo_losses, prior_losses, extra_losses = [], [], [], []
        for batch_data in dataloader:
            bs = batch_data["input"].shape[0]
            elbo_loss = elbo.differentiable_loss(
                model.model, model.guide,
                **{k: v.to(device) for k, v in batch_data.items()
                   if k in {"input", "out_counts", "out_normal", "batch_labels"}}) / bs
            idx = batch_data["indices"].to(device)
            batch_alpha = alpha_tensor[idx]
            topic_prior_batch = batch_data["topic_prior"].to(device)
            x = batch_data["input"].to(device)
            logtheta_loc = model.encode(x)
            theta = F.softmax(logtheta_loc, dim=-1)
            valid_sel = topic_prior_batch.sum(dim=1) > 0.5
            if valid_sel.sum() > 0:
                ce = -(topic_prior_batch[valid_sel] * torch.log(theta[valid_sel] + 1e-8)).sum(-1)
                weighted_ce = (batch_alpha[valid_sel] * ce).mean()
            else:
                weighted_ce = torch.zeros(1, device=device)
            loss = elbo_loss + weighted_ce
            extra = None
            if uses_contrast(e):
                p = partner_t[idx]
                ok = p >= 0
                if ok.sum() > 1:
                    with frozen_bn_stats(model.encoder):
                        loc_p = model.encode(rep_p[p[ok]])
                    lr_, lp_ = logtheta_loc[ok], loc_p
                    s_r = torch.logsumexp(lr_[:, :K], -1) - torch.logsumexp(lr_[:, K:], -1)
                    s_p = torch.logsumexp(lp_[:, :K], -1) - torch.logsumexp(lp_[:, K:], -1)
                    extra = lam * F.softplus(s_p - s_r).mean()
                else:
                    extra = torch.zeros((), device=device)
            if uses_sparse_gate(e):
                g = theta[:, :K].sum(-1).clamp(1e-6, 1 - 1e-6)
                gate_term = lam * (-(SPARSE_GATE_B - 1.0) * torch.log1p(-g)).mean()
                extra = gate_term if extra is None else extra + gate_term
            if extra is not None:
                loss = loss + extra
                extra_losses.append(float(extra))
            elbo_losses.append(elbo_loss.item())
            prior_losses.append(float(weighted_ce))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip_norm)
            adam.step()
            adam.zero_grad()
            losses.append(loss.item())
        out = {"total": np.mean(losses), "elbo": np.mean(elbo_losses),
               "topReg": np.mean(prior_losses)}
        if extra_losses:
            out["extra"] = np.mean(extra_losses)
        log.setdefault("epochs", []).append({k: float(v) for k, v in out.items()})
        return out

    return train_step


# ---------------------------------------------------------------- fit
def check_seeds_any(seeds: dict, feats: list[str]) -> list[str]:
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
    return cd.topic_order(seeds)


def fit_ext(Y, feats: list[str], seeds: dict, out_dir: Path, *, ext: dict | None = None,
            prior: np.ndarray | None = None, n_background: int = 0, blocks=None,
            Y_partner=None, partner: np.ndarray | None = None, device="cuda:0",
            n_epochs: int = st.CANONICAL["n_epochs"]) -> dict:
    """ccc_directions.fit with the ext options. blocks: list of feature index arrays (PoE).
    Y_partner / partner: contrast documents and, per document of Y, the row of its matched
    contrast document (-1: none) for the contrastive loss."""
    import anndata as ad
    import torch
    from seededntm.experiment import preprocess_ST

    e = resolve_ext(ext)
    names = check_seeds_any(seeds, feats)
    K, T = len(names), len(names) + n_background
    if uses_contrast(e) and n_background < 1:
        raise ValueError("contrastive loss needs background topics")
    if uses_sparse_gate(e) and n_background < 1:
        raise ValueError("sparse_gate needs background topics")
    if (e["encoder"] == "poe") != (blocks is not None):
        raise ValueError("blocks must be given exactly when encoder == 'poe'")
    if uses_contrast(e) != (Y_partner is not None and partner is not None):
        raise ValueError("Y_partner and partner must be given exactly for the contrastive loss")
    Ys = sparse.csr_matrix(Y, dtype=np.float32)
    n = Ys.shape[0]
    if Ys.shape[1] != len(feats):
        raise ValueError(f"{Ys.shape[1]} columns vs {len(feats)} feature names")
    if not np.allclose(Ys.data, np.round(Ys.data)) or (Ys.data < 0).any():
        raise ValueError("documents must be non-negative integer counts")
    if (np.asarray(Ys.sum(1)).ravel() == 0).any():
        raise ValueError("documents with zero total count; drop them first")
    if prior is None:
        if n_background:
            raise ValueError("background topics need an explicit prior")
        prior = st.topic_prior(Ys.toarray(), feats, seeds)
    if prior.shape != (n, T):
        raise ValueError(f"prior shape {prior.shape} != {(n, T)}")

    Yrep = Ys
    if uses_contrast(e):
        Yp = sparse.csr_matrix(Y_partner, dtype=np.float32)
        if Yp.shape[1] != len(feats) or len(partner) != n:
            raise ValueError("contrast documents / partner index do not match")
        if partner.max() >= Yp.shape[0] or partner.min() < -1:
            raise ValueError("partner index out of range")
        Yrep = sparse.vstack([Ys, Yp]).tocsr()
    if e["encoder"] == "poe":
        rep_all, splits = block_representations(Yrep, feats, seeds, K, e["rep"], blocks)
    else:
        rep_all, splits = representation(Yrep, feats, seeds, K, e["rep"]), None
    rep, rep_partner = rep_all[:n], (rep_all[n:] if uses_contrast(e) else None)

    n_lik = likelihood_counts(Ys, feats, seeds)
    alpha = document_alpha(prior, n_lik, e["alpha"])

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
    adata = ad.AnnData(X=Yout)
    adata.var_names = out_feats
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(model_seeds, fh)
        seeds_tmp = fh.name
    try:
        exp_data = preprocess_ST(adata=adata, n_topics=T, input_rep=rep,
                                 out_counts=Yout.toarray(), out_normal=None,
                                 condition_feat_path=seeds_tmp,
                                 topic_prior=prior.astype(np.float32))
    finally:
        Path(seeds_tmp).unlink()

    _, trainer = st._canonical_modules()
    cls, built = make_model_cls(trainer.SeededNTM, splits)
    log: dict = {}
    step = make_train_step(alpha, torch.device(device), e, K, n_background, rep_partner,
                           partner, log)
    orig_cls, orig_step = trainer.SeededNTM, trainer.make_perspot_train_step
    trainer.SeededNTM = cls
    trainer.make_perspot_train_step = lambda alpha_np, dev: step
    try:
        df = trainer.run_perspot_dirichlet(exp_data, T, str(out_dir), alpha,
                                           torch.device(device),
                                           early_stop=st.CANONICAL["early_stop"],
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
    theta = df.to_numpy()
    if theta.shape != (n, T) or vocab.shape != (T, len(feats)):
        raise RuntimeError(f"unexpected output shapes theta={theta.shape} vocab={vocab.shape}")
    if not (np.isfinite(theta).all() and np.isfinite(vocab).all()):
        raise RuntimeError("non-finite theta or vocab")
    last = log["epochs"][-1] if log.get("epochs") else {}
    return {"theta": theta, "vocab": vocab, "prior": prior, "alpha": alpha,
            "topic_names": names + [f"{cd.BG_PREFIX}{b}" for b in range(n_background)],
            "n_pathway_topics": K, "rep_shape": list(rep.shape), "ext": e,
            "poe_splits": splits, "dummy_features": dummies, "dummy_vocab_mass": dummy_mass,
            "alpha_stats": {"mean": float(alpha.mean()), "min": float(alpha.min()),
                            "max": float(alpha.max()),
                            "frac_capped": float((alpha < cd.per_document_alpha(prior)
                                                  - 1e-6).mean())},
            "final_losses": last,
            "likelihood_features": [f for f, v in zip(
                out_feats, built[0].valid_condition_genes.tolist()) if v]}
