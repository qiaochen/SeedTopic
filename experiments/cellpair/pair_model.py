"""Stage C: seeded cell-pair ligand-receptor topic model.

Generative model (see docs/CELLPAIR_LR_TOPIC_PROPOSAL.md, Section 3):

  edge e = (i -> j), j in N_k(i)
  theta_e  ~ LogisticNormal(0, I) over D programs          (amortized encoder)
  w_e      = softmax_{e in out(i)}(a_e - d_e / ell)        (sender partner weights)
  w'_e     = softmax_{e in in(j)}(a_e - d_e / ell)         (receiver partner weights)
  pi_i(j, d) = w_e * theta_e,d                             (k x D simplex per sender)

  program d: psi_d = softmax over P LR pairs (seed-masked for seeded programs,
             fixed for frozen programs), beta_d^L = norm(A_L psi_d),
             beta_d^R = norm(A_R psi_d)

  x_i^L ~ NB(n_i^L * norm[(1 - rho^L) * sum_{e in out(i)} w_e theta_e beta^L
                          + rho^L * T_i b^L], r^L)
  x_j^R ~ NB(n_j^R * norm[(1 - rho^R) * sum_{e in in(j)}  w'_e theta_e beta^R
                          + rho^R * T_j b^R], r^R)

T_i are cell-type proportions (SeedTopic output), b are learned type baselines,
rho are per-unit gates. Each cell's ligand and receptor counts enter the
likelihood once, as mixtures over its edges.

Objectives (amortization of theta_e and a_e):
  self   q(theta_e | L_i, R_j, L_j, R_i): the reconstructed counts are encoder inputs,
         so the fit does not depend on who the partners are (Stages B-C).
  cross  x_i^L uses q(theta_e | L_j, R_j) and x_j^R uses q(theta'_e | L_i, R_i): a cell is
         explained only through its partners, so real vs permuted edges is a test of
         neighbour information. Compared on held-out cells (fit(heldout=...)).
  cognate x_i^L uses q(theta_e | R_j) and x_j^R uses q(theta'_e | L_i): only the cognate
         side of the partner, so same-gene neighbour similarity (niche smoothing,
         segmentation spillover) cannot explain a cell's ligands or receptors.

Edges must not be self-loops: under cross / cognate a self-loop feeds a cell its own
counts at distance 0 (build_edges_ccc.repair_null removes them from the nulls).

Topic order is [frozen, seeded, free].
"""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)

CANONICAL = {
    "enc_hid_dim": 64,
    "dropout": 0.2,
    "n_epochs": 800,
    "batch_size": 8192,
    "lr": 0.01,
    "betas": (0.90, 0.999),
    "clip_norm": 5.0,
    "seed": 0,
    "wt_fusion_top_seed": 1.0,
}
OBJECTIVES = ("self", "cross", "cognate")
HOLDOUT_SEED = 20261126


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class PairData:
    L: np.ndarray            # (N, n_L) ligand unit counts
    R: np.ndarray            # (N, n_R) receptor unit counts
    src: np.ndarray          # (E,) sender index
    dst: np.ndarray          # (E,) receiver index
    dist: np.ndarray         # (E,) spatial distance
    type_prop: np.ndarray    # (N, K) cell-type proportions
    A_L: np.ndarray          # (n_L, P)
    A_R: np.ndarray          # (n_R, P)
    sample: np.ndarray = None  # (N,) sample id
    pair_names: list = field(default_factory=list)

    def __post_init__(self):
        N = self.L.shape[0]
        assert self.R.shape[0] == N and self.type_prop.shape[0] == N
        assert self.src.shape == self.dst.shape == self.dist.shape
        assert self.src.max() < N and self.dst.max() < N
        assert self.A_L.shape[1] == self.A_R.shape[1]
        assert self.A_L.shape[0] == self.L.shape[1] and self.A_R.shape[0] == self.R.shape[1]
        assert np.all(self.A_L.sum(1) > 0) and np.all(self.A_R.sum(1) > 0), \
            "every unit must belong to at least one LR pair"
        assert np.allclose(self.type_prop.sum(1), 1.0, atol=1e-4)
        if self.sample is None:
            self.sample = np.zeros(N, dtype=np.int64)

    @property
    def n_cells(self) -> int:
        return self.L.shape[0]


def concat_pair_data(parts: list[PairData]) -> PairData:
    """Stack samples; edges stay within samples (indices are offset)."""
    off = np.cumsum([0] + [p.n_cells for p in parts[:-1]])
    for p in parts[1:]:
        assert np.array_equal(p.A_L, parts[0].A_L) and np.array_equal(p.A_R, parts[0].A_R)
        assert p.type_prop.shape[1] == parts[0].type_prop.shape[1]
    return PairData(
        L=np.concatenate([p.L for p in parts]), R=np.concatenate([p.R for p in parts]),
        src=np.concatenate([p.src + o for p, o in zip(parts, off)]),
        dst=np.concatenate([p.dst + o for p, o in zip(parts, off)]),
        dist=np.concatenate([p.dist for p in parts]),
        type_prop=np.concatenate([p.type_prop for p in parts]),
        A_L=parts[0].A_L, A_R=parts[0].A_R,
        sample=np.concatenate([p.sample for p in parts]),
        pair_names=parts[0].pair_names,
    )


def scatter_softmax(scores: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of `scores` within groups given by `index` (values in [0, n))."""
    mx = torch.full((n,), -torch.inf, device=scores.device, dtype=scores.dtype)
    mx = mx.scatter_reduce(0, index, scores, reduce="amax", include_self=True)
    ex = torch.exp(scores - mx[index])
    den = torch.zeros(n, device=scores.device, dtype=scores.dtype).index_add(0, index, ex)
    return ex / den[index]


def log1p_cp10k(x: torch.Tensor) -> torch.Tensor:
    return torch.log1p(x / x.sum(1, keepdim=True).clamp(min=1.0) * 1e4)


class EdgeEncoder(nn.Module):
    """Maps edge features to logistic-normal theta and a partner score.

    objective="self":  input [L_i, R_j, L_j, R_i] (both endpoints).
    objective="cross": input [L, R] of the partner only (see PairTopicModel).
    """

    def __init__(self, in_dim: int, n_topics: int, hid: int, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(in_dim, hid, bias=False)
        self.bn = nn.BatchNorm1d(hid, affine=False)
        self.mu = nn.Linear(hid, n_topics, bias=False)
        self.lv = nn.Linear(hid, n_topics, bias=False)
        self.bn_mu = nn.BatchNorm1d(n_topics, affine=False)
        self.score = nn.Linear(hid, 1)

    def forward(self, feats: torch.Tensor):
        h = self.bn(F.gelu(self.fc1(self.drop(feats))))
        return self.bn_mu(self.mu(h)), self.lv(h).clamp(-8, 8), self.score(h).squeeze(-1)


class PairTopicModel(nn.Module):
    def __init__(self, A_L: np.ndarray, A_R: np.ndarray, n_types: int,
                 seed_mask: np.ndarray | None = None, n_free: int = 0,
                 frozen_psi: np.ndarray | None = None, init_baseline=None,
                 init_length_scale: float = 1.0, hid: int = CANONICAL["enc_hid_dim"],
                 dropout: float = CANONICAL["dropout"], objective: str = "self"):
        super().__init__()
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        self.objective = objective
        A_L = torch.as_tensor(A_L, dtype=torch.float32)
        A_R = torch.as_tensor(A_R, dtype=torch.float32)
        self.register_buffer("A_L", A_L)
        self.register_buffer("A_R", A_R)
        n_l, P = A_L.shape
        n_r = A_R.shape[0]

        self.n_frozen = 0 if frozen_psi is None else frozen_psi.shape[0]
        self.n_seeded = 0 if seed_mask is None else seed_mask.shape[0]
        self.n_free = n_free
        self.n_topics = self.n_frozen + self.n_seeded + self.n_free
        if self.n_topics == 0:
            raise ValueError("model has no topics")
        if frozen_psi is not None:
            fp = torch.as_tensor(frozen_psi, dtype=torch.float32)
            assert fp.shape[1] == P and torch.allclose(fp.sum(1), torch.ones(fp.shape[0]),
                                                       atol=1e-4)
            self.register_buffer("frozen_psi", fp)
        if seed_mask is not None:
            sm = torch.as_tensor(seed_mask, dtype=torch.bool)
            assert sm.shape[1] == P and bool(sm.any(1).all()), "every seeded topic needs a pair"
            self.register_buffer("seed_mask", sm)
            self.phi_seed = nn.Parameter(0.01 * torch.randn(self.n_seeded, P))
        if n_free > 0:
            self.phi_free = nn.Parameter(0.01 * torch.randn(n_free, P))

        if init_baseline is None:
            bl = torch.zeros(n_types, n_l)
            br = torch.zeros(n_types, n_r)
        else:
            bl, br = (torch.as_tensor(b, dtype=torch.float32) for b in init_baseline)
        self.base_L = nn.Parameter(bl.clone())
        self.base_R = nn.Parameter(br.clone())
        self.gate_L = nn.Parameter(torch.zeros(n_l))
        self.gate_R = nn.Parameter(torch.zeros(n_r))
        self.log_r_L = nn.Parameter(torch.zeros(n_l))
        self.log_r_R = nn.Parameter(torch.zeros(n_r))
        self.log_ell = nn.Parameter(torch.tensor(math.log(max(init_length_scale, 1e-6))))
        if objective == "self":
            self.encoder = EdgeEncoder(2 * (n_l + n_r), self.n_topics, hid, dropout)
        else:
            # The cell whose counts are reconstructed never enters its own encoder:
            # enc_L reads the receiver to explain the sender's ligands, enc_R reads
            # the sender to explain the receiver's receptors.
            cog = objective == "cognate"
            self.enc_L = EdgeEncoder(n_r if cog else n_l + n_r, self.n_topics, hid, dropout)
            self.enc_R = EdgeEncoder(n_l if cog else n_l + n_r, self.n_topics, hid, dropout)

    # ---- programs -------------------------------------------------------
    def psi(self) -> torch.Tensor:
        parts = []
        if self.n_frozen:
            parts.append(self.frozen_psi)
        if self.n_seeded:
            parts.append(torch.softmax(self.phi_seed.masked_fill(~self.seed_mask, -torch.inf), -1))
        if self.n_free:
            parts.append(torch.softmax(self.phi_free, -1))
        return torch.cat(parts, 0)

    def betas(self) -> tuple[torch.Tensor, torch.Tensor]:
        psi = self.psi()
        bl = psi @ self.A_L.T
        br = psi @ self.A_R.T
        return bl / bl.sum(1, keepdim=True), br / br.sum(1, keepdim=True)

    def phi_l2(self) -> torch.Tensor:
        tot = torch.zeros((), device=self.A_L.device)
        if self.n_seeded:
            tot = tot + (self.phi_seed.masked_fill(~self.seed_mask, 0) ** 2).sum()
        if self.n_free:
            tot = tot + (self.phi_free ** 2).sum()
        return tot

    # ---- forward ----------------------------------------------------------
    def encode_edges(self, L, R, src, dst):
        """Returns ((mu_L, lv_L, score_L), (mu_R, lv_R, score_R)): the posterior used for the
        sender's ligands and for the receiver's receptors (identical for objective="self")."""
        if self.objective == "self":
            feats = torch.cat([log1p_cp10k(L[src]), log1p_cp10k(R[dst]),
                               log1p_cp10k(L[dst]), log1p_cp10k(R[src])], 1)
            out = self.encoder(feats)
            return out, out
        if self.objective == "cognate":
            return self.enc_L(log1p_cp10k(R[dst])), self.enc_R(log1p_cp10k(L[src]))
        prof = lambda c: torch.cat([log1p_cp10k(L[c]), log1p_cp10k(R[c])], 1)  # noqa: E731
        return self.enc_L(prof(dst)), self.enc_R(prof(src))

    def edge_weights(self, score_L, score_R, dist, src, dst, n_cells):
        decay = dist / self.log_ell.exp()
        return (scatter_softmax(score_L - decay, src, n_cells),
                scatter_softmax(score_R - decay, dst, n_cells))

    def cell_means(self, theta_L, theta_R, w_out, w_in, src, dst, type_prop, n_cells,
                   baseline_only: bool = False):
        """Normalized ligand / receptor mean profiles for all cells touched by the edges."""
        base_L = type_prop @ torch.softmax(self.base_L, -1)
        base_R = type_prop @ torch.softmax(self.base_R, -1)
        if baseline_only:
            return base_L, base_R
        bl, br = self.betas()
        prog_L = torch.zeros(n_cells, bl.shape[1], device=theta_L.device).index_add(
            0, src, w_out[:, None] * (theta_L @ bl))
        prog_R = torch.zeros(n_cells, br.shape[1], device=theta_R.device).index_add(
            0, dst, w_in[:, None] * (theta_R @ br))
        rho_L, rho_R = torch.sigmoid(self.gate_L), torch.sigmoid(self.gate_R)
        mu_L = (1 - rho_L) * prog_L + rho_L * base_L
        mu_R = (1 - rho_R) * prog_R + rho_R * base_R
        return mu_L / mu_L.sum(1, keepdim=True), mu_R / mu_R.sum(1, keepdim=True)

    @staticmethod
    def nb_logprob(x, mean, log_r):
        r = log_r.exp()
        logits = torch.log(mean + 1e-8) - torch.log(r)
        return torch.distributions.NegativeBinomial(total_count=r, logits=logits).log_prob(x)


class PairGraph:
    """CSR views of out- and in-edges for minibatching over cells."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, n_cells: int):
        self.n_cells = n_cells
        self.out_order = np.argsort(src, kind="stable")
        self.out_ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n_cells))])
        self.in_order = np.argsort(dst, kind="stable")
        self.in_ptr = np.concatenate([[0], np.cumsum(np.bincount(dst, minlength=n_cells))])

    def edges_of(self, cells: np.ndarray) -> np.ndarray:
        out = [self.out_order[self.out_ptr[c]:self.out_ptr[c + 1]] for c in cells]
        inn = [self.in_order[self.in_ptr[c]:self.in_ptr[c + 1]] for c in cells]
        return np.unique(np.concatenate(out + inn))


def _to_device(data: PairData, device):
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    return {"L": t(data.L), "R": t(data.R), "src": t(data.src, torch.long),
            "dst": t(data.dst, torch.long), "dist": t(data.dist), "T": t(data.type_prop)}


def init_baseline_from_data(data: PairData, cells: np.ndarray | None = None
                            ) -> tuple[np.ndarray, np.ndarray]:
    """Log of type-weighted mean normalized ligand / receptor profiles (over `cells`)."""
    sel = slice(None) if cells is None else cells
    T = data.type_prop[sel]
    out = []
    for X in (data.L[sel], data.R[sel]):
        frac = X / np.maximum(X.sum(1, keepdims=True), 1.0)
        w = T / np.maximum(T.sum(0, keepdims=True), 1e-8)
        out.append(np.log(w.T @ frac + 1e-4).astype(np.float32))
    return out[0], out[1]


def cell_nll(model: PairTopicModel, xL, xR, mu_L, mu_R) -> torch.Tensor:
    """(n, 2) negative log-likelihood of each cell's ligand and receptor counts."""
    return -torch.stack([
        model.nb_logprob(xL, xL.sum(1, keepdim=True) * mu_L, model.log_r_L).sum(1),
        model.nb_logprob(xR, xR.sum(1, keepdim=True) * mu_R, model.log_r_R).sum(1)], 1)


def holdout_cells(n_cells: int, frac: float, seed: int = HOLDOUT_SEED) -> np.ndarray:
    """Boolean mask of held-out cells; depends only on n_cells, frac and seed."""
    mask = np.zeros(n_cells, dtype=bool)
    if frac > 0:
        mask[np.random.default_rng(seed).choice(n_cells, int(round(frac * n_cells)),
                                                replace=False)] = True
    return mask


def fit_type_baseline(data: PairData, heldout: np.ndarray | None = None, n_steps: int = 500,
                      lr: float = 0.05, device="cuda:0",
                      seed: int = CANONICAL["seed"]) -> np.ndarray:
    """(N, 2) per-cell NLL of an edge-free reference: per-type NB composition and dispersion
    fitted on the cells outside `heldout`. It does not depend on the edges, so
    NLL(type baseline) - NLL(pair model) is comparable across real and null edge sets."""
    seed_everything(seed)
    dev = torch.device(device)
    train = np.ones(data.n_cells, bool) if heldout is None else ~heldout
    T = torch.as_tensor(data.type_prop, dtype=torch.float32, device=dev)
    tr = torch.as_tensor(train, device=dev)
    out = []
    for X0, init in zip((data.L, data.R), init_baseline_from_data(data, train)):
        X = torch.as_tensor(X0, dtype=torch.float32, device=dev)
        n = X.sum(1, keepdim=True)
        logit = nn.Parameter(torch.as_tensor(init, device=dev))
        log_r = nn.Parameter(torch.zeros(X.shape[1], device=dev))
        opt = torch.optim.Adam([logit, log_r], lr=lr)
        for _ in range(n_steps):
            mu = T[tr] @ torch.softmax(logit, -1)
            loss = -PairTopicModel.nb_logprob(X[tr], n[tr] * mu, log_r).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu = T @ torch.softmax(logit, -1)
            out.append(-PairTopicModel.nb_logprob(X, n * mu, log_r).sum(1).cpu().numpy())
    return np.stack(out, 1)


def batch_loss(model: PairTopicModel, D: dict, graph: PairGraph, cells: np.ndarray,
               n_edges_total: int, sample_theta: bool = True):
    device = D["L"].device
    eids = torch.as_tensor(graph.edges_of(cells), device=device)
    src, dst = D["src"][eids], D["dst"][eids]
    (mu_l, lv_l, sc_l), (mu_r, lv_r, sc_r) = model.encode_edges(D["L"], D["R"], src, dst)
    draw = lambda m, v: m + torch.randn_like(m) * (0.5 * v).exp() if sample_theta else m  # noqa: E731
    theta_L = torch.softmax(draw(mu_l, lv_l), -1)
    theta_R = theta_L if model.objective == "self" else torch.softmax(draw(mu_r, lv_r), -1)
    N = graph.n_cells
    w_out, w_in = model.edge_weights(sc_l, sc_r, D["dist"][eids], src, dst, N)
    mu_L, mu_R = model.cell_means(theta_L, theta_R, w_out, w_in, src, dst, D["T"], N)
    c = torch.as_tensor(cells, device=device)
    nll = cell_nll(model, D["L"][c], D["R"][c], mu_L[c], mu_R[c]).sum(1)
    kl = 0.5 * (lv_l.exp() + mu_l ** 2 - 1 - lv_l).sum(1)
    if model.objective != "self":
        kl = kl + 0.5 * (lv_r.exp() + mu_r ** 2 - 1 - lv_r).sum(1)
    loss = (nll.mean()
            + kl.mean() * (n_edges_total / N)
            + 0.5 * model.phi_l2() / N)
    return loss, {"nll": nll.mean().item(), "kl": kl.mean().item()}


def fit(data: PairData, seed_mask=None, n_free: int = 0, frozen_psi=None,
        n_epochs: int = CANONICAL["n_epochs"], batch_size: int = CANONICAL["batch_size"],
        lr: float = CANONICAL["lr"], clip_norm: float = CANONICAL["clip_norm"],
        seed: int = CANONICAL["seed"], device="cuda:0", log_every: int = 50,
        objective: str = "self", heldout: np.ndarray | None = None):
    """Fit on all cells, or on cells outside the boolean mask `heldout` (their counts then
    never enter the loss or the baseline initialisation; they still serve as partners of
    training cells)."""
    if objective != "self" and np.any(data.src == data.dst):
        raise ValueError(f"{int((data.src == data.dst).sum())} self-loop edges: objective "
                         f"'{objective}' would see a cell's own counts")
    seed_everything(seed)
    device = torch.device(device)
    train = np.arange(data.n_cells) if heldout is None else np.flatnonzero(~heldout)
    model = PairTopicModel(data.A_L, data.A_R, data.type_prop.shape[1], seed_mask=seed_mask,
                           n_free=n_free, frozen_psi=frozen_psi,
                           init_baseline=init_baseline_from_data(data, train),
                           init_length_scale=float(np.median(data.dist)),
                           objective=objective).to(device)
    D = _to_device(data, device)
    graph = PairGraph(data.src, data.dst, data.n_cells)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            betas=CANONICAL["betas"])
    rng = np.random.default_rng(seed)
    losses = []
    for epoch in range(n_epochs):
        model.train()
        perm = train[rng.permutation(len(train))]
        ep = []
        for b in range(0, len(perm), batch_size):
            cells = perm[b:b + batch_size]
            if len(cells) < 2:
                continue
            loss, parts = batch_loss(model, D, graph, cells, len(data.src))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            opt.step()
            ep.append(loss.item())
        losses.append(float(np.mean(ep)))
        if log_every and (epoch % log_every == 0 or epoch == n_epochs - 1):
            logger.info("epoch %d loss %.4f nll %.4f kl %.4f", epoch, losses[-1],
                        parts["nll"], parts["kl"])
    return model, losses


@torch.no_grad()
def infer(model: PairTopicModel, data: PairData, device="cuda:0") -> dict:
    """Posterior-mean edge topics, partner weights, cell usage and programs."""
    model.eval()
    device = torch.device(device)
    model.to(device)
    D = _to_device(data, device)
    N = data.n_cells
    (mu_l, _, sc_l), (mu_r, _, sc_r) = model.encode_edges(D["L"], D["R"], D["src"], D["dst"])
    theta_L = torch.softmax(mu_l, -1)
    theta_R = theta_L if model.objective == "self" else torch.softmax(mu_r, -1)
    theta = 0.5 * (theta_L + theta_R)
    w_out, w_in = model.edge_weights(sc_l, sc_r, D["dist"], D["src"], D["dst"], N)
    pi = w_out[:, None] * theta_L
    send = torch.zeros(N, model.n_topics, device=device).index_add(0, D["src"], pi)
    recv = torch.zeros(N, model.n_topics, device=device).index_add(
        0, D["dst"], w_in[:, None] * theta_R)
    mu_L, mu_R = model.cell_means(theta_L, theta_R, w_out, w_in, D["src"], D["dst"], D["T"], N)
    b_L, b_R = model.cell_means(theta_L, theta_R, w_out, w_in, D["src"], D["dst"], D["T"], N,
                                baseline_only=True)
    nll = cell_nll(model, D["L"], D["R"], mu_L, mu_R)
    nll_base = cell_nll(model, D["L"], D["R"], b_L, b_R)
    bl, br = model.betas()
    return {
        "theta": theta.cpu().numpy(), "theta_L": theta_L.cpu().numpy(),
        "theta_R": theta_R.cpu().numpy(),
        "cell_nll": nll.cpu().numpy(), "cell_nll_baseline": nll_base.cpu().numpy(),
        "w_out": w_out.cpu().numpy(), "w_in": w_in.cpu().numpy(),
        "pi": pi.cpu().numpy(), "sender_usage": send.cpu().numpy(),
        "receiver_usage": recv.cpu().numpy(), "psi": model.psi().cpu().numpy(),
        "beta_L": bl.cpu().numpy(), "beta_R": br.cpu().numpy(),
        "rho_L": torch.sigmoid(model.gate_L).cpu().numpy(),
        "rho_R": torch.sigmoid(model.gate_R).cpu().numpy(),
        "length_scale": float(model.log_ell.exp()),
    }


def differential(ctrl: PairData, case: PairData, seed_mask=None, n_ctrl_free: int = 0,
                 n_new: int = 3, usage_tau: float = 0.05, device="cuda:0", **fit_kw) -> dict:
    """Harmonics-style condition-specific programs.

    1. fit on control samples -> control programs psi_ctrl
    2. fit on case samples with psi_ctrl frozen + n_new free programs
    3. refit encoder on control + case with all programs frozen; per-sample
       pseudobulk sender usage; Mann-Whitney U per program across conditions
    New programs whose mean case edge usage exceeds `usage_tau` are reported as
    condition-specific.
    """
    from scipy.stats import mannwhitneyu

    m_ctrl, _ = fit(ctrl, seed_mask=seed_mask, n_free=n_ctrl_free, device=device, **fit_kw)
    psi_ctrl = infer(m_ctrl, ctrl, device)["psi"]
    m_case, _ = fit(case, frozen_psi=psi_ctrl, n_free=n_new, device=device, **fit_kw)
    out_case = infer(m_case, case, device)
    psi_all = out_case["psi"]
    n_ctrl_topics = psi_ctrl.shape[0]
    new_usage = out_case["theta"][:, n_ctrl_topics:].mean(0)
    specific = [int(n_ctrl_topics + d) for d in np.where(new_usage > usage_tau)[0]]

    both = concat_pair_data([ctrl, case])
    cond = np.concatenate([np.zeros(ctrl.n_cells, int), np.ones(case.n_cells, int)])
    case_offset = ctrl.sample.max() + 1
    sample = np.concatenate([ctrl.sample, case.sample + case_offset])
    both.sample = sample
    m_all, _ = fit(both, frozen_psi=psi_all, n_free=0, device=device, **fit_kw)
    out_all = infer(m_all, both, device)
    samples = np.unique(sample)
    pb = np.stack([out_all["sender_usage"][sample == s].mean(0) for s in samples])
    pb_cond = np.array([cond[sample == s][0] for s in samples])
    tests = []
    for d in range(psi_all.shape[0]):
        a, b = pb[pb_cond == 0, d], pb[pb_cond == 1, d]
        p = (mannwhitneyu(a, b, alternative="two-sided").pvalue
             if len(a) >= 2 and len(b) >= 2 else float("nan"))
        tests.append({"topic": d, "is_new": d >= n_ctrl_topics,
                      "mean_ctrl": float(a.mean()), "mean_case": float(b.mean()),
                      "log2fc": float(np.log2((b.mean() + 1e-6) / (a.mean() + 1e-6))),
                      "p_mwu": float(p)})
    return {"psi_ctrl": psi_ctrl, "psi_all": psi_all, "new_usage": new_usage,
            "condition_specific_topics": specific, "pseudobulk_usage": pb,
            "pseudobulk_condition": pb_cond, "tests": tests}
