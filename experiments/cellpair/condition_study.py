"""Pre-registered study: condition-level differential communication, decomposed.

QUESTION
  Between conditions (patients as replicates), which ligand-receptor programs change their
  co-activity between adjacent cell types, and is a change due to cell-type composition,
  to expression, or to contact-specific co-activity?

DECOMPOSITION (per unit u = patient x condition, ordered type pair s -> r, program d)
  edges     real kNN edges i -> j (edges.npz src, dst); null_local edges keep i and replace j
            by a cell of j's type in j's spatial block (receiver type and local niche kept)
  score     program score of an edge, from one estimator (below)
  O         mean score over u's real s -> r edges
  X0        mean score over the matching null_local edges (same senders, same receiver type)
  A  composition       log((n_sr + 0.5) / (n_.r + 0.5)): share of r's incoming edges from s
  X  expression        log(X0 + eps_d)
  C  contact-specific  log(O + eps_d) - log(X0 + eps_d)
  eps_d = EPS_FRAC x mean score of program d over all real edges (label-agnostic).
  A unit enters a cell (s, r, d) if n_sr >= MIN_EDGES (X, C) or n_.r >= MIN_EDGES (A).
  C is contact beyond the receiver's spatial block: co-activity shared by all receivers of
  a block (regional signalling) enters X, not C.

ESTIMATORS (both on the same edges, cells and tests)
  seedtopic (primary)    canonical SeedTopic (ccc_ext_real.fit_ext_subset, ext {}, B 0,
                         st.CANONICAL) trained on the real edge documents (<= MAX_TRAIN_DOCS,
                         run_directions_real order); theta inferred with the same encoder
                         for both null_local draws; score = theta_d (0 on all-zero
                         documents). Representation and prior use all modelled documents.
  model_free (reference) sum over d's seed pairs of Ln[i, l] * Rn[j, r'], Ln / Rn = counts /
                         cell library x 1e4 (real: all genes; simulation: all simulated genes)

TESTS (confirmatory family = A, X, C together)
  Per cell: Welch t-test case vs control on unit values, two-sided p; tested if >= MIN_UNITS
  units per condition. Benjamini-Hochberg over all A, X and C tests of one estimator
  (q < FDR). Negative control (not in the family): C_nc = log(X0' + eps) - log(X0 + eps)
  with X0' from a second, independent null_local draw (same distribution as X0), so every
  condition call is false; BH within C_nc.

STAGE 1: ESTIMATOR VALIDATION ON SIMULATION (known truth, same code)
  N_CTRL control and N_CASE case patients (xenium_pf: 9 and 26). Each patient: a random
  CELLS_PER_PATIENT-cell crop of the CosMx layout (redrawn until programs 0-3 can be
  placed with >= MIN_ACTIVE_PATIENT active edges; decided before the condition), shared
  type expression profile x LogNormal(0, PATIENT_SD) patient deviations, library
  Gamma(5) with mean LIB_MEAN x LogNormal(0, PATIENT_LIB_SD), programs 0-2 planted at
  BASE_PROG_RATE in every patient (communication present in both conditions).
  Scenarios (case patients only):
    null         no difference
    expr         ligands of decoy program EXPR_PROGRAM (not shared with programs 0-3) x
                 EXPR_FOLD in its sender type, everywhere (no contact)
    comp         COMP_FRAC of COMP_DONOR cells relabelled COMP_TARGET (with its expression)
    depth        library x DEPTH_FOLD
    contact_<r>  program CONTACT_PROGRAM planted at rate r (absent in controls), r = 4/16/64
  Truth: true cells = A cells with s or r in {COMP_DONOR, COMP_TARGET} (comp); X cells
  (EXPR sender type, any r, programs seeding a raised ligand) (expr); C cell (contact type
  pair, CONTACT_PROGRAM) (contact). Counts are compositional (a raised gene lowers the
  others' share in that cell), so "affected" cells (neither true nor false) are: expr, X
  cells with s = EXPR sender type of the other programs; contact, X and C cells of every
  program with s = contact sender or r = contact receiver. Every other call is false.
  V1 calibration (per estimator; BH controls the FDR of the whole family): in every
     scenario, mean over seeds of FDP = false calls / max(calls, 1) over A, X, C <= FDR;
     in null at most 1 of the seeds with any call. False calls per component reported.
  V2 power (per estimator and component): A in comp and X in expr: mean share of true
     cells called >= 0.5; C in contact_16: the true cell called in >= 3 of 5 seeds.
  A component's real-data result is interpreted only for an estimator passing V1 and V2
  for that component; seedtopic is reported first, model_free as reference.
  Design checks before stage 1 (seed 99, model_free; not used for any decision other than
  these corrections): the first draft's negative control (null edges, location random)
  measured regional co-activity, not noise; per-component FDP <= FDR in scenarios
  without true cells required zero false calls in 5 of 5 seeds (stricter than BH);
  compositional side effects were labelled false. All three corrected as above.

STAGE 2: REAL DATA
  xenium_pf (9 Control vs 26 Disease patients): confirmatory. hcc_pd1 (3 vs 4) and vhd_crc
  (3 vs 2 units) cannot reach p < 0.05 with patient replication: descriptive effect sizes
  only (MIN_UNITS_DESCRIPTIVE). Reported: calls per component, top cells, C_nc calls.

Outputs: results_condition_study/<run>/{tests.csv.gz, units.npz, summary.json}

Usage:
  python experiments/cellpair/condition_study.py --sim --scenario contact_16 --seed 0
  python experiments/cellpair/condition_study.py --real xenium_pf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from build_edges import git_commit, knn_edges  # noqa: E402

logger = logging.getLogger("condition_study")
RES = HERE / "results_ccc"
OUT = HERE / "results_condition_study"
REAL = {"xenium_pf": ("Control", "Disease"), "hcc_pd1": ("NR", "R"), "vhd_crc": ("NAT", "CRC")}
CONFIRMATORY = ("xenium_pf",)
COMPONENTS = ("A", "X", "C")
ESTIMATORS = ("seedtopic", "model_free")

MIN_EDGES = 50
MIN_UNITS = 6
MIN_UNITS_DESCRIPTIVE = 2
EPS_FRAC = 0.01
LIB_SCALE = 1e4
FDR = 0.1
MAX_TRAIN_DOCS = 1_000_000
TRAIN_SEED = 0

N_CTRL, N_CASE = 9, 26
CELLS_PER_PATIENT = 3000
MIN_ACTIVE_PATIENT = 20
MAX_CROP_TRIES = 50
PATIENT_SD = 0.3
PATIENT_LIB_SD = 0.2
LIB_MEAN = 10.0
BASE_PROG_RATE = 16.0
BASE_PROGRAMS = (0, 1, 2)
CONTACT_PROGRAM = 3
EXPR_PROGRAM = 4
EXPR_FOLD = 2.0
COMP_DONOR, COMP_TARGET, COMP_FRAC = "tumor", "monocyte", 0.3
DEPTH_FOLD = 2.0
SCENARIOS = ("null", "expr", "comp", "depth", "contact_4", "contact_16", "contact_64")
N_SEEDS = 5


# ----------------------------------------------------------------------------- core
def mf_edge_scores(Ln, Rn, src, dst, lig, rec, programs: list[np.ndarray],
                   chunk: int = 1_000_000) -> np.ndarray:
    """(E, D) model-free scores: sum over program pairs of Ln[src, lig_p] * Rn[dst, rec_p]."""
    out = np.zeros((len(src), len(programs)), dtype=np.float32)
    for a in range(0, len(src), chunk):
        s, d = src[a:a + chunk], dst[a:a + chunk]
        for k, P in enumerate(programs):
            out[a:a + chunk, k] = (Ln[s][:, lig[P]] * Rn[d][:, rec[P]]).sum(1)
    return out


def normalise(M, lib) -> np.ndarray:
    M = M.toarray() if sparse.issparse(M) else np.asarray(M)
    return (M / np.maximum(lib, 1e-12)[:, None] * LIB_SCALE).astype(np.float32)


def cell_sums(key: np.ndarray, n_keys: int, vals: np.ndarray) -> np.ndarray:
    return np.stack([np.bincount(key, weights=vals[:, d], minlength=n_keys)
                     for d in range(vals.shape[1])], 1)


def components(score_real, score_nl, score_nl2, src, dst, ct, unit, n_types, n_units, eps):
    """Unit-level A [U, S, S], X, C, C_nc [U, S, S, D] (NaN where ineligible) and counts."""
    S, D = n_types, score_real.shape[1]
    key = (unit[src] * S + ct[src]) * S + ct[dst]
    nk = n_units * S * S
    n = np.bincount(key, minlength=nk).astype(np.float64)
    O = cell_sums(key, nk, score_real) / np.maximum(n, 1)[:, None]
    X0 = cell_sums(key, nk, score_nl) / np.maximum(n, 1)[:, None]
    X2 = cell_sums(key, nk, score_nl2) / np.maximum(n, 1)[:, None]
    n3 = n.reshape(n_units, S, S)
    n_in = n3.sum(1, keepdims=True)
    A = np.log((n3 + 0.5) / (n_in + 0.5))
    A[np.broadcast_to(n_in < MIN_EDGES, A.shape)] = np.nan
    ok = (n >= MIN_EDGES)[:, None]
    Xl = np.where(ok, np.log(X0 + eps), np.nan)
    C = np.where(ok, np.log(O + eps) - np.log(X0 + eps), np.nan)
    Cn = np.where(ok, np.log(X2 + eps) - np.log(X0 + eps), np.nan)
    shp = (n_units, S, S, D)
    return {"A": A, "X": Xl.reshape(shp), "C": C.reshape(shp), "C_nc": Cn.reshape(shp),
            "n": n3}


def welch(V: np.ndarray, case: np.ndarray, min_units: int) -> dict:
    """Column-wise Welch t-test of V [U, M] (NaN = missing), case vs control."""
    out = {}
    for nm, g in (("ctrl", ~case), ("case", case)):
        W = V[g]
        fin = np.isfinite(W)
        k = fin.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(fin, W, 0.0).sum(0) / k
            v = np.where(fin, (W - m) ** 2, 0.0).sum(0) / (k - 1)
        out.update({f"n_{nm}": k, f"mean_{nm}": m, f"var_{nm}": v})
    k0, k1 = out["n_ctrl"], out["n_case"]
    se2 = out["var_ctrl"] / np.maximum(k0, 1) + out["var_case"] / np.maximum(k1, 1)
    diff = out["mean_case"] - out["mean_ctrl"]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = diff / np.sqrt(se2)
        dof = se2 ** 2 / ((out["var_ctrl"] / k0) ** 2 / (k0 - 1) +
                          (out["var_case"] / k1) ** 2 / (k1 - 1))
    tested = (k0 >= min_units) & (k1 >= min_units) & np.isfinite(t) & (se2 > 0)
    p = np.full(V.shape[1], np.nan)
    p[tested] = 2 * t_dist.sf(np.abs(t[tested]), dof[tested])
    return {"n_ctrl": k0, "n_case": k1, "mean_ctrl": out["mean_ctrl"],
            "mean_case": out["mean_case"], "diff": diff, "t": t, "df": dof, "p": p,
            "tested": tested}


def bh(p: np.ndarray) -> np.ndarray:
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m:
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * m / np.arange(1, m + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty(m)
        qq[o] = np.minimum(r, 1.0)
        q[ok] = qq
    return q


def test_table(comp: dict, case: np.ndarray, min_units: int) -> pd.DataFrame:
    """One row per tested cell; q = BH over A, X and C jointly; C_nc with its own BH."""
    U, S = comp["A"].shape[:2]
    D = comp["X"].shape[3]
    frames = []
    for c in COMPONENTS + ("C_nc",):
        V = comp[c].reshape(U, -1)
        w = welch(V, case, min_units)
        if c == "A":
            s, r = np.unravel_index(np.arange(S * S), (S, S))
            d = np.full(S * S, -1)
        else:
            s, r, d = np.unravel_index(np.arange(S * S * D), (S, S, D))
        f = pd.DataFrame({"component": c, "s": s, "r": r, "d": d,
                          **{k: w[k] for k in ("n_ctrl", "n_case", "mean_ctrl", "mean_case",
                                               "diff", "t", "df", "p")}})
        frames.append(f[w["tested"]])
    df = pd.concat(frames, ignore_index=True)
    fam = df["component"].isin(COMPONENTS).to_numpy()
    df["q"] = np.nan
    df.loc[fam, "q"] = bh(df.loc[fam, "p"].to_numpy())
    df.loc[~fam, "q"] = bh(df.loc[~fam, "p"].to_numpy())
    df["call"] = df["q"] < FDR
    return df


# ----------------------------------------------------------------------------- estimators
def seedtopic_scores(L, R, src, dst_sets: dict, feats, seeds, out_dir: Path, device: str,
                     n_epochs: int, early_stop: bool | None = None) -> tuple[dict, dict]:
    """Canonical SeedTopic trained on the real documents; theta for every edge set.
    early_stop: None keeps st.CANONICAL["early_stop"] (see ccc_ext_real.fit_ext_subset)."""
    import ccc_ext_real as cer
    import seedtopic_ccc as st
    from run_directions_real import train_indices

    names = sorted(seeds, key=lambda k: seeds[k]["topic_index"])
    blocks, mods = [], {}
    for es, dst in dst_sets.items():
        Y = st.edge_documents(L, R, src, dst)
        mods[es] = Y.sum(1) > 0
        blocks.append(Y[mods[es]])
    sizes = [len(b) for b in blocks]
    order = np.random.default_rng(TRAIN_SEED).permutation(len(src))
    tr = train_indices(order, mods["real"], MAX_TRAIN_DOCS)
    out = cer.fit_ext_subset(np.concatenate(blocks), feats, seeds, out_dir, ext={},
                             n_background=0, train_idx=tr, device=device, n_epochs=n_epochs,
                             early_stop=early_stop)
    if out["topic_names"] != names:
        raise RuntimeError("topic order differs from the seed topic_index order")
    theta, scores, a = out["theta"], {}, 0
    for (es, m), k in zip(mods.items(), sizes):
        full = np.zeros((len(src), len(names)), dtype=np.float32)
        full[m] = theta[a:a + k]
        scores[es] = full
        a += k
    info = {"n_train": int(len(tr)), "n_modelled": {es: int(m.sum()) for es, m in mods.items()},
            "alpha_stats": out["alpha_stats"], "final_losses": out["final_losses"],
            "rep_shape": out["rep_shape"], "mean_theta_real": scores["real"].mean(0).tolist(),
            "early_stop": out["early_stop"], "n_epochs_run": out["n_epochs_run"]}
    return scores, info


def estimator_scores(est: str, data: SimpleNamespace, out_dir: Path, device: str,
                     n_epochs: int) -> tuple[dict, dict]:
    sets = {"real": data.dst, "null_local": data.nl_dst, "null_local2": data.nl2_dst}
    if est == "model_free":
        Ln, Rn = normalise(data.L, data.lib), normalise(data.R, data.lib)
        return {es: mf_edge_scores(Ln, Rn, data.src, d, data.lig, data.rec, data.programs)
                for es, d in sets.items()}, {}
    return seedtopic_scores(data.L, data.R, data.src, sets, data.feats, data.seeds,
                            out_dir / "seedtopic_model", device, n_epochs)


def analyse(data: SimpleNamespace, est: str, out_dir: Path, device: str, n_epochs: int,
            min_units: int) -> tuple[pd.DataFrame, dict, dict]:
    if not np.array_equal(data.ct[data.dst], data.ct[data.nl_dst]) or \
            not np.array_equal(data.ct[data.dst], data.ct[data.nl2_dst]):
        raise ValueError("null edges must keep the receiver type")
    sc, info = estimator_scores(est, data, out_dir, device, n_epochs)
    eps = EPS_FRAC * sc["real"].mean(0)
    if (eps <= 0).any():
        raise ValueError(f"{est}: program with zero mean real score: {eps.tolist()}")
    comp = components(sc["real"], sc["null_local"], sc["null_local2"], data.src, data.dst, data.ct,
                      data.unit, data.n_types, data.n_units, eps)
    df = test_table(comp, data.case, min_units)
    df.insert(0, "estimator", est)
    return df, comp, {**info, "eps": eps.tolist()}


# ----------------------------------------------------------------------------- simulation
class CondSim:
    """Multi-patient simulation with condition effects (see docstring STAGE 1)."""

    def __init__(self, scenario: str, seed: int, lib_mean: float = LIB_MEAN,
                 n_ctrl: int = N_CTRL, n_case: int = N_CASE,
                 cells_per_patient: int = CELLS_PER_PATIENT):
        import anndata as ad
        from scipy.spatial import cKDTree

        from simulate_ccc import BASE_RATE, LAYOUT_PATH, LAYOUT_SAMPLE, TYPE_PAIRS, make_db
        from simulate_seedtopic_ccc import simulation_seeds
        import seedtopic_ccc as st

        if scenario not in SCENARIOS:
            raise ValueError(scenario)
        self.scenario, self.seed = scenario, seed
        a = ad.read_h5ad(LAYOUT_PATH, backed="r")
        m = (a.obs["sample"].astype(str) == LAYOUT_SAMPLE).to_numpy()
        xy = np.asarray(a.obsm["spatial"][np.flatnonzero(m)], dtype=np.float64)
        labels = a.obs["cell_type"].astype(str).to_numpy()[m]
        self.ct_names, ct_all = np.unique(labels, return_inverse=True)
        self.ct_names = list(self.ct_names)
        S = self.n_types = len(self.ct_names)
        tid = {n: i for i, n in enumerate(self.ct_names)}
        self.type_pairs = [(tid[s], tid[r]) for s, r in TYPE_PAIRS]
        self.comp_types = (tid[COMP_DONOR], tid[COMP_TARGET])
        if set(self.comp_types) & {t for p in self.type_pairs[:4] for t in p}:
            raise ValueError("composition types must not be planted program types")

        rng_db = np.random.default_rng(seed)
        self.A_L, self.A_R, self.member, self.mask = make_db(rng_db)
        self.lig, self.rec = self.A_L.argmax(0), self.A_R.argmax(0)
        n_l, n_r = self.A_L.shape[0], self.A_R.shape[0]
        self.programs = [np.flatnonzero(self.mask[d]) for d in range(self.mask.shape[0])]
        self.seeds, lu, ru = simulation_seeds(self.A_L, self.A_R, self.mask)
        self.feats = st.feature_names(lu, ru)
        st.check_seeds(self.seeds, self.feats)
        type_L0 = rng_db.gamma(2.0, BASE_RATE / 2.0, (S, n_l))
        type_R0 = rng_db.gamma(2.0, BASE_RATE / 2.0, (S, n_r))
        planted_l = (self.A_L[:, self.member[:4].any(0)].sum(1) > 0)
        self.raised_ligands = np.flatnonzero((self.A_L @ self.member[EXPR_PROGRAM] > 0)
                                             & ~planted_l)
        if not len(self.raised_ligands):
            raise ValueError("expression program has no ligand outside programs 0-3")

        tree = cKDTree(xy)
        n_pat = n_ctrl + n_case
        self.case_units = np.r_[np.zeros(n_ctrl, bool), np.ones(n_case, bool)]
        parts, off, self.crop_tries = [], 0, []
        for u in range(n_pat):
            rng = np.random.default_rng([seed, 1, u])
            for tries in range(1, MAX_CROP_TRIES + 1):
                idx = tree.query(xy[rng.integers(len(xy))], k=cells_per_patient)[1]
                coords, ct = xy[idx], ct_all[idx].copy()
                src, dst, _ = knn_edges(coords, 6)
                act = self._placements(coords, ct, src, dst, rng)
                if act is not None:
                    break
            else:
                raise RuntimeError(f"patient {u}: no feasible crop in {MAX_CROP_TRIES} tries")
            self.crop_tries.append(tries)
            case = bool(self.case_units[u])
            rng_e = np.random.default_rng([seed, 2, u])
            if case and scenario == "comp":
                donor = np.flatnonzero(ct == self.comp_types[0])
                ct[rng_e.choice(donor, int(round(COMP_FRAC * len(donor))), replace=False)] = \
                    self.comp_types[1]
            type_L = type_L0 * rng_e.lognormal(0.0, PATIENT_SD, type_L0.shape)
            type_R = type_R0 * rng_e.lognormal(0.0, PATIENT_SD, type_R0.shape)
            if case and scenario == "expr":
                type_L[self.type_pairs[EXPR_PROGRAM][0], self.raised_ligands] *= EXPR_FOLD
            lib_m = lib_mean * rng_e.lognormal(0.0, PATIENT_LIB_SD)
            if case and scenario == "depth":
                lib_m *= DEPTH_FOLD
            lib = rng_e.gamma(5.0, lib_m / 5.0, len(ct))
            rates = {d: BASE_PROG_RATE for d in BASE_PROGRAMS}
            if case and scenario.startswith("contact_"):
                rates[CONTACT_PROGRAM] = float(scenario.split("_")[1])
            L, R = self._counts(ct, src, dst, act, rates, type_L, type_R, lib, rng_e)
            nl_dst, nl2_dst = null_edges(coords, ct, src, dst, seed * 1000 + u)
            parts.append((coords, ct, src + off, dst + off, nl_dst + off, nl2_dst + off, L, R,
                          np.full(len(ct), u)))
            off += len(ct)
        cat = lambda i: np.concatenate([p[i] for p in parts])  # noqa: E731
        self.coords, self.ct, self.src, self.dst = cat(0), cat(1), cat(2), cat(3)
        self.nl_dst, self.nl2_dst, self.L, self.R, self.unit = cat(4), cat(5), cat(6), cat(7), cat(8)
        self.lib = self.L.sum(1) + self.R.sum(1)
        self.n_units, self.case = n_pat, self.case_units

    def _placements(self, coords, ct, src, dst, rng):
        from simulate import place_program
        from simulate_ccc import DISK_RADIUS

        act = {}
        for d in (*BASE_PROGRAMS, CONTACT_PROGRAM):
            try:
                act[d] = place_program(coords, ct, src, dst, *self.type_pairs[d], rng,
                                       DISK_RADIUS, MIN_ACTIVE_PATIENT)
            except ValueError:
                return None
        return act

    def _counts(self, ct, src, dst, act, rates, type_L, type_R, lib, rng):
        N, K = len(ct), 6
        prog_L = self.member.astype(float) @ self.A_L.T
        prog_L /= np.maximum(prog_L.sum(1, keepdims=True), 1e-12)
        prog_R = self.member.astype(float) @ self.A_R.T
        prog_R /= np.maximum(prog_R.sum(1, keepdims=True), 1e-12)
        rate_L, rate_R = type_L[ct].copy(), type_R[ct].copy()
        for d, rate in rates.items():
            a = act[d]
            sp = np.bincount(src[a], minlength=N) / K
            rp = np.bincount(dst[a], minlength=N) / K
            rate_L += rate * sp[:, None] * prog_L[d][None]
            rate_R += rate * rp[:, None] * prog_R[d][None]
        mu_L = rate_L / rate_L.sum(1, keepdims=True) * lib[:, None]
        mu_R = rate_R / rate_R.sum(1, keepdims=True) * lib[:, None]
        return rng.poisson(mu_L).astype(np.float32), rng.poisson(mu_R).astype(np.float32)

    def truth(self) -> dict:
        """Per component: (true cells, affected cells) as sets of (s, r, d)."""
        S, D = self.n_types, self.mask.shape[0]
        out = {c: (set(), set()) for c in COMPONENTS}
        if self.scenario == "comp":
            ts = set(self.comp_types)
            out["A"] = ({(s, r, -1) for s in range(S) for r in range(S) if {s, r} & ts}, set())
        elif self.scenario == "expr":
            s_e = self.type_pairs[EXPR_PROGRAM][0]
            ds = [d for d in range(D) if np.isin(self.lig[self.programs[d]],
                                                 self.raised_ligands).any()]
            out["X"] = ({(s_e, r, d) for r in range(S) for d in ds},
                        {(s_e, r, d) for r in range(S) for d in range(D) if d not in ds})
        elif self.scenario.startswith("contact_"):
            s_c, r_c = self.type_pairs[CONTACT_PROGRAM]
            true = (s_c, r_c, CONTACT_PROGRAM)
            aff = {(s, r, d) for d in range(D) for s in range(S) for r in range(S)
                   if s == s_c or r == r_c}
            out["C"] = ({true}, aff - {true})
            out["X"] = (set(), aff)
        return out


def null_edges(coords, ct, src, dst, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two independent null_local draws (receiver type and spatial block kept)."""
    from simulate_ccc import null_local_edges

    a, _, _ = null_local_edges(coords, ct, src, dst, seed)
    b, _, _ = null_local_edges(coords, ct, src, dst, seed + 100_000)
    return a, b


def evaluate(df: pd.DataFrame, truth: dict) -> dict:
    out = {}
    for c in COMPONENTS:
        f = df[df["component"] == c]
        keys = list(zip(f["s"], f["r"], f["d"]))
        true, aff = truth[c]
        is_true = np.array([k in true for k in keys], bool)
        is_aff = np.array([k in aff for k in keys], bool)
        call = f["call"].to_numpy(bool)
        false = int((call & ~is_true & ~is_aff).sum())
        out[c] = {"n_tests": int(len(f)), "n_calls": int(call.sum()), "n_false": false,
                  "fdp": false / max(int(call.sum()), 1), "n_true": len(true),
                  "n_true_tested": int(is_true.sum()), "n_true_called": int((call & is_true).sum()),
                  "power": (float((call & is_true).sum() / len(true)) if true else None)}
    calls = sum(out[c]["n_calls"] for c in COMPONENTS)
    false = sum(out[c]["n_false"] for c in COMPONENTS)
    out["family"] = {"n_calls": calls, "n_false": false, "fdp": false / max(calls, 1)}
    calls = sum(out[c]["n_calls"] for c in COMPONENTS)
    false = sum(out[c]["n_false"] for c in COMPONENTS)
    out["family"] = {"n_calls": calls, "n_false": false, "fdp": false / max(calls, 1)}
    cn = df[df["component"] == "C_nc"]
    out["C_nc"] = {"n_tests": int(len(cn)), "n_calls": int(cn["call"].sum())}
    return out


# ----------------------------------------------------------------------------- real data
def real_data(tag: str) -> SimpleNamespace:
    import anndata as ad

    import run_directions_real as rdr

    d = rdr.Data(tag)
    z = d.z
    prov = json.loads((RES / "edges" / tag / "provenance.json").read_text())
    a = ad.read_h5ad(prov["input_path"])
    if not np.array_equal(np.asarray(a.obs_names, dtype=str), z["obs_names"]):
        raise ValueError("cells.h5ad and edges.npz cell order differ")
    X = sparse.csr_matrix(a.X, dtype=np.float32)
    del a
    if not np.allclose(X.data[:10000], np.round(X.data[:10000])):
        raise ValueError(f"{tag}: cells.h5ad X is not raw counts")
    lib = np.asarray(X.sum(1)).ravel()
    del X
    ctrl, case = REAL[tag]
    cond, pat = z["condition"].astype(str), z["patient"].astype(str)
    if not set(np.unique(cond)) <= {ctrl, case}:
        raise ValueError(f"{tag}: conditions {np.unique(cond)} vs {ctrl, case}")
    key = np.char.add(np.char.add(pat, "|"), cond)
    unit_names, unit = np.unique(key, return_inverse=True)
    case_u = np.array([k.split("|")[1] == case for k in unit_names])
    programs = [np.asarray(d.seeds[n]["pairs"]) for n in d.topic_names]
    nl2, nl2_info = d.contrast_dst("real")
    return SimpleNamespace(L=d.L, R=d.R, lib=lib, src=d.src, dst=z["dst"],
                           nl_dst=z["null_local_dst"], nl2_dst=nl2, nl2_info=nl2_info, ct=d.ct,
                           n_types=len(z["celltype_names"]), unit=unit, n_units=len(unit_names),
                           case=case_u, unit_names=list(unit_names), lig=d.lig, rec=d.rec,
                           programs=programs, feats=d.gene_feats, seeds=d.seeds,
                           type_names=[str(x) for x in z["celltype_names"]],
                           program_names=list(d.topic_names), seeds_path=str(d.seeds_path),
                           edges_path=str(d.path), input_path=prov["input_path"])


# ----------------------------------------------------------------------------- driver
def constants() -> dict:
    keys = ("MIN_EDGES", "MIN_UNITS", "MIN_UNITS_DESCRIPTIVE", "EPS_FRAC", "LIB_SCALE", "FDR",
            "MAX_TRAIN_DOCS", "TRAIN_SEED", "N_CTRL", "N_CASE", "CELLS_PER_PATIENT",
            "MIN_ACTIVE_PATIENT", "PATIENT_SD", "PATIENT_LIB_SD", "LIB_MEAN", "BASE_PROG_RATE",
            "BASE_PROGRAMS", "CONTACT_PROGRAM", "EXPR_PROGRAM", "EXPR_FOLD", "COMP_DONOR",
            "COMP_TARGET", "COMP_FRAC", "DEPTH_FOLD", "N_SEEDS")
    return {k: globals()[k] for k in keys}


def run(name: str, data: SimpleNamespace, info: dict, estimators, out_root: Path, device: str,
        n_epochs: int, min_units: int, truth: dict | None = None):
    import seedtopic_ccc as st

    out = out_root / name
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    seeds_md5 = hashlib.md5(json.dumps(data.seeds, sort_keys=True).encode()).hexdigest()
    logger.info("Start %s git=%s cells=%d edges=%d units=%d (case %d) types=%d programs=%d "
                "seeds_md5=%s canonical=%s constants=%s", name, git_commit(), len(data.ct),
                len(data.src), data.n_units, int(data.case.sum()), data.n_types,
                len(data.programs), seeds_md5, st.CANONICAL, constants())
    frames, summ, units = [], {}, {}
    for est in estimators:
        t1 = time.time()
        df, comp, est_info = analyse(data, est, out, device, n_epochs, min_units)
        frames.append(df)
        s = {"runtime_s": round(time.time() - t1, 1), **est_info,
             **{f"n_tests_{c}": int((df.component == c).sum()) for c in COMPONENTS + ("C_nc",)},
             **{f"n_calls_{c}": int(df.loc[df.component == c, "call"].sum())
                for c in COMPONENTS + ("C_nc",)}}
        if truth is not None:
            s["evaluation"] = evaluate(df, truth)
        summ[est] = s
        units.update({f"{est}_{c}": comp[c].astype(np.float32) for c in ("X", "C", "C_nc")})
        units["A"], units["n_edges"] = comp["A"].astype(np.float32), comp["n"].astype(np.int32)
        logger.info("%s %s done in %.0fs: %s", name, est, time.time() - t1,
                    {k: v for k, v in s.items() if k.startswith(("n_calls", "evaluation"))})
    pd.concat(frames, ignore_index=True).to_csv(out / "tests.csv.gz", index=False,
                                                float_format="%.6g")
    np.savez_compressed(out / "units.npz", case=data.case, **units)
    (out / "summary.json").write_text(json.dumps({
        "name": name, "estimators": summ, "info": info, "constants": constants(),
        "canonical": st.CANONICAL, "min_units": min_units, "n_epochs": n_epochs,
        "seeds_md5": seeds_md5, "git_commit": git_commit(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "packages": {p: version(p) for p in ("numpy", "scipy", "torch", "pyro-ppl")},
        "runtime_s": round(time.time() - t0, 1)}, indent=1, default=lambda o: (
            o.tolist() if isinstance(o, np.ndarray) else int(o) if isinstance(o, np.integer)
            else float(o))))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--real", choices=list(REAL))
    g.add_argument("--sim", action="store_true")
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--estimators", nargs="+", default=list(ESTIMATORS), choices=ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import seedtopic_ccc as st
    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    if args.n_epochs is not None and args.n_epochs != st.CANONICAL["n_epochs"]:
        logger.warning("n_epochs %d differs from canonical %d (tests only)", args.n_epochs,
                       st.CANONICAL["n_epochs"])
    if args.sim:
        if args.scenario is None or args.seed is None:
            ap.error("--sim needs --scenario and --seed")
        sim = CondSim(args.scenario, args.seed)
        info = {"scenario": args.scenario, "seed": args.seed, "n_cells": int(len(sim.ct)),
                "crop_tries": sim.crop_tries, "type_names": sim.ct_names,
                "raised_ligands": sim.raised_ligands.tolist(),
                "type_pairs": sim.type_pairs, "comp_types": list(sim.comp_types)}
        run(f"sim_{args.scenario}_s{args.seed}", sim, info, args.estimators, args.out_root,
            args.device, n_epochs, MIN_UNITS, truth=sim.truth())
    else:
        data = real_data(args.real)
        mu = MIN_UNITS if args.real in CONFIRMATORY else MIN_UNITS_DESCRIPTIVE
        info = {"tag": args.real, "conditions": REAL[args.real],
                "role": "confirmatory" if args.real in CONFIRMATORY else "descriptive",
                "units": data.unit_names, "type_names": data.type_names,
                "program_names": data.program_names, "edges_path": data.edges_path,
                "seeds_path": data.seeds_path, "input_path": data.input_path,
                "null_local2": data.nl2_info}
        run(f"real_{args.real}", data, info, args.estimators, args.out_root, args.device,
            n_epochs, mu)


if __name__ == "__main__":
    main()
