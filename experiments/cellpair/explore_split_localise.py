"""EXPLORATORY feasibility check (not a pre-registered study; its seed is excluded from any
future validation): locate-then-test within slides, with count splitting.

  Counts of every cell are thinned into two independent halves (Poisson in the simulation:
  L1 ~ Binomial(L, 1/2), L2 = L - L1). Half 1 chooses, per patient and cell (s, r, d), a region:
  the top `frac` of the patient's s -> r edges by smoothed train residual (real minus
  null_local model_free score, mean over the `k` nearest s -> r edges by sender position).
  Half 2 tests it with the v3 contrast: Delta_u = C(region) - C(rest), one-sample t over the
  26 patients, BH, call at q < 0.05; C_nc control likewise.
  Family: all tested cells, or the `top` cells ranked by the half-1 t of the same contrast
  (computed entirely on half 1).
  Reports per configuration: the true cell's t and call, false calls, localisation quality.

  micromamba run -n seededntm python experiments/cellpair/explore_split_localise.py \
      --seed 20 --scenarios contact_16 null contact_64
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import niche_study as ns  # noqa: E402

GRID_K = (25, 50, 100)
GRID_FRAC = (0.1, 0.2)
GRID_TOP = (None, 50, 10)
FDR_CALL = 0.05


def half_scores(sim, L, R):
    lib = L.sum(1) + R.sum(1)
    Ln, Rn = cs.normalise(L, lib), cs.normalise(R, lib)
    return {k: cs.mf_edge_scores(Ln, Rn, sim.src, d, sim.lig, sim.rec, sim.programs)
            for k, d in (("real", sim.dst), ("nl", sim.nl_dst), ("nl2", sim.nl2_dst))}


def contrasts(sim, s1, s2, k, frac):
    S, D, U = sim.n_types, len(sim.programs), sim.n_units
    eps1, eps2 = cs.EPS_FRAC * s1["real"].mean(0), cs.EPS_FRAC * s2["real"].mean(0)
    ct, src, dst = sim.ct, sim.src, sim.dst
    pair = ct[src] * S + ct[dst]
    eu = sim.unit[src]
    order = np.lexsort((pair, eu))
    bounds = np.flatnonzero(np.diff(np.r_[-1, eu[order] * S * S + pair[order], -1]))
    out = {n: np.full((U, S * S, D), np.nan) for n in ("C2", "Cnc2", "C1")}
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    loc = []

    def C(sc, eps, e, sel, d, a="real", b="nl"):
        return np.log(sc[a][e[sel], d].mean() + eps[d]) - np.log(sc[b][e[sel], d].mean() + eps[d])

    for a, b in zip(bounds[:-1], bounds[1:]):
        e = order[a:b]
        n = len(e)
        if n < 2 * cs.MIN_EDGES:
            continue
        u, p = int(eu[e[0]]), int(pair[e[0]])
        xy = sim.coords[src[e]]
        _, nb = cKDTree(xy).query(xy, k=min(k, n))
        stat = (s1["real"][e] - s1["nl"][e])[nb].mean(1)
        m = max(cs.MIN_EDGES, int(round(frac * n)))
        if n - m < cs.MIN_EDGES:
            continue
        top = np.argsort(-stat, axis=0, kind="stable")[:m]
        for d in range(D):
            g = np.zeros(n, bool)
            g[top[:, d]] = True
            out["C2"][u, p, d] = C(s2, eps2, e, g, d) - C(s2, eps2, e, ~g, d)
            out["Cnc2"][u, p, d] = (C(s2, eps2, e, g, d, "nl2") - C(s2, eps2, e, ~g, d, "nl2"))
            out["C1"][u, p, d] = C(s1, eps1, e, g, d) - C(s1, eps1, e, ~g, d)
            if p == s_c * S + r_c and d == cs.CONTACT_PROGRAM:
                pl = sim.group[src[e]] == 0
                if pl.any() and (~pl).any():
                    loc.append((roc_auc_score(pl, stat[:, d]), pl[g].mean(), pl.mean()))
    return out, np.array(loc)


def report(sim, scenario, out, loc, k, frac, top):
    S, D, U = sim.n_types, len(sim.programs), sim.n_units
    r2 = ns.one_sample(out["C2"].reshape(U, -1), cs.MIN_UNITS)
    rn = ns.one_sample(out["Cnc2"].reshape(U, -1), cs.MIN_UNITS)
    fam = r2["tested"].copy()
    if top is not None:
        r1 = ns.one_sample(out["C1"].reshape(U, -1), cs.MIN_UNITS)
        t1 = np.where(r1["tested"] & fam, r1["t"], -np.inf)
        keep = np.zeros_like(fam)
        keep[np.argsort(-t1, kind="stable")[:top]] = True
        fam &= keep & np.isfinite(t1)
    q = cs.bh(np.where(fam, r2["p"], np.nan))
    qn = cs.bh(np.where(fam, rn["p"], np.nan))
    call = q < FDR_CALL
    idx = np.arange(S * S * D)
    s_, r_, d_ = idx // (S * D), (idx // D) % S, idx % D
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    true = (s_ == s_c) & (r_ == r_c) & (d_ == cs.CONTACT_PROGRAM)
    has = scenario.startswith("contact_")
    aff = ((s_ == s_c) | (r_ == r_c)) & ~true
    false = call & ~((true | aff) & has)
    ti = int(np.flatnonzero(true)[0])
    lq = (f"AUROC {np.median(loc[:, 0]):.2f}, region purity {loc[:, 1].mean():.2f} vs "
          f"{loc[:, 2].mean():.2f}" if len(loc) else "")
    print(f"  k {k:3d} frac {frac:.1f} family {('all' if top is None else f'top {top}'):7s} | "
          f"tests {int(fam.sum()):4d} calls {int(call.sum()):2d} false {int(false.sum()):2d} "
          f"C_nc {int((qn < FDR_CALL).sum())} | true: in family {bool(fam[ti])}, t {r2['t'][ti]:.2f}, "
          f"q {q[ti]:.3g} | {lq}")
    base = {d: tuple(sim.type_pairs[d]) for d in cs.BASE_PROGRAMS}
    for j in np.flatnonzero(false):
        tag = ("base program pair" if base.get(int(d_[j])) == (int(s_[j]), int(r_[j]))
               else "base program, other pair" if int(d_[j]) in base else "other")
        print(f"      false call s {sim.ct_names[s_[j]]} -> r {sim.ct_names[r_[j]]} program "
              f"{d_[j]} t {r2['t'][j]:.2f} effect {r2['effect'][j]:.3f} [{tag}]")


def run(scenario: str, seed: int):
    t0 = time.time()
    sim = ns.NicheSim(scenario, seed)
    rng = np.random.default_rng([seed, 77])
    L, R = sim.L.astype(np.int64), sim.R.astype(np.int64)
    L1, R1 = rng.binomial(L, 0.5), rng.binomial(R, 0.5)
    s1, s2 = half_scores(sim, L1, R1), half_scores(sim, L - L1, R - R1)
    print(f"\n=== {scenario} seed {seed} (sim + scores {time.time() - t0:.0f}s)", flush=True)
    for k, frac in itertools.product(GRID_K, GRID_FRAC):
        out, loc = contrasts(sim, s1, s2, k, frac)
        for top in GRID_TOP:
            report(sim, scenario, out, loc, k, frac, top)
        sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--scenarios", nargs="+", required=True)
    args = ap.parse_args()
    for sc in args.scenarios:
        run(sc, args.seed)


if __name__ == "__main__":
    main()
