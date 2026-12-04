"""EXPLORATORY (not pre-registered): SeedTopic edge-score variants for locate-then-test, from the
fits saved by explore_split_localise.py (no refitting). Seed 20, or a split_contact_study
validation seed with --posthoc (diagnosis of a closed criterion only).

Why: in split_contact_study stage 1 SeedTopic (theta shares) made false H calls in the comp trap
(seeds 30, 31) and false DvC calls in 3 of 16 trap runs; model_free made none. Theta is a share:
evidence for one program moves every other program's share, and the per-document Dirichlet
prior (alpha ~ 199) ties theta to the document's total seed-gene counts.

Variants (scores per edge and program; all at the study's fixed setting k 100, frac 0.1):
  share         theta (the study's score)
  intensity     theta * document total count (undoes the share normalisation)
  gated         theta * [a cognate pair of the program is detected on the edge: ligand count of
                the sender > 0 and receptor count of the receiver > 0]
  gated_int     intensity * gate
  model_free    reference
  loc_st_test_mf  locate with SeedTopic share (half 1), test with model_free (half 2)
  loc_mf_test_st  locate with model_free, test with SeedTopic share
For every false call: share of the region's edges inside the planted niche, half-2 mean scores
real vs null inside/outside the region, and mean receiver library size real vs null.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import split_contact_study as scs  # noqa: E402

KEYS = ("real", "nl", "nl2")


def gate(L, R, src, dst, lig, rec, programs) -> np.ndarray:
    g = np.zeros((len(src), len(programs)), bool)
    for d, P in enumerate(programs):
        for p in P:
            g[:, d] |= (L[src, lig[p]] > 0) & (R[dst, rec[p]] > 0)
    return g


def variants(sim, halves, st, mf):
    dsts = {"real": sim.dst, "nl": sim.nl_dst, "nl2": sim.nl2_dst}
    out = {v: [{}, {}] for v in ("share", "intensity", "gated", "gated_int", "model_free")}
    for i, (L, R) in enumerate(halves):
        lt, rt = L.sum(1), R.sum(1)
        for k, d in dsts.items():
            th = st[f"s{i + 1}_{k}"].astype(np.float64)
            tot = (lt[sim.src] + rt[d]).astype(np.float64)[:, None]
            g = gate(L, R, sim.src, d, sim.lig, sim.rec, sim.programs)
            out["share"][i][k] = th
            out["intensity"][i][k] = th * tot
            out["gated"][i][k] = th * g
            out["gated_int"][i][k] = th * tot * g
            out["model_free"][i][k] = mf[f"s{i + 1}_{k}"].astype(np.float64)
    out["loc_st_test_mf"] = [out["share"][0], out["model_free"][1]]
    out["loc_mf_test_st"] = [out["model_free"][0], out["share"][1]]
    return out


def describe_false(sim, halves, s1, s2, eps, cell, case):
    """Region of `cell` per disease patient: niche share, half-2 real/null means, receiver lib."""
    from scipy.spatial import cKDTree

    s, r, d = cell
    S = sim.n_types
    planted = sim.group == 0
    lib2 = halves[1][0].sum(1) + halves[1][1].sum(1)
    rows = []
    for u in np.flatnonzero(case):
        e = np.flatnonzero((sim.unit[sim.src] == u) & (sim.ct[sim.src] == s) & (sim.ct[sim.dst] == r))
        n = len(e)
        m = max(cs.MIN_EDGES, int(round(scs.FRAC * n)))
        if n - m < cs.MIN_EDGES:
            continue
        xy = sim.coords[sim.src[e]]
        _, nb = cKDTree(xy).query(xy, k=min(scs.K_NEIGH, n))
        stat = (s1["real"][e, d] - s1["nl"][e, d])[nb.reshape(n, -1)].mean(1)
        g = np.zeros(n, bool)
        g[np.argsort(-stat, kind="stable")[:m]] = True
        rows.append([planted[sim.src[e]][g].mean(), planted[sim.src[e]].mean(),
                     s2["real"][e[g], d].mean(), s2["nl"][e[g], d].mean(),
                     s2["real"][e[~g], d].mean(), s2["nl"][e[~g], d].mean(),
                     lib2[sim.dst[e[g]]].mean(), lib2[sim.nl_dst[e[g]]].mean(),
                     lib2[sim.dst[e[~g]]].mean(), lib2[sim.nl_dst[e[~g]]].mean()])
    a = np.array(rows).mean(0)
    names = sim.ct_names
    print(f"      {names[s]} -> {names[r]} program {d}: region niche share {a[0]:.2f} (overall "
          f"{a[1]:.2f}); half-2 real/null region {a[2]:.4g}/{a[3]:.4g}, rest {a[4]:.4g}/"
          f"{a[5]:.4g}; receiver lib real/null region {a[6]:.0f}/{a[7]:.0f}, rest "
          f"{a[8]:.0f}/{a[9]:.0f}")


def main():
    import comm_niche_study as cns
    import niche_study as ns

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--save_dir", type=Path, required=True)
    ap.add_argument("--posthoc", action="store_true")
    args = ap.parse_args()
    if args.seed != 20 and not (args.posthoc and args.seed in scs.SEEDS):
        ap.error("seed 20, or a validation seed with --posthoc")
    tag = f"{args.scenario}_s{args.seed}"
    st = np.load(args.save_dir / f"scores_{tag}_seedtopic.npz")
    mf = np.load(args.save_dir / f"scores_{tag}_model_free.npz")
    sim = ns.NicheSim(args.scenario, args.seed, pathology=cns.pathology())
    halves = scs.split_counts(sim.L, sim.R, args.seed)
    S, D = sim.n_types, sim.mask.shape[0]
    true, aff = sim.truth()["N"]["C"]
    base = scs.background_cells(sim.type_pairs)
    case = np.arange(sim.n_units) < scs.N_CASE
    planted = sim.group == 0
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    loc_cell = (int(s_c), int(r_c), cs.CONTACT_PROGRAM)
    names = sim.ct_names
    print(f"=== {tag} (k {scs.K_NEIGH}, frac {scs.FRAC})", flush=True)
    for v, (s1, s2) in variants(sim, halves, st, mf).items():
        eps = cs.EPS_FRAC * s2["real"].mean(0)
        frames, loc = [], None
        for comp, (rk, nk) in {"C": ("real", "nl"), "C_nc": ("nl2", "nl")}.items():
            V, lc = scs.locate_test(s1[rk], s1[nk], s2[rk], s2[nk], eps, sim.ct, sim.src,
                                    sim.dst, sim.unit, sim.coords, S, scs.K_NEIGH, scs.FRAC,
                                    planted, loc_cell if comp == "C" else None)
            frames.append(scs.test_table(V, case, S, D, v, comp))
            loc = lc if comp == "C" else loc
        import pandas as pd

        df = pd.concat(frames, ignore_index=True)
        ev = scs.evaluate(df, true, aff, base)
        for qn in scs.QUESTIONS:
            e = ev[qn]
            tt = "" if e["t_true"] is None else f" | true t {e['t_true']:.2f} q {e['q_true']:.3g}"
            lq = (f" | localisation AUROC {np.median(loc[:, 0]):.2f}"
                  if qn == "H" and len(loc) else "")
            print(f"  {v:15s} {qn:3s} | calls {e['n_calls']:2d} (background "
                  f"{e['n_background_calls']}) false {e['n_false']:2d} | C_nc calls "
                  f"{e['C_nc_calls']}{tt}{lq}", flush=True)
            g = df[(df.question == qn) & (df.component == "C") & df.call]
            for row in g.itertuples():
                k = (row.s, row.r, row.d)
                if k in true or k in aff or (qn == "H" and k in base):
                    continue
                print(f"    false: {names[row.s]} -> {names[row.r]} program {row.d} "
                      f"t {row.t:.2f}", flush=True)
                if qn == "H":
                    describe_false(sim, halves, s1, s2, eps, k, case)


if __name__ == "__main__":
    main()
