"""EXPLORATORY (not pre-registered): locate-then-test with a spatial checkerboard split of the CELLS,
from the fits saved by explore_split_localise.py (no refitting). Seed 20, or a split_contact_study
validation seed with --posthoc (diagnosis only).

Why: count splitting makes the Poisson noise of the two halves independent, but not the cells.
A region chosen on half 1 selects edges whose particular receivers (library size, own expression)
favour real over look-alike; those traits are the same in half 2, so the test is biased. Seen in
explore_seedtopic_variants: theta * document total gave ~700 false H calls and ~700 C_nc calls
in every scenario (receiver library real 11 vs look-alike 10 inside the chosen regions).

Checkerboard: per patient, square tiles of side BLOCK_FACTOR (8) x median real-edge length with
the grid origin at the patient's minimum coordinate, i.e. the blocks inside which null_local
look-alike receivers are drawn. Tile colour = (ix + iy) mod 2. An edge is usable if its sender,
real receiver and both look-alike receivers have the same colour. Per patient, type pair and
program: locate on one colour (smoothed residual over the K_NEIGH nearest same-colour edges, top
FRAC), carry the region to the other colour (smoothed residual at each test edge from its K_NEIGH
nearest locate-colour edges, region if >= the locate cutoff), compute Delta there; swap colours;
Delta = mean of the available directions (cross-fitting). A direction needs >= MIN_SIDE test edges
inside and outside the region.

Modes:
  count     the study's design (count split only), reference
  tile2     checkerboard + count split (locate on half 1, test on half 2)
  tile1     checkerboard only: half-2 scores for both locating and testing (what a single fit on
            all counts would allow; validity then rests on the checkerboard alone)
Scores: seedtopic share, seedtopic intensity (theta * document total), model_free, and locate
with model_free / test with seedtopic share (mf_st).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import split_contact_study as scs  # noqa: E402

BLOCK_FACTOR = 8.0
MIN_SIDE = 25


def tile_colour(coords, src, dst, unit) -> np.ndarray:
    col = np.zeros(len(coords), np.int64)
    for u in np.unique(unit):
        m = np.flatnonzero(unit == u)
        e = unit[src] == u
        side = BLOCK_FACTOR * float(np.median(np.linalg.norm(coords[src[e]] - coords[dst[e]], axis=1)))
        g = np.floor((coords[m] - coords[m].min(0)) / side).astype(np.int64)
        col[m] = (g[:, 0] + g[:, 1]) % 2
    return col


def cross_fit(r1, n1, r2, n2, eps, ct, src, dst, nl, nl2, unit, coords, col, n_types, k, frac,
              planted=None, loc_cell=None, n_case=scs.N_CASE):
    S, D = n_types, r1.shape[1]
    U = int(unit.max()) + 1
    usable = (col[src] == col[dst]) & (col[dst] == col[nl]) & (col[nl] == col[nl2])
    side = col[src]
    pair = ct[src] * S + ct[dst]
    eu = unit[src]
    order = np.lexsort((pair, eu))
    bounds = np.flatnonzero(np.diff(np.r_[-1, eu[order] * S * S + pair[order], -1]))
    acc = np.zeros((U, S * S, D))
    cnt = np.zeros((U, S * S, D))
    loc = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = order[a:b]
        u, p = int(eu[e[0]]), int(pair[e[0]])
        e = e[usable[e]]
        for c in (0, 1):
            Le, Te = e[side[e] == c], e[side[e] != c]
            nL = len(Le)
            mL = max(cs.MIN_EDGES, int(round(frac * nL)))
            if nL - mL < cs.MIN_EDGES or len(Te) < 2 * MIN_SIDE:
                continue
            tree = cKDTree(coords[src[Le]])
            raw = r1[Le] - n1[Le]
            kk = min(k, nL)
            _, nbL = tree.query(coords[src[Le]], k=kk)
            smL = raw[nbL.reshape(nL, -1)].mean(1)
            cut = -np.sort(-smL, axis=0)[mL - 1]
            _, nbT = tree.query(coords[src[Te]], k=kk)
            smT = raw[nbT.reshape(len(Te), -1)].mean(1)
            for d in range(D):
                g = smT[:, d] >= cut[d]
                if g.sum() < MIN_SIDE or (~g).sum() < MIN_SIDE:
                    continue
                Ci = np.log(r2[Te[g], d].mean() + eps[d]) - np.log(n2[Te[g], d].mean() + eps[d])
                Co = np.log(r2[Te[~g], d].mean() + eps[d]) - np.log(n2[Te[~g], d].mean() + eps[d])
                acc[u, p, d] += Ci - Co
                cnt[u, p, d] += 1
            if loc_cell is not None and u < n_case and p == loc_cell[0] * S + loc_cell[1]:
                pl = planted[src[Te]]
                if pl.any() and (~pl).any():
                    loc.append(roc_auc_score(pl, smT[:, loc_cell[2]]))
    with np.errstate(invalid="ignore"):
        V = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return V.reshape(U, -1), np.array(loc)


def report(name, df, true, aff, base, loc, names):
    ev = scs.evaluate(df, true, aff, base)
    for qn in scs.QUESTIONS:
        e = ev[qn]
        tt = "" if e["t_true"] is None else f" | true t {e['t_true']:.2f} q {e['q_true']:.3g}"
        lq = f" | localisation AUROC {np.median(loc):.2f}" if qn == "H" and len(loc) else ""
        print(f"  {name:22s} {qn:3s} | tests {e['n_tests']:4d} calls {e['n_calls']:3d} (background "
              f"{e['n_background_calls']}) false {e['n_false']:3d} | C_nc calls "
              f"{e['C_nc_calls']}{tt}{lq}", flush=True)
        g = df[(df.question == qn) & (df.component == "C") & df.call]
        shown = 0
        for row in g.itertuples():
            kk = (row.s, row.r, row.d)
            if kk in true or kk in aff or (qn == "H" and kk in base):
                continue
            if shown < 5:
                print(f"      false: {names[row.s]} -> {names[row.r]} program {row.d} t {row.t:.2f}")
            shown += 1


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
    dsts = {"real": sim.dst, "nl": sim.nl_dst, "nl2": sim.nl2_dst}
    sc = {"share": [{}, {}], "intensity": [{}, {}], "model_free": [{}, {}]}
    for i, (L, R) in enumerate(halves):
        lt, rt = L.sum(1), R.sum(1)
        for kk, d in dsts.items():
            th = st[f"s{i + 1}_{kk}"].astype(np.float64)
            sc["share"][i][kk] = th
            sc["intensity"][i][kk] = th * (lt[sim.src] + rt[d]).astype(np.float64)[:, None]
            sc["model_free"][i][kk] = mf[f"s{i + 1}_{kk}"].astype(np.float64)
    col = tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    usable = ((col[sim.src] == col[sim.dst]) & (col[sim.dst] == col[sim.nl_dst])
              & (col[sim.nl_dst] == col[sim.nl2_dst]))
    print(f"=== {tag} (k {scs.K_NEIGH}, frac {scs.FRAC}; usable edges {usable.mean():.3f})",
          flush=True)
    plans = {"share": ("share", "share"), "intensity": ("intensity", "intensity"),
             "model_free": ("model_free", "model_free"), "mf_st": ("model_free", "share")}
    for mode in ("count", "tile2", "tile1"):
        for nm, (loc_s, test_s) in plans.items():
            if mode == "count" and nm == "intensity":
                continue
            s1 = sc[loc_s][0] if mode != "tile1" else sc[loc_s][1]
            s2 = sc[test_s][1]
            eps = cs.EPS_FRAC * s2["real"].mean(0)
            frames, loc = [], np.array([])
            for comp, (rk, nk) in {"C": ("real", "nl"), "C_nc": ("nl2", "nl")}.items():
                lc = loc_cell if comp == "C" else None
                if mode == "count":
                    V, lr = scs.locate_test(s1[rk], s1[nk], s2[rk], s2[nk], eps, sim.ct, sim.src,
                                            sim.dst, sim.unit, sim.coords, S, scs.K_NEIGH,
                                            scs.FRAC, planted, lc)
                    lr = lr[:, 0] if len(lr) else lr
                else:
                    V, lr = cross_fit(s1[rk], s1[nk], s2[rk], s2[nk], eps, sim.ct, sim.src,
                                      sim.dst, sim.nl_dst, sim.nl2_dst, sim.unit, sim.coords, col,
                                      S, scs.K_NEIGH, scs.FRAC, planted, lc)
                frames.append(scs.test_table(V, case, S, D, nm, comp))
                loc = lr if comp == "C" else loc
            report(f"{mode}:{nm}", pd.concat(frames, ignore_index=True), true, aff, base, loc,
                   sim.ct_names)


if __name__ == "__main__":
    main()
