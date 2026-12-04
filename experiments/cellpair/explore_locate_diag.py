"""EXPLORATORY (not pre-registered): where does locate-then-test lose power under the checkerboard
design? Uses the full-count scores saved by explore_tile_full.py (no refitting). Seed 20, or a
split_contact_study validation seed with --posthoc (diagnosis only).

Per scenario, with the same cross-fitting as explore_tile_split.cross_fit, compare region rules:
  oracle_cf   region = sender in the planted niche, test-colour usable edges only (the most any
              located region can give under this design)
  knn k f     smoothed residual over the k nearest same-pair locate-colour edges, top frac
  rad c f     smoothed residual over same-pair locate-colour edges within c x median edge length
              of the sender, top frac
--grid locate: knn rules with the locate statistic (LOCATE: residual or real score alone) and the
locating score (seedtopic or model_free) varied; the test always uses seedtopic share.
For contact scenarios also the per-patient purity (share of region test edges that are planted) and
recall (share of planted test edges inside the region) of the true cell.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import explore_tile_split as ets  # noqa: E402
import split_contact_study as scs  # noqa: E402

RULES = [("oracle_cf", None, None)] + \
        [("knn", k, f) for k in (25, 50, 100) for f in (0.05, 0.1)] + \
        [("rad", c, f) for c in (3.0, 6.0) for f in (0.05, 0.1)]
# --locate: what is smoothed on the locate colour. "res" = real - null_local (the study's rule);
# "real" = real score alone (the look-alike shares the sender, so the residual cancels the sender's
# raised ligand). Validity rests on the checkerboard either way: the test colour is untouched.
LOCATE = ("res", "real")


def smooth(rule, par, coords_L, coords_T, raw, med):
    tree = cKDTree(coords_L)
    if rule == "knn":
        kk = min(par, len(coords_L))
        _, nbL = tree.query(coords_L, k=kk)
        _, nbT = tree.query(coords_T, k=kk)
        return (raw[nbL.reshape(len(coords_L), -1)].mean(1),
                raw[nbT.reshape(len(coords_T), -1)].mean(1))
    out = []
    for q in (coords_L, coords_T):
        W = cKDTree(q).sparse_distance_matrix(tree, par * med, output_type="coo_matrix")
        W = sparse.csr_matrix((np.ones(W.nnz), (W.row, W.col)), shape=(len(q), len(coords_L)))
        n = np.asarray(W.sum(1)).ravel()
        s = W @ raw
        glob = raw.mean(0)
        out.append(np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], glob[None]))
    return out


def cross_fit(rule, par, frac, r, n, eps, ct, src, nl, nl2, dst, unit, coords, col, planted,
              n_types, loc_cell=None, lr=None, ln=None, locate="res"):
    lr = r if lr is None else lr
    ln = n if ln is None else ln
    S, D = n_types, r.shape[1]
    U = int(unit.max()) + 1
    usable = (col[src] == col[dst]) & (col[dst] == col[nl]) & (col[nl] == col[nl2])
    side, pair, eu = col[src], ct[src] * S + ct[dst], unit[src]
    med = np.array([np.median(np.linalg.norm(coords[src[eu == u]] - coords[dst[eu == u]], axis=1))
                    for u in range(U)])
    order = np.lexsort((pair, eu))
    bounds = np.flatnonzero(np.diff(np.r_[-1, eu[order] * S * S + pair[order], -1]))
    acc, cnt = np.zeros((U, S * S, D)), np.zeros((U, S * S, D))
    pr = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = order[a:b]
        u, p = int(eu[e[0]]), int(pair[e[0]])
        e = e[usable[e]]
        for c in (0, 1):
            Le, Te = e[side[e] == c], e[side[e] != c]
            nL = len(Le)
            if rule == "oracle_cf":
                if nL < cs.MIN_EDGES or len(Te) < 2 * ets.MIN_SIDE:
                    continue
                G = np.repeat(planted[src[Te]][:, None], D, 1)
            else:
                mL = max(cs.MIN_EDGES, int(round(frac * nL)))
                if nL - mL < cs.MIN_EDGES or len(Te) < 2 * ets.MIN_SIDE:
                    continue
                raw = lr[Le] - ln[Le] if locate == "res" else lr[Le]
                smL, smT = smooth(rule, par, coords[src[Le]], coords[src[Te]], raw, med[u])
                cut = -np.sort(-smL, axis=0)[mL - 1]
                G = smT >= cut[None]
            for d in range(D):
                g = G[:, d]
                if g.sum() < ets.MIN_SIDE or (~g).sum() < ets.MIN_SIDE:
                    continue
                Ci = np.log(r[Te[g], d].mean() + eps[d]) - np.log(n[Te[g], d].mean() + eps[d])
                Co = np.log(r[Te[~g], d].mean() + eps[d]) - np.log(n[Te[~g], d].mean() + eps[d])
                acc[u, p, d] += Ci - Co
                cnt[u, p, d] += 1
            if loc_cell is not None and u < scs.N_CASE and p == loc_cell[0] * S + loc_cell[1]:
                pl, g = planted[src[Te]], G[:, loc_cell[2]]
                pr.append((u, c, len(Te), int(pl.sum()), int(g.sum()), int((g & pl).sum())))
    with np.errstate(invalid="ignore"):
        V = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return V.reshape(U, -1), pr


def main():
    import comm_niche_study as cns
    import niche_study as ns

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--save_dir", type=Path, required=True)
    ap.add_argument("--posthoc", action="store_true")
    ap.add_argument("--grid", choices=("rules", "locate"), default="rules")
    args = ap.parse_args()
    if args.seed != 20 and not (args.posthoc and args.seed in scs.SEEDS):
        ap.error("seed 20, or a validation seed with --posthoc")
    tag = f"{args.scenario}_s{args.seed}"
    sim = ns.NicheSim(args.scenario, args.seed, pathology=cns.pathology())
    scores = {}
    for est in ("seedtopic", "model_free"):
        z = np.load(args.save_dir / f"full_{tag}_{est}.npz")
        scores[est] = {k: z[k].astype(np.float64) for k in ("real", "nl", "nl2")}
    sc = scores["seedtopic"]
    S, D = sim.n_types, sim.mask.shape[0]
    true, aff = sim.truth()["N"]["C"]
    base = scs.background_cells(sim.type_pairs)
    case = np.arange(sim.n_units) < scs.N_CASE
    planted = sim.group == 0
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    loc_cell = (int(s_c), int(r_c), cs.CONTACT_PROGRAM)
    col = ets.tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    print(f"=== {tag} seedtopic share, full-count scores, checkerboard cross-fit", flush=True)
    if args.grid == "rules":
        grid = [(rule, par, frac, "res", "seedtopic") for rule, par, frac in RULES]
    else:
        grid = [("oracle_cf", None, None, "res", "seedtopic")] + \
               [("knn", k, f, lo, le) for le in ("seedtopic", "model_free") for lo in LOCATE
                for k in (25, 50, 100) for f in (0.05, 0.1)]
    for rule, par, frac, lo, le in grid:
        frames, pr = [], []
        q = scores[le]
        for comp, (rk, nk) in {"C": ("real", "nl"), "C_nc": ("nl2", "nl")}.items():
            V, p_ = cross_fit(rule, par, frac, sc[rk], sc[nk], eps, sim.ct, sim.src, sim.nl_dst,
                              sim.nl2_dst, sim.dst, sim.unit, sim.coords, col, planted, S,
                              loc_cell if comp == "C" else None, q[rk], q[nk], lo)
            frames.append(scs.test_table(V, case, S, D, "share", comp))
            pr = p_ if comp == "C" else pr
        name = rule if par is None else f"{rule} {par:g} f{frac:g}"
        if args.grid == "locate" and par is not None:
            name = f"{le[:2]}:{lo}:{name}"
        ets.report(name, pd.concat(frames, ignore_index=True), true, aff, base, np.array([]),
                   sim.ct_names)
        if args.scenario.startswith("contact_") and pr:
            t = pd.DataFrame(pr, columns=["unit", "colour", "n_test", "n_planted", "n_region",
                                          "n_hit"])
            pur = (t.n_hit / t.n_region.clip(lower=1)).median()
            rec = (t.n_hit / t.n_planted.clip(lower=1)).median()
            print(f"      true pair per patient-direction (median): test edges "
                  f"{t.n_test.median():.0f}, planted {t.n_planted.median():.0f}, region "
                  f"{t.n_region.median():.0f}, purity {pur:.2f}, recall {rec:.2f}", flush=True)


if __name__ == "__main__":
    main()
