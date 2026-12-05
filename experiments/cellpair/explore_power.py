"""EXPLORATORY (not pre-registered): two ways to raise the power of tile_contact_study, on the
seed-20 full-count SeedTopic scores of explore_tile_full.py (no refitting). Seed 20, or comp seed
31 with --posthoc (diagnosis only).

  decoys   denominator of the contrast = mean of the two look-alike draws (null_local and
           null_local2) instead of null_local alone; decoy noise enters Delta once per draw, so
           averaging draws shrinks it. (C_nc is not available in this arm: it uses null_local2.)
  family   BH only over the top-M cells (s, r, d) ranked by the mean real SeedTopic share of the
           cell over all edges and patients (a filter that does not look at the contrast).

Everything else as tile_contact_study (real-score locator, K_NEIGH 100, FRAC 0.05, H over the 26
disease patients). Also the oracle region (planted niche, test-colour edges) for contact runs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import explore_locate_diag as eld  # noqa: E402
import split_contact_study as scs  # noqa: E402
import tile_contact_study as tcs  # noqa: E402

M_GRID = (50, 100, 200, 400)


def h_table(V, case, S, D):
    import niche_study as ns

    r = ns.one_sample(V[case], cs.MIN_UNITS)
    idx = np.arange(S * S * D)
    return pd.DataFrame({"s": idx // (S * D), "r": (idx // D) % S, "d": idx % D, "t": r["t"],
                         "p": r["p"], "n": r["n"]})[r["tested"]].reset_index(drop=True)


def verdict(tab, keep, true, aff, base):
    g = tab[keep].copy()
    g["q"] = cs.bh(g.p.to_numpy())
    call = g.q < tcs.FDR_CALL
    keys = list(zip(g.s, g.r, g.d))
    ok = np.array([k in true or k in aff or k in base for k in keys])
    tr = np.array([k in true for k in keys])
    t_true = f"true cell t {g.t[tr].iloc[0]:.2f} q {g.q[tr].iloc[0]:.3g}" if tr.any() else \
        ("true cell not in family" if true else "")
    return (f"tests {len(g):4d} calls {int(call.sum()):2d} false {int((call & ~ok).sum())} | "
            f"{t_true}")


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
    sim = ns.NicheSim(args.scenario, args.seed, pathology=cns.pathology())
    z = np.load(args.save_dir / f"full_{tag}_seedtopic.npz")
    sc = {k: z[k].astype(np.float64) for k in ("real", "nl", "nl2")}
    S, D = sim.n_types, sim.mask.shape[0]
    true, aff = sim.truth()["N"]["C"]
    base = tcs.background_cells(sim.type_pairs, S)
    case = np.arange(sim.n_units) < tcs.N_CASE
    planted = sim.group == 0
    col = tcs.tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    pair = sim.ct[sim.src] * S + sim.ct[sim.dst]
    level = np.zeros((S * S, D))
    np.add.at(level, pair, sc["real"])
    level /= np.maximum(np.bincount(pair, minlength=S * S), 1)[:, None]
    level = level.ravel()
    denoms = {"1 decoy": sc["nl"], "2 decoys": 0.5 * (sc["nl"] + sc["nl2"])}
    print(f"=== {tag}", flush=True)
    for name, n in denoms.items():
        V, _ = tcs.locate_test(sc["real"], n, eps, sim.ct, sim.src, sim.dst, sim.nl_dst,
                               sim.nl2_dst, sim.unit, sim.coords, col, S, tcs.K_NEIGH, tcs.FRAC)
        tab = h_table(V, case, S, D)
        cell = tab.s * S * D + tab.r * D + tab.d
        rank = pd.Series(level[cell.to_numpy()]).rank(ascending=False, method="first").to_numpy()
        if true:
            k = next(iter(true))
            j = np.flatnonzero((tab.s == k[0]) & (tab.r == k[1]) & (tab.d == k[2]))
            if len(j):
                print(f"  {name}: true cell level rank {int(rank[j[0]])} of {len(tab)}")
        print(f"  {name:9s} all       | {verdict(tab, np.ones(len(tab), bool), true, aff, base)}")
        for M in M_GRID:
            print(f"  {name:9s} top {M:<5d} | {verdict(tab, rank <= M, true, aff, base)}")
        if args.scenario.startswith("contact_"):
            Vo, _ = eld.cross_fit("oracle_cf", None, None, sc["real"], n, eps, sim.ct, sim.src,
                                  sim.nl_dst, sim.nl2_dst, sim.dst, sim.unit, sim.coords, col,
                                  planted, S)
            to = h_table(Vo, case, S, D)
            print(f"  {name:9s} oracle    | {verdict(to, np.ones(len(to), bool), true, aff, base)}")


if __name__ == "__main__":
    main()
