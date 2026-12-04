"""EXPLORATORY (not pre-registered): checkerboard cross-fitting with ONE SeedTopic fit on all counts.
Seed 20, or a split_contact_study validation seed with --posthoc (diagnosis only).

Follows explore_tile_split.py: the checkerboard split of the cells (not count splitting) is what
keeps the test valid, so the scores can come from one fit on the full counts. Per scenario: one
canonical SeedTopic fit (early stopping by the size rule) and model_free on the full counts;
then explore_tile_split.cross_fit with the same scores for locating and testing, over a small
grid (K_GRID x FRAC_GRID), plus the oracle contrast (region = planted niche, all edges; the most a
located region could give). Scores are saved (--save_dir) and reused with --load.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import explore_tile_split as ets  # noqa: E402
import split_contact_study as scs  # noqa: E402

K_GRID = (50, 100)
FRAC_GRID = (0.1, 0.2, 0.3)
KEYS = {"real": "dst", "nl": "nl_dst", "nl2": "nl2_dst"}


def oracle(r, n, eps, ct, src, dst, unit, planted, n_types):
    """Delta = C(sender in planted niche) - C(rest) per patient, type pair, program."""
    S, D = n_types, r.shape[1]
    U = int(unit.max()) + 1
    pair = ct[src] * S + ct[dst]
    V = np.full((U, S * S, D), np.nan)
    key = unit[src] * S * S + pair
    g = planted[src]
    order = np.argsort(key, kind="stable")
    bounds = np.flatnonzero(np.diff(np.r_[-1, key[order], -1]))
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = order[a:b]
        gi = g[e]
        if gi.sum() < ets.MIN_SIDE or (~gi).sum() < ets.MIN_SIDE:
            continue
        u, p = int(unit[src[e[0]]]), int(pair[e[0]])
        for d in range(D):
            ci = np.log(r[e[gi], d].mean() + eps[d]) - np.log(n[e[gi], d].mean() + eps[d])
            co = np.log(r[e[~gi], d].mean() + eps[d]) - np.log(n[e[~gi], d].mean() + eps[d])
            V[u, p, d] = ci - co
    return V.reshape(U, -1)


def build(sim, est, out_dir, device, n_epochs):
    sets = {"real": sim.dst, "null_local": sim.nl_dst, "null_local2": sim.nl2_dst}
    L, R = sim.L.astype(np.float32), sim.R.astype(np.float32)
    if est == "model_free":
        lib = L.sum(1) + R.sum(1)
        Ln, Rn = cs.normalise(L, lib), cs.normalise(R, lib)
        sc = {k: cs.mf_edge_scores(Ln, Rn, sim.src, d, sim.lig, sim.rec, sim.programs)
              for k, d in sets.items()}
        return {"real": sc["real"], "nl": sc["null_local"], "nl2": sc["null_local2"]}, {}
    n_docs = int(((L.sum(1)[sim.src] + R.sum(1)[sim.dst]) > 0).sum())
    early_stop = min(n_docs, cs.MAX_TRAIN_DOCS) >= scs.EARLY_STOP_MIN_DOCS
    sc, info = cs.seedtopic_scores(L, R, sim.src, sets, sim.feats, sim.seeds, out_dir, device,
                                   n_epochs, early_stop=early_stop)
    print(f"  seedtopic fit: {info['n_train']} training documents, early_stop "
          f"{info['early_stop']}, {info['n_epochs_run']} of {n_epochs} epochs", flush=True)
    return {"real": sc["real"], "nl": sc["null_local"], "nl2": sc["null_local2"]}, info


def main():
    import comm_niche_study as cns
    import niche_study as ns
    import seedtopic_ccc as st

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--save_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--posthoc", action="store_true")
    args = ap.parse_args()
    if args.seed != 20 and not (args.posthoc and args.seed in scs.SEEDS):
        ap.error("seed 20, or a validation seed with --posthoc")
    tag = f"{args.scenario}_s{args.seed}"
    sim = ns.NicheSim(args.scenario, args.seed, pathology=cns.pathology())
    args.save_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    for est in ("seedtopic", "model_free"):
        f = args.save_dir / f"full_{tag}_{est}.npz"
        if not args.load:
            t0 = time.time()
            sc, info = build(sim, est, args.save_dir / f"full_model_{tag}_{est}", args.device,
                             st.CANONICAL["n_epochs"])
            np.savez(f, **{k: v.astype(np.float32) for k, v in sc.items()})
            (args.save_dir / f"full_{tag}_{est}.json").write_text(json.dumps(
                {"info": info, "git": cs.git_commit(), "canonical": st.CANONICAL}, default=str))
            print(f"{tag} {est}: full-count scores in {time.time() - t0:.0f}s", flush=True)
        z = np.load(f)
        scores[est] = {k: z[k].astype(np.float64) for k in KEYS}
    S, D = sim.n_types, sim.mask.shape[0]
    true, aff = sim.truth()["N"]["C"]
    base = scs.background_cells(sim.type_pairs)
    case = np.arange(sim.n_units) < scs.N_CASE
    planted = sim.group == 0
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    loc_cell = (int(s_c), int(r_c), cs.CONTACT_PROGRAM)
    col = ets.tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    print(f"=== {tag} full-count fit, checkerboard cross-fit", flush=True)
    plans = {"share": ("seedtopic", "seedtopic"), "model_free": ("model_free", "model_free"),
             "mf_st": ("model_free", "seedtopic")}
    for nm, (ls_, ts_) in plans.items():
        s2 = scores[ts_]
        eps = cs.EPS_FRAC * s2["real"].mean(0)
        frames = []
        for comp, (rk, nk) in {"C": ("real", "nl"), "C_nc": ("nl2", "nl")}.items():
            V = oracle(s2[rk], s2[nk], eps, sim.ct, sim.src, sim.dst, sim.unit, planted, S)
            frames.append(scs.test_table(V, case, S, D, nm, comp))
        if nm != "mf_st":
            ets.report(f"oracle:{nm}", pd.concat(frames, ignore_index=True), true, aff, base,
                       np.array([]), sim.ct_names)
        for k, frac in itertools.product(K_GRID, FRAC_GRID):
            s1 = scores[ls_]
            frames, loc = [], np.array([])
            for comp, (rk, nk) in {"C": ("real", "nl"), "C_nc": ("nl2", "nl")}.items():
                V, lr = ets.cross_fit(s1[rk], s1[nk], s2[rk], s2[nk], eps, sim.ct, sim.src,
                                      sim.dst, sim.nl_dst, sim.nl2_dst, sim.unit, sim.coords,
                                      col, S, k, frac, planted,
                                      loc_cell if comp == "C" else None)
                frames.append(scs.test_table(V, case, S, D, nm, comp))
                loc = lr if comp == "C" else loc
            ets.report(f"k{k} f{frac}:{nm}", pd.concat(frames, ignore_index=True), true, aff,
                       base, loc, sim.ct_names)


if __name__ == "__main__":
    main()
