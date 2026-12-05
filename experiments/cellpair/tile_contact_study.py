"""Pre-registered study: locate-then-test with a spatial checkerboard split of the CELLS. Where in
each slide is a cell-type pair communicating more (touching vs look-alike contrast), found on one
set of tiles and tested on the other. Simulation validation first (stage 1); real data only for an
estimator that passes.

WHY (follows split_contact_study.py, stopped for futility; its revision log)
  Count splitting makes the Poisson noise of the two halves independent, but not the cells: a
  region chosen on half 1 selects edges whose particular cells favour real over look-alike, and
  those traits are the same in half 2. Exploratory checks on seed 20 (seed 20 is never a
  validation seed; logs in results_explore_split/):
    explore_seedtopic_variants.py (job 5963858): theta x document total gave ~700 false H calls
      and ~700 C_nc calls in every scenario under count splitting; the false seedtopic call of
      split_contact comp seed 31 (monocyte -> epithelial program 5, t 8.8) was reproduced.
    explore_tile_split.py (job 5964653): a checkerboard split of the cells removed both.
    explore_tile_full.py (job 5965044): with the checkerboard, one fit on all counts suffices;
      the oracle region (planted niche) gives contact_16 t 9.93 (seedtopic) vs 5.15
      (model_free), but the located region (smoothed real - null_local) only t 2.3-3.9.
    explore_locate_diag.py (jobs 5969386, 5969456, 5969646): the oracle restricted to test-colour
      edges still gives t 9.63, so the loss is localisation. The look-alike edge shares the
      sender, so the residual cancels the sender's raised ligand; locating on the real score
      alone raised contact_16 region purity from 0.38-0.57 to 0.84-0.97 and the H t to 4.8-6.7,
      with no false H call in null, comp (seeds 20 and 31, post-hoc), contact_16 and contact_64
      at k 100 (see SETTING for the rule and the expr / depth / contact_4 checks).

DATA (stage 1)
  niche_study.NicheSim, unchanged, with comm_niche_study.pathology(): 26 disease patients + 9
  controls (pathology 0). Scenarios: null, expr, comp, depth (traps), contact_4/16/64
  (fibroblast -> plasmablast, program 3, inside the planted niche, scaled by pathology).
  Background programs 0-2 are planted in spatial patches in every patient.

SCORES (one process per run, seededntm environment, GPU), on ALL counts (no count splitting)
  seedtopic   split_contact_study.half_scores on the full counts: canonical SeedTopic, one fit on
              the real edge documents (<= MAX_TRAIN_DOCS), theta for real, null_local and
              null_local2 edges. Early stopping iff >= 50,000 training documents (size rule).
  model_free  condition_study.mf_edge_scores on counts normalised by library size.
  The same estimator locates and tests.

CHECKERBOARD
  Per patient, square tiles of side BLOCK_FACTOR x median real-edge length (the blocks inside
  which null_local look-alike receivers are drawn), origin at the patient's minimum coordinate;
  colour = (ix + iy) mod 2 of the cell. An edge is usable if its sender, real receiver and both
  look-alike receivers have the same colour; the edge's colour is that colour.

LOCATE (one colour) THEN TEST (the other colour), cross-fitted; fixed before any validation run
  For every patient u, ordered type pair (s, r) and colour c (locate colour c, test colour 1-c),
  usable s -> r edges only; nL locate edges, nT test edges:
    skipped if nL - max(MIN_EDGES, round(FRAC * nL)) < MIN_EDGES or nT < 2 * MIN_SIDE.
    Locate statistic per program d: the REAL score of each locate edge, averaged over its
    K_NEIGH nearest locate edges (by sender position, itself included; min(K_NEIGH, nL)).
    Cutoff = the m-th largest value, m = max(MIN_EDGES, round(FRAC * nL)).
    Carry: for each test edge, the mean real score of its K_NEIGH nearest LOCATE edges; region =
    test edges at or above the cutoff. Skipped for d if region or rest has < MIN_SIDE edges.
    Delta_c = C(region) - C(rest) on test edges, C(set) = log(mean real + eps_d) -
    log(mean null + eps_d), eps = EPS_FRAC * mean real score over all edges (per program).
  Delta[u, (s, r, d)] = mean of the available Delta_c (c = 0, 1).
  The locate statistic never uses the test colour's cells, so choosing the region cannot bias the
  test; it may use any locate-colour score (the real score alone is not a contrast by itself).
  Component C: real = real edges, null = null_local. Negative control C_nc: real = null_local2,
  null = null_local, same steps (the locate statistic is then the null_local2 score).

QUESTIONS, TRUTH, CRITERIA: as split_contact_study.py (its docstring), on FRESH SEEDS 40-44.
  H (primary): one-sample t over the 26 disease patients; DvC (secondary, descriptive): Welch t
  disease vs controls. BH per estimator, question and component; call at q < 0.05.
  V1: null, expr, comp, depth: at most 1 of 5 seeds with any false H call; contact_4/16/64: mean
      FDP <= 0.10. V2: contact_16: the true cell called (H) in >= 3 of 5 seeds.
  Background: for each background program d = 0, 1, 2 with planted pair (s_d, r_d), the cell
  itself and its spillover cells (s_d, x, d) and (x, r_d, d) for any type x (the "affected" rule
  that v3 applies to the contact program) are neither true nor false for H, false for DvC.
  (split_contact_study excused only (s_d, r_d, d); changed before any validation run after the
  plumbing smoke on seed 97, job 5969710, called neutrophil -> neutrophil program 1, spillover of
  the macrophage -> neutrophil program-1 patches.)
  Descriptive: DvC, C_nc calls, region purity / recall of the true cell in disease patients.
  Early stop for futility: seed-major launcher (run_tile_contact_sim.sh), --futility after every
  finished run; stop only when every estimator has a criterion that can no longer pass.
  Smoke runs (SMOKE_SEED 97, separate output root) check the plumbing only.

SETTING (K_NEIGH, FRAC), chosen on seed 20 only by a rule stated before the expr / depth /
contact_4 fits were seen: among seedtopic real-score settings k in {25, 50, 100} x frac in
{0.05, 0.1}, keep those with no false H call in any seed-20 scenario (null, expr, comp, depth,
contact_4, contact_16, contact_64) and none in comp seed 31 (post-hoc); take the highest
contact_16 H t. (Background cells were then counted as in split_contact_study, i.e. stricter.)
  Result: k 100 with frac 0.05 or 0.1 had no false H call in any of the 8 runs; every k 25 / 50
  setting had a false call in expr (and k 50 also in comp and contact_64). contact_16 H t: frac
  0.05 6.71 (q 3e-4), frac 0.1 5.92 -> K_NEIGH 100, FRAC 0.05. contact_4 was not called by any
  setting (nor by the oracle region: t 3.75, q 0.75).
  Plumbing smoke (seed 97, 120 epochs, job 5969710): 35 min and 63 GB per run; 84.6% of edges
  usable.

REVISION LOG
  2026-12-04 stage 1 complete, 35 of 35 runs (jobs 5971929-5971934, git 4bec90f); no change to
    the design. seedtopic: V1 and V2 pass (traps: false H calls in 1/5 null, 0/5 expr, 1/5 comp,
    0/5 depth seeds; contact mean FDP 0.000 / 0.090 / 0.040 for contact_4 / 16 / 64; contact_16
    true cell called in 5/5 seeds, H t 6.29-7.33) -> interpretable on real data. model_free: V1
    passes, V2 fails (contact_16 called in 0/5, H t 1.13-3.83) -> not interpretable.
    contact_4 not called by either (as expected from the seed-20 oracle). Summary in
    results_tile_contact/summary/STAGE1.md.

Outputs: results_tile_contact/sim_<scenario>_s<seed>/{tests.csv.gz, summary.json}

Usage:
  python experiments/cellpair/tile_contact_study.py --scenario contact_16 --seed 40
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import split_contact_study as scs  # noqa: E402

OUT = HERE / "results_tile_contact"
SEEDS = (40, 41, 42, 43, 44)
SMOKE_SEED = 97
EXPLORATORY_SEED = 20
ESTIMATORS = ("seedtopic", "model_free")
SCENARIOS = cs.SCENARIOS
N_CASE = scs.N_CASE
N_CTRL = scs.N_CTRL
BLOCK_FACTOR = 8.0
MIN_SIDE = 25
K_NEIGH = 100
FRAC = 0.05
FDR_CALL = scs.FDR_CALL
EARLY_STOP_MIN_DOCS = scs.EARLY_STOP_MIN_DOCS
QUESTIONS = scs.QUESTIONS
COMPONENTS = scs.COMPONENTS
logger = logging.getLogger("tile_contact_study")


def run_name(scenario: str, seed: int) -> str:
    return f"sim_{scenario}_s{seed}"


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "EXPLORATORY_SEED": EXPLORATORY_SEED,
            "ESTIMATORS": ESTIMATORS, "SCENARIOS": SCENARIOS, "N_CASE": N_CASE,
            "N_CTRL": N_CTRL, "BLOCK_FACTOR": BLOCK_FACTOR, "MIN_SIDE": MIN_SIDE,
            "K_NEIGH": K_NEIGH, "FRAC": FRAC, "FDR_CALL": FDR_CALL,
            "EARLY_STOP_MIN_DOCS": EARLY_STOP_MIN_DOCS, "MIN_EDGES": cs.MIN_EDGES,
            "MIN_UNITS": cs.MIN_UNITS, "EPS_FRAC": cs.EPS_FRAC,
            "MAX_TRAIN_DOCS": cs.MAX_TRAIN_DOCS, "CONTACT_PROGRAM": cs.CONTACT_PROGRAM,
            "BASE_PROGRAMS": cs.BASE_PROGRAMS}


# ----------------------------------------------------------------------------- checkerboard
def tile_colour(coords, src, dst, unit) -> np.ndarray:
    """Per cell: (ix + iy) mod 2 of its tile; tiles of side BLOCK_FACTOR x the patient's median
    real-edge length, origin at the patient's minimum coordinate."""
    col = np.zeros(len(coords), np.int64)
    for u in np.unique(unit):
        m = np.flatnonzero(unit == u)
        e = unit[src] == u
        side = BLOCK_FACTOR * float(np.median(np.linalg.norm(coords[src[e]] - coords[dst[e]],
                                                             axis=1)))
        g = np.floor((coords[m] - coords[m].min(0)) / side).astype(np.int64)
        col[m] = (g[:, 0] + g[:, 1]) % 2
    return col


def locate_test(r, n, eps, ct, src, dst, nl, nl2, unit, coords, col, n_types: int, k: int,
                frac: float, planted=None, loc_cell=None, n_case: int = N_CASE):
    """Delta [U, S*S*D] (NaN where skipped), cross-fitted over the two colours. r: real scores
    (locate statistic and contrast numerator), n: null scores. With planted (per cell) and
    loc_cell = (s, r, d): rows (unit, colour, n_test, n_planted, n_region, n_hit) of that cell
    in units < n_case."""
    S, D = n_types, r.shape[1]
    U = int(unit.max()) + 1
    usable = (col[src] == col[dst]) & (col[dst] == col[nl]) & (col[nl] == col[nl2])
    side, pair, eu = col[src], ct[src] * S + ct[dst], unit[src]
    order = np.lexsort((pair, eu))
    bounds = np.flatnonzero(np.diff(np.r_[-1, eu[order] * S * S + pair[order], -1]))
    acc, cnt = np.zeros((U, S * S, D)), np.zeros((U, S * S, D))
    loc = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = order[a:b]
        u, p = int(eu[e[0]]), int(pair[e[0]])
        e = e[usable[e]]
        for c in (0, 1):
            Le, Te = e[side[e] == c], e[side[e] != c]
            nL = len(Le)
            m = max(cs.MIN_EDGES, int(round(frac * nL)))
            if nL - m < cs.MIN_EDGES or len(Te) < 2 * MIN_SIDE:
                continue
            tree = cKDTree(coords[src[Le]])
            kk = min(k, nL)
            _, nbL = tree.query(coords[src[Le]], k=kk)
            _, nbT = tree.query(coords[src[Te]], k=kk)
            stat = r[Le]
            cut = -np.sort(-stat[nbL.reshape(nL, -1)].mean(1), axis=0)[m - 1]
            G = stat[nbT.reshape(len(Te), -1)].mean(1) >= cut[None]
            for d in range(D):
                g = G[:, d]
                if g.sum() < MIN_SIDE or (~g).sum() < MIN_SIDE:
                    continue
                Ci = np.log(r[Te[g], d].mean() + eps[d]) - np.log(n[Te[g], d].mean() + eps[d])
                Co = np.log(r[Te[~g], d].mean() + eps[d]) - np.log(n[Te[~g], d].mean() + eps[d])
                acc[u, p, d] += Ci - Co
                cnt[u, p, d] += 1
            if loc_cell is not None and u < n_case and p == loc_cell[0] * S + loc_cell[1]:
                pl, g = planted[src[Te]], G[:, loc_cell[2]]
                loc.append((u, c, len(Te), int(pl.sum()), int(g.sum()), int((g & pl).sum())))
    with np.errstate(invalid="ignore"):
        V = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return V.reshape(U, -1), np.array(loc, dtype=np.int64).reshape(-1, 6)


def background_cells(type_pairs, n_types: int) -> set:
    """Background-program cells and their spillover (same program, sharing sender or receiver)."""
    out = set()
    for d in cs.BASE_PROGRAMS:
        s, r = int(type_pairs[d][0]), int(type_pairs[d][1])
        out |= {(s, x, int(d)) for x in range(n_types)} | {(x, r, int(d)) for x in range(n_types)}
    return out


def localisation(loc: np.ndarray) -> dict:
    if not len(loc):
        return {"n_patient_directions": 0, "purity_median": None, "recall_median": None}
    n_pl, n_reg, n_hit = loc[:, 3], loc[:, 4], loc[:, 5]
    return {"n_patient_directions": int(len(loc)),
            "purity_median": float(np.median(n_hit / np.maximum(n_reg, 1))),
            "recall_median": float(np.median(n_hit / np.maximum(n_pl, 1))),
            "planted_share_median": float(np.median(n_pl / np.maximum(loc[:, 2], 1)))}


# ----------------------------------------------------------------------------- run
def run(scenario: str, seed: int, out_root: Path, device: str, n_epochs: int, estimators):
    import comm_niche_study as cns
    import niche_study as ns
    import seedtopic_ccc as st

    name = run_name(scenario, seed)
    out = out_root / name
    work = out_root / "work" / name
    for p in (out, work):
        if p.exists():
            shutil.rmtree(p)
    out.mkdir(parents=True)
    work.mkdir(parents=True)
    t0 = time.time()
    sim = ns.NicheSim(scenario, seed, pathology=cns.pathology())
    if len(sim.pathology) != N_CASE + N_CTRL or (sim.pathology[N_CASE:] != 0).any() \
            or (sim.pathology[:N_CASE] <= 0).any():
        raise ValueError("patients must be 26 disease then 9 controls")
    if not np.array_equal(sim.ct[sim.dst], sim.ct[sim.nl_dst]) or \
            not np.array_equal(sim.ct[sim.dst], sim.ct[sim.nl2_dst]):
        raise ValueError("null edges must keep the receiver type")
    S, D = sim.n_types, sim.mask.shape[0]
    seeds_md5 = hashlib.md5(json.dumps(sim.seeds, sort_keys=True).encode()).hexdigest()
    col = tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    usable = ((col[sim.src] == col[sim.dst]) & (col[sim.dst] == col[sim.nl_dst])
              & (col[sim.nl_dst] == col[sim.nl2_dst]))
    logger.info("Start %s git=%s cells=%d edges=%d usable=%.3f units=%d types=%d programs=%d "
                "seeds_md5=%s canonical=%s constants=%s sim_time=%.0fs", name, cns.git_commit(),
                len(sim.ct), len(sim.src), usable.mean(), sim.n_units, S, D, seeds_md5,
                st.CANONICAL, constants(), time.time() - t0)
    true, aff = sim.truth()["N"]["C"]
    base = background_cells(sim.type_pairs, S)
    if true & base:
        raise ValueError("a background cell is the true cell")
    case = np.arange(sim.n_units) < N_CASE
    planted = sim.group == 0
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    loc_cell = (int(s_c), int(r_c), cs.CONTACT_PROGRAM)
    L, R = sim.L.astype(np.int64), sim.R.astype(np.int64)
    frames, summ = [], {}
    for est in estimators:
        t1 = time.time()
        s, info = scs.half_scores(sim, L, R, est, work / est, device, n_epochs)
        sc = {k: v.astype(np.float64) for k, v in s.items()}
        shutil.rmtree(work / est, ignore_errors=True)
        eps = cs.EPS_FRAC * sc["real"].mean(0)
        if (eps <= 0).any():
            raise ValueError(f"{est}: program with zero mean real score: {eps.tolist()}")
        loc, est_frames = None, []
        for comp, (rk, nk) in {"C": ("real", "null_local"),
                               "C_nc": ("null_local2", "null_local")}.items():
            V, lc = locate_test(sc[rk], sc[nk], eps, sim.ct, sim.src, sim.dst, sim.nl_dst,
                                sim.nl2_dst, sim.unit, sim.coords, col, S, K_NEIGH, FRAC,
                                planted, loc_cell if comp == "C" else None)
            est_frames.append(scs.test_table(V, case, S, D, est, comp))
            if comp == "C":
                loc = lc
        df = pd.concat(est_frames, ignore_index=True)
        frames += est_frames
        ev = scs.evaluate(df, true, aff, base)
        summ[est] = {"evaluation": ev["H"], "evaluation_dvc": ev["DvC"],
                     "localisation": localisation(loc), "fits": [info] if info else [],
                     "eps": eps.tolist(), "runtime_s": round(time.time() - t1, 1)}
        logger.info("%s %s: H %s | DvC %s | localisation %s (%.0fs)", name, est, ev["H"],
                    ev["DvC"], summ[est]["localisation"], time.time() - t1)
    shutil.rmtree(work, ignore_errors=True)
    pd.concat(frames, ignore_index=True).to_csv(out / "tests.csv.gz", index=False,
                                                float_format="%.6g")
    (out / "summary.json").write_text(scs.jdump({
        "name": name, "estimators": summ,
        "info": {"scenario": scenario, "seed": seed, "n_cells": int(len(sim.ct)),
                 "n_edges": int(len(sim.src)), "usable_share": float(usable.mean()),
                 "n_types": S, "n_programs": D, "type_names": sim.ct_names,
                 "type_pairs": sim.type_pairs, "pathology": sim.pathology.tolist(),
                 "niche_frac": sim.niche_frac, "crop_tries": sim.crop_tries},
        "truth": {"true": sorted(true), "affected": sorted(aff), "background": sorted(base)},
        "constants": constants(), "niche_study": ns.constants(), "canonical": st.CANONICAL,
        "n_epochs": n_epochs, "seeds_md5": seeds_md5, "git_commit": cns.git_commit(),
        "packages": cns.pkg_versions(("numpy", "scipy", "torch", "pyro-ppl", "scikit-learn")),
        "runtime_s": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=SCENARIOS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--estimators", nargs="+", default=list(ESTIMATORS), choices=ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.seed not in SEEDS and args.seed != SMOKE_SEED:
        ap.error(f"seed {args.seed} is neither a validation seed {SEEDS} nor the smoke seed")
    if args.seed == SMOKE_SEED and args.out_root.resolve() == OUT.resolve():
        ap.error("smoke runs must use a separate --out_root")
    import seedtopic_ccc as st

    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    if n_epochs != st.CANONICAL["n_epochs"]:
        if args.seed != SMOKE_SEED:
            ap.error("validation runs use the canonical n_epochs")
        logger.warning("n_epochs %d differs from canonical (smoke only)", n_epochs)
    if args.seed in SEEDS and tuple(args.estimators) != ESTIMATORS:
        ap.error("validation runs use both estimators")
    run(args.scenario, args.seed, args.out_root, args.device, n_epochs, args.estimators)


if __name__ == "__main__":
    main()
