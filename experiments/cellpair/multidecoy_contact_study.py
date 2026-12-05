"""Pre-registered study: tile_contact_study.py with the look-alike denominator averaged over TWO
null_local draws, and a negative control built from two further draws. Simulation validation on
FRESH SEEDS 45-49 (stage 1); real data only for an estimator that passes.

WHY (follows tile_contact_study.py, whose stage 1 passed for seedtopic on seeds 40-44)
  The weakest contact signal (contact_4) was never called: the decoy noise of a single
  null_local draw enters every Delta. Exploratory checks on seed 20 only (never a validation seed;
  logs in results_explore_split/):
    explore_power.py (job 5975989), existing fit with two draws: located contact_4 H t 3.78 ->
      5.72 (q 0.0026) with the mean of the two draws; contact_16 6.71 -> 6.59, contact_64
      9.31 -> 9.18; no false H call in null, expr, comp (also seed 31, post-hoc), depth or the
      contact runs. A filter of the hypothesis family by mean real share dropped the true cell
      (ranked 334-1109 of ~1320) and was abandoned.
    explore_multidecoy.py (job 5979516), one fit with four draws, 1 / 2 / 4-draw denominators:
      located H t of the true cell, contact_4 3.06 / 4.87 / 5.59 (called with 2 and 4),
      contact_16 6.47 / 6.89 / 7.63, contact_64 9.67 / 9.72 / 8.95. False calls: 1 decoy none;
      2 decoys one DvC call in null and one in contact_4; 4 decoys one H call in comp.
      C_nc (2 vs 2 draws): no H call in any scenario, one DvC call in contact_64 (also with 1 vs 1).
  Two draws are chosen (not four) because a negative control of the same construction needs as
  many further draws, and four draws per edge set already fit in one process (~100 GB).

DATA, CHECKERBOARD, LOCATE THEN TEST, QUESTIONS, TRUTH: as tile_contact_study.py (its docstring),
with these changes only:
  Draws     N_DRAWS = 4 null_local draws per patient: draws 0 and 1 are NicheSim's nl_dst and
            nl2_dst (checked); draw j >= 2 uses seed * 1000 + u + j * DRAW_OFFSET (the offset that
            condition_study.null_edges uses for draw 1). Every draw keeps the receiver type.
  Usable    an edge is usable if its sender, real receiver and all N_DRAWS decoy receivers have
            the same colour (the draws stay inside the receiver's block, so this equals the
            two-draw rule on seed 20: 84.6% of edges).
  Scores    seedtopic: ONE canonical fit on the real edge documents (size rule for early
            stopping), theta for the real edges and every draw (cs.seedtopic_scores);
            model_free: cs.mf_edge_scores for every edge set.
  PRIMARY   C    = real vs mean of draws 0, 1
  arm       C_nc = mean of draws 2, 3 vs mean of draws 0, 1 (locate statistic: its numerator)
  Descriptive arm (same fit, same usable edges): one draw, C = real vs draw 0, C_nc = draw 1 vs
            draw 0, i.e. tile_contact_study's contrasts.
CRITERIA, on the primary arm, H, per estimator (V1, V2 as tile_contact_study):
  V1  null, expr, comp, depth: at most 1 of 5 seeds with any false H call; contact_4/16/64: mean
      FDP <= 0.10.
  V2  contact_16: the true cell called in >= 3 of 5 seeds.
  V3  contact_4: the true cell called in >= 3 of 5 seeds (the gain this study is for).
  V4  every scenario: at most 1 of 5 seeds with any C_nc H call.
  Interpretable on real data: V1, V2 and V4. Power gain shown: V3 as well.
  Descriptive: DvC, the one-draw arm, region purity / recall.
  Early stop for futility: seed-major launcher (run_multidecoy_contact_sim.sh), --futility after
  every finished run; stop only when every estimator has a criterion (V1-V4) that can no longer
  pass. Smoke runs (SMOKE_SEED 96, separate output root) check the plumbing only.

REVISION LOG
  2026-12-05 stage 1 STOPPED FOR FUTILITY at 27 of 35 runs (jobs 5980627-5980631, git 74951aa;
    finished runs in _backups/multidecoy_contact_stage1_partial_27runs/). V3 closed for both
    estimators: contact_4 true cell not called in seeds 45, 46, 49 (seedtopic two-draw H t 0.52,
    1.60, 1.34; one-draw 0.11, 1.22, 1.39), so at most 2 of 5 seeds can be called (needed 3).
    model_free also closed V2 (contact_16 called in 0 of 3: t 2.51-3.03). For seedtopic, V1, V2
    and V4 were all still open at the stop (traps with a false H call: null 0/5, expr 1/5, comp
    1/5, depth 1/5; contact FDP 0 so far; contact_16 called 3/3, t 4.97-7.41; no C_nc H call in
    any run), but the pre-registered futility rule counts V3, so the remaining runs were not
    finished and no real-data stage follows. The seed-20 contact_4 signal (t 3.06 with one draw)
    was a favourable seed: tile_contact_study seeds 40-44 gave one-draw t 1.75-3.63.

Outputs: results_multidecoy_contact/sim_<scenario>_s<seed>/{tests.csv.gz, summary.json}

Usage:
  python experiments/cellpair/multidecoy_contact_study.py --scenario contact_4 --seed 45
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import split_contact_study as scs  # noqa: E402
import tile_contact_study as tcs  # noqa: E402

OUT = HERE / "results_multidecoy_contact"
SEEDS = (45, 46, 47, 48, 49)
SMOKE_SEED = 96
EXPLORATORY_SEED = 20
ESTIMATORS = tcs.ESTIMATORS
SCENARIOS = tcs.SCENARIOS
N_CASE, N_CTRL = tcs.N_CASE, tcs.N_CTRL
N_DRAWS = 4
N_DENOM = 2
DRAW_OFFSET = 100_000
ARMS = {"two_draws": N_DENOM, "one_draw": 1}
logger = logging.getLogger("multidecoy_contact_study")


def run_name(scenario: str, seed: int) -> str:
    return f"sim_{scenario}_s{seed}"


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "EXPLORATORY_SEED": EXPLORATORY_SEED,
            "N_DRAWS": N_DRAWS, "N_DENOM": N_DENOM, "DRAW_OFFSET": DRAW_OFFSET, "ARMS": ARMS,
            **{k: v for k, v in tcs.constants().items()
               if k not in ("SEEDS", "SMOKE_SEED", "EXPLORATORY_SEED")}}


def decoy_draws(sim, seed: int, n_draws: int = N_DRAWS) -> np.ndarray:
    """[n_draws, E] decoy receivers; per patient u, draw j uses seed*1000 + u + j*DRAW_OFFSET."""
    from simulate_ccc import null_local_edges

    out = np.empty((n_draws, len(sim.src)), dtype=np.int64)
    for u in range(int(sim.unit.max()) + 1):
        cells = np.flatnonzero(sim.unit == u)
        off = int(cells[0])
        if not np.array_equal(cells, np.arange(off, off + len(cells))):
            raise ValueError("patient cells are not contiguous")
        e = np.flatnonzero(sim.unit[sim.src] == u)
        if (sim.unit[sim.dst[e]] != u).any():
            raise ValueError("edges cross patients")
        s, d = sim.src[e] - off, sim.dst[e] - off
        for j in range(n_draws):
            nd, _, _ = null_local_edges(sim.coords[cells], sim.ct[cells], s, d,
                                        seed * 1000 + u + j * DRAW_OFFSET)
            out[j, e] = nd + off
    if not (np.array_equal(out[0], sim.nl_dst) and np.array_equal(out[1], sim.nl2_dst)):
        raise ValueError("draws 0 and 1 do not reproduce the simulator's nl_dst and nl2_dst")
    if not (sim.ct[out] == sim.ct[sim.dst][None]).all():
        raise ValueError("decoys must keep the receiver type")
    return out


def contrasts(real: np.ndarray, draws: list, m: int) -> dict:
    """{component: (numerator, denominator)} for an m-draw denominator: C = real vs mean of draws
    [0, m), C_nc = mean of draws [m, 2m) vs the same denominator."""
    if 2 * m > len(draws):
        raise ValueError(f"{m}-draw arm needs {2 * m} draws")
    den = np.mean(draws[:m], axis=0)
    return {"C": (real, den), "C_nc": (np.mean(draws[m:2 * m], axis=0), den)}


def edge_scores(sim, L, R, est: str, draws: np.ndarray, out_dir: Path, device: str,
                n_epochs: int):
    sets = {"real": sim.dst, **{f"d{j}": draws[j] for j in range(len(draws))}}
    if est == "model_free":
        lib = L.sum(1) + R.sum(1)
        Ln, Rn = cs.normalise(L, lib), cs.normalise(R, lib)
        return {k: cs.mf_edge_scores(Ln, Rn, sim.src, d, sim.lig, sim.rec, sim.programs)
                for k, d in sets.items()}, {}
    n_docs = int(((L.sum(1)[sim.src] + R.sum(1)[sim.dst]) > 0).sum())
    n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
    early_stop = n_train >= scs.EARLY_STOP_MIN_DOCS
    sc, info = cs.seedtopic_scores(L.astype(np.float32), R.astype(np.float32), sim.src, sets,
                                   sim.feats, sim.seeds, out_dir, device, n_epochs,
                                   early_stop=early_stop)
    if info["n_train"] != n_train or info["early_stop"] is not early_stop:
        raise RuntimeError(f"training size / early stop mismatch: {info['n_train']} vs {n_train}")
    logger.info("seedtopic fit: %d training documents, early_stop %s, %d of %d epochs",
                n_train, early_stop, info["n_epochs_run"], n_epochs)
    return sc, info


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
    draws = decoy_draws(sim, seed)
    S, D = sim.n_types, sim.mask.shape[0]
    seeds_md5 = hashlib.md5(json.dumps(sim.seeds, sort_keys=True).encode()).hexdigest()
    col = tcs.tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    usable = (col[sim.src] == col[sim.dst]) & (col[draws] == col[sim.dst][None]).all(0)
    e = np.flatnonzero(usable)
    logger.info("Start %s git=%s cells=%d edges=%d usable=%.3f units=%d types=%d programs=%d "
                "draws=%d seeds_md5=%s canonical=%s constants=%s sim_time=%.0fs", name,
                cns.git_commit(), len(sim.ct), len(sim.src), usable.mean(), sim.n_units, S, D,
                N_DRAWS, seeds_md5, st.CANONICAL, constants(), time.time() - t0)
    true, aff = sim.truth()["N"]["C"]
    base = tcs.background_cells(sim.type_pairs, S)
    if true & base:
        raise ValueError("a background cell is the true cell")
    case = np.arange(sim.n_units) < N_CASE
    planted = sim.group == 0
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    loc_cell = (int(s_c), int(r_c), cs.CONTACT_PROGRAM)
    L, R = sim.L.astype(np.int64), sim.R.astype(np.int64)
    src, dst, d0, d1 = sim.src[e], sim.dst[e], draws[0, e], draws[1, e]
    frames, summ = [], {}
    for est in estimators:
        t1 = time.time()
        s, info = edge_scores(sim, L, R, est, draws, work / est, device, n_epochs)
        sc = {k: v.astype(np.float64) for k, v in s.items()}
        shutil.rmtree(work / est, ignore_errors=True)
        eps = cs.EPS_FRAC * sc["real"].mean(0)
        if (eps <= 0).any():
            raise ValueError(f"{est}: program with zero mean real score: {eps.tolist()}")
        real, dr = sc["real"][e], [sc[f"d{j}"][e] for j in range(N_DRAWS)]
        res, loc = {}, None
        for arm, m in ARMS.items():
            arm_frames = []
            for comp, (num, den) in contrasts(real, dr, m).items():
                primary = arm == "two_draws" and comp == "C"
                V, lc = tcs.locate_test(num, den, eps, sim.ct, src, dst, d0, d1, sim.unit,
                                        sim.coords, col, S, tcs.K_NEIGH, tcs.FRAC, planted,
                                        loc_cell if primary else None)
                arm_frames.append(scs.test_table(V, case, S, D, est, comp).assign(arm=arm))
                if primary:
                    loc = lc
            df = pd.concat(arm_frames, ignore_index=True)
            frames.append(df)
            res[arm] = scs.evaluate(df, true, aff, base)
        summ[est] = {"evaluation": res["two_draws"]["H"],
                     "evaluation_dvc": res["two_draws"]["DvC"],
                     "evaluation_one_draw": res["one_draw"]["H"],
                     "evaluation_dvc_one_draw": res["one_draw"]["DvC"],
                     "localisation": tcs.localisation(loc), "fits": [info] if info else [],
                     "eps": eps.tolist(), "runtime_s": round(time.time() - t1, 1)}
        logger.info("%s %s: two draws H %s | DvC %s | one draw H %s | localisation %s (%.0fs)",
                    name, est, res["two_draws"]["H"], res["two_draws"]["DvC"],
                    res["one_draw"]["H"], summ[est]["localisation"], time.time() - t1)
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
