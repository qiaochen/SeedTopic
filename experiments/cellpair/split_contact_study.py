"""Pre-registered study: locate-then-test with count splitting. Where in each slide is a cell-type
pair communicating more (touching vs look-alike contrast), found and tested on independent
halves of the same counts. Simulation validation first (stage 1); real data only for an
estimator that passes.

WHY
  Defining niches first (cell-type layout: niche_contact_v3; Harmonics on communication
  profiles: comm_niche_study, stopped for futility, 0 condition-specific niches) loses the
  planted contact effect, because the planted niche has the same composition as its
  surroundings. Here the region is chosen per sender -> receiver pair and program from the data
  itself, on one half of the counts, and tested on the other half, so choosing the region
  cannot bias the test.
  Exploratory check on seed 20 (explore_split_localise.py, job 5962021, git a46c2ca; seed 20 is
  never a validation seed): SeedTopic called the true cell for H in 3 of 6 settings at
  contact_16 and 6 of 6 at contact_64, model_free in none; null: 0 false H calls for both. The
  setting fixed below (k 100, frac 0.1) had the best localisation and no false call in any
  scenario of that check. It was chosen after seeing seed 20, which is why seed 20 is excluded.

DATA (stage 1)
  niche_study.NicheSim, unchanged, with comm_niche_study.pathology(): 26 disease patients
  (SIM_PATHOLOGY, identical to v3 for the same seed) + 9 controls (pathology 0, no disease
  effect). Scenarios as v3: null, expr, comp, depth (no contact effect; traps), contact_4/16/64
  (fibroblast -> plasmablast, program 3, raised inside the planted niche, scaled by pathology).
  Background programs 0-2 are planted in spatial patches in every patient of every scenario.

COUNT SPLITTING
  Every cell's ligand and receptor counts are thinned: L1 ~ Binomial(L, 1/2), L2 = L - L1 (same
  for R), rng = default_rng([seed, SPLIT_STREAM]). For Poisson counts (the simulation) the
  halves are independent. Real data would need the negative-binomial version (not stage 1).

SCORES (one process per run, seededntm environment, GPU)
  Per estimator and half, edge scores for real, null_local and null_local2 edges:
    seedtopic   condition_study.seedtopic_scores, unchanged: canonical SeedTopic, one fit per
                half on that half's real edge documents (<= MAX_TRAIN_DOCS), theta for all three
                edge sets. Early stopping iff >= 50,000 training documents (project size rule;
                every fit here has 1,000,000, so it is on).
    model_free  condition_study.mf_edge_scores on the half's counts normalised by the half's
                library size.

LOCATE (half 1) THEN TEST (half 2), fixed before any validation run
  For every patient u and ordered type pair (s, r), with n directed s -> r edges:
    m = max(MIN_EDGES, round(FRAC * n)); the group is skipped if n - m < MIN_EDGES.
    Per program d, the half-1 residual of edge e is real1[e, d] - null1[e, d]; it is smoothed
    as the mean over the K_NEIGH nearest s -> r edges of the patient (by sender position,
    the edge itself included; min(K_NEIGH, n) when fewer). The region is the m edges with the
    largest smoothed residual (stable sort).
    Half 2: Delta[u, (s, r, d)] = C(region) - C(rest), with
      C(set) = log(mean real2 over set + eps_d) - log(mean null2 over set + eps_d),
      eps = EPS_FRAC * mean real2 over all edges (per program).
  Component C: real = real edges, null = null_local. Negative control C_nc: real = null_local2,
  null = null_local, same steps (two look-alike draws; no effect anywhere by construction).

QUESTIONS (BH per estimator, question and component over tested cells; call at q < 0.05)
  H    (primary) within-slide heterogeneity: one-sample t of Delta over the 26 disease
       patients with a value; tested if >= MIN_UNITS = 6.
  DvC  (secondary, descriptive) heterogeneity stronger in disease: Welch t of Delta, 26 disease
       vs 9 controls; tested if >= MIN_UNITS in each group.

TRUTH
  true      contact scenarios: (fibroblast, plasmablast, program 3).
  affected  contact scenarios: cells sharing the sender or the receiver type (neither true nor
            false), as v3 (NicheSim.truth()["N"]["C"]).
  background (s_d, r_d, d) for the planted pair of each background program d = 0, 1, 2. These
            are real within-slide heterogeneity in every patient: neither true nor false for H;
            false for DvC (the same in disease and controls).
  false     any other call.

CRITERIA (H, component C; FRESH SEEDS 30-34; summarize_split_contact.verdict)
  V1: null, expr, comp, depth: at most 1 of 5 seeds with any false call; contact_4/16/64: mean
      FDP <= 0.10 (FDP = false calls / max(calls, 1)).
  V2: contact_16: the true cell called in >= 3 of 5 seeds.
  An estimator is interpretable on real data only if it passes V1 and V2.
  (v3 counts any call in a trap scenario; here background-program calls are real heterogeneity
  for H, so only false calls count. All calls are reported.)
  Descriptive (not criteria): DvC calls, false calls and true t/q; C_nc calls; localisation of
  the planted niche by the half-1 region of the true cell in disease patients (AUROC of the
  smoothed residual, share of region edges inside the niche vs overall share).
  Early stop for futility (.cursor/rules/early-stop-futility.mdc): seed-major launcher
  (run_split_contact_sim.sh), --futility after every finished run; stop only when every
  estimator has a criterion that can no longer pass.
  Smoke runs (SMOKE_SEED 98, separate output root) check the plumbing only.

REVISION LOG
  2026-12-04 stage 1 stopped for futility at 30 of 35 runs (jobs 5963462-5963466, git d4c94aa).
    Closed criterion, both estimators: V2 (contact_16 true cell called in 0 of 3 finished seeds;
    the 2 remaining seeds cannot reach 3). H true-cell t at contact_16: seedtopic 3.77, 4.35,
    2.51 (q 0.30, 0.17, 0.84); model_free -0.10, 1.02, 1.60. Also closed for seedtopic: V1 comp
    (false H calls in seeds 30 and 31: pDC -> mDC program 4, t -5.2; monocyte -> epithelial
    program 5, t 8.8). contact_64: true cell called in 3 of 3 seeds (seedtopic), 1 of 3
    (model_free). C_nc: 0 H calls in all 60 estimator-runs. DvC (descriptive): seedtopic false
    calls in 6 of 30 runs (0 for model_free). Not run: contact_16 s32, s34; contact_4 s33;
    contact_64 s30, s33 (killed). Finished runs in _backups/split_contact_stage1_partial_30runs.

Outputs: results_split_contact/sim_<scenario>_s<seed>/{tests.csv.gz, summary.json}

Usage:
  python experiments/cellpair/split_contact_study.py --scenario contact_16 --seed 30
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
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402

OUT = HERE / "results_split_contact"
SEEDS = (30, 31, 32, 33, 34)
SMOKE_SEED = 98
EXPLORATORY_SEED = 20
ESTIMATORS = ("seedtopic", "model_free")
SCENARIOS = cs.SCENARIOS
N_CASE = 26
N_CTRL = 9
SPLIT_STREAM = 77
K_NEIGH = 100
FRAC = 0.1
FDR_CALL = 0.05
EARLY_STOP_MIN_DOCS = 50_000
QUESTIONS = ("H", "DvC")
COMPONENTS = ("C", "C_nc")
TEST_COLUMNS = ["estimator", "question", "component", "s", "r", "d", "n_units", "effect", "t",
                "p", "q", "call"]
logger = logging.getLogger("split_contact_study")


def run_name(scenario: str, seed: int) -> str:
    return f"sim_{scenario}_s{seed}"


def jdump(obj) -> str:
    return json.dumps(obj, indent=1, default=lambda o: (
        o.tolist() if isinstance(o, np.ndarray) else int(o) if isinstance(o, np.integer)
        else float(o) if isinstance(o, np.floating) else str(o)))


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "EXPLORATORY_SEED": EXPLORATORY_SEED,
            "ESTIMATORS": ESTIMATORS, "SCENARIOS": SCENARIOS, "N_CASE": N_CASE,
            "N_CTRL": N_CTRL, "SPLIT_STREAM": SPLIT_STREAM, "K_NEIGH": K_NEIGH, "FRAC": FRAC,
            "FDR_CALL": FDR_CALL, "EARLY_STOP_MIN_DOCS": EARLY_STOP_MIN_DOCS,
            "MIN_EDGES": cs.MIN_EDGES, "MIN_UNITS": cs.MIN_UNITS, "EPS_FRAC": cs.EPS_FRAC,
            "MAX_TRAIN_DOCS": cs.MAX_TRAIN_DOCS, "CONTACT_PROGRAM": cs.CONTACT_PROGRAM,
            "BASE_PROGRAMS": cs.BASE_PROGRAMS}


# ----------------------------------------------------------------------------- scores
def split_counts(L: np.ndarray, R: np.ndarray, seed: int):
    rng = np.random.default_rng([seed, SPLIT_STREAM])
    L, R = np.asarray(L).astype(np.int64), np.asarray(R).astype(np.int64)
    if (L < 0).any() or (R < 0).any():
        raise ValueError("counts must be non-negative")
    L1, R1 = rng.binomial(L, 0.5), rng.binomial(R, 0.5)
    return (L1, R1), (L - L1, R - R1)


def half_scores(sim, L, R, est: str, out_dir: Path, device: str, n_epochs: int):
    sets = {"real": sim.dst, "null_local": sim.nl_dst, "null_local2": sim.nl2_dst}
    if est == "model_free":
        lib = L.sum(1) + R.sum(1)
        Ln, Rn = cs.normalise(L, lib), cs.normalise(R, lib)
        return {k: cs.mf_edge_scores(Ln, Rn, sim.src, d, sim.lig, sim.rec, sim.programs)
                for k, d in sets.items()}, {}
    n_docs = int(((L.sum(1)[sim.src] + R.sum(1)[sim.dst]) > 0).sum())
    n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
    early_stop = n_train >= EARLY_STOP_MIN_DOCS
    sc, info = cs.seedtopic_scores(L.astype(np.float32), R.astype(np.float32), sim.src, sets,
                                   sim.feats, sim.seeds, out_dir, device, n_epochs,
                                   early_stop=early_stop)
    if info["n_train"] != n_train or info["early_stop"] is not early_stop:
        raise RuntimeError(f"training size / early stop mismatch: {info['n_train']} vs {n_train}")
    logger.info("seedtopic fit: %d training documents, early_stop %s, %d of %d epochs",
                n_train, early_stop, info["n_epochs_run"], n_epochs)
    return sc, info


# ----------------------------------------------------------------------------- locate, test
def locate_test(r1, n1, r2, n2, eps, ct, src, dst, unit, coords, n_types: int, k: int,
                frac: float, planted=None, loc_cell=None, n_case: int = N_CASE):
    """Delta [U, S*S*D] (NaN where a group is skipped). With planted (per cell) and
    loc_cell = (s, r, d): localisation rows (AUROC, share of region edges in the niche, overall
    share) of that cell in units < n_case."""
    S, D = n_types, r1.shape[1]
    U = int(unit.max()) + 1
    pair = ct[src] * S + ct[dst]
    eu = unit[src]
    order = np.lexsort((pair, eu))
    bounds = np.flatnonzero(np.diff(np.r_[-1, eu[order] * S * S + pair[order], -1]))
    V = np.full((U, S * S, D), np.nan)
    loc = []

    def C(e, sel, d):
        return (np.log(r2[e[sel], d].mean() + eps[d])
                - np.log(n2[e[sel], d].mean() + eps[d]))

    for a, b in zip(bounds[:-1], bounds[1:]):
        e = order[a:b]
        n = len(e)
        m = max(cs.MIN_EDGES, int(round(frac * n)))
        if n - m < cs.MIN_EDGES:
            continue
        u, p = int(eu[e[0]]), int(pair[e[0]])
        xy = coords[src[e]]
        _, nb = cKDTree(xy).query(xy, k=min(k, n))
        nb = nb.reshape(n, -1)
        stat = (r1[e] - n1[e])[nb].mean(1)
        top = np.argsort(-stat, axis=0, kind="stable")[:m]
        for d in range(D):
            g = np.zeros(n, bool)
            g[top[:, d]] = True
            V[u, p, d] = C(e, g, d) - C(e, ~g, d)
        if loc_cell is not None and u < n_case and p == loc_cell[0] * S + loc_cell[1]:
            pl = planted[src[e]]
            d = loc_cell[2]
            if pl.any() and (~pl).any():
                g = np.zeros(n, bool)
                g[top[:, d]] = True
                loc.append((roc_auc_score(pl, stat[:, d]), pl[g].mean(), pl.mean()))
    return V.reshape(U, -1), np.array(loc).reshape(-1, 3)


def test_table(V: np.ndarray, case: np.ndarray, n_types: int, n_programs: int, est: str,
               component: str) -> pd.DataFrame:
    """H (one-sample over case units) and DvC (Welch, case vs the rest) per cell; BH per question
    over tested cells; call at q < FDR_CALL."""
    import niche_study as ns

    S, D = n_types, n_programs
    idx = np.arange(S * S * D)
    res = {"H": ns.one_sample(V[case], cs.MIN_UNITS), "DvC": cs.welch(V, case, cs.MIN_UNITS)}
    frames = []
    for qn, r in res.items():
        tested = r["tested"]
        q = cs.bh(np.where(tested, r["p"], np.nan))
        n_units = r["n"] if qn == "H" else r["n_case"] + r["n_ctrl"]
        effect = r["effect"] if qn == "H" else r["diff"]
        frames.append(pd.DataFrame({
            "estimator": est, "question": qn, "component": component,
            "s": idx // (S * D), "r": (idx // D) % S, "d": idx % D, "n_units": n_units,
            "effect": effect, "t": r["t"], "p": r["p"], "q": q, "call": q < FDR_CALL})[tested])
    return pd.concat(frames, ignore_index=True)[TEST_COLUMNS]


def background_cells(type_pairs) -> set:
    return {(int(type_pairs[d][0]), int(type_pairs[d][1]), int(d)) for d in cs.BASE_PROGRAMS}


def evaluate(df: pd.DataFrame, true: set, aff: set, base: set) -> dict:
    """Per question: calls, false calls (background allowed for H only), true cell, C_nc calls."""
    out = {}
    for qn in QUESTIONS:
        g = df[(df.question == qn) & (df.component == "C")]
        keys = list(zip(g.s, g.r, g.d))
        is_true = np.array([x in true for x in keys], bool)
        is_aff = np.array([x in aff for x in keys], bool)
        is_base = np.array([x in base for x in keys], bool)
        ok = is_true | is_aff | (is_base if qn == "H" else False)
        call = g["call"].to_numpy(bool)
        n_calls, n_false = int(call.sum()), int((call & ~ok).sum())
        tr = g[is_true]
        nc = df[(df.question == qn) & (df.component == "C_nc")]
        out[qn] = {"n_tests": int(len(g)), "n_calls": n_calls, "n_false": n_false,
                   "fdp": n_false / max(n_calls, 1), "n_true": len(true),
                   "n_true_tested": int(is_true.sum()),
                   "n_true_called": int((call & is_true).sum()),
                   "n_background_calls": int((call & is_base).sum()),
                   "t_true": float(tr.t.iloc[0]) if len(tr) else None,
                   "q_true": float(tr.q.iloc[0]) if len(tr) else None,
                   "C_nc_tests": int(len(nc)), "C_nc_calls": int(nc["call"].sum())}
    return out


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
    logger.info("Start %s git=%s cells=%d edges=%d units=%d types=%d programs=%d seeds_md5=%s "
                "canonical=%s constants=%s sim_time=%.0fs", name, cns.git_commit(), len(sim.ct),
                len(sim.src), sim.n_units, S, D, seeds_md5, st.CANONICAL, constants(),
                time.time() - t0)
    halves = split_counts(sim.L, sim.R, seed)
    if not (np.array_equal(halves[0][0] + halves[1][0], sim.L.astype(np.int64)) and
            np.array_equal(halves[0][1] + halves[1][1], sim.R.astype(np.int64))):
        raise RuntimeError("count halves do not add up")
    true, aff = sim.truth()["N"]["C"]
    base = background_cells(sim.type_pairs)
    case = np.arange(sim.n_units) < N_CASE
    planted = sim.group == 0
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    loc_cell = (int(s_c), int(r_c), cs.CONTACT_PROGRAM)
    frames, summ = [], {}
    for est in estimators:
        t1 = time.time()
        sc, fits = [], []
        for i, (Lh, Rh) in enumerate(halves):
            s, info = half_scores(sim, Lh, Rh, est, work / f"{est}_h{i + 1}", device, n_epochs)
            sc.append({k: v.astype(np.float64) for k, v in s.items()})
            fits.append(info)
            shutil.rmtree(work / f"{est}_h{i + 1}", ignore_errors=True)
        eps = cs.EPS_FRAC * sc[1]["real"].mean(0)
        if (eps <= 0).any():
            raise ValueError(f"{est}: program with zero mean half-2 real score: {eps.tolist()}")
        loc, est_frames = None, []
        for comp, (rk, nk) in {"C": ("real", "null_local"),
                               "C_nc": ("null_local2", "null_local")}.items():
            V, lc = locate_test(sc[0][rk], sc[0][nk], sc[1][rk], sc[1][nk], eps, sim.ct,
                                sim.src, sim.dst, sim.unit, sim.coords, S, K_NEIGH, FRAC,
                                planted, loc_cell if comp == "C" else None)
            est_frames.append(test_table(V, case, S, D, est, comp))
            if comp == "C":
                loc = lc
        df = pd.concat(est_frames, ignore_index=True)
        frames += est_frames
        ev = evaluate(df, true, aff, base)
        summ[est] = {
            "evaluation": ev["H"], "evaluation_dvc": ev["DvC"],
            "localisation": {"n_patients": int(len(loc)),
                             "auroc_median": float(np.median(loc[:, 0])) if len(loc) else None,
                             "region_share_in_niche": float(loc[:, 1].mean()) if len(loc) else None,
                             "overall_share_in_niche": float(loc[:, 2].mean()) if len(loc) else None},
            "fits": fits, "eps": eps.tolist(), "runtime_s": round(time.time() - t1, 1)}
        logger.info("%s %s: H %s | DvC %s | localisation %s (%.0fs)", name, est, ev["H"],
                    ev["DvC"], summ[est]["localisation"], time.time() - t1)
    shutil.rmtree(work, ignore_errors=True)
    pd.concat(frames, ignore_index=True).to_csv(out / "tests.csv.gz", index=False,
                                                float_format="%.6g")
    (out / "summary.json").write_text(jdump({
        "name": name, "estimators": summ,
        "info": {"scenario": scenario, "seed": seed, "n_cells": int(len(sim.ct)),
                 "n_edges": int(len(sim.src)), "n_types": S, "n_programs": D,
                 "type_names": sim.ct_names, "type_pairs": sim.type_pairs,
                 "pathology": sim.pathology.tolist(), "niche_frac": sim.niche_frac,
                 "crop_tries": sim.crop_tries},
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
