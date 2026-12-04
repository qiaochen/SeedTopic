"""Pre-registered study: communication niches. Harmonics niches found on SeedTopic communication
profiles; changes in communication tested with the touching-vs-look-alike contrast (C) on
held-out patients. Simulation validation first (stage 1); real data only for an estimator that
passes.

WHY
  niche_contact_v3 tests C inside niches defined by cell-type layout (the dataset authors'
  labels, or Harmonics on cell types). A colleague suggested finding the niches from the
  communication itself, as Harmonics does from cell-type composition: each cell is described by
  the topic mixtures of its kNN cell pairs, cells with similar descriptions form niches, and
  niches seen only in disease are condition-specific. This study asks whether that pipeline
  finds the planted contact effect without false calls.

DATA (stage 1)
  niche_study.NicheSim, unchanged, with 9 control patients appended: pathology =
  SIM_PATHOLOGY (26 disease patients, identical to v3 for the same seed) + (0,) * 9. Controls
  have the same layout, base programs and niche geometry; every disease effect is scaled by
  pathology, so controls carry none. Patient split (fixed before any run):
    discovery = disease patients 0, 2, ..., 24 (13), test = 1, 3, ..., 25 (13),
    controls = patients 26..34 (9).
  SIM_PATHOLOGY is sorted, so the two halves have matched pathology.

STEP A: SCORES (--score, seededntm environment, GPU)
  condition_study.estimator_scores, unchanged: seedtopic (canonical SeedTopic, one fit over all
  35 patients' real edges; theta for real, null_local, null_local2 edges) and model_free.

STEP B: NICHES (--niches, harmonics environment, CPU)
  Communication profile per cell (2 * S * D = 288 dims), from real edges only:
    share_e = score_e / sum_d score_e,d (edges with zero total contribute nothing);
    outgoing half, column ct[dst]*D + d: sum of share over the cell's outgoing edges;
    incoming half, column S*D + ct[src]*D + d: sum over its incoming edges;
    row normalised to 1 (a cell without any scored edge gets the uniform row).
  Harmonics (harmonics-bio, package code unchanged) with the profile as the per-cell
  distribution (its documented proportion_label input), the authors' xenium PF settings
  (niche_contact_harmonics.HARMONICS: joint graph, n_step 2, n_neighbors 20, cut 99, Qmax 20,
  Rmax 10, jsd_v2, threshold 0.1, min_cell_per_niche 100, seed 1234, light mode):
    basic niches from the 9 control patients; condition-specific niches (CSN) from the 13
    discovery patients.
  Test patients: microenvironment profiles with the same Harmonics preprocessing, each cell
  assigned to the nearest niche (basic or CSN) by Harmonics' own JSD assignment
  (utils.rowwise_distribution_gap, metric jsd). Test patients never enter niche discovery.
  Basic niches are only the reference: if Harmonics' automatic basic selection finds no
  solution (no pair of control niches differs by the threshold, e.g. homogeneous profiles),
  the solution with the fewest basic niches is used. If the condition-specific step raises,
  or no CSN survives, the run has no CSN and therefore no tests (counts as no calls; this can
  only cost power). Any other failure stops the run.

STEP C: TESTS (--test, seededntm environment, CPU)
  On the 13 test patients only: the v3 contrast, unchanged (cs.components; ns.niche_tests;
  v3.contact_table): per CSN k, Delta = C(CSN k) - C(all basic niches pooled) per patient, an
  edge belongs to its sender's niche; one-sample t over patients with >= MIN_UNITS = 6
  eligible; BH per estimator over C (and separately over C_nc); call at q < 0.05.
  Truth (as v3): the planted cell (fibroblast -> plasmablast, program 3) is true in any CSN;
  cells sharing its sender or receiver are affected (neither true nor false).

CRITERIA (identical to v3; summarize_niche_contact_study.verdict; FRESH SEEDS 20-24)
  V1: null, expr, comp, depth: at most 1 of 5 seeds with any C call; contact_4/16/64: mean
      family FDP <= 0.10.
  V2: contact_16: the true cell called in >= 3 of 5 seeds.
  An estimator is interpretable on real data only if it passes V1 and V2.
  Descriptive (not criteria): number of basic niches and CSNs; overlap of CSN cells with the
  planted niche (recall, precision, Jaccard) in discovery and test patients; the same contrast
  on test patients with the planted niche (oracle: what is lost by finding niches).
  Early stop for futility (.cursor/rules/early-stop-futility.mdc): seed-major launcher
  (run_comm_niche_sim.sh), --futility after every finished run.
  Smoke runs (SMOKE_SEED 99, separate output root) check the plumbing only; they never enter
  validation.

REVISION LOG
  2026-12-03 stage 1 stopped for futility at 29 of 35 runs (jobs 5952280-5952284, git 9ec6b8a).
    Closed criterion, both estimators: V2 (contact_16 true cell called in 0 of 3 finished seeds;
    the 2 remaining seeds cannot reach 3). Harmonics found 6-8 basic niches and 0 CSNs in all
    29 runs of both estimators, so no test was ever made (V1 trap scenarios 0 calls, trivially).
    Descriptive oracle (planted niche, same test patients): contact_16 true cell called in 3 of
    3 seeds for both estimators. The loss is in niche discovery, not in the contrast. Not run:
    contact_4/16/64 s20 and s23 (killed); partial work files in
    _backups/comm_niche_stage1_partial_29runs. Smoke (seed 99, 100 epochs): also 0 CSNs.

Outputs: results_comm_niche/sim_<scenario>_s<seed>/{tests.csv.gz, summary.json,
labels_<estimator>.csv.gz}; intermediate files in results_comm_niche/work/<run>/ (removed by
the launcher after step C).

Usage:
  python experiments/cellpair/comm_niche_study.py --score  --scenario contact_16 --seed 20
  micromamba run -n harmonics python experiments/cellpair/comm_niche_study.py --niches \
      --scenario contact_16 --seed 20
  python experiments/cellpair/comm_niche_study.py --test   --scenario contact_16 --seed 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

OUT = HERE / "results_comm_niche"
SEEDS = (20, 21, 22, 23, 24)
SMOKE_SEED = 99
ESTIMATORS = ("seedtopic", "model_free")
SCENARIOS = ("null", "expr", "comp", "depth", "contact_4", "contact_16", "contact_64")
N_CASE = 26
N_CTRL = 9
DISCOVERY = tuple(range(0, N_CASE, 2))
TEST = tuple(range(1, N_CASE, 2))
CONTROLS = tuple(range(N_CASE, N_CASE + N_CTRL))
ASSIGN_METRIC = "jsd"
PROFILE_KEY = "comm"
ROLE = {"control": 0, "discovery": 1, "test": 2}
logger = logging.getLogger("comm_niche_study")


def pathology() -> tuple:
    import niche_study as ns

    if len(ns.SIM_PATHOLOGY) != N_CASE:
        raise ValueError("SIM_PATHOLOGY length changed")
    return tuple(ns.SIM_PATHOLOGY) + (0,) * N_CTRL


def roles(unit: np.ndarray) -> np.ndarray:
    r = np.full(len(unit), -1)
    for name, us in (("control", CONTROLS), ("discovery", DISCOVERY), ("test", TEST)):
        r[np.isin(unit, us)] = ROLE[name]
    if (r < 0).any():
        raise ValueError("cells outside the patient split")
    return r


def run_name(scenario: str, seed: int) -> str:
    return f"sim_{scenario}_s{seed}"


def pkg_versions(names) -> dict:
    out = {}
    for p in names:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def git_commit() -> str:
    from build_edges import git_commit as gc

    return gc()


def jdump(obj) -> str:
    return json.dumps(obj, indent=1, default=lambda o: (
        o.tolist() if isinstance(o, np.ndarray) else int(o) if isinstance(o, np.integer)
        else float(o) if isinstance(o, np.floating) else str(o)))


# ----------------------------------------------------------------------------- step A
def score(scenario: str, seed: int, out_root: Path, device: str, n_epochs: int, estimators):
    import condition_study as cs
    import niche_study as ns
    import seedtopic_ccc as st

    work = out_root / "work" / run_name(scenario, seed)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    t0 = time.time()
    sim = ns.NicheSim(scenario, seed, pathology=pathology())
    if not np.array_equal(sim.ct[sim.dst], sim.ct[sim.nl_dst]) or \
            not np.array_equal(sim.ct[sim.dst], sim.ct[sim.nl2_dst]):
        raise ValueError("null edges must keep the receiver type")
    seeds_md5 = hashlib.md5(json.dumps(sim.seeds, sort_keys=True).encode()).hexdigest()
    logger.info("Start %s git=%s cells=%d edges=%d units=%d types=%d programs=%d seeds_md5=%s "
                "canonical=%s sim_time=%.0fs", run_name(scenario, seed), git_commit(),
                len(sim.ct), len(sim.src), sim.n_units, sim.n_types, sim.mask.shape[0],
                seeds_md5, st.CANONICAL, time.time() - t0)
    np.savez(work / "sim.npz", coords=sim.coords, ct=sim.ct, unit=sim.unit,
             planted=sim.group == 0, src=sim.src, dst=sim.dst, nl_dst=sim.nl_dst,
             nl2_dst=sim.nl2_dst)
    true, aff = sim.truth()["N"]["C"]
    est_info = {}
    for est in estimators:
        t1 = time.time()
        sc, info = cs.estimator_scores(est, sim, work, device, n_epochs)
        eps = cs.EPS_FRAC * sc["real"].mean(0)
        if (eps <= 0).any():
            raise ValueError(f"{est}: program with zero mean real score: {eps.tolist()}")
        np.savez(work / f"scores_{est}.npz", eps=eps,
                 **{k: v.astype(np.float32) for k, v in sc.items()})
        est_info[est] = {**info, "eps": eps.tolist(), "runtime_score_s": round(time.time() - t1, 1)}
        logger.info("%s scores done in %.0fs", est, time.time() - t1)
    shutil.rmtree(work / "seedtopic_model", ignore_errors=True)
    (work / "score.json").write_text(jdump({
        "info": {"scenario": scenario, "seed": seed, "n_cells": int(len(sim.ct)),
                 "n_edges": int(len(sim.src)), "n_types": sim.n_types,
                 "n_programs": int(sim.mask.shape[0]), "crop_tries": sim.crop_tries,
                 "niche_frac": sim.niche_frac, "type_names": sim.ct_names,
                 "type_pairs": sim.type_pairs, "pathology": sim.pathology.tolist(),
                 "discovery": DISCOVERY, "test": TEST, "controls": CONTROLS},
        "truth": {"true": sorted(true), "affected": sorted(aff)},
        "estimators": est_info, "seeds_md5": seeds_md5, "canonical": st.CANONICAL,
        "n_epochs": n_epochs, "git_commit": git_commit(),
        "packages": pkg_versions(("numpy", "scipy", "torch", "pyro-ppl")),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}))


# ----------------------------------------------------------------------------- step B
def comm_profiles(src, dst, ct, w, n_cells: int, n_types: int) -> sparse.csr_matrix:
    """Per-cell communication profile [n_cells, 2*S*D] (docstring, step B); rows sum to 1."""
    w = np.asarray(w, dtype=np.float64)
    if (w < 0).any() or not np.isfinite(w).all():
        raise ValueError("edge scores must be finite and non-negative")
    E, D = w.shape
    S = n_types
    tot = w.sum(1, keepdims=True)
    share = np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)
    d = np.arange(D)
    rows = np.r_[np.repeat(src, D), np.repeat(dst, D)]
    cols = np.r_[((ct[dst] * D)[:, None] + d).ravel(), (S * D + (ct[src] * D)[:, None] + d).ravel()]
    vals = np.r_[share.ravel(), share.ravel()]
    P = sparse.coo_matrix((vals, (rows, cols)), shape=(n_cells, 2 * S * D)).tocsr()
    P.sum_duplicates()
    P.eliminate_zeros()
    rs = np.asarray(P.sum(1)).ravel()
    empty = np.flatnonzero(rs == 0)
    P = sparse.diags(np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 0)) @ P
    if len(empty):
        U = sparse.csr_matrix((np.full(len(empty) * 2 * S * D, 1.0 / (2 * S * D)),
                               (np.repeat(empty, 2 * S * D),
                                np.tile(np.arange(2 * S * D), len(empty)))),
                              shape=P.shape)
        P = P + U
    return P.tocsr()


def _slices(P, coords, unit, units):
    import anndata as ad

    out = []
    for u in units:
        m = np.flatnonzero(unit == u)
        b = ad.AnnData(obs=pd.DataFrame(index=[f"p{u}_{i}" for i in range(len(m))]))
        b.obsm["spatial"] = np.asarray(coords[m], dtype=np.float64)
        b.obsm[PROFILE_KEY] = P[m]
        out.append(b)
    return out


def harmonics_niches(P, coords, unit, params: dict) -> dict:
    """Basic niches from controls, CSNs from discovery patients, nearest-niche assignment of test
    patients. Returns per-cell niche names (all cells) and diagnostics."""
    from Harmonics.model import Harmonics_Model
    from Harmonics.utils import rowwise_distribution_gap

    h = params
    names = np.full(len(unit), "", dtype=object)
    diag = {"status": "ok", "error": None}

    def model_for(base, cond=None):
        kw = {}
        if cond is not None:
            kw = {"cond_list": _slices(P, coords, unit, cond),
                  "cond_name_list": [f"p{u}" for u in cond]}
        m = Harmonics_Model(_slices(P, coords, unit, base), [f"p{u}" for u in base],
                            concat_label="slice_name", proportion_label=PROFILE_KEY,
                            seed=h["seed"], parallel=True, verbose=True,
                            light_mode=h["light_mode"], **kw)
        m.preprocess(spatial_key="spatial", method=h["method"], n_step=h["n_step"],
                     n_neighbors=h["n_neighbors"], cut_percentage=h["cut_percentage"])
        return m

    def cells(units):
        return np.concatenate([np.flatnonzero(unit == u) for u in units])

    model = model_for(CONTROLS, DISCOVERY)
    model.initialize_clusters(Qmax=h["Qmax"])
    model.hier_dist_match()
    try:
        model.select_solution(auto=True, metric=h["metric"], threshold=h["threshold"],
                              return_adata=False, plot=False, save=False)
    except ValueError as e:
        logger.warning("Harmonics basic selection failed (%s); fewest-niche solution used", e)
        diag["basic_fallback"] = str(e)
        model.select_solution(n_niche=min(model.cn_count_list_basic), auto=False,
                              return_adata=False, plot=False, save=False)
    basic = [int(x) for x in model.cn_label_summary_basic]
    basic_name = {b: f"B{b}" for b in basic}
    names[cells(CONTROLS)] = [basic_name[int(x)] for x in model.cn_label_basic]
    dist = {basic_name[b]: model.cn_dist_basic.toarray()[i] for i, b in enumerate(basic)}
    try:
        model.initialize_clusters_cond(threshold=h["threshold"],
                                       min_cell_per_niche=h["min_cell_per_niche"],
                                       Rmax=h["Rmax"])
        model.hier_dist_match_cond()
        model.select_solution_cond(auto=True, metric=h["metric"], threshold=h["threshold"],
                                   return_adata=False, plot=False, save=False)
        cond_labels = [int(x) for x in model.cn_label_cond]
        summ = [int(x) for x in model.cn_label_summary_cond]
        D_cond = model.cn_dist_cond.toarray()
        n_basic = len(basic)
        lab_name = {x: basic_name[x] if x in basic_name else f"R{x - n_basic}" for x in summ}
        for i, x in enumerate(summ):
            if x not in basic_name:
                dist[lab_name[x]] = D_cond[i]
        names[cells(DISCOVERY)] = [lab_name[x] for x in cond_labels]
    except ValueError as e:
        logger.warning("Harmonics condition-specific step failed: %s", e)
        diag.update(status="no_csn_step_failed", error=str(e))
        names[cells(DISCOVERY)] = "unassigned"

    order = sorted(dist, key=lambda n: (n[0] != "B", int(n[1:])))
    D_all = sparse.csr_matrix(np.vstack([dist[n] for n in order]))
    mt = model_for(TEST)
    idx, _ = rowwise_distribution_gap(D_all, mt.micro_dist_basic, metric=ASSIGN_METRIC,
                                      precompute=None, parallel=True, block_size=100000,
                                      eps=1e-10)
    names[cells(TEST)] = [order[i] for i in idx]
    diag.update(niches=order, n_basic=len(basic),
                csns=[n for n in order if n.startswith("R")])
    return {"names": names.astype(str), "diag": diag}


def niches(scenario: str, seed: int, out_root: Path, estimators):
    import niche_contact_harmonics as nch

    work = out_root / "work" / run_name(scenario, seed)
    meta = json.loads((work / "score.json").read_text())
    z = np.load(work / "sim.npz")
    S = int(meta["info"]["n_types"])
    for est in estimators:
        t1 = time.time()
        w = np.load(work / f"scores_{est}.npz")["real"]
        P = comm_profiles(z["src"], z["dst"], z["ct"], w, len(z["ct"]), S)
        logger.info("%s profiles %s nnz=%d", est, P.shape, P.nnz)
        res = harmonics_niches(P, z["coords"], z["unit"], nch.HARMONICS)
        pd.DataFrame({"niche": res["names"]}).to_csv(work / f"labels_{est}.csv.gz", index=False)
        diag = {**res["diag"], "params": nch.HARMONICS, "assign_metric": ASSIGN_METRIC,
                "profile_dims": int(P.shape[1]), "runtime_niches_s": round(time.time() - t1, 1),
                "packages": pkg_versions(("harmonics-bio", "numpy", "scipy", "anndata",
                                          "scikit-learn"))}
        (work / f"niches_{est}.json").write_text(jdump(diag))
        logger.info("%s niches: %s (%.0fs)", est, diag["niches"], time.time() - t1)


# ----------------------------------------------------------------------------- step C
TEST_COLUMNS = ["estimator", "component", "niche", "s", "r", "d", "n_units", "effect", "t", "p",
                "q", "call"]


def contrast(sc: dict, eps, src, dst, ct, unit, group, unit_mask, G: int, niches_k, ref: int,
             n_types: int, est: str) -> pd.DataFrame:
    """v3 within-slide contrast (niche_study.analyse, N part) on the units in unit_mask."""
    import condition_study as cs
    import niche_contact_v3 as v3
    import niche_study as ns

    if not len(niches_k):
        return pd.DataFrame(columns=TEST_COLUMNS)
    keep = unit_mask[unit[src]]
    s_, d_ = src[keep], dst[keep]
    Sk = {k: v[keep] for k, v in sc.items()}
    remap = np.full(len(unit_mask), -1)
    remap[np.flatnonzero(unit_mask)] = np.arange(int(unit_mask.sum()))
    u = np.where(unit_mask[unit], remap[unit], 0)
    U = int(unit_mask.sum())
    gu = u * G + group
    comp = cs.components(Sk["real"], Sk["null_local"], Sk["null_local2"], s_, d_, ct, gu,
                         n_types, U * G, eps)
    df = ns.niche_tests(comp, U, G, list(niches_k), ref, cs.MIN_UNITS)
    df.insert(0, "estimator", est)
    return v3.contact_table(df)


def recovery(planted: np.ndarray, in_csn: np.ndarray) -> dict:
    tp = int((planted & in_csn).sum())
    return {"n_planted": int(planted.sum()), "n_csn_cells": int(in_csn.sum()),
            "recall": tp / max(int(planted.sum()), 1),
            "precision": tp / max(int(in_csn.sum()), 1),
            "jaccard": tp / max(int((planted | in_csn).sum()), 1)}


def test(scenario: str, seed: int, out_root: Path, estimators):
    import niche_contact_study as ncs
    import niche_contact_v3 as v3
    import niche_study as ns

    name = run_name(scenario, seed)
    work = out_root / "work" / name
    meta = json.loads((work / "score.json").read_text())
    z = {k: v for k, v in np.load(work / "sim.npz").items()}
    S = int(meta["info"]["n_types"])
    truth = ({tuple(int(v) for v in k) for k in meta["truth"]["true"]},
             {tuple(int(v) for v in k) for k in meta["truth"]["affected"]})
    out = out_root / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    role = roles(z["unit"])
    test_units = np.zeros(int(z["unit"].max()) + 1, bool)
    test_units[list(TEST)] = True
    frames, summ, desc = [], {}, {}
    for est in estimators:
        t1 = time.time()
        f = np.load(work / f"scores_{est}.npz")
        sc = {k: f[k].astype(np.float64) for k in ("real", "null_local", "null_local2")}
        eps = f["eps"]
        lab = pd.read_csv(work / f"labels_{est}.csv.gz")["niche"].astype(str).to_numpy()
        nd = json.loads((work / f"niches_{est}.json").read_text())
        csns = list(nd["csns"])
        tm = role == ROLE["test"]
        if not np.isin(lab[tm], nd["niches"]).all():
            raise ValueError("test cells without a niche")
        gid = {n: i for i, n in enumerate(csns)}
        K = len(csns)
        group = np.array([gid.get(n, K) for n in lab])
        df = contrast(sc, eps, z["src"], z["dst"], z["ct"], z["unit"], group, test_units, K + 1,
                      range(K), K, S, est)
        if len(df):
            df["niche_name"] = [csns[int(k)] for k in df["niche"]]
        frames.append(df)
        in_csn = np.isin(lab, csns)
        rec = {r: recovery(z["planted"][role == ROLE[r]], in_csn[role == ROLE[r]])
               for r in ("discovery", "test")}
        per_csn = [{"csn": n, "n_test_cells": int(((lab == n) & tm).sum()),
                    "planted_share_test": float(z["planted"][(lab == n) & tm].mean())
                    if ((lab == n) & tm).any() else None} for n in csns]
        oracle = contrast(sc, eps, z["src"], z["dst"], z["ct"], z["unit"],
                          np.where(z["planted"], 0, 1), test_units, 2, [0], 1, S, est)
        desc[est] = {"oracle_planted_niche": ncs.evaluate(oracle, truth),
                     "niche_recovery": rec, "per_csn": per_csn}
        runtime = (meta["estimators"][est]["runtime_score_s"] + nd["runtime_niches_s"]
                   + time.time() - t1)
        summ[est] = {"runtime_s": round(runtime, 1), "evaluation": ncs.evaluate(df, truth),
                     "n_tests_C": int((df.component == "C").sum()),
                     "n_calls_C": int(df.loc[df.component == "C", "call"].sum()),
                     "n_tests_C_nc": int((df.component == "C_nc").sum()),
                     "n_calls_C_nc": int(df.loc[df.component == "C_nc", "call"].sum()),
                     "n_csn": K, "niches": nd, "score_info": meta["estimators"][est]}
        pd.DataFrame({"niche": lab}).to_csv(out / f"labels_{est}.csv.gz", index=False)
        logger.info("%s %s: %s; CSNs %s; recovery %s; oracle %s", name, est,
                    summ[est]["evaluation"], csns, rec, desc[est]["oracle_planted_niche"])
    pd.concat(frames, ignore_index=True).to_csv(out / "tests.csv.gz", index=False,
                                                float_format="%.6g")
    (out / "summary.json").write_text(jdump({
        "name": name, "estimators": summ, "descriptive": desc, "info": meta["info"],
        "truth": meta["truth"], "constants": constants(), "v3_constants": v3.constants(),
        "niche_study": ns.constants(), "canonical": meta["canonical"],
        "n_epochs": meta["n_epochs"], "seeds_md5": meta["seeds_md5"],
        "git_commit_score": meta["git_commit"], "git_commit_test": git_commit(),
        "packages_score": meta["packages"],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}))


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "N_CASE": N_CASE, "N_CTRL": N_CTRL,
            "DISCOVERY": DISCOVERY, "TEST": TEST, "CONTROLS": CONTROLS,
            "ASSIGN_METRIC": ASSIGN_METRIC, "SCENARIOS": SCENARIOS, "ESTIMATORS": ESTIMATORS}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--score", action="store_true")
    g.add_argument("--niches", action="store_true")
    g.add_argument("--test", action="store_true")
    ap.add_argument("--scenario", choices=SCENARIOS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--estimators", nargs="+", default=list(ESTIMATORS), choices=ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.seed not in SEEDS and args.seed != SMOKE_SEED:
        ap.error(f"seed {args.seed} is neither a validation seed {SEEDS} nor the smoke seed")
    if args.seed == SMOKE_SEED and args.out_root.resolve() == OUT.resolve():
        ap.error("smoke runs must use a separate --out_root")
    if args.score:
        import seedtopic_ccc as st

        n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
        if n_epochs != st.CANONICAL["n_epochs"]:
            if args.seed != SMOKE_SEED:
                ap.error("validation runs use the canonical n_epochs")
            logger.warning("n_epochs %d differs from canonical (smoke only)", n_epochs)
        score(args.scenario, args.seed, args.out_root, args.device, n_epochs, args.estimators)
    elif args.niches:
        niches(args.scenario, args.seed, args.out_root, args.estimators)
    else:
        test(args.scenario, args.seed, args.out_root, args.estimators)


if __name__ == "__main__":
    main()
