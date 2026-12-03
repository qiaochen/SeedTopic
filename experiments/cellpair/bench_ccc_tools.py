"""Published-method scores on a bench_ccc_export cache (environments: cccbench for cpdb, liana
and model_free; commot for COMMOT, which needs numpy < 2; CellChat runs from
bench_ccc_cellchat.R in the cellchat environment). Every tool receives the same cache: raw counts of the seeded ligand and
receptor units, cell types, micrometre coordinates, slides, units (patients), niche groups, the
size factor lib (total counts over all genes) and the seeded pairs with their program.

Normalisation (authors' recommendations; size factor lib in all cases):
  log-normalised  log1p(counts / lib * 1e4)   COMMOT, LIANA+
  normalised      counts / lib * 1e4          CellPhoneDB (squidpy.gr.ligrec)

Native score V[u, g, s, r, d] (cells of unit u in group g only; NaN where the sender or the
receiver type has < MIN_CELLS cells in the subset, for every tool):
  cpdb      squidpy.gr.ligrec (CellPhoneDB statistical method, n_perms 1000, threshold 0.01):
            sum over the program's pairs of the CellPhoneDB mean where p < 0.05, else 0
  liana     liana.mt.rank_aggregate (consensus, expr_prop 0.1, min_cells MIN_CELLS):
            sum over the program's pairs of -log10(magnitude_rank) (0 for pairs not returned);
            n_perms 100 (magnitude_rank does not depend on permutations)
  liana_biv LIANA+ bivariate local cosine score (li.ut.spatial_neighbors gaussian, bandwidth =
            cache contact range, cutoff 0.1, set_diag True; nz_prop 0.05): not directional, so
            a RECEIVER-TYPE score V[u, g, r, d] = mean over the subset's cells of type r of
            the program-summed local score (native_recv.npz)
  commot    COMMOT spatial_communication per slide (dis_thr = cache contact range, the 99th
            percentile of k-nearest-neighbour edge lengths; heteromeric False; pathway_sum):
            per program, the COMMOT cluster-level communication between sender type s and
            receiver type r among the subset's cells (definition: commot_cluster below)
  harmonics Harmonics cci_enrichment_test (adjacency enrichment of UNORDERED cell type pairs
            per niche against all cells outside it; no genes, no program; authors' calls),
            harmonics environment -> adjacency.csv.gz
  cellchat  computed by bench_ccc_cellchat.R (netP pathway probability); --tool cellchat only
            converts its native_long.csv.gz into native.npz
Plug-in score (per edge, real edges and both decoys; only where the tool defines a cell-pair
score): commot - the COMMOT transport S_d[i, j] of the program on the edge i -> j.
  model_free  ligand x receptor product per program (condition_study.mf_edge_scores); pipeline
              reference, must reproduce niche_contact_v3 model_free exactly.

Outputs: bench_ccc_scores/<run>/<tool>/{native.npz (V), plugin.npz, info.json}

Usage:
  python experiments/cellpair/bench_ccc_tools.py --run sim_contact_16_s10 --tool cpdb --jobs 24
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
CACHE = HERE / "bench_ccc_cache"
SCORES = HERE / "bench_ccc_scores"
TOOLS = ("cpdb", "liana", "liana_biv", "commot", "model_free", "cellchat", "harmonics")
MIN_CELLS = 10
CPDB_PERMS = 1000
CPDB_THRESHOLD = 0.01
CPDB_ALPHA = 0.05
LIANA_EXPR_PROP = 0.1
LIANA_PERMS = 100
LIANA_BIV_CUTOFF = 0.1
LIANA_BIV_NZ_PROP = 0.05
HARMONICS_CUT = 99
NORM_TARGET = 1e4
SEED = 0
logger = logging.getLogger("bench_ccc_tools")


# ----------------------------------------------------------------------------- shared
def load(run_dir: Path):
    import anndata as ad

    meta = json.loads((run_dir / "meta.json").read_text())
    a = ad.read_h5ad(run_dir / "cells.h5ad")
    a.X = sparse.csr_matrix(a.X, dtype=np.float32)
    lr = pd.read_csv(run_dir / "lr.csv")
    e = np.load(run_dir / "edges.npz")
    return meta, a, lr, {k: e[k] for k in e.files}


def normalised(a, log: bool):
    """Copy of a with counts / lib * NORM_TARGET (log1p if log); cells with lib 0 have no counts
    and stay all-zero (condition_study.normalise convention)."""
    b = a.copy()
    lib = a.obs["lib"].to_numpy(dtype=np.float64)
    if (a.X[lib <= 0].sum() if (lib <= 0).any() else 0) > 0:
        raise ValueError("cells with counts but non-positive size factor")
    X = sparse.diags((NORM_TARGET / np.maximum(lib, 1e-12)).astype(np.float32)) @ a.X
    b.X = X.log1p() if log else X
    return b


def subsets(a, meta):
    """(u, g, obs index array) for every analysed unit and every group."""
    u = a.obs["unit"].to_numpy()
    g = a.obs["group"].to_numpy()
    return [(i, k, np.flatnonzero((u == i) & (g == k)))
            for i in range(meta["n_units"]) for k in range(meta["n_groups"])]


def type_mask(ct_idx: np.ndarray, S: int) -> np.ndarray:
    """(S, S) True where both the sender and the receiver type have >= MIN_CELLS cells."""
    ok = np.bincount(ct_idx, minlength=S) >= MIN_CELLS
    return ok[:, None] & ok[None, :]


def program_sum(pair_scores: pd.DataFrame, lr: pd.DataFrame, tid: dict, S: int, D: int):
    """pair_scores: columns source, target (type names), ligand, receptor, score ->
    (S, S, D) sum over each program's pairs (0 where a pair has no row). Feature names match
    case-insensitively (squidpy upper-cases them)."""
    key = {(l.upper(), r.upper()): d for l, r, d in zip(lr.ligand, lr.receptor, lr.program)}
    if len(key) != len(lr):
        raise ValueError("seeded pairs collide when feature names are upper-cased")
    out = np.zeros((S, S, D))
    for s, t, l, r, v in zip(pair_scores.source, pair_scores.target, pair_scores.ligand,
                             pair_scores.receptor, pair_scores.score):
        d = key.get((str(l).upper(), str(r).upper()))
        if d is not None and np.isfinite(v):
            out[tid[s], tid[t], d] += v
    return out


# ----------------------------------------------------------------------------- tools
def cpdb_subset(args):
    import squidpy as sq

    b, lr, type_names = args
    D = int(lr.program.max()) + 1
    S = len(type_names)
    tid = {n: i for i, n in enumerate(type_names)}
    present = b.obs["cell_type"].value_counts()
    keep = present.index[present >= MIN_CELLS]
    if len(keep) == 0:
        return np.full((S, S, D), np.nan)
    b = b[b.obs["cell_type"].isin(keep)].copy()
    b.obs["cell_type"] = b.obs["cell_type"].astype(str).astype("category")
    res = sq.gr.ligrec(b, "cell_type", interactions=lr.rename(
        columns={"ligand": "source", "receptor": "target"})[["source", "target"]],
        use_raw=False, n_perms=CPDB_PERMS, threshold=CPDB_THRESHOLD, seed=SEED, copy=True,
        corr_method=None, n_jobs=1, show_progress_bar=False)
    m, p = res["means"], res["pvalues"]
    rows = []
    for (l, r) in m.index:
        for (s, t) in m.columns:
            v, pv = m.loc[(l, r), (s, t)], p.loc[(l, r), (s, t)]
            rows.append((s, t, l, r, v if (np.isfinite(pv) and pv < CPDB_ALPHA) else 0.0))
    ps = pd.DataFrame(rows, columns=["source", "target", "ligand", "receptor", "score"])
    V = program_sum(ps, lr, tid, S, D)
    V[~type_mask(b.obs["cell_type"].map(tid).to_numpy(int), S)] = np.nan
    return V


def liana_subset(args):
    import liana as li

    b, lr, type_names = args
    D = int(lr.program.max()) + 1
    S = len(type_names)
    tid = {n: i for i, n in enumerate(type_names)}
    present = b.obs["cell_type"].value_counts()
    keep = present.index[present >= MIN_CELLS]
    if len(keep) < 1:
        return np.full((S, S, D), np.nan)
    b = b[b.obs["cell_type"].isin(keep)].copy()
    b.obs["cell_type"] = b.obs["cell_type"].astype(str).astype("category")
    res = li.mt.rank_aggregate(b, groupby="cell_type", resource=lr[["ligand", "receptor"]],
                               expr_prop=LIANA_EXPR_PROP, min_cells=MIN_CELLS, use_raw=False,
                               n_perms=LIANA_PERMS, seed=SEED, verbose=False, inplace=False)
    ps = pd.DataFrame({"source": res["source"].astype(str), "target": res["target"].astype(str),
                       "ligand": res["ligand_complex"].astype(str),
                       "receptor": res["receptor_complex"].astype(str),
                       "score": -np.log10(res["magnitude_rank"].astype(float))})
    V = program_sum(ps, lr, tid, S, D)
    V[~type_mask(b.obs["cell_type"].map(tid).to_numpy(int), S)] = np.nan
    return V


def liana_biv_slide(args):
    """LIANA+ bivariate local cosine scores on one slide -> per (unit, group, cell type,
    program) sums of the program-summed local score and per (unit, group, type) cell counts."""
    import liana as li

    b, lr, meta = args
    U, G, S = meta["n_units"], meta["n_groups"], len(meta["type_names"])
    D = len(meta["program_names"])
    li.ut.spatial_neighbors(b, bandwidth=meta["contact_range_um"], cutoff=LIANA_BIV_CUTOFF,
                            kernel="gaussian", set_diag=True, spatial_key="spatial")
    res = li.mt.bivariate(b, local_name="cosine", global_name=None,
                          resource=lr[["ligand", "receptor"]], connectivity_key="spatial_connectivities",
                          n_perms=None, mask_negatives=False, nz_prop=LIANA_BIV_NZ_PROP,
                          complex_sep=None, use_raw=False, verbose=False)
    key = {(l.upper(), r.upper()): d for l, r, d in zip(lr.ligand, lr.receptor, lr.program)}
    X = res.X.toarray() if sparse.issparse(res.X) else np.asarray(res.X)
    P = np.zeros((b.n_obs, D))
    for j, name in enumerate(res.var_names):
        l, r = name.split("^")
        d = key.get((l.upper(), r.upper()))
        if d is None:
            raise ValueError(f"LIANA bivariate returned an unseeded interaction {name}")
        P[:, d] += np.nan_to_num(X[:, j])
    ct = b.obs["cell_type_index"].to_numpy()
    gi = b.obs["unit"].to_numpy() * G + b.obs["group"].to_numpy()
    sums = np.zeros((U * G * S, D))
    np.add.at(sums, gi * S + ct, P)
    counts = np.bincount(gi * S + ct, minlength=U * G * S)
    return sums.reshape(U, G, S, D), counts.reshape(U, G, S)


def run_liana_biv(a, meta, lr, jobs: int) -> np.ndarray:
    """Receiver-type score V[u, g, r, d]: mean over the subset's cells of type r of the
    program-summed local score (NaN where the type has < MIN_CELLS cells)."""
    b = normalised(a, log=True)
    b.obsm["spatial"] = np.asarray(a.obsm["spatial"], dtype=np.float64)
    slide = b.obs["slide"].astype(str).to_numpy()
    U, G, S = meta["n_units"], meta["n_groups"], len(meta["type_names"])
    sums = np.zeros((U, G, S, len(meta["program_names"])))
    counts = np.zeros((U, G, S))
    with ProcessPoolExecutor(jobs) as ex:
        for s_, c_ in ex.map(liana_biv_slide, [(b[slide == s].copy(), lr, meta)
                                               for s in np.unique(slide)]):
            sums += s_
            counts += c_
    with np.errstate(invalid="ignore", divide="ignore"):
        V = sums / counts[..., None]
    V[counts < MIN_CELLS] = np.nan
    return V


def native_groupwise(fn, a, meta, lr, jobs: int) -> np.ndarray:
    U, G, S = meta["n_units"], meta["n_groups"], len(meta["type_names"])
    D = len(meta["program_names"])
    V = np.full((U, G, S, S, D), np.nan)
    tasks = [(u, g, idx) for u, g, idx in subsets(a, meta) if len(idx)]
    with ProcessPoolExecutor(jobs) as ex:
        futs = {(u, g): ex.submit(fn, (a[idx].copy(), lr, meta["type_names"]))
                for u, g, idx in tasks}
        for (u, g), f in futs.items():
            V[u, g] = f.result()
    return V


# COMMOT --------------------------------------------------------------------------------------
def commot_slide(args):
    """Pathway transport matrices of one slide -> (plug-in edge scores, native V rows)."""
    import commot as ct

    b, lr, meta, src, dst_sets = args
    src = np.array(src, dtype=np.int64)
    dst_sets = {k: np.array(v, dtype=np.int64) for k, v in dst_sets.items()}
    df = lr[["ligand", "receptor", "pathway"]].copy()
    ct.tl.spatial_communication(b, database_name="bench", df_ligrec=df,
                                dis_thr=meta["contact_range_um"], heteromeric=False,
                                pathway_sum=True)
    empty = sparse.csr_matrix((b.n_obs, b.n_obs))
    mats = [sparse.csr_matrix(b.obsp[f"commot-bench-{p}"]) if f"commot-bench-{p}" in b.obsp
            else empty for p in meta["program_names"]]
    plug = {k: np.stack([np.asarray(M[src, d_]).ravel() for M in mats], 1).astype(np.float32)
            for k, d_ in dst_sets.items()}
    S = len(meta["type_names"])
    ct_idx = b.obs["cell_type_index"].to_numpy()
    unit, grp = b.obs["unit"].to_numpy(), b.obs["group"].to_numpy()
    nat = {}
    for u in np.unique(unit):
        for g in range(meta["n_groups"]):
            m = (unit == u) & (grp == g)
            if not m.any():
                continue
            V = np.stack([commot_cluster(M, ct_idx, m, S) for M in mats], -1)
            V[~type_mask(ct_idx[m], S)] = np.nan
            nat[(int(u), g)] = V
    return plug, nat


def commot_cluster(M, ct_idx, m, S) -> np.ndarray:
    """commot.tools summarize_cluster restricted to the cells in mask m: entry (s, r) is the mean
    of M over all (sender of type s, receiver of type r) cell pairs, zeros included."""
    idx = np.flatnonzero(m)
    sub = sparse.csr_matrix(M)[idx][:, idx]
    P = sparse.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), ct_idx[idx])),
                          shape=(len(idx), S))
    tot = np.asarray((P.T @ sub @ P).todense())
    n = np.bincount(ct_idx[idx], minlength=S).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tot / (n[:, None] * n[None, :])


def run_commot(a, meta, lr, edges, jobs: int):
    b = normalised(a, log=True)
    slide = b.obs["slide"].astype(str).to_numpy()
    E, D = len(edges["src"]), len(meta["program_names"])
    U, G, S = meta["n_units"], meta["n_groups"], len(meta["type_names"])
    plug = {k: np.zeros((E, D), np.float32) for k in ("real", "null_local", "null_local2")}
    V = np.full((U, G, S, S, D), np.nan)
    keys = {"real": "dst", "null_local": "nl_dst", "null_local2": "nl2_dst"}
    tasks = []
    for s in np.unique(slide):
        idx = np.flatnonzero(slide == s)
        loc = np.full(len(slide), -1)
        loc[idx] = np.arange(len(idx))
        e = np.flatnonzero(slide[edges["src"]] == s)
        dsts = {k: loc[edges[v][e]] for k, v in keys.items()}
        if any((d < 0).any() for d in dsts.values()):
            raise ValueError(f"slide {s}: edge receiver outside the slide")
        tasks.append((e, (b[idx].copy(), lr, meta, loc[edges["src"][e]], dsts)))
    with ProcessPoolExecutor(jobs) as ex:
        futs = [(e, ex.submit(commot_slide, t)) for e, t in tasks]
        for e, f in futs:
            p, nat = f.result()
            for k in plug:
                plug[k][e] = p[k]
            for (u, g), v in nat.items():
                V[u, g] = v
    return V, plug


def run_harmonics(a, meta) -> pd.DataFrame:
    """Harmonics cci_enrichment_test as published (Delaunay graph per slide minus the longest
    1% of edges, Fisher two-sided, B-Y FDR 0.05, call = enriched with log2FC >= 1 and >= 1% of
    the niche's edges), with the cache's niche groups as niches; cell types and coordinates
    only."""
    import anndata as ad
    from Harmonics.hypo_test import cci_enrichment_test

    slide = a.obs["slide"].astype(str).to_numpy()
    obs = pd.DataFrame({"niche": np.asarray(meta["group_names"])[a.obs["group"].to_numpy()],
                        "cell_type": a.obs["cell_type"].astype(str).to_numpy()},
                       index=a.obs_names)
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    adatas = []
    for s in np.unique(slide):
        m = slide == s
        b = ad.AnnData(obs=obs[m].reset_index(drop=True))
        b.obsm["spatial"] = xy[m]
        adatas.append(b)
    df, *_ = cci_enrichment_test(adatas, niche_key="niche", ct_key="cell_type",
                                 spatial_key="spatial", cut_percentage=HARMONICS_CUT,
                                 method="fisher", alpha=0.05, fdr_method="fdr_by",
                                 log2fc_threshold=1, prop_threshold=0.01, verbose=False)
    return df


def collect_cellchat(meta, out: Path) -> np.ndarray:
    """native_long.csv.gz from bench_ccc_cellchat.R -> V (NaN for unwritten subsets/types)."""
    U, G, S = meta["n_units"], meta["n_groups"], len(meta["type_names"])
    V = np.full((U, G, S, S, len(meta["program_names"])), np.nan)
    df = pd.read_csv(out / "native_long.csv.gz")
    if df.duplicated(["u", "g", "s", "r", "d"]).any():
        raise ValueError("duplicated CellChat rows")
    V[df.u, df.g, df.s, df.r, df.d] = df.value
    return V


def run_model_free(a, meta, lr, edges):
    sys.path.insert(0, str(HERE))
    import condition_study as cs

    var = list(a.var_names)
    nL = sum(v.startswith("L.") for v in var)
    li = {v: i for i, v in enumerate(var[:nL])}
    ri = {v: i for i, v in enumerate(var[nL:])}
    lib = a.obs["lib"].to_numpy()
    Ln, Rn = cs.normalise(a.X[:, :nL], lib), cs.normalise(a.X[:, nL:], lib)
    lig = np.array([li[x] for x in lr.ligand])
    rec = np.array([ri[x] for x in lr.receptor])
    progs = [np.flatnonzero(lr.program.to_numpy() == d) for d in range(int(lr.program.max()) + 1)]
    return {k: cs.mf_edge_scores(Ln, Rn, edges["src"], edges[v], lig, rec, progs)
            for k, v in (("real", "dst"), ("null_local", "nl_dst"), ("null_local2", "nl2_dst"))}


# ----------------------------------------------------------------------------- driver
def run(run_name: str, tool: str, jobs: int, cache: Path = CACHE, scores: Path = SCORES):
    t0 = time.time()
    if tool == "cellchat":
        meta = json.loads((cache / run_name / "meta.json").read_text())
        out = scores / run_name / tool
        np.savez_compressed(out / "native.npz", V=collect_cellchat(meta, out))
        info = json.loads((out / "info_r.json").read_text())
        if info["cache_md5"] != meta["md5"]:
            raise ValueError("CellChat scores were computed on a different cache")
        (out / "info.json").write_text(json.dumps(info, indent=1))
        logger.info("%s cellchat collected", run_name)
        return
    meta, a, lr, edges = load(cache / run_name)
    out = scores / run_name / tool
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    params = {"MIN_CELLS": MIN_CELLS, "NORM_TARGET": NORM_TARGET, "SEED": SEED}
    if tool == "cpdb":
        params.update(CPDB_PERMS=CPDB_PERMS, CPDB_THRESHOLD=CPDB_THRESHOLD, CPDB_ALPHA=CPDB_ALPHA)
        np.savez_compressed(out / "native.npz",
                            V=native_groupwise(cpdb_subset, normalised(a, log=False), meta, lr,
                                               jobs))
        pkgs = ("squidpy",)
    elif tool == "liana":
        params.update(LIANA_EXPR_PROP=LIANA_EXPR_PROP, LIANA_PERMS=LIANA_PERMS)
        np.savez_compressed(out / "native.npz",
                            V=native_groupwise(liana_subset, normalised(a, log=True), meta, lr,
                                               jobs))
        pkgs = ("liana",)
    elif tool == "liana_biv":
        params.update(bandwidth=meta["contact_range_um"], LIANA_BIV_CUTOFF=LIANA_BIV_CUTOFF,
                      LIANA_BIV_NZ_PROP=LIANA_BIV_NZ_PROP, local_name="cosine", set_diag=True)
        np.savez_compressed(out / "native_recv.npz", V=run_liana_biv(a, meta, lr, jobs))
        pkgs = ("liana",)
    elif tool == "commot":
        params.update(dis_thr=meta["contact_range_um"], heteromeric=False)
        V, plug = run_commot(a, meta, lr, edges, jobs)
        np.savez_compressed(out / "native.npz", V=V)
        np.savez_compressed(out / "plugin.npz", **plug)
        pkgs = ("commot",)
    elif tool == "model_free":
        np.savez_compressed(out / "plugin.npz", **run_model_free(a, meta, lr, edges))
        pkgs = ()
    elif tool == "harmonics":
        params.update(cut_percentage=HARMONICS_CUT, method="fisher", fdr_method="fdr_by",
                      alpha=0.05, log2fc_threshold=1, prop_threshold=0.01)
        run_harmonics(a, meta).to_csv(out / "adjacency.csv.gz", index=False)
        pkgs = ("harmonics_bio",)
    else:
        raise ValueError(tool)
    info = {"tool": tool, "run": run_name, "params": params, "cache_md5": meta["md5"],
            "n_cells_zero_lib": int((a.obs["lib"].to_numpy() <= 0).sum()),
            "versions": {p: version(p) for p in pkgs + ("numpy", "scipy", "anndata")},
            "runtime_s": round(time.time() - t0, 1), "jobs": jobs,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    logger.info("%s %s done in %.0fs", run_name, tool, info["runtime_s"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tool", choices=TOOLS, required=True)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--scores", type=Path, default=SCORES)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.run, args.tool, args.jobs, args.cache, args.scores)


if __name__ == "__main__":
    main()
