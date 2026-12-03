"""Niche-contrast tests on published-method scores (bench_ccc.py); seededntm environment.

Two modes, the statistics of niche_contact_v3.py in both (one-sample t over units, >= MIN_UNITS,
BH per tool and mode, call at q < FDR_CALL = 0.05, truth and evaluation as niche_contact_study):

  plugin   per-edge program scores on real edges and both decoy sets
           (bench_ccc_scores/<run>/<tool>/plugin.npz: real, null_local, null_local2, each E x D)
           -> condition_study.components -> C and C_nc niche contrasts (exactly the path of
           seedtopic and model_free).
  native   the tool's own sender type x receiver type x program score per unit and group
           (bench_ccc_scores/<run>/<tool>/native.npz: V, U x G x S x S x D, NaN where the tool
           gives no score) -> Delta = log(V_niche + eps) - log(V_ref + eps),
           eps_d = EPS_FRAC x mean of finite V[..., d]. No decoy control: the tool's score is
           tested as the authors report it.
  native_recv  receiver-type score V[u, g, r, d] of non-directional tools (native_recv.npz),
           same log contrast; rows carry s = -1. Truth: the true cell's (receiver type,
           program) is true; rows whose type is a true cell's sender or receiver type are
           affected; every other call is false.
  adjacency  Harmonics cell type adjacency enrichment (adjacency.csv.gz) with the authors'
           own calls (no t-test over units, no BH here); rows are unordered type pairs
           (s = max, r = min, d = -1). Truth: the true cell's unordered pair is true; pairs
           containing its sender or receiver type are affected.

Outputs: results_bench_ccc/<run>/<tool>_<mode>/{tests.csv.gz, summary.json}

Usage:
  python experiments/cellpair/bench_ccc_analyse.py --run sim_contact_16_s10 --tool commot --mode plugin
"""
from __future__ import annotations

import argparse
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
import niche_contact_study as ncs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import niche_study as ns  # noqa: E402
from build_edges import git_commit  # noqa: E402

logger = logging.getLogger("bench_ccc_analyse")
CACHE = HERE / "bench_ccc_cache"
SCORES = HERE / "bench_ccc_scores"
OUT = HERE / "results_bench_ccc"
MODES = ("plugin", "native", "native_recv", "adjacency")


def load_cache(run_dir: Path):
    import anndata as ad

    meta = json.loads((run_dir / "meta.json").read_text())
    obs = ad.read_h5ad(run_dir / "cells.h5ad", backed="r").obs
    e = np.load(run_dir / "edges.npz")
    return meta, obs, {k: e[k] for k in e.files}


def plugin_tests(meta, obs, edges, sc: dict) -> pd.DataFrame:
    ct = obs["cell_type_index"].to_numpy()
    unit = obs["unit"].to_numpy()
    group = obs["group"].to_numpy()
    if (unit < 0).any():
        raise ValueError("cache contains cells of units that are not analysed")
    U, G, S = meta["n_units"], meta["n_groups"], len(meta["type_names"])
    D = len(meta["program_names"])
    for k in ("real", "null_local", "null_local2"):
        if sc[k].shape != (len(edges["src"]), D):
            raise ValueError(f"plugin {k} shape {sc[k].shape} != {(len(edges['src']), D)}")
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    if (eps <= 0).any():
        raise ValueError(f"program with zero mean real score: {eps.tolist()}")
    gu = unit * G + group
    comp = cs.components(sc["real"], sc["null_local"], sc["null_local2"], edges["src"],
                         edges["dst"], ct, gu, S, U * G, eps)
    return ns.niche_tests(comp, U, G, meta["niches"], meta["ref"], cs.MIN_UNITS)


def log_niche_tests(meta, V: np.ndarray) -> list[dict]:
    """Per niche: one-sample tests of log(V_niche + eps) - log(V_ref + eps) over units,
    flattened over V's trailing axes."""
    U, D = meta["n_units"], len(meta["program_names"])
    fin = np.isfinite(V)
    eps = np.array([cs.EPS_FRAC * V[..., d][fin[..., d]].mean() if fin[..., d].any() else np.nan
                    for d in range(D)])
    bad = ~(eps > 0)
    if bad.all():
        raise ValueError("no program has a positive mean native score")
    W = np.log(np.where(fin, np.maximum(V, 0), np.nan) + np.where(bad, np.nan, eps))
    return [(k, ns.one_sample((W[:, k] - W[:, meta["ref"]]).reshape(U, -1), cs.MIN_UNITS))
            for k in meta["niches"]]


def native_recv_tests(meta, V: np.ndarray) -> pd.DataFrame:
    """Receiver-type scores V[u, g, r, d] (tools without a sender type); rows have s = -1."""
    U, G, S = meta["n_units"], meta["n_groups"], len(meta["type_names"])
    D = len(meta["program_names"])
    if V.shape != (U, G, S, D):
        raise ValueError(f"native_recv V shape {V.shape} != {(U, G, S, D)}")
    r_, d_ = np.unravel_index(np.arange(S * D), (S, D))
    frames = []
    for k, r in log_niche_tests(meta, V):
        f = pd.DataFrame({"analysis": "N", "component": "C", "niche": k, "s": -1, "r": r_,
                          "d": d_, "n_units": r["n"], "effect": r["effect"], "t": r["t"],
                          "p": r["p"]})
        frames.append(f[r["tested"]])
    return pd.concat(frames, ignore_index=True)


def recv_truth(meta, key: str) -> tuple[set, set]:
    """Receiver-type truth: (-1, r, d) of the true cells is true; any (-1, r', d') with r' a
    sender or receiver type of a true cell is affected."""
    true, _ = truth_sets(meta, key)
    t = {(-1, r, d) for _, r, d in true}
    types = {x for s, r, _ in true for x in (s, r)}
    aff = {(-1, r, d) for r in types for d in range(len(meta["program_names"]))} - t
    return t, aff


def adjacency_tests(meta, adj: pd.DataFrame) -> pd.DataFrame:
    """Harmonics rows of the disease niches with the authors' calls; unordered type pairs as
    (s, r) = (max, min) of the cache type indices, d = -1, t = log2 fold change."""
    tid = {n: i for i, n in enumerate(meta["type_names"])}
    names = list(meta["group_names"])
    keep = adj["niche"].isin([names[k] for k in meta["niches"]])
    a = adj[keep]
    i1, i2 = a["ct1"].map(tid).to_numpy(), a["ct2"].map(tid).to_numpy()
    if np.isnan(i1.astype(float)).any() or np.isnan(i2.astype(float)).any():
        raise ValueError("Harmonics returned a cell type not in the cache")
    return pd.DataFrame({"component": "C", "niche": a["niche"].map(names.index).to_numpy(),
                         "s": np.maximum(i1, i2), "r": np.minimum(i1, i2), "d": -1,
                         "n_units": np.nan, "effect": a["log2fc"].to_numpy(),
                         "t": a["log2fc"].to_numpy(), "p": a["p-value"].to_numpy(),
                         "q": a["q-value"].to_numpy(), "call": a["enrichment"].to_numpy(bool)})


def adjacency_truth(meta, key: str) -> tuple[set, set]:
    """Unordered type-pair truth: the true cells' pairs are true; pairs containing a true
    cell's sender or receiver type are affected."""
    true, _ = truth_sets(meta, key)
    t = {(max(s, r), min(s, r), -1) for s, r, _ in true}
    types = {x for s, r, _ in true for x in (s, r)}
    S = len(meta["type_names"])
    aff = {(max(i, j), min(i, j), -1) for i in types for j in range(S)} - t
    return t, aff


def native_tests(meta, V: np.ndarray) -> pd.DataFrame:
    U, G, S = meta["n_units"], meta["n_groups"], len(meta["type_names"])
    D = len(meta["program_names"])
    if V.shape != (U, G, S, S, D):
        raise ValueError(f"native V shape {V.shape} != {(U, G, S, S, D)}")
    fin = np.isfinite(V)
    eps = np.array([cs.EPS_FRAC * V[..., d][fin[..., d]].mean() if fin[..., d].any() else np.nan
                    for d in range(D)])
    bad = ~(eps > 0)
    if bad.all():
        raise ValueError("no program has a positive mean native score")
    W = np.log(np.where(fin, np.maximum(V, 0), np.nan) + np.where(bad, np.nan, eps))
    frames = []
    for k in meta["niches"]:
        r = ns.one_sample((W[:, k] - W[:, meta["ref"]]).reshape(U, -1), cs.MIN_UNITS)
        s_, r_, d_ = ns.cells_index((S, S, D), "C")
        f = pd.DataFrame({"analysis": "N", "component": "C", "niche": k, "s": s_, "r": r_,
                          "d": d_, "n_units": r["n"], "effect": r["effect"], "t": r["t"],
                          "p": r["p"]})
        frames.append(f[r["tested"]])
    return pd.concat(frames, ignore_index=True)


def truth_sets(meta, key: str) -> tuple[set, set]:
    t = meta[key]
    return {tuple(x) for x in t["true"]}, {tuple(x) for x in t["affected"]}


def analyse(run: str, tool: str, mode: str, cache: Path = CACHE, scores: Path = SCORES,
            out_root: Path = OUT) -> dict:
    t0 = time.time()
    meta, obs, edges = load_cache(cache / run)
    if mode == "adjacency":
        df = adjacency_tests(meta, pd.read_csv(scores / run / tool / "adjacency.csv.gz"))
        df.insert(0, "estimator", f"{tool}_{mode}")
    else:
        z = np.load(scores / run / tool / f"{mode}.npz")
        if mode == "plugin":
            df = plugin_tests(meta, obs, edges, {k: z[k] for k in ("real", "null_local",
                                                                   "null_local2")})
        elif mode == "native":
            df = native_tests(meta, z["V"])
        else:
            df = native_recv_tests(meta, z["V"])
        df.insert(0, "estimator", f"{tool}_{mode}")
        df = v3.contact_table(df)
    truth = {"native_recv": recv_truth, "adjacency": adjacency_truth}.get(mode, truth_sets)
    out = out_root / run / f"{tool}_{mode}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    df.to_csv(out / "tests.csv.gz", index=False, float_format="%.6g")
    tool_info = json.loads((scores / run / tool / "info.json").read_text())
    s = {"run": run, "tool": tool, "mode": mode, "n_tests_C": int((df.component == "C").sum()),
         "n_calls_C": int(df.loc[df.component == "C", "call"].sum()),
         "n_tests_C_nc": int((df.component == "C_nc").sum()),
         "n_calls_C_nc": int(df.loc[df.component == "C_nc", "call"].sum()),
         "FDR_CALL": v3.FDR_CALL, "MIN_UNITS": cs.MIN_UNITS, "EPS_FRAC": cs.EPS_FRAC,
         "cache_md5": meta["md5"], "tool_info": tool_info, "git_commit": git_commit(),
         "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "runtime_s": round(time.time() - t0, 1)}
    if meta["kind"] == "sim":
        s["info"] = {"scenario": meta["scenario"], "seed": meta["seed"],
                     "type_pairs": meta["type_pairs"]}
        s["evaluation"] = ncs.evaluate(df, truth(meta, "truth_C"))
        xt, _ = truth(meta, "truth_X")
        g = df[(df.component == "C") & df.call]
        s["evaluation"]["n_calls_expression_true"] = int(sum(
            (a, b, c) in xt for a, b, c in zip(g.s, g.r, g.d)))
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=lambda o: (
        o.tolist() if isinstance(o, np.ndarray) else int(o) if isinstance(o, np.integer)
        else float(o) if isinstance(o, np.floating) else str(o))))
    logger.info("%s %s_%s: %s", run, tool, mode, s.get("evaluation", s["n_calls_C"]))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    analyse(args.run, args.tool, args.mode, args.cache, args.scores, args.out)


if __name__ == "__main__":
    main()
