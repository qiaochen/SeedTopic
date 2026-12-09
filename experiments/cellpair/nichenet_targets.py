"""Validation V3: do receivers of a program up-regulate its ligands' downstream targets?

Program target set (per objective, from the real-edge fit):
  ligand weight  w_l = sum_p psi_dp A_L[l, p]
  target weight  t_g = sum_l w_l * NicheNet v2 regulatory potential(l, g), over each
                 ligand's top-250 targets (ligand units split on "_" into genes)
  target set     top N_TARGETS genes by t_g that are measured and are not any LR gene
                 (so the targets cannot be the counts the model reconstructs)
Target score per cell: mean of per-gene z-scored log1p(CP10k) over the target set.

Statistic r: Spearman(receiver usage of the program, target score) within each cell
type with >= MIN_CELLS cells, cell-count weighted mean. Reported for receiver usage
from the real, null and null_local fits (same target set), and against N_RANDOM random
gene sets with the target set's expression-decile composition (z and empirical p).

Outputs: results_ccc/validation/{tag}/nichenet_targets.csv

Usage:
  python experiments/cellpair/nichenet_targets.py --tag hcc_pd1
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_edges import git_commit  # noqa: E402
from lr_db import file_md5  # noqa: E402

logger = logging.getLogger("nichenet_targets")
HERE = Path(__file__).resolve().parent
RES = HERE / "results_ccc"
PROCESSED = HERE / "data" / "processed"
NICHENET = HERE / "resources" / "nichenet" / "nichenet_v2_top250_targets.csv.gz"
EDGE_SETS = ["real", "null", "null_local"]
OBJECTIVES = ["cross", "cognate"]
N_TARGETS = 50
MIN_TARGETS = 10
MIN_CELLS = 200
N_RANDOM = 50
RANDOM_SEED = 0


def unit_genes(units) -> set[str]:
    return {g for u in units for g in str(u).split("_")}


def log_norm(X: sp.spmatrix) -> sp.csc_matrix:
    X = sp.csr_matrix(X, dtype=np.float32)
    tot = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / np.maximum(tot, 1.0)) @ X
    X.data = np.log1p(X.data)
    return sp.csc_matrix(X)


def gene_moments(X: sp.csc_matrix) -> tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(X.mean(0)).ravel()
    sq = np.asarray(X.multiply(X).mean(0)).ravel()
    return mu, np.sqrt(np.maximum(sq - mu ** 2, 1e-12))


def set_score(X: sp.csc_matrix, mu, sd, genes: np.ndarray) -> np.ndarray:
    w = 1.0 / (sd[genes] * len(genes))
    return X[:, genes] @ w - float((mu[genes] * w).sum())


def within_type_spearman(a_ranks: list, b: np.ndarray, groups: list) -> float:
    """a_ranks: per-group ranks of the first variable (precomputed)."""
    num, den = 0.0, 0
    for ra, idx in zip(a_ranks, groups):
        rb = rankdata(b[idx])
        ra_c, rb_c = ra - ra.mean(), rb - rb.mean()
        d = np.sqrt((ra_c ** 2).sum() * (rb_c ** 2).sum())
        if d > 0:
            num += len(idx) * float((ra_c * rb_c).sum() / d)
            den += len(idx)
    return num / den if den else float("nan")


def program_targets(psi_row: np.ndarray, A_L: np.ndarray, lig_units, nn: pd.DataFrame,
                    measured: set, lr_genes: set) -> pd.Series:
    w_unit = A_L @ psi_row
    w = {}
    for u, wu in zip(lig_units, w_unit):
        if wu <= 0:
            continue
        genes = str(u).split("_")
        for g in genes:
            w[g] = w.get(g, 0.0) + wu / len(genes)
    sub = nn[nn["ligand"].isin(w)]
    t = (sub["weight"] * sub["ligand"].map(w)).groupby(sub["target"]).sum()
    t = t[t.index.isin(measured) & ~t.index.isin(lr_genes)]
    return t.sort_values(ascending=False).head(N_TARGETS)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model_prefix", default="pair_model",
                    help="fits are read from results_ccc/<model_prefix>_<objective>/<tag>/")
    ap.add_argument("--objectives", nargs="+", default=OBJECTIVES)
    ap.add_argument("--val_name", default="validation",
                    help="outputs go to results_ccc/<val_name>/<tag>/")
    ap.add_argument("--fit_root", type=Path, default=RES,
                    help="root holding the fits and the validation outputs (edges: results_ccc)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    import anndata as ad

    out = args.fit_root / args.val_name / args.tag
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(RES / "edges" / args.tag / "edges.npz", allow_pickle=False)
    prov = json.loads((RES / "edges" / args.tag / "provenance.json").read_text())
    adata = ad.read_h5ad(prov["input_path"])
    if not np.array_equal(np.asarray(adata.obs_names, dtype=str), z["obs_names"]):
        raise ValueError("cells.h5ad and edges.npz cell order differ")
    genes = np.asarray(adata.var_names, dtype=str)
    X = log_norm(adata.X)
    mu, sd = gene_moments(X)
    lig_units, rec_units = z["ligand_units"], z["receptor_units"]
    lr_genes = unit_genes(lig_units) | unit_genes(rec_units)
    expressed = (np.asarray((X > 0).mean(0)).ravel() >= 0.01)
    measured = set(genes[expressed])
    gidx = {g: i for i, g in enumerate(genes)}
    pool = np.array([i for i, g in enumerate(genes) if expressed[i] and g not in lr_genes])
    decile = np.zeros(len(genes), dtype=int)
    decile[pool] = pd.qcut(rankdata(mu[pool]), 10, labels=False)
    nn = pd.read_csv(NICHENET)
    ct = z["celltype"]
    groups = [np.flatnonzero(ct == t) for t in np.unique(ct) if (ct == t).sum() >= MIN_CELLS]
    rng = np.random.default_rng(RANDOM_SEED)
    logger.info("Start %s: cells=%d genes=%d pool=%d lr_genes=%d nichenet_md5=%s git=%s",
                args.tag, X.shape[0], X.shape[1], len(pool), len(lr_genes), file_md5(NICHENET),
                git_commit())

    rows = []
    for obj in args.objectives:
        base = args.fit_root / f"{args.model_prefix}_{obj}" / args.tag
        psi = pd.read_csv(base / "real" / "program_lr_pairs.csv.gz", index_col=0)
        if list(psi.columns) != list(z["pair_names"]):
            raise ValueError(f"{obj}: psi columns differ from edges.npz pair order")
        usage = {}
        for es in EDGE_SETS:
            u = pd.read_csv(base / es / "receiver_usage.csv.gz", index_col=0)
            if not np.array_equal(u.index.to_numpy(dtype=str), z["obs_names"]):
                raise ValueError(f"{obj}/{es}: receiver_usage cell order differs")
            usage[es] = u[psi.index].to_numpy()
        for d, prog in enumerate(psi.index):
            t = program_targets(psi.loc[prog].to_numpy(), z["A_L"], lig_units, nn, measured,
                                lr_genes)
            row = {"dataset": args.tag, "objective": obj, "program": prog,
                   "n_targets": int(len(t)), "top_targets": ";".join(t.index[:10])}
            if len(t) < MIN_TARGETS:
                rows.append(row)
                continue
            tg = np.array([gidx[g] for g in t.index])
            score = set_score(X, mu, sd, tg)
            ranks = {es: [rankdata(usage[es][idx, d]) for idx in groups] for es in EDGE_SETS}
            for es in EDGE_SETS:
                row[f"r_{es}"] = within_type_spearman(ranks[es], score, groups)
            comp = np.bincount(decile[tg], minlength=10)
            rand = []
            for _ in range(N_RANDOM):
                pick = np.concatenate([rng.choice(pool[decile[pool] == q], c, replace=False)
                                       for q, c in enumerate(comp) if c])
                rand.append(within_type_spearman(ranks["real"], set_score(X, mu, sd, pick),
                                                 groups))
            rand = np.asarray(rand)
            row.update({"r_random_mean": float(rand.mean()), "r_random_sd": float(rand.std(ddof=1)),
                        "z_real_vs_random": float((row["r_real"] - rand.mean())
                                                  / max(rand.std(ddof=1), 1e-12)),
                        "p_emp_real_vs_random": float((1 + (rand >= row["r_real"]).sum())
                                                      / (1 + N_RANDOM)),
                        "r_real_minus_null_local": row["r_real"] - row["r_null_local"]})
            rows.append(row)
            logger.info("%s %s %s: r_real=%.4f r_null_local=%.4f z=%.2f", args.tag, obj, prog,
                        row["r_real"], row["r_null_local"], row["z_real_vs_random"])
    pd.DataFrame(rows).to_csv(out / "nichenet_targets.csv", index=False)
    (out / "nichenet_provenance.json").write_text(json.dumps({
        "tag": args.tag, "model_prefix": args.model_prefix,
        "objectives": args.objectives, "git_commit": git_commit(), "nichenet": str(NICHENET),
        "nichenet_md5": file_md5(NICHENET), "n_targets": N_TARGETS, "min_targets": MIN_TARGETS,
        "min_cells": MIN_CELLS, "n_random": N_RANDOM, "random_seed": RANDOM_SEED,
        "n_type_groups": len(groups), "runtime_s": round(time.time() - t0, 1)}, indent=1))
    logger.info("Done %s in %.0fs", args.tag, time.time() - t0)


if __name__ == "__main__":
    main()
