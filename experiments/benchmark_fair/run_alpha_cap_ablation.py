#!/usr/bin/env python
"""Deconvolution ablation of the per-spot prior weight cap (NOT canonical unless it wins).

The canonical per-spot weight alpha_i = 199 * (0.8 + 0.2 * confidence_i) multiplies the
cross-entropy between the topic prior and theta; the ELBO term it competes with scales with
the spot's counts. Candidate universal rule (motivated by sparse SeedTopic-CCC edge
documents, ~6 counts): never weigh the prior more than the counts the spot observes.

  canonical  alpha_i                                   (current canonical)
  cap_total  min(alpha_i, total counts of spot i)
  cap_lik    min(alpha_i, counts of spot i on the likelihood features: the union of the seed
             genes, the only features in the likelihood at wt_fusion_top_seed = 1)

Everything else is run_rep_prior_ablation.run_single with the canonical (representation,
prior) = (idf_lev_seed_spec, standard): same data, seeds, trainer, hyperparameters, metrics
(Hungarian, 6 metrics). Only compute_per_spot_alpha is wrapped (the cap is applied after the
canonical formula) and results / outputs go to separate per-mode locations. The universal
choice is made by average rank over all datasets and metrics (--analyze).

Usage:
  python run_alpha_cap_ablation.py --show
  python run_alpha_cap_ablation.py --idx N      # 0..11
  python run_alpha_cap_ablation.py --analyze
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from experiments.benchmark_fair import run_rep_prior_ablation as rra  # noqa: E402

logger = logging.getLogger("alpha_cap_ablation")
MODES = ["canonical", "cap_total", "cap_lik"]
REP, PRIOR = "idf_lev_seed_spec", "standard"
OUT = HERE / "alpha_cap_ablation"
MATRIX = [{"mode": m, "dataset": ds} for m in MODES for ds in rra.DATASETS]
METRICS = ["f1", "precision", "recall", "AMI", "ARI", "AUPRC"]
assert len(MATRIX) == 12


def spot_counts(ds: str, mode: str) -> np.ndarray:
    """Counts per spot exactly as run_single sees the data (var_names_make_unique)."""
    import scanpy as sc
    from scipy.sparse import issparse
    adata = sc.read_h5ad(str(rra.PROCESSED_DIR / ds / "spatial_adata.h5ad"))
    adata.var_names_make_unique()
    X = adata.X
    if mode == "cap_lik":
        seeds = json.loads((rra.PROCESSED_DIR / ds / "seeds.json").read_text())
        genes = {g for r in seeds.values() for g in r.get("features", r.get("genes", []))}
        missing = genes - set(adata.var_names)
        if missing:
            raise ValueError(f"seed genes missing from {ds}: {sorted(missing)[:10]}")
        X = X[:, np.isin(adata.var_names, sorted(genes))]
    n = np.asarray(X.sum(1)).ravel() if issparse(X) else X.sum(1)
    return np.asarray(n, dtype=np.float32)


def install(mode: str, ds: str):
    rra.RESULTS_PATH = OUT / f"results_{mode}.json"
    rra.OUTPUT_DIR = OUT / "raw_outputs" / mode
    if mode == "canonical":
        return
    counts = spot_counts(ds, mode)
    orig = rra.compute_per_spot_alpha

    def capped(topic_prior, base_alpha, floor=0.1):
        alpha, conf = orig(topic_prior, base_alpha, floor=floor)
        if len(alpha) != len(counts):
            raise RuntimeError(f"{len(alpha)} spots in the prior vs {len(counts)} counts")
        out = np.minimum(alpha, counts).astype(np.float32)
        logger.info(f"  alpha cap ({mode}): {float((out < alpha).mean()):.3f} of spots capped; "
                    f"counts pct 1/50/99 = {np.percentile(counts, [1, 50, 99]).round(1)}")
        return out, conf

    rra.compute_per_spot_alpha = capped


def analyze():
    rows = []
    for m in MODES:
        f = OUT / f"results_{m}.json"
        if not f.exists():
            continue
        for k, r in json.loads(f.read_text()).items():
            if r.get("status") == "ok":
                rows.append({"mode": m, "dataset": r["dataset"], **{x: r["metrics"][x]
                                                                    for x in METRICS},
                             "alpha_mean": r["alpha_stats"]["mean"],
                             "alpha_min": r["alpha_stats"]["min"]})
    if not rows:
        raise SystemExit("no results")
    import pandas as pd
    df = pd.DataFrame(rows)
    for ds in rra.DATASETS:
        d = df[df.dataset == ds]
        print(f"\n## {ds}\n")
        print("| alpha mode | " + " | ".join(METRICS) + " | alpha mean | alpha min |")
        print("|---" * (len(METRICS) + 3) + "|")
        for _, r in d.iterrows():
            print(f"| {r['mode']} | " + " | ".join(f"{r[x]:.4f}" for x in METRICS)
                  + f" | {r.alpha_mean:.1f} | {r.alpha_min:.1f} |")
    complete = df.groupby("mode").dataset.nunique()
    full = complete[complete == len(rra.DATASETS)].index
    ranks = []
    for ds in rra.DATASETS:
        d = df[(df.dataset == ds) & df["mode"].isin(full)]
        for x in METRICS:
            ranks += [{"mode": m, "rank": v} for m, v in
                      zip(d["mode"], d[x].rank(ascending=False, method="average"))]
    avg = pd.DataFrame(ranks).groupby("mode")["rank"].mean().sort_values()
    print("\n## Average rank over all datasets and metrics (modes with all datasets)\n")
    print("| alpha mode | average rank |\n|---|---|")
    for m, v in avg.items():
        print(f"| {m} | {v:.3f} |")
    (OUT / "summary.json").write_text(json.dumps(
        {"rows": rows, "average_rank": avg.to_dict(), "complete_modes": list(full)}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx", type=int)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.analyze:
        analyze()
    elif a.idx is not None:
        cfg = MATRIX[a.idx]
        logger.info(f"alpha cap ablation idx={a.idx} {cfg}")
        install(cfg["mode"], cfg["dataset"])
        rra.run_single({"dataset": cfg["dataset"], "representation": REP, "prior_mode": PRIOR})
    else:
        for i, c in enumerate(MATRIX):
            print(i, c)


if __name__ == "__main__":
    main()
