#!/usr/bin/env python3
"""Stage 2 Simulation Parity Validation for fixed_b3_unseeded (K + 3 unseeded).

Evaluates the single universal K + 3 unseeded SeedTopic architecture across ALL readouts
(simplex, alr, alr_half, alr_eb, alr_med, alr_soft25, logit, zmix, clr × raw & per-slide sp6)
on BOTH simulation benchmarks in seed-major order:
  - Track 2 (GP Table 2.1): 5 scenarios × 3 seeds = 15 runs
  - Track 3 (Pathway Table 2.1): 4 scenarios × 3 seeds = 12 runs

Reuses exact ground-truth generators and evaluation functions from `run_gp_benchmark.py`
and `run_pathway_sim.py` with zero divergence. Saves raw theta arrays for zero-retraining reuse.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GP_DIR = REPO / "experiments" / "gene_programs"
PW_DIR = REPO / "experiments" / "pathways"
for p in (REPO, GP_DIR, PW_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_kb_universal as kbu
import gp_baselines as gpb
import run_gp_benchmark as rgp
import run_pathway_sim as rpw_sim
import sim_gp_generator as gen

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("sim_parity_b3")


def _compute_beta_loadings(X_dense: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Canonical correlation between readout usage U [N, K] and log1p-normalized expression [N, G]."""
    lib = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense / lib * 1e4)
    X_c = X_log - X_log.mean(axis=0, keepdims=True)
    X_sd = np.maximum(np.sqrt((X_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    T_c = U - U.mean(axis=0, keepdims=True)
    T_sd = np.maximum(np.sqrt((T_c ** 2).mean(axis=0, keepdims=True)), 1e-8)
    return ((T_c / T_sd).T @ (X_c / X_sd) / max(X_dense.shape[0], 1)).astype(np.float32)


def _write_summary(out_dir: Path, track: str, scenarios: tuple[str, ...]) -> Path:
    rows = []
    for p in sorted(out_dir.glob("runs/*/metrics.json")):
        doc = json.loads(p.read_text())
        for r in doc["rows"]:
            r2 = dict(r)
            r2["seed"] = doc["seed"]
            rows.append(r2)
    md_path = out_dir / f"SIM_PARITY_B3_{track.upper()}.md"
    if not rows:
        return md_path
    df = pd.DataFrame(rows)
    lines = [f"# Stage 2 Simulation Parity — `fixed_b3_unseeded` ($K+3$) [{track.upper()}]\n"]
    for scen in scenarios:
        sub = df[df["scenario"] == scen]
        if sub.empty:
            continue
        lines.append(f"## `{scen}` (n_seeds={sub['seed'].nunique()})\n")
        if track == "gp":
            cols = ["F1", "AUPRC", "Pearson", "Spearman", "AMI", "ARI"]
            if scen == "gp_seed_drop_50":
                cols += ["beta_auprc", "beta_ndcg", "beta_recall20"]
            if scen in ("gp_diff_case_ctrl", "gp_null"):
                cols += ["diff_power", "diff_fdp"]
        else:
            cols = ["F1", "AUPRC", "Pearson", "Spearman"]
            if scen == "pw_drop50":
                cols += ["beta_auprc", "beta_ndcg", "beta_recall20"]
            if scen == "pw_diff_case_ctrl":
                cols += ["diff_power", "diff_fdp"]
        lines.append("| Variant | " + " | ".join(cols) + " |")
        lines.append("|---|" + "|".join(["---"] * len(cols)) + "|")
        for m, g in sub.groupby("method", sort=False):
            vals = [f"`{m}`"]
            for c in cols:
                s = g[c].dropna()
                vals.append(f"{s.mean():.3f} ± {s.std(ddof=1) if len(s) > 1 else 0.0:.3f}" if not s.empty else "NaN")
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    md_path.write_text("\n".join(lines) + "\n")
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["gp", "pathways"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--mode", default="fixed_b3_unseeded")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-epochs", type=int, default=gpb.CANONICAL_ST["n_epochs"])
    ap.add_argument("--signed-prior", action="store_true", help="Use signed W_obs for pathway simulation prior")
    ap.add_argument("--sgcn", action="store_true", help="STAMP-style 1-hop per-slide k=6 SGCN aggregation on encoder input and prior")
    ap.add_argument(
        "--bg-logit", type=str, default="0.0",
        help="Prior logit offset for unseeded background topics (float e.g. '0.0', '2.0', or 'auto'/'analytic')",
    )
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "thetas").mkdir(parents=True, exist_ok=True)
    scenarios = gen.SCENARIOS if a.track == "gp" else rpw_sim.SCENARIOS

    # Seed-major order (all scenarios for seed 0, then seed 1, then seed 2)
    for seed in a.seeds:
        for scen in scenarios:
            rd = a.out / "runs" / f"{scen}_s{seed}"
            rd.mkdir(parents=True, exist_ok=True)
            mpath = rd / "metrics.json"
            if mpath.exists():
                logger.info("Skipping completed %s", mpath)
                continue

            logger.info("[%s] mode=%s scenario=%s seed=%d", a.track, a.mode, scen, seed)
            if a.track == "gp":
                sim = gen.simulate(scen, seed)
                adata = ad.AnnData(
                    X=sim.X.astype(np.float32),
                    obs=pd.DataFrame({
                        "cell_type": [sim.type_names[i] for i in sim.ct],
                        "unit": sim.unit,
                        "group": sim.group,
                        "slide": sim.slide,
                    }),
                    var=pd.DataFrame(index=sim.gene_names),
                )
                adata.obsm["spatial"] = sim.coords.copy()
                seeds_dict = sim.seeds_dict
                W_obs = None
            else:
                sim = rpw_sim.simulate_pathways(scen, seed=seed)
                adata = sim["adata"]
                seeds_dict = sim["seeds_dict"]
                W_obs = sim["W_obs"]

            X_dense = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
            B, results, theta_raw = kbu.fit_kb_and_readouts(
                adata, seeds_dict, mode=a.mode, device=a.device, n_epochs=a.n_epochs,
                W_prior=(W_obs if (a.signed_prior and W_obs is not None) else None),
                sgcn=a.sgcn,
                bg_logit=a.bg_logit,
            )
            np.save(a.out / "thetas" / f"theta_{a.mode}_{scen}_s{seed}.npy", theta_raw)

            rows = []
            for res in results:
                res.loadings = _compute_beta_loadings(X_dense, res.usage)
                if a.track == "gp":
                    row = rgp.evaluate_gp_result(res, sim)
                else:
                    row = rpw_sim.evaluate_pathway_sim(res, sim, scen)
                row["B"] = B
                rows.append(row)

            tmp = mpath.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({
                "track": a.track, "mode": a.mode, "scenario": scen, "seed": seed,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows,
            }, indent=2))
            tmp.replace(mpath)
            md = _write_summary(a.out, a.track, scenarios)
            logger.info("Saved %s and %s", mpath, md)


if __name__ == "__main__":
    main()
