#!/usr/bin/env python3
"""Unified Spatial Gene Program (GP) Benchmark Runner.

Evaluates canonical SeedTopic head-to-head against published GP methods on identical
raw-count spatial AnnData + identical validated seed dictionaries:
  - SeedTopic (`seedtopic`, canonical immutable hyperparameters)
  - ScoreGenes (`score_genes`, scanpy/Seurat AddModuleScore)
  - AUCell (`aucell`)
  - UCell (`ucell`)
  - Unsupervised NMF (`nmf`, Hungarian-matched)
  - NicheCompass (`nichecompass`, Birk et al. Nat Genet 2025 — when installed)
  - Spectra (`spectra`, Kunes et al. Nat Biotech 2023 — when installed)

Reports ALL required metrics:
  - Usage recovery: Pearson r, Spearman rho, RMSE, JSD
  - Classification / dominant GP: F1, Precision, Recall, AMI, ARI, AUPRC
  - Held-out seed gene recovery in learned beta: beta_auprc, beta_ndcg, beta_recall_at_k
  - Spatial coherence: Moran's I on k=6 spatial graph
  - Paired Case-vs-Control differential GP calibration (mCLR + EB t-test + BH q<0.05 + LOPO):
    diff_power, diff_fdp, diff_lopo_power, diff_lopo_fdp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    average_precision_score,
    f1_score,
    ndcg_score,
    precision_score,
    recall_score,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO / "experiments" / "cellpair") not in sys.path:
    sys.path.insert(0, str(REPO / "experiments" / "cellpair"))

import gp_baselines as gpb
import sim_gp_generator as gen

RES_ROOT = HERE / "results_sim_gp"
ALL_METHODS = ("seedtopic", "score_genes", "aucell", "ucell", "nmf", "nichecompass", "spectra")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_gp_bench")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def _row_simplex(M: np.ndarray) -> np.ndarray:
    """Shift non-negative & row-normalize for RMSE / JSD comparison against simplex truth."""
    A = np.asarray(M, dtype=np.float64)
    A = A - np.minimum(A.min(axis=1, keepdims=True), 0.0)
    s = A.sum(axis=1, keepdims=True)
    return np.where(s > 1e-12, A / np.maximum(s, 1e-12), 1.0 / A.shape[1])


def morans_i(values: np.ndarray, coords: np.ndarray, slide: np.ndarray, k: int = 6) -> float:
    """Mean Moran's I across programs on the per-slide kNN spatial graph."""
    N, P = values.shape
    rows, cols = [], []
    for sl in np.unique(slide):
        idx = np.flatnonzero(slide == sl)
        _, nn = cKDTree(coords[idx]).query(coords[idx], k=min(k + 1, len(idx)))
        for j in range(1, nn.shape[1]):
            rows.append(idx)
            cols.append(idx[nn[:, j]])
    src = np.concatenate(rows)
    dst = np.concatenate(cols)
    W_sum = float(len(src))
    if W_sum == 0:
        return float("nan")

    vals = []
    for p in range(P):
        x = values[:, p].astype(np.float64)
        z = x - x.mean()
        denom = float(np.dot(z, z))
        if denom < 1e-12:
            continue
        num = float(np.dot(z[src], z[dst]))
        vals.append((N / W_sum) * (num / denom))
    return float(np.mean(vals)) if vals else float("nan")


def hungarian_align(pred_usage: np.ndarray, true_usage: np.ndarray) -> np.ndarray:
    """Align unsupervised columns (e.g. NMF or unseeded de novo topics) to ground truth by Pearson r."""
    K_pred, K_true = pred_usage.shape[1], true_usage.shape[1]
    C = np.zeros((K_true, K_pred), dtype=np.float64)
    for i in range(K_true):
        for j in range(K_pred):
            if np.std(pred_usage[:, j]) > 1e-12 and np.std(true_usage[:, i]) > 1e-12:
                C[i, j] = pearsonr(true_usage[:, i], pred_usage[:, j])[0]
    r_ind, c_ind = linear_sum_assignment(-C)
    perm = np.full(K_true, -1, dtype=np.int64)
    perm[r_ind] = c_ind
    return perm


def evaluate_gp_result(res: gpb.GPResult, sim: gen.GPSimData) -> dict:
    """Compute all 10+ GP recovery, classification, held-out beta, spatial, and differential metrics."""
    import cellpair_harmonics_study as chs

    P = sim.theta_true.shape[1]
    K_seeded = P - sim.n_unseeded
    usage = res.usage.astype(np.float64)
    loadings = res.loadings.astype(np.float64) if res.loadings is not None else None

    # Align columns: Hungarian ONLY for unsupervised NMF (and for unseeded de novo tail!)
    if res.method == "nmf":
        perm = hungarian_align(usage, sim.theta_true)
        usage_aligned = usage[:, perm]
        loadings_aligned = loadings[perm] if loadings is not None else None
        eval_cols = list(range(P))
    elif sim.n_unseeded > 0 and usage.shape[1] == P:
        # Seeded columns [0:K_seeded] keep exact direct index; align only de novo tail [K_seeded:P]
        perm_tail = hungarian_align(usage[:, K_seeded:], sim.theta_true[:, K_seeded:])
        idx = list(range(K_seeded)) + [K_seeded + int(j) for j in perm_tail]
        usage_aligned = usage[:, idx]
        loadings_aligned = loadings[idx] if loadings is not None else None
        eval_cols = list(range(P))
    else:
        # Fixed scorers only score the seeded programs [0:K_seeded]
        usage_aligned = usage[:, : min(usage.shape[1], P)]
        loadings_aligned = loadings[: min(loadings.shape[0], P)] if loadings is not None else None
        eval_cols = list(range(usage_aligned.shape[1]))

    T = sim.theta_true[:, eval_cols].astype(np.float64)
    U_raw = usage_aligned
    U_prob = _row_simplex(U_raw)
    T_prob = T / np.maximum(T.sum(axis=1, keepdims=True), 1e-12)

    # 1. Continuous usage metrics (Pearson r, Spearman rho, RMSE, JSD)
    pearsons, spearmans = [], []
    for k in range(len(eval_cols)):
        if np.std(U_raw[:, k]) > 1e-12 and np.std(T[:, k]) > 1e-12:
            pearsons.append(float(pearsonr(T[:, k], U_raw[:, k])[0]))
            spearmans.append(float(spearmanr(T[:, k], U_raw[:, k])[0]))
    pearson_mean = float(np.mean(pearsons)) if pearsons else float("nan")
    spearman_mean = float(np.mean(spearmans)) if spearmans else float("nan")
    rmse = float(np.sqrt(np.mean((U_prob - T_prob) ** 2)))
    jsd_vals = [float(jensenshannon(T_prob[i], U_prob[i])) for i in range(0, len(T_prob), max(1, len(T_prob) // 2000))]
    jsd = float(np.nanmean(jsd_vals))

    # 2. Dominant-program classification metrics (all 6 mandatory metrics: AMI, ARI, F1, Prec, Rec, AUPRC)
    # Column z-score both T and U_raw before argmax so simplex, signed, rank, and unconstrained
    # factor methods (NMF, Spectra, NicheCompass) are evaluated on an identical scale.
    T_z = (T - T.mean(axis=0, keepdims=True)) / np.maximum(T.std(axis=0, keepdims=True), 1e-8)
    U_z = (U_raw - U_raw.mean(axis=0, keepdims=True)) / np.maximum(U_raw.std(axis=0, keepdims=True), 1e-8)
    y_true = np.argmax(T_z, axis=1)
    y_pred = np.argmax(U_z, axis=1)
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    ami = float(adjusted_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    auprcs = []
    for k in range(len(eval_cols)):
        yk = (y_true == k).astype(int)
        if yk.sum() > 0 and yk.sum() < len(yk):
            auprcs.append(float(average_precision_score(yk, U_raw[:, k])))
    auprc = float(np.mean(auprcs)) if auprcs else float("nan")

    # 3. De novo unseeded program Pearson r (when n_unseeded > 0)
    denovo_pearson = float("nan")
    if sim.n_unseeded > 0 and len(eval_cols) == P:
        dn_r = [float(pearsonr(T[:, k], U_raw[:, k])[0]) for k in range(K_seeded, P) if np.std(U_raw[:, k]) > 1e-12]
        denovo_pearson = float(np.mean(dn_r)) if dn_r else float("nan")

    # 4. Held-out seed gene recovery in learned beta (AUPRC, nDCG, Recall@20)
    beta_auprc, beta_ndcg, beta_recall20 = float("nan"), float("nan"), float("nan")
    if loadings_aligned is not None and sim.heldout_mask[eval_cols].any():
        b_aups, b_ndcgs, b_recs = [], [], []
        for idx_k, p in enumerate(eval_cols):
            ho = sim.heldout_mask[p]
            if not ho.any():
                continue
            # Evaluate strictly on non-seed genes (exclude genes already given as input seeds!)
            non_seed = ~sim.seed_mask[p]
            y_ho = ho[non_seed].astype(int)
            s_ho = loadings_aligned[idx_k, non_seed]
            if y_ho.sum() > 0 and y_ho.sum() < len(y_ho) and np.isfinite(s_ho).all():
                b_aups.append(float(average_precision_score(y_ho, s_ho)))
                b_ndcgs.append(float(ndcg_score(y_ho[None, :], s_ho[None, :], k=20)))
                top20 = np.argsort(-s_ho)[:20]
                b_recs.append(float(y_ho[top20].sum() / y_ho.sum()))
        if b_aups:
            beta_auprc = float(np.mean(b_aups))
            beta_ndcg = float(np.mean(b_ndcgs))
            beta_recall20 = float(np.mean(b_recs))

    # 5. Spatial coherence (Moran's I)
    mi = morans_i(U_raw, sim.coords, sim.slide, k=gen.K_NEIGHBORS)

    # 6. Paired Case vs Control differential GP test (universal mCLR + EB t-test + BH q<0.05 + LOPO)
    U_pat = sim.params["n_patients"]
    V = np.zeros((U_pat, 2, len(eval_cols)), dtype=np.float64)
    for u in range(U_pat):
        for g in (0, 1):
            m = (sim.unit == u) & (sim.group == g)
            V[u, g] = U_prob[m].mean(axis=0)
    # Median-centered paired log-fold-change (exact mCLR on paired ratio so global simplex scaling cancels)
    eps = 1e-6
    diffs = np.log(V[:, 1] + eps) - np.log(V[:, 0] + eps)
    diffs = diffs - np.nanmedian(diffs, axis=1, keepdims=True)

    mean, _, _, _, _, p_mod, _ = chs.eb_paired_t(diffs)
    q = chs.bh(p_mod)
    called = np.isfinite(p_mod) & (q < 0.05)
    lopo_called = np.zeros(len(eval_cols), dtype=bool)
    for j in np.flatnonzero(called):
        _, holds = chs.lopo_check_1d(diffs[:, j], mean[j])
        lopo_called[j] = holds

    y_d = sim.y_diff[eval_cols]
    is_true = y_d != 0
    correct = called & is_true & (np.sign(mean) == y_d)
    lopo_correct = lopo_called & is_true & (np.sign(mean) == y_d)
    diff_power = float(correct.sum() / is_true.sum()) if is_true.any() else float("nan")
    diff_fdp = float((called.sum() - correct.sum()) / max(int(called.sum()), 1))
    diff_lopo_power = float(lopo_correct.sum() / is_true.sum()) if is_true.any() else float("nan")
    diff_lopo_fdp = float((lopo_called.sum() - lopo_correct.sum()) / max(int(lopo_called.sum()), 1))

    return {
        "scenario": sim.scenario,
        "seed": sim.seed,
        "method": res.method,
        "runtime_s": res.runtime_s,
        "F1": f1,
        "Precision": prec,
        "Recall": rec,
        "AMI": ami,
        "ARI": ari,
        "AUPRC": auprc,
        "Pearson": pearson_mean,
        "Spearman": spearman_mean,
        "RMSE": rmse,
        "JSD": jsd,
        "denovo_pearson": denovo_pearson,
        "beta_auprc": beta_auprc,
        "beta_ndcg": beta_ndcg,
        "beta_recall20": beta_recall20,
        "morans_i": mi,
        "diff_n_calls": int(called.sum()),
        "diff_power": diff_power,
        "diff_fdp": diff_fdp,
        "diff_lopo_power": diff_lopo_power,
        "diff_lopo_fdp": diff_lopo_fdp,
    }


def run_sim_one(
    scenario: str,
    seed: int,
    methods: list[str],
    out_root: Path,
    device: str = "cuda:0",
    n_epochs: int = gpb.CANONICAL_ST["n_epochs"],
    n_patients: int = gen.N_PATIENTS_DEFAULT,
    cells_per_slice: int = gen.CELLS_PER_SLICE_DEFAULT,
) -> Path:
    rd = out_root / "runs" / f"{scenario}_s{seed}"
    sim = gen.simulate(scenario, seed, n_patients=n_patients, cells_per_slice=cells_per_slice)
    gen.save(sim, rd)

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

    seeds_md5 = hashlib.md5(json.dumps(sim.seeds_dict, sort_keys=True).encode()).hexdigest()
    logger.info(
        "GP benchmark start: git=%s scenario=%s seed=%d shape=%s n_programs=%d n_unseeded=%d seeds_md5=%s methods=%s",
        git_commit(), scenario, seed, adata.shape, len(sim.program_names), sim.n_unseeded, seeds_md5, methods,
    )

    rows = []
    for m in methods:
        if m == "seedtopic":
            res = gpb.run_seedtopic(adata, sim.seeds_dict, n_unseeded=sim.n_unseeded, n_epochs=n_epochs, device=device)
        elif m == "score_genes":
            res = gpb.run_score_genes(adata, sim.seeds_dict)
        elif m == "aucell":
            res = gpb.run_aucell(adata, sim.seeds_dict)
        elif m == "ucell":
            res = gpb.run_ucell(adata, sim.seeds_dict)
        elif m == "nmf":
            res = gpb.run_nmf(adata, n_components=len(sim.program_names), seed=seed)
        elif m == "nichecompass":
            res = gpb.run_nichecompass(adata, sim.seeds_dict, n_unseeded=sim.n_unseeded)
        elif m == "spectra":
            res = gpb.run_spectra(adata, sim.seeds_dict, n_unseeded=sim.n_unseeded)
        else:
            raise ValueError(f"Unknown method: {m}")
        row = evaluate_gp_result(res, sim)
        rows.append(row)
        logger.info("  %s: Pearson=%.3f F1=%.3f AUPRC=%.3f beta_auprc=%s diff_pow=%s diff_fdp=%.3f (%.1fs)",
                    m, row["Pearson"], row["F1"], row["AUPRC"],
                    f"{row['beta_auprc']:.3f}" if np.isfinite(row["beta_auprc"]) else "NaN",
                    f"{row['diff_power']:.3f}" if np.isfinite(row["diff_power"]) else "NaN",
                    row["diff_fdp"], row["runtime_s"])

    out_json = rd / "metrics.json"
    out_json.write_text(json.dumps({
        "run": rd.name,
        "git_commit": git_commit(),
        "sim_checksum": sim.checksum(),
        "seeds_md5": seeds_md5,
        "n_epochs": n_epochs,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
    }, indent=2))
    (rd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    return out_json


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=gen.SCENARIOS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=["seedtopic", "score_genes", "aucell", "ucell", "nmf"])
    ap.add_argument("--out", type=Path, default=RES_ROOT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-epochs", type=int, default=gpb.CANONICAL_ST["n_epochs"])
    ap.add_argument("--n-patients", type=int, default=gen.N_PATIENTS_DEFAULT)
    ap.add_argument("--cells-per-slice", type=int, default=gen.CELLS_PER_SLICE_DEFAULT)
    a = ap.parse_args(argv)
    run_sim_one(a.scenario, a.seed, a.methods, a.out, a.device, a.n_epochs, a.n_patients, a.cells_per_slice)


if __name__ == "__main__":
    main()
