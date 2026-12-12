#!/usr/bin/env python3
"""Spatial Signaling Pathway Activity Simulation Benchmark (14 signed pathways × 4 scenarios × 9 methods).

Simulates multi-patient spatial Negative Binomial tissues with 14 overlapping signaling pathways
(matching PROGENy's 14 pathways: EGFR, MAPK, PI3K, JAK-STAT, NFkB, TNFa, TGFb, Hypoxia, p53,
WNT, Estrogen, Androgen, Trail, VEGF), where each pathway has BOTH positive (upregulated) and
negative (downregulated) downstream target genes with continuous signed footprint weights W [G, 14].

Scenarios:
  1. pw_clean          - 14 overlapping signed spatial pathways at 1x depth
  2. pw_sparse_02x     - Same pathways at 0.2x depth (Visium HD / Xenium sparsity)
  3. pw_drop50         - 50% of positive target genes withheld from seeds/footprints (tests beta discovery)
  4. pw_diff_case_ctrl - Paired Case-vs-Control differential signaling (2 up, 2 down, 10 null)
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr, ttest_1samp
from sklearn.metrics import average_precision_score, f1_score, ndcg_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GP_DIR = REPO / "experiments" / "gene_programs"
for p in (REPO, GP_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb
import pathway_baselines as pwb

SCENARIOS = ("pw_clean", "pw_sparse_02x", "pw_drop50", "pw_diff_case_ctrl")
OUT_ROOT = HERE / "results_sim_pathways"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("sim_pathways")


def git_commit() -> str:
    try:
        return subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def simulate_pathways(
    scenario: str,
    seed: int = 0,
    n_patients: int = 6,
    cells_per_slice: int = 1500,
) -> dict:
    """Generate multi-patient spatial NB counts with 14 signed signaling pathways."""
    rng = np.random.default_rng(20000 * SCENARIOS.index(scenario) + seed + 41)
    P = 14
    pw_names = list(pwb.PROGENY_14)
    n_pos_u = 16  # 16 unique + 4 shared positive targets = 20 positive targets/pathway
    n_neg_u = 6   # 6 negative (repressed) targets/pathway
    n_bg = 250
    n_pos_total = P * n_pos_u
    n_neg_total = P * n_neg_u
    G = n_pos_total + n_neg_total + n_bg
    gene_names = (
        [f"PW_POS_{i:03d}" for i in range(n_pos_total)]
        + [f"PW_NEG_{i:03d}" for i in range(n_neg_total)]
        + [f"PW_BG_{i:03d}" for i in range(n_bg)]
    )

    pos_mask = np.zeros((P, G), dtype=bool)
    neg_mask = np.zeros((P, G), dtype=bool)
    W_true = np.zeros((G, P), dtype=np.float64)
    for p in range(P):
        s0 = p * n_pos_u
        pos_mask[p, s0 : s0 + n_pos_u] = True
        # 20% cross-pathway positive target overlap
        nxt1 = ((p + 1) % P) * n_pos_u
        nxt2 = ((p + 2) % P) * n_pos_u
        pos_mask[p, nxt1 : nxt1 + 2] = True
        pos_mask[p, nxt2 + 2 : nxt2 + 4] = True

        n0 = n_pos_total + p * n_neg_u
        neg_mask[p, n0 : n0 + n_neg_u] = True

        W_true[pos_mask[p], p] = rng.lognormal(mean=np.log(2.0), sigma=0.35, size=int(pos_mask[p].sum()))
        W_true[neg_mask[p], p] = -rng.lognormal(mean=np.log(1.4), sigma=0.30, size=int(neg_mask[p].sum()))

    gene_base = rng.lognormal(mean=0.0, sigma=0.40, size=(1, G))
    base_rate = np.full((1, G), 0.12, dtype=np.float64) * gene_base
    # Repressed targets start with higher baseline so repression is observable
    base_rate[0, n_pos_total : n_pos_total + n_neg_total] = 0.65 * gene_base[0, n_pos_total : n_pos_total + n_neg_total]

    depth_scale = 0.20 if scenario == "pw_sparse_02x" else 1.00
    pat_eff = rng.normal(0.0, 0.18, size=(n_patients, G))

    Xs, coords_l, unit_l, grp_l, slide_l, theta_l = [], [], [], [], [], []
    y_diff = np.zeros(P, dtype=np.int8)
    if scenario == "pw_diff_case_ctrl":
        y_diff[1] = 1   # EGFR up
        y_diff[4] = 1   # JAK-STAT up
        y_diff[8] = -1  # TGFb down
        y_diff[13] = -1 # p53 down

    for u in range(n_patients):
        for g in (0, 1):
            coords = rng.uniform(0.0, 1000.0, size=(cells_per_slice, 2))
            xy = coords / 1000.0
            act = np.full((cells_per_slice, P), 0.15, dtype=np.float64)
            # Spatial gradients (0-3) + localized signaling niches (4-13)
            act[:, 0] += 1.8 * np.clip(1.0 - xy[:, 0], 0.0, 1.0) ** 1.5
            act[:, 1] += 1.8 * np.clip(xy[:, 1], 0.0, 1.0) ** 1.5
            act[:, 2] += 2.0 * np.exp(-((np.linalg.norm(xy - 0.5, axis=1) / 0.30) ** 2))
            act[:, 3] += 1.6 * np.clip((xy[:, 0] + xy[:, 1]) / 2.0, 0.0, 1.0) ** 1.5
            for p in range(4, P):
                c = rng.uniform(0.15, 0.85, size=2)
                dist = np.linalg.norm(xy - c[None, :], axis=1)
                act[:, p] += 2.6 * np.exp(-((dist / 0.22) ** 2))

            if scenario == "pw_diff_case_ctrl" and g == 1:
                act[:, 1] *= 2.8
                act[:, 4] *= 2.8
                act[:, 8] *= 0.35
                act[:, 13] *= 0.35

            act *= np.exp(rng.normal(0.0, 0.20, size=act.shape))
            theta_s = act / act.sum(axis=1, keepdims=True)

            # Signed expression modulation: positive lift (Hill-saturated) + negative repression
            pos_lin = theta_s @ np.maximum(W_true.T, 0.0)
            neg_lin = theta_s @ np.maximum(-W_true.T, 0.0)
            rate = base_rate * np.exp(-1.5 * neg_lin) + pos_lin / (1.0 + 0.15 * pos_lin)
            slice_eff = rng.normal(0.0, 0.08, size=(1, G))
            cell_depth = depth_scale * np.exp(rng.normal(0.0, 0.25, size=(cells_per_slice, 1)))
            mu = np.clip(cell_depth * rate * np.exp(pat_eff[u : u + 1] + slice_eff), 1e-6, 1e4)
            X_s = rng.poisson(rng.gamma(shape=5.0, scale=mu / 5.0)).astype(np.int32)

            # Offset spatial coordinates per slice so kNN never bridges slices
            s_idx = u * 2 + g
            coords_off = coords.copy()
            coords_off[:, 0] += float(s_idx * 5000.0)
            Xs.append(X_s)
            coords_l.append(coords_off)
            unit_l.append(np.full(cells_per_slice, u, dtype=np.int64))
            grp_l.append(np.full(cells_per_slice, g, dtype=np.int64))
            slide_l.append(np.full(cells_per_slice, f"P{u}_{'Case' if g else 'Ctrl'}"))
            theta_l.append(theta_s.astype(np.float32))

    adata = ad.AnnData(
        X=np.vstack(Xs).astype(np.float32),
        obs=pd.DataFrame({
            "unit": np.concatenate(unit_l),
            "group": np.concatenate(grp_l),
            "slide": np.concatenate(slide_l),
        }),
        var=pd.DataFrame(index=gene_names),
    )
    adata.obsm["spatial"] = np.vstack(coords_l).astype(np.float32)
    theta_true = np.vstack(theta_l)

    # Build observed seeds & W_obs (withhold 50% of positive targets in pw_drop50)
    W_obs = W_true.copy()
    seeds_dict: dict[str, dict] = {}
    heldout_mask = np.zeros((P, G), dtype=bool)
    seed_mask = np.zeros((P, G), dtype=bool)
    for p, pw in enumerate(pw_names):
        p_idx = np.where(pos_mask[p])[0]
        if scenario == "pw_drop50":
            perm = rng.permutation(len(p_idx))
            keep = np.sort(p_idx[perm[: len(p_idx) // 2]])
            drop = np.sort(p_idx[perm[len(p_idx) // 2 :]])
            seed_mask[p, keep] = True
            heldout_mask[p, drop] = True
            W_obs[drop, p] = 0.0
            seeds_dict[pw] = {"topic_index": p, "genes": [gene_names[i] for i in keep]}
        else:
            seed_mask[p, p_idx] = True
            seeds_dict[pw] = {"topic_index": p, "genes": [gene_names[i] for i in p_idx]}

    return {
        "adata": adata,
        "theta_true": theta_true,
        "seeds_dict": seeds_dict,
        "W_obs": W_obs,
        "pw_names": pw_names,
        "seed_mask": seed_mask,
        "heldout_mask": heldout_mask,
        "y_diff": y_diff,
    }


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order] * m / np.arange(1, m + 1)
    q_ord = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(pvals)
    q[order] = np.clip(q_ord, 0.0, 1.0)
    return q


def evaluate_pathway_sim(res: gpb.GPResult, sim: dict, scenario: str) -> dict:
    U = res.usage.astype(np.float64)
    T = sim["theta_true"].astype(np.float64)
    P = T.shape[1]

    # Per-pathway Pearson & Spearman
    pears, spears = [], []
    for p in range(P):
        r = pearsonr(U[:, p], T[:, p]).statistic if np.std(U[:, p]) > 1e-12 else 0.0
        s = spearmanr(U[:, p], T[:, p]).statistic if np.std(U[:, p]) > 1e-12 else 0.0
        pears.append(0.0 if not np.isfinite(r) else float(r))
        spears.append(0.0 if not np.isfinite(s) else float(s))

    # Dominant pathway F1 & continuous AUPRC (z-scored usage for fair comparison across signed/simplex scales)
    U_z = (U - U.mean(axis=0, keepdims=True)) / np.maximum(U.std(axis=0, keepdims=True), 1e-8)
    T_z = (T - T.mean(axis=0, keepdims=True)) / np.maximum(T.std(axis=0, keepdims=True), 1e-8)
    f1 = float(f1_score(np.argmax(T_z, axis=1), np.argmax(U_z, axis=1), average="macro"))
    auprcs = []
    for p in range(P):
        y_bin = (T[:, p] >= np.percentile(T[:, p], 75)).astype(int)
        auprcs.append(float(average_precision_score(y_bin, U[:, p])))

    # Patient-level paired Case vs Control differential pathway testing
    unit = sim["adata"].obs["unit"].to_numpy()
    grp = sim["adata"].obs["group"].to_numpy()
    y_diff = sim["y_diff"]
    uniq_u = sorted(np.unique(unit))
    diffs = np.zeros((len(uniq_u), P), dtype=np.float64)
    for i, u in enumerate(uniq_u):
        m_c = (unit == u) & (grp == 1)
        m_0 = (unit == u) & (grp == 0)
        diffs[i] = U[m_c].mean(axis=0) - U[m_0].mean(axis=0)
    # Median-center per patient to cancel global shift
    diffs -= np.median(diffs, axis=1, keepdims=True)
    pvals = np.array([float(ttest_1samp(diffs[:, p], 0.0).pvalue) for p in range(P)])
    pvals = np.where(np.isfinite(pvals), pvals, 1.0)
    qvals = _bh_fdr(pvals)
    called = qvals <= 0.10
    is_true = y_diff != 0
    if is_true.sum() > 0:
        sign_ok = np.sign(diffs.mean(axis=0)) == np.sign(y_diff)
        tp = int((called & is_true & sign_ok).sum())
        fp = int((called & (~is_true | ~sign_ok)).sum())
        diff_power = tp / int(is_true.sum())
        diff_fdp = fp / max(tp + fp, 1)
    else:
        diff_power = float("nan")
        diff_fdp = float(called.sum() > 0)

    # Held-out target gene recovery (pw_drop50)
    if scenario == "pw_drop50" and res.loadings is not None:
        B = res.loadings.astype(np.float64)
        G = B.shape[1]
        b_ap, b_ndcg, b_rec = [], [], []
        for p in range(P):
            cand = np.where(~sim["seed_mask"][p])[0]
            y_h = sim["heldout_mask"][p, cand].astype(int)
            sc_v = B[p, cand]
            if y_h.sum() > 0 and np.isfinite(sc_v).all() and np.std(sc_v) > 0:
                b_ap.append(float(average_precision_score(y_h, sc_v)))
                b_ndcg.append(float(ndcg_score(y_h[None, :], sc_v[None, :], k=50)))
                b_rec.append(float(y_h[np.argsort(-sc_v)[:20]].sum() / y_h.sum()))
        beta_auprc = float(np.mean(b_ap)) if b_ap else float("nan")
        beta_ndcg = float(np.mean(b_ndcg)) if b_ndcg else float("nan")
        beta_recall20 = float(np.mean(b_rec)) if b_rec else float("nan")
    else:
        beta_auprc = beta_ndcg = beta_recall20 = float("nan")

    return {
        "method": res.method,
        "scenario": scenario,
        "F1": f1,
        "AUPRC": float(np.mean(auprcs)),
        "Pearson": float(np.mean(pears)),
        "Spearman": float(np.mean(spears)),
        "diff_power": float(diff_power),
        "diff_fdp": float(diff_fdp),
        "beta_auprc": beta_auprc,
        "beta_ndcg": beta_ndcg,
        "beta_recall20": beta_recall20,
        "runtime_s": res.runtime_s,
    }


def write_summary(out_root: Path) -> Path:
    rows = []
    for p in sorted(out_root.glob("runs/*/metrics.json")):
        doc = json.loads(p.read_text())
        for r in doc["rows"]:
            r2 = dict(r)
            r2["seed"] = doc["seed"]
            rows.append(r2)
    if not rows:
        return out_root / "PATHWAY_SIM.md"
    df = pd.DataFrame(rows)
    lines = ["# Spatial Signaling Pathway Simulation Benchmark (14 Signed Pathways)\n"]
    for scen in SCENARIOS:
        sub = df[df["scenario"] == scen]
        if sub.empty:
            continue
        lines.append(f"## `{scen}` (n_seeds={sub['seed'].nunique()})\n")
        cols = ["F1", "AUPRC", "Pearson", "Spearman"]
        if scen == "pw_drop50":
            cols += ["beta_auprc", "beta_ndcg", "beta_recall20"]
        if scen == "pw_diff_case_ctrl":
            cols += ["diff_power", "diff_fdp"]
        cols += ["runtime_s"]
        lines.append("| method | " + " | ".join(cols) + " |")
        lines.append("|---|" + "|".join(["---"] * len(cols)) + "|")
        for m, g in sub.groupby("method", sort=False):
            vals = [m]
            for c in cols:
                s = g[c].dropna()
                if s.empty:
                    vals.append("NaN")
                else:
                    vals.append(f"{s.mean():.3f} ± {s.std(ddof=1) if len(s) > 1 else 0.0:.3f}")
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    md = out_root / "PATHWAY_SIM.md"
    md.write_text("\n".join(lines) + "\n")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=SCENARIOS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-epochs", type=int, default=gpb.CANONICAL_ST["n_epochs"])
    a = ap.parse_args()

    rd = a.out / "runs" / f"{a.scenario}_s{a.seed}"
    rd.mkdir(parents=True, exist_ok=True)
    mpath = rd / "metrics.json"
    rows = json.loads(mpath.read_text()).get("rows", []) if mpath.exists() else []

    sim = simulate_pathways(a.scenario, seed=a.seed)
    adata = sim["adata"]
    logger.info("Pathway sim start: scenario=%s seed=%d shape=%s methods=%s", a.scenario, a.seed, adata.shape, a.methods)

    for m in a.methods:
        if m == "seedtopic":
            res_s, res_a = pwb.run_seedtopic_both(adata, sim["seeds_dict"], device=a.device, n_epochs=a.n_epochs)
            for res in (res_s, res_a):
                row = evaluate_pathway_sim(res, sim, a.scenario)
                rows = [r for r in rows if r["method"] != res.method] + [row]
                logger.info("  %s: F1=%.3f AUPRC=%.3f Pearson=%.3f beta=%.3f (%.1fs)",
                            res.method, row["F1"], row["AUPRC"], row["Pearson"],
                            row["beta_auprc"] if np.isfinite(row["beta_auprc"]) else -1.0, row["runtime_s"])
            continue
        elif m == "seedtopic_k":
            res = pwb.run_seedtopic_k(adata, sim["seeds_dict"], device=a.device, n_epochs=a.n_epochs)
        elif m == "progeny_ulm":
            res = pwb.run_progeny_ulm(adata, sim["W_obs"], sim["pw_names"])
        elif m == "progeny_mlm":
            res = pwb.run_progeny_mlm(adata, sim["W_obs"], sim["pw_names"])
        elif m == "ssgsea":
            res = pwb.run_ssgsea(adata, sim["seeds_dict"])
        elif m == "score_genes":
            res = gpb.run_score_genes(adata, sim["seeds_dict"])
        elif m == "aucell":
            res = gpb.run_aucell(adata, sim["seeds_dict"])
        elif m == "ucell":
            res = gpb.run_ucell(adata, sim["seeds_dict"])
        elif m == "nichecompass":
            res = gpb.run_nichecompass(adata, sim["seeds_dict"], n_unseeded=0)
        elif m == "spectra":
            res = gpb.run_spectra(adata, sim["seeds_dict"], n_unseeded=0)
        else:
            raise ValueError(f"Unknown method: {m}")

        row = evaluate_pathway_sim(res, sim, a.scenario)
        rows = [r for r in rows if r["method"] != res.method] + [row]
        logger.info("  %s: F1=%.3f AUPRC=%.3f Pearson=%.3f beta=%.3f (%.1fs)",
                    res.method, row["F1"], row["AUPRC"], row["Pearson"],
                    row["beta_auprc"] if np.isfinite(row["beta_auprc"]) else -1.0, row["runtime_s"])

    mpath.write_text(json.dumps({
        "scenario": a.scenario, "seed": a.seed, "git_commit": git_commit(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows,
    }, indent=2))
    md = write_summary(a.out)
    logger.info("Saved %s and %s", mpath, md)


if __name__ == "__main__":
    main()
