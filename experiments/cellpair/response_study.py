"""Pre-registered study: contact-dependent receiver response for known ligand-receptor pairs.

QUESTION
  Do receptor-expressing receivers next to ligand-expressing neighbours express more of the
  ligand's downstream targets than cell type, sample, neighbourhood composition, transcript
  spill-over and library size explain? Model-free: no SeedTopic fit is involved.

UNITS AND EXPOSURE (fixed per platform, before any result)
  xenium_pf, cosmx_nsclc  segmented cells; neighbours = the 6 kNN of edges.npz
  hcc_pd1                 55 um Visium spots (100 um apart); neighbours = the 6 kNN
                          (adjacent spots: paracrine scale, within-spot signalling invisible)
  vhd_crc                 8 um bins; a cell spans several bins, so adjacent bins are often
                          the same cell; neighbours = bins at RING_UM = (12, 32] um
  simulation              response simulator cells; neighbours = the 6 kNN

ESTIMAND (per seeded pair p = ligand unit l, receptor unit r)
  E_j   share of j's neighbours with L[., l] >= 1      (ligand exposure)
  R+_j  R[j, r] >= 1                                   (receptor status)
  y_j   target score: mean of per-gene z-scored log1p(CP10k) over p's target set, divided by
        its SD (target set: NicheNet v2 top-250 targets of l's genes, summed weights, top
        N_TARGETS measured genes detected in >= MIN_EXPR of units, no ligand/receptor gene;
        simulation: seeded targets of the programs whose seed holds p)
  OLS with (sample x receiver type) fixed effects, strata with >= MIN_STRATUM units:
        y = b1 E + b2 R+ + gamma E*R+ + niche' d + c log(library) + FE + e
  niche = neighbour cell-type shares. gamma (the difference-in-differences: exposure effect
  in R+ minus R- receivers) is the primary estimate; standard errors are cluster-robust
  (CR1) over spatial blocks (build_edges_ccc.spatial_blocks). b1 (exposure effect in R-
  receivers) is reported as a spill-over / niche indicator. Secondary estimate: b1 + gamma,
  the exposure effect within R+ receivers (more power under receptor dropout, not protected
  against spill-over / niche effects by the R- contrast).
  Eligible pair: >= MIN_TARGETS targets, >= MIN_RPOS R+ units and >= MIN_EXPOSED units with
  E > 0 among modelled units.

NEGATIVE CONTROLS (pre-specified)
  NC1 target specificity  N_GENESET random gene sets matching the target set's expression
                          deciles (same design matrix)
  NC2 ligand specificity  N_LIGSWAP non-cognate ligand units nearest in detection rate
                          (not cognate to r, no gene shared with l) replace l in E
  NC3 contact dependence  E from placebo neighbours: neighbour identities permuted within
                          (sample, neighbour type, spatial block) (null_local construction);
                          niche covariates stay those of the true neighbours
  S1  sensitivity         targets enriched > SENDER_FOLD x in ligand+ units removed

HYPOTHESES AND DECISION RULE (dataset level, eligible pairs, z_p = gamma_p / SE_p)
  H1 existence   mean z over pairs exceeds the NC1 and the NC2 reference distributions
                 of the same mean (empirical one-sided p < 0.05 for both)
  H2 contact     z_p - z_p(NC3) > 0 on average (one-sided sign-flip test over pairs, p < 0.05)
  H3 known       positive controls (evaluate_ccc.POSITIVE_CONTROLS) have larger z than other
                 pairs (one-sided Mann-Whitney; exploratory, few controls)
  Per pair: BH over pairs (q < FDR) of the NC1 empirical p with gamma > 0.
  Primary datasets: cosmx_nsclc (cells, 960 genes) and vhd_crc (bins, whole transcriptome);
  secondary: hcc_pd1 (spots); exploratory: xenium_pf (343 genes).
  Receiver response is taken as carrying contact-dependent communication evidence only if
  H1 and H2 both hold in at least one primary dataset AND the estimator passes its
  simulation validation (below). Then a response-augmented model is built, validated with a
  target-gene split (model targets disjoint from validation targets). Otherwise edge-level
  communication is not identifiable from these data and the work moves to condition-level
  differential communication.

STAGES
  Stage 1: estimator validation on simulation only (below). If V1 or V2 fails, the design is
  revised (documented here with the reason) and Stage 1 repeated; no real dataset is
  analysed before the design is frozen. Stage 2: the frozen design on the real datasets.

ESTIMATOR VALIDATION ON SIMULATION (known truth; same code)
  V1 calibration  null_confounded (no planted signal; spill + field), depth 3 and 10, seeds
                  0-2: H1 holds in at most 1 of the 6 runs; per-pair BH calls <= FDR share
  V2 power        clean, rate 16, depth 10: H1 holds in >= 2 of 3 seeds and planted pairs
                  rank above the others (AUROC of z > 0.7)
  Also reported: rates 4/16/64, depths 3/10, spill20, field_shared, realistic.

Outputs: results_response_study/<name>/{pairs.csv, summary.json, placebo.npz}

Usage:
  python experiments/cellpair/response_study.py --real cosmx_nsclc
  python experiments/cellpair/response_study.py --sim --lib 10 --rate 16 --scenario clean --seed 0
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu, rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_edges import git_commit  # noqa: E402
from build_edges_ccc import null_strata, spatial_blocks, stratified_permutation  # noqa: E402
from evaluate_ccc import POSITIVE_CONTROLS  # noqa: E402
from nichenet_targets import NICHENET, gene_moments, log_norm, set_score, unit_genes  # noqa: E402

logger = logging.getLogger("response_study")
HERE = Path(__file__).resolve().parent
RES = HERE / "results_ccc"
OUT = HERE / "results_response_study"
REAL = ["cosmx_nsclc", "vhd_crc", "hcc_pd1", "xenium_pf"]
RING_DATASETS = {"vhd_crc": (12.0, 32.0)}
N_TARGETS = 50
MIN_TARGETS = 10
MIN_EXPR = 0.01
MIN_STRATUM = 200
MIN_RPOS = 100
MIN_EXPOSED = 100
N_GENESET = 200
N_LIGSWAP = 40
N_SIGNFLIP = 20000
SENDER_FOLD = 2.0
FDR = 0.1
SEED = 0


# ----------------------------------------------------------------------------- estimation
def demean(M: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Subtract group means (rows grouped by g = 0..G-1)."""
    cnt = np.bincount(g).astype(np.float64)
    M = np.asarray(M, dtype=np.float64)
    if M.ndim == 1:
        return M - (np.bincount(g, weights=M) / cnt)[g]
    out = np.empty_like(M)
    for c in range(M.shape[1]):
        out[:, c] = M[:, c] - (np.bincount(g, weights=M[:, c]) / cnt)[g]
    return out


def ols_cluster(Xd: np.ndarray, Yd: np.ndarray, clusters: np.ndarray, j):
    """OLS of each column of Yd on Xd (both demeaned); contrast j (column index or weight
    vector over coefficients) and its CR1 SE."""
    Yd = Yd.reshape(len(Yd), -1)
    n, k = Xd.shape
    c = np.eye(k)[j] if np.isscalar(j) else np.r_[np.asarray(j, float), np.zeros(k - len(j))]
    inv = np.linalg.pinv(Xd.T @ Xd)
    B = inv @ (Xd.T @ Yd)
    E = Yd - Xd @ B
    u = Xd @ (inv @ c)
    _, cl = np.unique(clusters, return_inverse=True)
    G = cl.max() + 1
    S = np.stack([np.bincount(cl, weights=u * E[:, b], minlength=G) for b in range(E.shape[1])], 1)
    fac = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    se = np.sqrt(fac * (S ** 2).sum(0))
    return c @ B, se, B


def exposure(Lb: np.ndarray, nb_src: np.ndarray, nb_dst: np.ndarray, n: int) -> np.ndarray:
    deg = np.bincount(nb_src, minlength=n).astype(np.float64)
    return np.bincount(nb_src, weights=Lb[nb_dst], minlength=n) / np.maximum(deg, 1)


def niche_shares(ct: np.ndarray, nb_src, nb_dst, n: int, n_types: int) -> np.ndarray:
    M = np.bincount(nb_src * n_types + ct[nb_dst], minlength=n * n_types).reshape(n, n_types)
    return (M / np.maximum(M.sum(1, keepdims=True), 1)).astype(np.float32)


def design(E, Rpos, niche, loglib, strata):
    """Demeaned design; column 2 is E*R+. Zero-variance niche columns are dropped."""
    cols = [E, Rpos, E * Rpos, loglib]
    Xd = demean(np.column_stack(cols + [niche[:, :-1]]), strata)
    keep = np.r_[[True] * 4, Xd[:, 4:].std(0) > 1e-9]
    return Xd[:, keep]


def matched_gene_sets(genes: np.ndarray, decile: np.ndarray, pool: np.ndarray, n_sets: int,
                      rng) -> list[np.ndarray]:
    by = {d: pool[decile[pool] == d] for d in np.unique(decile[pool])}
    have = np.array(sorted(by))
    near = [int(have[np.argmin(np.abs(have - d))]) for d in decile[genes]]
    need = pd.Series(near).value_counts()
    out = []
    for _ in range(n_sets):
        out.append(np.concatenate([rng.choice(by[d], min(c, len(by[d])), replace=False)
                                   for d, c in need.items()]))
    return out


def swap_ligands(l: int, r: int, A_L, A_R, lig_genes: list[set], det: np.ndarray,
                 n_swap: int) -> np.ndarray:
    cognate_to_r = (A_L @ A_R[r]) > 0
    ok = np.array([u != l and not cognate_to_r[u] and not (lig_genes[u] & lig_genes[l])
                   for u in range(A_L.shape[0])])
    cand = np.flatnonzero(ok)
    return cand[np.argsort(np.abs(det[cand] - det[l]), kind="stable")[:n_swap]]


def sign_flip_p(d: np.ndarray, rng) -> float:
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return float("nan")
    flips = rng.choice([-1.0, 1.0], (N_SIGNFLIP, len(d)))
    return float((1 + ((flips * np.abs(d)).mean(1) >= d.mean()).sum()) / (N_SIGNFLIP + 1))


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty(len(pv))
        qq[o] = np.minimum(r, 1.0)
        q[ok] = qq
    return q


# ----------------------------------------------------------------------------- study
def analyse(u: SimpleNamespace, rng) -> tuple[pd.DataFrame, dict, dict]:
    """u: X (csc log-normalized), mu, sd, decile, pool, L, R, A_L, A_R, lig, rec, pairs,
    pair_names, targets (list of gene index arrays per pair), ct, n_types, strata, clusters,
    loglib, nb_src, nb_dst, pl_dst, lig_genes, label (optional bool per pair)."""
    n = u.L.shape[0]
    niche = niche_shares(u.ct, u.nb_src, u.nb_dst, n, u.n_types)
    det_L = (u.L >= 1).mean(0)
    keep = u.strata >= 0
    st_k = np.unique(u.strata[keep], return_inverse=True)[1]
    cl_k = u.clusters[keep]
    rows, nc1_all, nc2_all, nc1_rp_all = [], [], [], []
    for j, p in enumerate(u.pairs):
        l, r = u.lig[p], u.rec[p]
        tg = u.targets[j]
        row = {"pair": u.pair_names[j], "pair_idx": int(p), "n_targets": int(len(tg))}
        Lb = (u.L[:, l] >= 1).astype(np.float64)
        E = exposure(Lb, u.nb_src, u.nb_dst, n)[keep]
        Rpos = (u.R[keep, r] >= 1).astype(np.float64)
        row.update({"n_units": int(keep.sum()), "n_rpos": int(Rpos.sum()),
                    "n_exposed": int((E > 0).sum())})
        eligible = (len(tg) >= MIN_TARGETS and row["n_rpos"] >= MIN_RPOS
                    and row["n_exposed"] >= MIN_EXPOSED and ((E > 0) & (Rpos > 0)).sum() >= 20)
        row["eligible"] = bool(eligible)
        if not eligible:
            rows.append(row)
            nc1_all.append(np.full(N_GENESET, np.nan))
            nc2_all.append(np.full(N_LIGSWAP, np.nan))
            nc1_rp_all.append(np.full(N_GENESET, np.nan))
            continue
        Xd = design(E, Rpos, niche[keep], u.loglib[keep], st_k)

        def score(genes):
            s = set_score(u.X, u.mu, u.sd, genes)[keep]
            return s / max(s.std(), 1e-12)

        sets = matched_gene_sets(tg, u.decile, u.pool, N_GENESET, rng)
        Y = np.column_stack([score(tg)] + [score(g) for g in sets])
        Yd = demean(Y, st_k)
        g, se, B = ols_cluster(Xd, Yd, cl_k, 2)
        _, se_b1, _ = ols_cluster(Xd, Yd[:, 0], cl_k, 0)
        g_rp, se_rp, _ = ols_cluster(Xd, Yd, cl_k, [1.0, 0.0, 1.0])
        z_rp = g_rp / np.maximum(se_rp, 1e-12)
        row.update({"exp_rpos": float(g_rp[0]), "z_exp_rpos": float(z_rp[0]),
                    "p_nc1_exp_rpos": float((1 + (z_rp[1:] >= z_rp[0]).sum()) / (N_GENESET + 1))})
        nc1_rp_all.append(z_rp[1:])
        z = g / np.maximum(se, 1e-12)
        row.update({"gamma": float(g[0]), "se": float(se[0]), "z": float(z[0]),
                    "mde_80": float(2.8 * se[0]), "b1_exposure_rneg": float(B[0, 0]),
                    "z_b1": float(B[0, 0] / max(se_b1[0], 1e-12)),
                    "p_nc1": float((1 + (z[1:] >= z[0]).sum()) / (N_GENESET + 1))})
        nc1_all.append(z[1:])
        y0 = Yd[:, 0]
        zs = []
        for s_l in swap_ligands(l, r, u.A_L, u.A_R, u.lig_genes, det_L, N_LIGSWAP):
            Es = exposure((u.L[:, s_l] >= 1).astype(np.float64), u.nb_src, u.nb_dst, n)[keep]
            gs, ss, _ = ols_cluster(design(Es, Rpos, niche[keep], u.loglib[keep], st_k), y0,
                                    cl_k, 2)
            zs.append(gs[0] / max(ss[0], 1e-12))
        zs = np.array(zs + [np.nan] * (N_LIGSWAP - len(zs)))
        nc2_all.append(zs)
        row["p_nc2"] = float((1 + (zs[np.isfinite(zs)] >= z[0]).sum()) /
                             (np.isfinite(zs).sum() + 1))
        Ep = exposure(Lb, u.nb_src, u.pl_dst, n)[keep]
        gp, sp_, _ = ols_cluster(design(Ep, Rpos, niche[keep], u.loglib[keep], st_k), y0, cl_k, 2)
        row["z_nc3"] = float(gp[0] / max(sp_[0], 1e-12))
        if u.sender_ratio is not None:
            ratio = u.sender_ratio(Lb)
            tg1 = tg[ratio[tg] <= SENDER_FOLD]
            row["n_targets_s1"] = int(len(tg1))
            if len(tg1) >= MIN_TARGETS:
                g1, s1, _ = ols_cluster(Xd, demean(score(tg1), st_k), cl_k, 2)
                row["z_s1"] = float(g1[0] / max(s1[0], 1e-12))
        rows.append(row)
        if (j + 1) % 20 == 0:
            logger.info("pair %d/%d", j + 1, len(u.pairs))
    df = pd.DataFrame(rows)
    if u.label is not None:
        df["label"] = u.label
    nc1, nc2, nc1_rp = np.array(nc1_all), np.array(nc2_all), np.array(nc1_rp_all)
    el = df["eligible"].to_numpy()
    summ = {"n_pairs": int(len(df)), "n_eligible": int(el.sum())}
    if el.sum() >= 3:
        zr = df.loc[el, "z"].to_numpy()
        zbar = float(zr.mean())
        ref1 = np.nanmean(nc1[el], 0)
        ref2 = np.nanmean(nc2[el], 0)
        ref2 = ref2[np.isfinite(ref2)]
        p1 = float((1 + (ref1 >= zbar).sum()) / (len(ref1) + 1))
        p2 = float((1 + (ref2 >= zbar).sum()) / (len(ref2) + 1))
        d3 = zr - df.loc[el, "z_nc3"].to_numpy()
        p3 = sign_flip_p(d3, rng)
        q = bh(np.where(df["gamma"].fillna(-1) > 0, df["p_nc1"], 1.0)[el])
        summ.update({
            "mean_z": zbar, "median_z": float(np.median(zr)),
            "nc1_mean_z_mean": float(ref1.mean()), "nc1_mean_z_q95": float(np.quantile(ref1, .95)),
            "nc2_mean_z_mean": float(ref2.mean()) if len(ref2) else float("nan"),
            "nc2_mean_z_q95": float(np.quantile(ref2, .95)) if len(ref2) else float("nan"),
            "p_H1_nc1": p1, "p_H1_nc2": p2, "H1": bool(p1 < 0.05 and p2 < 0.05),
            "mean_z_nc3": float(df.loc[el, "z_nc3"].mean()), "mean_diff_nc3": float(d3.mean()),
            "p_H2": p3, "H2": bool(p3 < 0.05),
            "n_bh_calls": int((q < FDR).sum()), "share_bh_calls": float((q < FDR).mean()),
            "mean_z_b1_exposure_rneg": float(df.loc[el, "z_b1"].mean()),
            "median_mde_80": float(df.loc[el, "mde_80"].median())})
        zrp = df.loc[el, "z_exp_rpos"].to_numpy()
        ref_rp = np.nanmean(nc1_rp[el], 0)
        q_rp = bh(np.where(df["exp_rpos"].fillna(-1) > 0, df["p_nc1_exp_rpos"], 1.0)[el])
        summ.update({"secondary_mean_z_exp_rpos": float(zrp.mean()),
                     "secondary_p_nc1_exp_rpos": float((1 + (ref_rp >= zrp.mean()).sum()) /
                                                       (len(ref_rp) + 1)),
                     "secondary_n_bh_calls_exp_rpos": int((q_rp < FDR).sum())})
        if "z_s1" in df:
            s1 = df.loc[el, "z_s1"].dropna()
            summ["mean_z_s1"] = float(s1.mean()) if len(s1) else float("nan")
            summ["n_s1"] = int(len(s1))
        if u.controls is not None:
            c = np.asarray(u.controls)[el]
            summ["n_controls_eligible"] = int(c.sum())
            if 0 < c.sum() < len(c):
                summ["p_H3"] = float(mannwhitneyu(zr[c], zr[~c], alternative="greater").pvalue)
                summ["mean_z_controls"] = float(zr[c].mean())
        if u.label is not None:
            lab = np.asarray(u.label)[el]
            if 0 < lab.sum() < len(lab):
                summ["auroc_planted"] = float(roc_auc_score(lab, zr))
                summ["mean_z_planted"] = float(zr[lab].mean())
                summ["mean_z_other"] = float(zr[~lab].mean())
                summ["bh_calls_planted"] = int((q[lab] < FDR).sum())
                summ["bh_calls_other"] = int((q[~lab] < FDR).sum())
                summ["secondary_auroc_planted"] = float(roc_auc_score(lab, zrp))
                summ["secondary_bh_calls_planted"] = int((q_rp[lab] < FDR).sum())
                summ["secondary_bh_calls_other"] = int((q_rp[~lab] < FDR).sum())
    return df, summ, {"nc1": nc1, "nc2": nc2, "nc1_exp_rpos": nc1_rp}


# ----------------------------------------------------------------------------- data
def strata_and_blocks(ct, sample, coords, nb_src, nb_dst, n_types):
    s_codes = np.unique(sample, return_inverse=True)[1]
    st = s_codes * n_types + ct
    size = np.bincount(st)[st]
    strata = np.where(size >= MIN_STRATUM, st, -1)
    d = np.linalg.norm(coords[nb_src] - coords[nb_dst], axis=1)
    med = {s: float(np.median(d[s_codes[nb_src] == s])) for s in np.unique(s_codes)}
    blocks = spatial_blocks(coords, s_codes, med)
    return strata, blocks, s_codes


def placebo_dst(nb_src, nb_dst, s_codes, ct, blocks, seed: int) -> np.ndarray:
    strata = null_strata(nb_dst, s_codes, ct, blocks)
    return stratified_permutation(nb_dst, strata, seed)


def ring_neighbours(coords, s_codes, r_in, r_out):
    from scipy.spatial import cKDTree
    src, dst = [], []
    for s in np.unique(s_codes):
        idx = np.flatnonzero(s_codes == s)
        pairs = cKDTree(coords[idx]).query_pairs(r_out, output_type="ndarray")
        d = np.linalg.norm(coords[idx[pairs[:, 0]]] - coords[idx[pairs[:, 1]]], axis=1)
        pairs = pairs[d > r_in]
        a, b = idx[pairs[:, 0]], idx[pairs[:, 1]]
        src += [a, b]
        dst += [b, a]
    return np.concatenate(src), np.concatenate(dst)


def nichenet_targets_for(lig_unit: str, nn: pd.DataFrame, measured: set, lr_genes: set):
    genes = str(lig_unit).split("_")
    sub = nn[nn["ligand"].isin(genes)]
    t = sub.groupby("target")["weight"].sum()
    t = t[t.index.isin(measured) & ~t.index.isin(lr_genes)]
    return list(t.sort_values(ascending=False).head(N_TARGETS).index)


def real_units(tag: str) -> tuple[SimpleNamespace, dict]:
    import anndata as ad
    z = np.load(RES / "edges" / tag / "edges.npz", allow_pickle=False)
    prov = json.loads((RES / "edges" / tag / "provenance.json").read_text())
    seeds = json.loads((RES / "edges" / tag / "seeds_F1.json").read_text())
    adata = ad.read_h5ad(prov["input_path"])
    if not np.array_equal(np.asarray(adata.obs_names, dtype=str), z["obs_names"]):
        raise ValueError("cells.h5ad and edges.npz cell order differ")
    raw = sparse.csr_matrix(adata.X, dtype=np.float32)
    if not np.allclose(raw.data[:10000], np.round(raw.data[:10000])):
        raise ValueError(f"{tag}: cells.h5ad X is not raw counts")
    lib = np.asarray(raw.sum(1)).ravel()
    X = log_norm(raw)
    del raw
    mu, sd = gene_moments(X)
    genes = np.asarray(adata.var_names, dtype=str)
    lu, ru = z["ligand_units"], z["receptor_units"]
    lr_genes = unit_genes(lu) | unit_genes(ru)
    expressed = np.asarray((X > 0).mean(0)).ravel() >= MIN_EXPR
    gidx = {g: i for i, g in enumerate(genes)}
    pool = np.array([i for i, g in enumerate(genes) if expressed[i] and g not in lr_genes])
    decile = np.zeros(len(genes), dtype=int)
    decile[pool] = pd.qcut(rankdata(mu[pool]), 10, labels=False)
    nn = pd.read_csv(NICHENET)
    measured = set(genes[expressed])
    A_L, A_R = z["A_L"], z["A_R"]
    lig, rec = A_L.argmax(0), A_R.argmax(0)
    pairs = np.array(sorted({int(p) for r in seeds.values() for p in r["pairs"]}))
    names = [str(z["pair_names"][p]) for p in pairs]
    targets = [np.array([gidx[g] for g in nichenet_targets_for(lu[lig[p]], nn, measured,
                                                               lr_genes)], dtype=int)
               for p in pairs]
    ct = z["celltype"]
    n_types = int(ct.max()) + 1
    coords, sample = z["coords"], z["sample"]
    if tag in RING_DATASETS:
        s_codes = np.unique(sample, return_inverse=True)[1]
        nb_src, nb_dst = ring_neighbours(coords, s_codes, *RING_DATASETS[tag])
    else:
        nb_src, nb_dst = z["src"], z["dst"]
    strata, blocks, s_codes = strata_and_blocks(ct, sample, coords, nb_src, nb_dst, n_types)
    pl = placebo_dst(nb_src, nb_dst, s_codes, ct, blocks, SEED + 7)
    Xcsr = X.tocsr()
    mean_all = np.asarray(X.mean(0)).ravel()

    def sender_ratio(Lb):
        pos = np.flatnonzero(Lb > 0)
        m_pos = np.asarray(Xcsr[pos].mean(0)).ravel()
        return m_pos / np.maximum(mean_all, 1e-12)

    u = SimpleNamespace(X=X, mu=mu, sd=sd, decile=decile, pool=pool, L=z["L"], R=z["R"],
                        A_L=A_L, A_R=A_R, lig=lig, rec=rec, pairs=pairs, pair_names=names,
                        targets=targets, ct=ct, n_types=n_types, strata=strata,
                        clusters=blocks, loglib=np.log1p(lib), nb_src=nb_src, nb_dst=nb_dst,
                        pl_dst=pl, lig_genes=[set(str(x).split("_")) for x in lu],
                        label=None, controls=np.isin(names, POSITIVE_CONTROLS),
                        sender_ratio=sender_ratio)
    info = {"tag": tag, "input_path": prov["input_path"], "n_units": int(len(ct)),
            "n_genes": int(len(genes)), "n_pool": int(len(pool)),
            "neighbours": ("ring_um " + str(RING_DATASETS[tag])) if tag in RING_DATASETS
            else "kNN6", "n_neighbour_links": int(len(nb_src)),
            "mean_neighbours": float(len(nb_src) / len(ct)),
            "n_blocks": int(len(np.unique(blocks))), "n_strata_kept": int(len(np.unique(
                strata[strata >= 0]))), "units_in_kept_strata": int((strata >= 0).sum()),
            "nichenet_md5": __import__("lr_db").file_md5(NICHENET)}
    return u, info


def sim_units(lib: float, rate: float, scenario: str, seed: int, realistic: bool):
    import simulate_ccc_directions as sd
    import simulate_response as sr
    args = SimpleNamespace(seed=seed, scenario=scenario, prog_rate=rate, lib_mean=lib,
                           disk_radius=sd.DISK_RADIUS, edge_frac=1.0, target_rate=None,
                           target_lib=None, realistic=realistic)
    rs = sr.ResponseSim(args)
    s = rs.base
    T = sparse.csr_matrix(rs.T)
    lib_t = np.asarray(T.sum(1)).ravel()
    X = log_norm(T)
    mu, sd_ = gene_moments(X)
    n_t = rs.T.shape[1]
    pool = np.arange(n_t)
    decile = pd.qcut(rankdata(mu), 10, labels=False)
    pairs = s.seeded_pairs
    targets = [np.flatnonzero(rs.mask_T[s.mask[:, p]].any(0)) for p in pairs]
    planted = (s.member[s.truth["planted_programs"]].any(0) if s.truth["planted_programs"]
               else np.zeros(s.member.shape[1], bool))[pairs]
    ct = s.ct
    n_types = int(ct.max()) + 1
    sample = np.zeros(len(ct), dtype=int)
    strata, blocks, s_codes = strata_and_blocks(ct, sample, s.coords, s.src, s.dst, n_types)
    pl = placebo_dst(s.src, s.dst, s_codes, ct, blocks, SEED + 7)
    u = SimpleNamespace(X=X, mu=mu, sd=sd_, decile=decile, pool=pool, L=s.L, R=s.R,
                        A_L=s.A_L, A_R=s.A_R, lig=s.lig, rec=s.rec, pairs=pairs,
                        pair_names=[s.pair_names[p] for p in pairs], targets=targets, ct=ct,
                        n_types=n_types, strata=strata, clusters=blocks,
                        loglib=np.log1p(lib_t), nb_src=s.src, nb_dst=s.dst, pl_dst=pl,
                        lig_genes=[{f"l{i}"} for i in range(s.A_L.shape[0])], label=planted,
                        controls=None, sender_ratio=None)
    info = {"lib_mean": lib, "prog_rate": rate, "scenario": scenario, "seed": seed,
            "realistic": realistic, "n_units": int(len(ct)), "n_targets_panel": int(n_t),
            "n_blocks": int(len(np.unique(blocks))), "target_info": rs.target_info}
    return u, info


def run(name: str, u, info: dict, out_root: Path):
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("pairs.csv", "summary.json", "placebo.npz"):
        (out / f).unlink(missing_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df, summ, pl = analyse(u, rng)
    df.to_csv(out / "pairs.csv", index=False)
    np.savez_compressed(out / "placebo.npz", **pl)
    consts = {k: globals()[k] for k in ("N_TARGETS", "MIN_TARGETS", "MIN_EXPR", "MIN_STRATUM",
                                        "MIN_RPOS", "MIN_EXPOSED", "N_GENESET", "N_LIGSWAP",
                                        "SENDER_FOLD", "FDR", "SEED")}
    (out / "summary.json").write_text(json.dumps({
        "name": name, **summ, "info": info, "constants": consts,
        "ring_datasets": {k: list(v) for k, v in RING_DATASETS.items()},
        "git_commit": git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_s": round(time.time() - t0, 1)}, indent=1, default=float))
    logger.info("%s done in %.0fs: %s", name, time.time() - t0,
                {k: summ.get(k) for k in ("n_eligible", "mean_z", "p_H1_nc1", "p_H1_nc2",
                                          "p_H2", "auroc_planted")})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", choices=REAL)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--lib", type=float, default=10.0)
    ap.add_argument("--rate", type=float, default=16.0)
    ap.add_argument("--scenario", default="clean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--realistic", action="store_true")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.real:
        logger.info("Start real %s git=%s", args.real, git_commit())
        u, info = real_units(args.real)
        logger.info("%s: %s", args.real, info)
        run(f"real_{args.real}", u, info, args.out_root)
    elif args.sim:
        name = (f"sim_lib{args.lib:g}_rate{args.rate:g}_{args.scenario}"
                f"{'_realistic' if args.realistic else ''}_s{args.seed}")
        logger.info("Start %s git=%s", name, git_commit())
        u, info = sim_units(args.lib, args.rate, args.scenario, args.seed, args.realistic)
        run(name, u, info, args.out_root)
    else:
        ap.error("give --real <dataset> or --sim")


if __name__ == "__main__":
    main()
