"""SeedTopic Cell-Pair Communication Topics + Harmonics Condition-Specific Communication Niches
on crc_wtx (7 patients, 8 sections, whole transcriptome, REF normal mucosa vs TVA adenoma vs
CRC carcinoma).

PIPELINE (directly implementing the cell-pair SeedTopic + Harmonics framework)
  Step 1 (--score, seededntm env, GPU):
    - Load crc_wtx directional kNN cell pairs (src -> dst, 3,327,798 edges, 20 CellChat
      pathways, seeds_F1.json, 501 ligand units + 451 receptor units).
    - Fit canonical SeedTopic (seedtopic_ccc.CANONICAL, early_stop=True since n_train >= 50k)
      on directional edge documents [L_src ; R_dst] and score all 3.33M real edges -> theta
      [E, D]. Also compute model_free (normalised cognate LR product) on the exact same edges.
    - Aggregate per cell i into a directional 2*D = 40-dim communication profile summing to 1:
        [outgoing_theta_i (D), incoming_theta_i (D)] / sum
      (each cell's k outgoing + incoming pairs x D topics sum to 1).
    - Run paired patient-level differential communication tests (CRC vs REF across the 6
      patients with both domains; TVA vs REF across all 7 patients):
        (a) Pathway-level overall communication O (log mean theta_d per patient x domain)
        (b) Pathway-level cell-type-adjusted communication (within each cell type, weighted)
        (c) Sender -> Receiver x Pathway level (top pairs, BH q < 0.05 + LOPO p < 0.05)
        (d) Independent biological validation: NicheNet v2 downstream target enrichment
            (strictly non-LR genes) in CRC vs REF for every pathway, paired across patients.
    - Save per-cell profiles (seedtopic, model_free, cell_type) and differential tables.

  Step 2 (--harmonics, harmonics env, CPU):
    - Run Harmonics_Model (Liu et al., bioRxiv 2026.10.12.758505) on per-cell communication
      profiles with Control slices = REF (7 patients) and Condition slices = CRC (6 patients),
      comparing:
        (1) seedtopic_comm: SeedTopic 40-dim directional communication profiles
        (2) model_free_comm: model_free 40-dim directional communication profiles
        (3) celltype_only: standard Harmonics on cell-type composition
    - Quantify:
        - Number and size of Basic (B*) vs CRC-Specific Communication Niches (CSNs, R*)
        - Cross-patient replication of every CSN (share of each of the 6 CRC patients)
        - Dominant SeedTopic communication programs defining each CSN vs Basic niches
        - Independent NicheNet downstream target activation in each CSN vs Basic niches
          (paired across the 6 CRC patients).

Outputs: results_cellpair_harmonics/crc_wtx/
  {profiles.npz, diff_pathways.csv, diff_pairs.csv.gz, nichenet_domain.csv,
   harmonics_labels.csv.gz, harmonics_csn_summary.csv, summary.json, REPORT.md}

Usage:
  python experiments/cellpair/cellpair_harmonics_study.py --score --device cuda:0
  python experiments/cellpair/cellpair_harmonics_study.py --harmonics
  python experiments/cellpair/cellpair_harmonics_study.py --report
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
from scipy import sparse
from scipy.special import polygamma
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

OUT = HERE / "results_cellpair_harmonics" / "crc_wtx"
TAG = "crc_wtx"
NICHENET_PATH = HERE / "resources" / "nichenet" / "nichenet_v2_top250_targets.csv.gz"
EPS_FRAC = 0.05
FDR_CALL = 0.05
LOPO_P = 0.05
MIN_PAIR_EDGES = 50
MIN_PATIENTS = 6
PROFILE_KEY = "comm_profile"
HARMONICS_PARAMS = {
    "seed": 1234, "light_mode": True, "method": "joint", "n_step": 2,
    "n_neighbors": 20, "cut_percentage": 99, "Qmax": 12, "Rmax": 8,
    "metric": "jsd_v2", "threshold": 0.1, "min_cell_per_niche": 500,
}

logger = logging.getLogger("cellpair_harmonics_study")


# ----------------------------------------------------------------------------- helpers
def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if not m:
        return q
    pv = p[ok]
    order = np.argsort(pv, kind="stable")
    ranked = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0.0, 1.0)
    q[ok] = out
    return q


def eb_paired_t(diffs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Column-wise Smyth (2004) / limma EB moderated two-sided paired t-test on diffs [P, M].
    Returns (mean, sd, n, t_raw, t_mod, p_mod, d0).
    """
    fin = np.isfinite(diffs)
    n = fin.sum(0).astype(np.float64)
    y0 = np.where(fin, diffs, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = y0.sum(0) / n
        s2 = np.where(fin, (y0 - mean[None, :]) ** 2, 0.0).sum(0) / np.maximum(n - 1.0, 1.0)
    sd = np.sqrt(np.maximum(s2, 0.0))
    ok = (n >= 3) & (s2 > 1e-14) & np.isfinite(mean)
    t_raw = np.full(diffs.shape[1], np.nan)
    t_mod = np.full(diffs.shape[1], np.nan)
    p_mod = np.full(diffs.shape[1], np.nan)
    d0 = 0.0
    if ok.sum() >= 5:
        df = n[ok] - 1.0
        v = np.maximum(s2[ok], 1e-14)
        e = np.log(v) - polygamma(0, df / 2.0) + np.log(df / 2.0)
        emean = float(np.mean(e))
        evar = float(np.var(e, ddof=1) - np.mean(polygamma(1, df / 2.0)))
        if evar <= 1e-6:
            d0 = 1e4
        else:
            lo, hi = 1e-3, 1e4
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if float(polygamma(1, mid / 2.0)) > evar:
                    lo = mid
                else:
                    hi = mid
            d0 = 0.5 * (lo + hi)
        s02 = float(np.exp(emean + polygamma(0, d0 / 2.0) - np.log(d0 / 2.0)))
        s2_post = (d0 * s02 + df * v) / (d0 + df)
        t_raw[ok] = mean[ok] / np.sqrt(v / n[ok])
        t_mod[ok] = mean[ok] / np.sqrt(s2_post / n[ok])
        p_mod[ok] = 2.0 * t_dist.sf(np.abs(t_mod[ok]), df=d0 + df)
    elif ok.sum() > 0:
        df = n[ok] - 1.0
        t_raw[ok] = mean[ok] / np.sqrt(s2[ok] / n[ok])
        t_mod[ok] = t_raw[ok]
        p_mod[ok] = 2.0 * t_dist.sf(np.abs(t_raw[ok]), df=df)
    return mean, sd, n, t_raw, t_mod, p_mod, float(d0)


def lopo_check_1d(vals: np.ndarray, sign: float) -> tuple[float, bool]:
    """Leave-one-patient-out two-sided one-sample t check keeping sign."""
    v = vals[np.isfinite(vals)]
    if len(v) < 4:
        return 1.0, False
    worst, holds = 0.0, True
    for i in range(len(v)):
        sub = np.delete(v, i)
        m, sd = float(np.mean(sub)), float(np.std(sub, ddof=1))
        if sd <= 1e-14 or np.sign(m) != np.sign(sign):
            p_i = 1.0
        else:
            p_i = float(2.0 * t_dist.sf(abs(m / (sd / np.sqrt(len(sub)))), df=len(sub) - 1))
        worst = max(worst, p_i)
        holds &= (p_i < LOPO_P)
    return float(worst), bool(holds)


def sharpen_profiles(P: np.ndarray, power: float) -> np.ndarray:
    """Power-sharpen per-cell communication distributions (row-normalised, sums to 1)."""
    P = np.asarray(P, dtype=np.float64)
    if (P < 0).any() or not np.isfinite(P).all():
        raise ValueError("profiles must be finite and non-negative")
    Q = np.power(P, power)
    rs = Q.sum(1, keepdims=True)
    out = np.divide(Q, rs, out=np.full_like(Q, 1.0 / P.shape[1]), where=rs > 0)
    return out.astype(np.float32)


def mclr_transform(mat: np.ndarray) -> np.ndarray:
    """Row-wise median-centered log-ratio (DESeq2-style compositional centering).
    Expects log-transformed pathway matrix [..., D]; subtracts the median across D.
    """
    mat = np.asarray(mat, dtype=np.float64)
    return mat - np.nanmedian(mat, axis=-1, keepdims=True)


def edge_lr_rate(L_sum: np.ndarray, R_sum: np.ndarray, lib: np.ndarray,
                 src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Library-normalised total LR count per directed edge (per 10k UMIs).
    Multiplying simplex topic proportions theta[e, d] by edge_lr_rate[e] yields the
    non-compositional NB expected pathway rate, eliminating simplex closure artefacts.
    """
    num = np.asarray(L_sum[src], dtype=np.float64) + np.asarray(R_sum[dst], dtype=np.float64)
    den = np.maximum(np.asarray(lib[src], dtype=np.float64) + np.asarray(lib[dst], dtype=np.float64), 1.0)
    return (num / den * 1e4).astype(np.float32)


def cell_comm_profiles(src: np.ndarray, dst: np.ndarray, scores: np.ndarray, n_cells: int) -> np.ndarray:
    """Aggregate directed edge scores [E, D] into per-cell directional communication profiles
    [n_cells, 2*D] = [outgoing_D, incoming_D], row-normalised so each cell sums to 1.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if (scores < 0).any() or not np.isfinite(scores).all():
        raise ValueError("edge scores must be finite and non-negative")
    D = scores.shape[1]
    out = np.zeros((n_cells, 2 * D), dtype=np.float64)
    for d in range(D):
        out[:, d] = np.bincount(src, weights=scores[:, d], minlength=n_cells)
        out[:, D + d] = np.bincount(dst, weights=scores[:, d], minlength=n_cells)
    rs = out.sum(1, keepdims=True)
    empty = (rs.ravel() <= 0)
    out = np.divide(out, rs, out=np.full_like(out, 1.0 / (2 * D)), where=rs > 0)
    if empty.any():
        out[empty] = 1.0 / (2 * D)
    return out.astype(np.float32)


# ----------------------------------------------------------------------------- step 1: score + diff
def run_score(out_dir: Path, device: str, n_epochs: int):
    import anndata as ad
    import comm_niche_study as cns
    import condition_study as cs
    import crc_response_topic_study as rt
    import explore_twosided as et
    import run_directions_real as rdr
    import seedtopic_ccc as st
    import split_contact_study as scs

    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    t0 = time.time()

    d = rdr.Data(TAG)
    z = d.z
    prov = json.loads((cs.RES / "edges" / TAG / "provenance.json").read_text())
    a = ad.read_h5ad(prov["input_path"])
    if not np.array_equal(np.asarray(a.obs_names, dtype=str), z["obs_names"]):
        raise ValueError("cells.h5ad and edges.npz cell order differ")

    X = sparse.csr_matrix(a.X, dtype=np.float32)
    lib = np.asarray(X.sum(1)).ravel()
    det = np.asarray((X > 0).mean(0)).ravel()
    var = np.asarray(a.var_names, dtype=str)
    obs = a.obs
    coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
    patient = obs["patient"].astype(str).to_numpy()
    niche = obs["niche"].astype(str).to_numpy()
    sample = obs["sample"].astype(str).to_numpy()
    ct = d.ct.astype(np.int64)
    type_names = [str(x) for x in z["celltype_names"]]
    program_names = list(d.topic_names)
    programs = [np.asarray(d.seeds[n]["pairs"]) for n in program_names]
    N, D, S = len(ct), len(program_names), len(type_names)
    seeds_md5 = hashlib.md5(json.dumps(d.seeds, sort_keys=True).encode()).hexdigest()

    logger.info("Start %s score git=%s cells=%d edges=%d types=%d programs=%d seeds_md5=%s",
                TAG, cns.git_commit(), N, len(d.src), S, D, seeds_md5)

    src, dst = d.src, z["dst"]
    # 1. Fit canonical SeedTopic on real directional edges [L_src ; R_dst]
    pairs = {"real": (src, dst)}
    n_docs = int(((np.asarray(d.L.sum(1)).ravel()[src] + np.asarray(d.R.sum(1)).ravel()[dst]) > 0).sum())
    n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
    early_stop = n_train >= scs.EARLY_STOP_MIN_DOCS
    t1 = time.time()
    sc_st_dict, st_info = et.seedtopic_pair_scores(
        d.L, d.R, pairs, d.gene_feats, d.seeds, work / "seedtopic", device, n_epochs, early_stop
    )
    shutil.rmtree(work / "seedtopic", ignore_errors=True)
    sc_st = sc_st_dict["real"].astype(np.float32)
    logger.info("SeedTopic done in %.0fs: %s", time.time() - t1, st_info)

    # 2. Non-compositional NB-rate SeedTopic (theta * edge_lr_rate) + model_free cognate LR product
    t2 = time.time()
    L_sum = np.asarray(d.L.sum(1)).ravel()
    R_sum = np.asarray(d.R.sum(1)).ravel()
    lr_rate = edge_lr_rate(L_sum, R_sum, lib, src, dst)
    sc_st_rate = (sc_st * lr_rate[:, None]).astype(np.float32)
    Ln, Rn = cs.normalise(d.L, lib), cs.normalise(d.R, lib)
    sc_mf = cs.mf_edge_scores(Ln, Rn, src, dst, d.lig, d.rec, programs).astype(np.float32)
    logger.info("seedtopic_rate + model_free done in %.0fs", time.time() - t2)

    # 3. Per-cell directional communication profiles [N, 2*D] summing to 1
    prof_st_rate = cell_comm_profiles(src, dst, sc_st_rate, N)
    prof_st = cell_comm_profiles(src, dst, sc_st, N)
    prof_mf = cell_comm_profiles(src, dst, sc_mf, N)

    # 4. NicheNet v2 downstream target scores (strictly non-LR genes) per cell [N, 18]
    lr_genes = {g for u in list(z["ligand_units"]) + list(z["receptor_units"]) for g in str(u).split("_")}
    nn_seeds, nn_vocab, nn_stats = rt.build_nichenet_target_seeds(d.seeds, var, det, lr_genes)
    nn_pws = rt.check_target_seeds(nn_seeds, nn_vocab)
    g2i = {g: i for i, g in enumerate(var)}
    v_cols = np.array([g2i[g] for g in nn_vocab], dtype=np.int64)
    Y_nn = rt.score_model_free_targets(sparse.csr_matrix(X[:, v_cols], dtype=np.float32), lib, nn_vocab, nn_seeds)
    del X

    # 5. Paired patient-level differential communication: CRC vs REF (6 pts) and TVA vs REF (7 pts)
    pats = sorted(np.unique(patient).tolist())
    P = len(pats)
    p2i = {p: i for i, p in enumerate(pats)}
    pat_i = np.array([p2i[p] for p in patient], dtype=np.int64)
    src_pat = pat_i[src]
    src_niche = niche[src]
    src_ct, dst_ct = ct[src], ct[dst]

    pw_rows, pair_rows = [], []
    for est, sc in (("seedtopic_rate", sc_st_rate), ("seedtopic_mclr", sc_st), ("seedtopic_prop", sc_st), ("model_free", sc_mf)):
        eps = EPS_FRAC * np.maximum(sc.mean(0), 1e-9)
        for case_dom in ("CRC", "TVA"):
            # (a) Pathway-level overall communication O: log(mean_edge_score + eps) per patient x domain
            dom_mat = {}
            for dom in (case_dom, "REF"):
                M = np.full((P, D), np.nan)
                for pi in range(P):
                    m = (src_pat == pi) & (src_niche == dom)
                    if m.sum() >= MIN_PAIR_EDGES:
                        M[pi] = np.log(sc[m].mean(0) + eps)
                if est == "seedtopic_mclr":
                    M = mclr_transform(M)
                dom_mat[dom] = M
            diff = dom_mat[case_dom] - dom_mat["REF"]
            mean, sd, n, t_raw, t_mod, p_mod, d0 = eb_paired_t(diff)
            q_mod = bh(p_mod)
            for dd in range(D):
                if not np.isfinite(p_mod[dd]):
                    continue
                wp, lopo = lopo_check_1d(diff[:, dd], mean[dd])
                pw_rows.append({
                    "estimator": est, "contrast": f"{case_dom}_vs_REF", "program": program_names[dd],
                    "n_patients": int(n[dd]), "n_same_sign": int((np.sign(diff[np.isfinite(diff[:, dd]), dd]) == np.sign(mean[dd])).sum()),
                    "logFC": float(mean[dd]), "sd": float(sd[dd]), "t_raw": float(t_raw[dd]),
                    "t_mod": float(t_mod[dd]), "p": float(p_mod[dd]), "q": float(q_mod[dd]),
                    "call": bool(q_mod[dd] < FDR_CALL), "lopo_worst_p": wp, "lopo_holds": lopo,
                })

            # (b) Sender -> Receiver x Pathway level (within-pair expression/co-activity, controlling composition!)
            # Key = patient * S * S + s * S + r
            pair_dom = {}
            for dom in (case_dom, "REF"):
                m = (src_niche == dom)
                key = (src_pat[m] * S + src_ct[m]) * S + dst_ct[m]
                nk = P * S * S
                cnt = np.bincount(key, minlength=nk).astype(np.float64)
                V = np.full((nk, D), np.nan)
                ok = cnt >= MIN_PAIR_EDGES
                for dd in range(D):
                    s_sum = np.bincount(key, weights=sc[m, dd].astype(np.float64), minlength=nk)
                    V[ok, dd] = np.log(s_sum[ok] / cnt[ok] + eps[dd])
                if est == "seedtopic_mclr":
                    V[ok] = mclr_transform(V[ok])
                pair_dom[dom] = V.reshape(P, S * S * D)
            pdiff = pair_dom[case_dom] - pair_dom["REF"]
            ok_col = np.isfinite(pdiff).sum(0) >= MIN_PATIENTS
            if ok_col.any():
                sub_d = pdiff[:, ok_col]
                mean, sd, n, t_raw, t_mod, p_mod, d0 = eb_paired_t(sub_d)
                q_mod = bh(p_mod)
                cols_idx = np.flatnonzero(ok_col)
                s_arr, r_arr, d_arr = np.unravel_index(cols_idx, (S, S, D))
                for k in range(len(cols_idx)):
                    if not np.isfinite(p_mod[k]):
                        continue
                    is_call = bool(q_mod[k] < FDR_CALL)
                    wp, lopo = lopo_check_1d(sub_d[:, k], mean[k]) if is_call else (np.nan, False)
                    pair_rows.append({
                        "estimator": est, "contrast": f"{case_dom}_vs_REF",
                        "sender": type_names[int(s_arr[k])], "receiver": type_names[int(r_arr[k])],
                        "program": program_names[int(d_arr[k])],
                        "n_patients": int(n[k]),
                        "n_same_sign": int((np.sign(sub_d[np.isfinite(sub_d[:, k]), k]) == np.sign(mean[k])).sum()),
                        "logFC": float(mean[k]), "t_raw": float(t_raw[k]), "t_mod": float(t_mod[k]),
                        "p": float(p_mod[k]), "q": float(q_mod[k]), "call": is_call,
                        "lopo_worst_p": wp, "lopo_holds": lopo,
                    })

    # 6. Independent NicheNet downstream target validation in CRC vs REF and TVA vs REF
    nn_rows = []
    for case_dom in ("CRC", "TVA"):
        M_case = np.full((P, len(nn_pws)), np.nan)
        M_ref = np.full((P, len(nn_pws)), np.nan)
        for pi in range(P):
            mc = (pat_i == pi) & (niche == case_dom)
            mr = (pat_i == pi) & (niche == "REF")
            if mc.sum() >= 100 and mr.sum() >= 100:
                M_case[pi] = Y_nn[mc].mean(0)
                M_ref[pi] = Y_nn[mr].mean(0)
        ndiff = M_case - M_ref
        mean, sd, n, t_raw, t_mod, p_mod, _ = eb_paired_t(ndiff)
        q_mod = bh(p_mod)
        for dd, pw in enumerate(nn_pws):
            if np.isfinite(p_mod[dd]):
                wp, lopo = lopo_check_1d(ndiff[:, dd], mean[dd])
                nn_rows.append({
                    "contrast": f"{case_dom}_vs_REF", "program": pw,
                    "n_patients": int(n[dd]), "nn_diff": float(mean[dd]),
                    "nn_t": float(t_mod[dd]), "nn_p": float(p_mod[dd]), "nn_q": float(q_mod[dd]),
                    "nn_lopo": lopo,
                })

    pd.DataFrame(pw_rows).to_csv(out_dir / "diff_pathways.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out_dir / "diff_pairs.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame(nn_rows).to_csv(out_dir / "nichenet_domain.csv", index=False)

    np.savez_compressed(
        out_dir / "profiles.npz",
        prof_st_rate=prof_st_rate, prof_st=prof_st, prof_mf=prof_mf, Y_nn=Y_nn.astype(np.float32),
        coords=coords.astype(np.float32), ct=ct.astype(np.int16),
        patient=patient, niche=niche, sample=sample,
        type_names=np.array(type_names), program_names=np.array(program_names),
        nn_pws=np.array(nn_pws),
    )
    shutil.rmtree(work, ignore_errors=True)
    (out_dir / "summary.json").write_text(json.dumps({
        "dataset": TAG, "n_cells": int(N), "n_edges": int(len(d.src)),
        "patients": pats, "type_names": type_names, "program_names": program_names,
        "st_info": st_info, "nn_stats": nn_stats, "seeds_md5": seeds_md5,
        "git_commit": cns.git_commit(), "canonical": st.CANONICAL,
        "runtime_score_s": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=1))
    logger.info("Step 1 (--score) finished in %.0fs", time.time() - t0)


# ----------------------------------------------------------------------------- step 2: Harmonics
def _fit_harmonics_mode(
    feat_mat: np.ndarray | None,
    ct_str: np.ndarray,
    coords: np.ndarray,
    patient: np.ndarray,
    niche: np.ndarray,
    mode: str,
    threshold: float = HARMONICS_PARAMS["threshold"],
) -> tuple[np.ndarray, dict]:
    """Run Harmonics_Model with Control = REF slices (7 pts) and Condition = CRC slices (6 pts)."""
    import anndata as ad
    from Harmonics.model import Harmonics_Model

    h = HARMONICS_PARAMS
    pats = sorted(np.unique(patient).tolist())
    ctrl_slices, ctrl_names, ctrl_idx = [], [], []
    case_slices, case_names, case_idx = [], [], []

    for p in pats:
        for dom, s_list, n_list, i_list in (("REF", ctrl_slices, ctrl_names, ctrl_idx),
                                            ("CRC", case_slices, case_names, case_idx)):
            idx = np.flatnonzero((patient == p) & (niche == dom))
            if len(idx) < 500:
                continue
            b = ad.AnnData(obs=pd.DataFrame({"cell_type": pd.Categorical(ct_str[idx])},
                                            index=[f"{p}_{dom}_{k}" for k in range(len(idx))]))
            b.obsm["spatial"] = np.asarray(coords[idx], dtype=np.float64)
            if feat_mat is not None:
                b.obsm[PROFILE_KEY] = sparse.csr_matrix(feat_mat[idx].astype(np.float64))
            s_list.append(b)
            n_list.append(f"{p}_{dom}")
            i_list.append(idx)

    kw = {"concat_label": "slice_name", "seed": h["seed"], "parallel": True,
          "verbose": True, "light_mode": h["light_mode"],
          "cond_list": case_slices, "cond_name_list": case_names}
    if feat_mat is not None:
        kw["proportion_label"] = PROFILE_KEY
    model = Harmonics_Model(ctrl_slices, ctrl_names, **kw)
    pp_kw = {"spatial_key": "spatial", "method": h["method"], "n_step": h["n_step"],
             "n_neighbors": h["n_neighbors"], "cut_percentage": h["cut_percentage"]}
    if feat_mat is None:
        pp_kw["ct_key"] = "cell_type"
    model.preprocess(**pp_kw)
    model.initialize_clusters(Qmax=h["Qmax"])
    model.hier_dist_match()
    try:
        model.select_solution(auto=True, metric=h["metric"], threshold=threshold,
                              return_adata=False, plot=False, save=False)
    except ValueError as e:
        logger.warning("%s basic auto selection failed (%s); using fewest niches", mode, e)
        model.select_solution(n_niche=min(model.cn_count_list_basic), auto=False,
                              return_adata=False, plot=False, save=False)

    basic_ids = [int(x) for x in model.cn_label_summary_basic]
    basic_map = {b: f"B{b}" for b in basic_ids}
    labels = np.full(len(patient), "", dtype=object)
    labels[np.concatenate(ctrl_idx)] = [basic_map[int(x)] for x in model.cn_label_basic]

    n_csn = 0
    try:
        model.initialize_clusters_cond(threshold=threshold,
                                       min_cell_per_niche=h["min_cell_per_niche"],
                                       Rmax=h["Rmax"])
        model.hier_dist_match_cond()
        model.select_solution_cond(auto=True, metric=h["metric"], threshold=threshold,
                                   return_adata=False, plot=False, save=False)
        cond_labs = [int(x) for x in model.cn_label_cond]
        summ = [int(x) for x in model.cn_label_summary_cond]
        n_basic = len(basic_ids)
        lab_map = {x: basic_map[x] if x in basic_map else f"R{x - n_basic}" for x in summ}
        labels[np.concatenate(case_idx)] = [lab_map[x] for x in cond_labs]
        n_csn = sum(1 for x in summ if x not in basic_map)
    except Exception as e:
        logger.warning("%s cond CSN selection failed (%s); basic only", mode, e)

    return labels, {"mode": mode, "threshold": float(threshold),
                    "n_basic": len(basic_ids), "n_csn": int(n_csn),
                    "n_ctrl_slices": len(ctrl_slices), "n_case_slices": len(case_slices)}


def run_harmonics(out_dir: Path):
    z = np.load(out_dir / "profiles.npz", allow_pickle=True)
    prof_st_rate = z["prof_st_rate"] if "prof_st_rate" in z.files else z["prof_st"]
    prof_mf, Y_nn = z["prof_mf"], z["Y_nn"]
    coords, ct = z["coords"], z["ct"]
    patient = z["patient"].astype(str)
    niche = z["niche"].astype(str)
    type_names = [str(x) for x in z["type_names"]]
    program_names = [str(x) for x in z["program_names"]]
    nn_pws = [str(x) for x in z["nn_pws"]]
    ct_str = np.array([type_names[i] for i in ct])
    D = len(program_names)

    lab_df = pd.DataFrame({"patient": patient, "niche": niche, "cell_type": ct_str})
    mode_diags, csn_rows = {}, []

    modes = [
        ("seedtopic_rate_thr0025", prof_st_rate, 0.025),
        ("seedtopic_rate_sharp3", sharpen_profiles(prof_st_rate, 3.0), 0.1),
        ("model_free_thr0025", prof_mf, 0.025),
        ("model_free_sharp3", sharpen_profiles(prof_mf, 3.0), 0.1),
        ("celltype_only", None, 0.1),
    ]
    st_pw = prof_st_rate[:, :D] + prof_st_rate[:, D:]

    for mode, feat, thr in modes:
        t0 = time.time()
        labs, diag = _fit_harmonics_mode(feat, ct_str, coords, patient, niche, mode, threshold=thr)
        diag["runtime_s"] = round(time.time() - t0, 1)
        mode_diags[mode] = diag
        lab_df[mode] = labs
        logger.info("Harmonics %s done in %.0fs: %s", mode, time.time() - t0, diag)

        # Characterise every discovered CSN (R*) on CRC cells
        crc_mask = (niche == "CRC") & (labs != "")
        basic_mask = crc_mask & np.char.startswith(labs.astype(str), "B")
        crc_pats = sorted(np.unique(patient[crc_mask]).tolist())
        csn_names = sorted({str(x) for x in labs[crc_mask] if str(x).startswith("R")})
        for csn in csn_names:
            m = crc_mask & (labs == csn)
            pat_shares = [float((m & (patient == p)).sum() / max((crc_mask & (patient == p)).sum(), 1))
                          for p in crc_pats]
            n_pat_rep = sum(s >= 0.01 for s in pat_shares)
            # Top 3 enriched SeedTopic programs in this CSN vs CRC basic niches
            delta_pw = st_pw[m].mean(0) - (st_pw[basic_mask].mean(0) if basic_mask.any() else st_pw[crc_mask].mean(0))
            top_idx = np.argsort(delta_pw)[::-1][:3]
            top_pws = ", ".join(f"{program_names[i]} (+{delta_pw[i]:.3f})" for i in top_idx)
            # Top 3 cell types in this CSN
            vc = pd.Series(ct_str[m]).value_counts(normalize=True).head(3)
            top_cts = ", ".join(f"{k} ({v:.0%})" for k, v in vc.items())
            # Independent NicheNet target enrichment of the #1 enriched program (paired across CRC patients)
            top_prog = program_names[int(top_idx[0])]
            nn_t, nn_p = np.nan, np.nan
            if top_prog in nn_pws and basic_mask.any():
                ni = nn_pws.index(top_prog)
                diffs = []
                for p in crc_pats:
                    mp_c = m & (patient == p)
                    mp_b = basic_mask & (patient == p)
                    if mp_c.sum() >= 20 and mp_b.sum() >= 20:
                        diffs.append(float(Y_nn[mp_c, ni].mean() - Y_nn[mp_b, ni].mean()))
                if len(diffs) >= 4:
                    arr = np.array(diffs)
                    sd = float(arr.std(ddof=1))
                    if sd > 1e-12:
                        nn_t = float(arr.mean() / (sd / np.sqrt(len(arr))))
                        nn_p = float(t_dist.sf(nn_t, df=len(arr) - 1))
            csn_rows.append({
                "mode": mode, "csn": csn, "n_cells": int(m.sum()),
                "crc_share": float(m.sum() / crc_mask.sum()),
                "patients_ge1pct": f"{n_pat_rep}/{len(crc_pats)}",
                "min_pat_share": round(min(pat_shares), 4),
                "max_pat_share": round(max(pat_shares), 4),
                "top_seedtopic_programs": top_pws,
                "top_cell_types": top_cts,
                "top_prog_nichenet_t": round(nn_t, 2) if np.isfinite(nn_t) else None,
                "top_prog_nichenet_p": round(nn_p, 4) if np.isfinite(nn_p) else None,
            })

    lab_df.to_csv(out_dir / "harmonics_labels.csv.gz", index=False)
    pd.DataFrame(csn_rows).to_csv(out_dir / "harmonics_csn_summary.csv", index=False)
    summ = json.loads((out_dir / "summary.json").read_text())
    summ["harmonics"] = mode_diags
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------- step 3: report
def _md(df: pd.DataFrame) -> str:
    if df.empty:
        return "none\n"
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        vals = [f"{v:.4g}" if isinstance(v, float) and np.isfinite(v) else ("NA" if isinstance(v, float) else str(v))
                for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def run_report(out_dir: Path):
    pw = pd.read_csv(out_dir / "diff_pathways.csv")
    pairs = pd.read_csv(out_dir / "diff_pairs.csv.gz")
    nn = pd.read_csv(out_dir / "nichenet_domain.csv")
    csn = pd.read_csv(out_dir / "harmonics_csn_summary.csv")
    summ = json.loads((out_dir / "summary.json").read_text())

    txt = [f"# SeedTopic Cell-Pair Topics + Harmonics Communication Niches ({TAG})\n",
           f"git {summ['git_commit']}, {summ['n_cells']} cells, {summ['n_edges']} edges, "
           f"{len(summ['patients'])} patients\n"]

    txt.append("## 1. Pathway-level differential communication (paired across patients) + NicheNet target validation\n")
    m = pw.merge(nn[["contrast", "program", "nn_diff", "nn_t", "nn_q", "nn_lopo"]],
                 on=["contrast", "program"], how="left")
    txt.append(_md(m.sort_values(["contrast", "estimator", "q"])))

    txt.append("## 2. Sender -> Receiver x Pathway differential communication summary (BH q < 0.05 & LOPO)\n")
    srows = []
    for (est, ctr), g in pairs.groupby(["estimator", "contrast"]):
        lv = g.call & g.lopo_holds
        srows.append({"estimator": est, "contrast": ctr, "tests": len(g),
                      "bh_calls": int(g.call.sum()),
                      "lopo_total": int(lv.sum()),
                      "lopo_pos": int((lv & (g.logFC > 0)).sum()),
                      "lopo_neg": int((lv & (g.logFC < 0)).sum())})
    txt.append(_md(pd.DataFrame(srows)))

    txt.append("### Top 25 positive LOPO-validated seedtopic_mclr CRC_vs_REF sender -> receiver calls\n")
    top_p = pairs[(pairs.estimator == "seedtopic_mclr") & (pairs.contrast == "CRC_vs_REF")
                  & pairs.call & pairs.lopo_holds & (pairs.logFC > 0)]
    txt.append(_md(top_p.sort_values("t_mod", ascending=False).head(25)[
        ["sender", "receiver", "program", "n_patients", "n_same_sign", "logFC", "t_mod", "q", "lopo_worst_p"]]))

    txt.append("## 3. Harmonics Condition-Specific Communication Niches (REF control vs CRC condition)\n")
    txt.append(_md(pd.DataFrame(list(summ.get("harmonics", {}).values()))))
    txt.append("### Discovered CRC-specific niches (CSNs)\n")
    txt.append(_md(csn))

    (out_dir / "REPORT.md").write_text("\n".join(txt))
    logger.info("Wrote %s", out_dir / "REPORT.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--score", action="store_true")
    g.add_argument("--harmonics", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_epochs", type=int, default=800)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.score:
        run_score(args.out_dir, args.device, args.n_epochs)
    elif args.harmonics:
        run_harmonics(args.out_dir)
    else:
        run_report(args.out_dir)


if __name__ == "__main__":
    main()
