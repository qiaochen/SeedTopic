"""SeedTopic Cell-Pair Communication Topics + Harmonics Condition-Specific Communication Niches
for unpaired multi-patient cohorts:
  - hcc_pd1   (Visium whole-transcriptome, 7 patients: 3 NR control vs 4 R condition, 20 pathways)
  - xenium_pf (Xenium pulmonary fibrosis, 35 patients / 45 samples: 9 Control vs 26 Disease, 8 pathways)

Follows the exact same canonical SeedTopic + Harmonics framework validated on crc_wtx:
  Step 1 (--score, seededntm env, GPU):
    - Fit canonical SeedTopic (seedtopic_ccc.CANONICAL, early_stop iff n_train >= 50k) on real
      directional edges [L_src ; R_dst].
    - Compute 3 edge-level estimators:
        (1) seedtopic_rate = theta * edge_lr_rate (non-compositional NB expected rate)
        (2) seedtopic_prop = theta (simplex proportions)
        (3) model_free     = normalised cognate LR product
    - Build per-cell 2*D directional communication profiles [outgoing_D, incoming_D] summing to 1.
    - Run unpaired patient-level differential communication tests (case vs control, Smyth/limma
      EB moderated two-sample t-test + leave-one-patient-out check) at:
        (a) Pathway level
        (b) Sender -> Receiver x Pathway level (within-pair, controlling cell-type composition)
    - When whole-transcriptome non-LR genes are present (e.g. hcc_pd1), compute NicheNet v2
      downstream target scores (strictly non-LR genes) for independent biological validation.

  Step 2 (--harmonics, harmonics env, CPU):
    - Run Harmonics_Model (Control slices vs Case slices, per-sample spatial frames) across 5
      matched modes: seedtopic_rate_thr0025, seedtopic_rate_sharp3, model_free_thr0025,
      model_free_sharp3, celltype_only.
    - Characterise every discovered Condition-Specific Niche (CSN, R*) by size, cross-patient
      replication, enriched SeedTopic programs, cell types, and (when available) NicheNet
      downstream target activation paired across case patients.

Outputs: results_cellpair_harmonics/<tag>/
  {profiles.npz, diff_pathways.csv, diff_pairs.csv.gz, nichenet_domain.csv,
   harmonics_labels.csv.gz, harmonics_csn_summary.csv, summary.json, REPORT.md}

Usage:
  python experiments/cellpair/cellpair_harmonics_unpaired.py --tag hcc_pd1 --score --device cuda:0
  python experiments/cellpair/cellpair_harmonics_unpaired.py --tag hcc_pd1 --harmonics
  python experiments/cellpair/cellpair_harmonics_unpaired.py --tag hcc_pd1 --report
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

import cellpair_harmonics_study as ch  # noqa: E402

DATASET_SPEC = {
    "hcc_pd1": {
        "ctrl": "NR", "case": "R", "min_pair_edges": 20, "min_ctrl_pts": 3, "min_case_pts": 3,
        "min_slice_cells": 200, "min_cell_per_niche": 150,
    },
    "xenium_pf": {
        "ctrl": "Control", "case": "Disease", "min_pair_edges": 50, "min_ctrl_pts": 5, "min_case_pts": 10,
        "min_slice_cells": 500, "min_cell_per_niche": 500,
    },
}

logger = logging.getLogger("cellpair_harmonics_unpaired")


# ----------------------------------------------------------------------------- unpaired EB stats
def eb_two_sample_t(
    Y_case: np.ndarray, Y_ctrl: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Column-wise Smyth (2004) / limma EB moderated two-sided two-sample t-test
    (pooled variance across case & control, moderated across M features).
    Returns (diff, se_raw, n_case, n_ctrl, t_raw, t_mod, p_mod, d0).
    """
    fc = np.isfinite(Y_case)
    f0 = np.isfinite(Y_ctrl)
    n1 = fc.sum(0).astype(np.float64)
    n0 = f0.sum(0).astype(np.float64)
    y1 = np.where(fc, Y_case, 0.0)
    y0 = np.where(f0, Y_ctrl, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m1 = y1.sum(0) / n1
        m0 = y0.sum(0) / n0
        diff = m1 - m0
        ss1 = np.where(fc, (y1 - m1[None, :]) ** 2, 0.0).sum(0)
        ss0 = np.where(f0, (y0 - m0[None, :]) ** 2, 0.0).sum(0)
        df = n1 + n0 - 2.0
        s2 = (ss1 + ss0) / np.maximum(df, 1.0)
        scale = 1.0 / np.maximum(n1, 1.0) + 1.0 / np.maximum(n0, 1.0)
    se_raw = np.sqrt(np.maximum(s2 * scale, 0.0))
    ok = (n1 >= 2) & (n0 >= 2) & (df >= 2) & (s2 > 1e-14) & np.isfinite(diff)
    M = Y_case.shape[1]
    t_raw = np.full(M, np.nan)
    t_mod = np.full(M, np.nan)
    p_mod = np.full(M, np.nan)
    d0 = 0.0
    if ok.sum() >= 5:
        df_ok = df[ok]
        v = np.maximum(s2[ok], 1e-14)
        e = np.log(v) - polygamma(0, df_ok / 2.0) + np.log(df_ok / 2.0)
        emean = float(np.mean(e))
        evar = float(np.var(e, ddof=1) - np.mean(polygamma(1, df_ok / 2.0)))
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
        s2_post = (d0 * s02 + df_ok * v) / (d0 + df_ok)
        t_raw[ok] = diff[ok] / np.sqrt(v * scale[ok])
        t_mod[ok] = diff[ok] / np.sqrt(s2_post * scale[ok])
        p_mod[ok] = 2.0 * t_dist.sf(np.abs(t_mod[ok]), df=d0 + df_ok)
    elif ok.sum() > 0:
        t_raw[ok] = diff[ok] / se_raw[ok]
        t_mod[ok] = t_raw[ok]
        p_mod[ok] = 2.0 * t_dist.sf(np.abs(t_raw[ok]), df=df[ok])
    return diff, se_raw, n1, n0, t_raw, t_mod, p_mod, float(d0)


def lopo_two_sample(y_case: np.ndarray, y_ctrl: np.ndarray, sign: float) -> tuple[float, bool]:
    """Leave-one-patient-out two-sided two-sample t check preserving sign."""
    c1 = y_case[np.isfinite(y_case)]
    c0 = y_ctrl[np.isfinite(y_ctrl)]
    if len(c1) < 3 or len(c0) < 3:
        return 1.0, False
    worst, holds = 0.0, True
    for drop_group in (1, 0):
        arr = c1 if drop_group == 1 else c0
        for i in range(len(arr)):
            a1 = np.delete(c1, i) if drop_group == 1 else c1
            a0 = c0 if drop_group == 1 else np.delete(c0, i)
            d = float(a1.mean() - a0.mean())
            df = len(a1) + len(a0) - 2
            s2 = float(((a1 - a1.mean()) ** 2).sum() + ((a0 - a0.mean()) ** 2).sum()) / df
            if s2 <= 1e-14 or np.sign(d) != np.sign(sign):
                p_i = 1.0
            else:
                se = np.sqrt(s2 * (1.0 / len(a1) + 1.0 / len(a0)))
                p_i = float(2.0 * t_dist.sf(abs(d / se), df=df))
            worst = max(worst, p_i)
            holds &= (p_i < ch.LOPO_P)
    return float(worst), bool(holds)


# ----------------------------------------------------------------------------- step 1: score + diff
def run_score(tag: str, out_dir: Path, device: str, n_epochs: int):
    import anndata as ad
    import comm_niche_study as cns
    import condition_study as cs
    import crc_response_topic_study as rt
    import explore_twosided as et
    import run_directions_real as rdr
    import seedtopic_ccc as st
    import split_contact_study as scs

    spec = DATASET_SPEC[tag]
    ctrl_lbl, case_lbl = spec["ctrl"], spec["case"]
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    t0 = time.time()

    d = rdr.Data(tag)
    z = d.z
    prov = json.loads((cs.RES / "edges" / tag / "provenance.json").read_text())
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
    condition = obs["condition"].astype(str).to_numpy()
    sample = obs["sample"].astype(str).to_numpy()
    ct = d.ct.astype(np.int64)
    type_names = [str(x) for x in z["celltype_names"]]
    program_names = list(d.topic_names)
    programs = [np.asarray(d.seeds[n]["pairs"]) for n in program_names]
    N, D, S = len(ct), len(program_names), len(type_names)
    seeds_md5 = hashlib.md5(json.dumps(d.seeds, sort_keys=True).encode()).hexdigest()

    logger.info("Start %s score git=%s cells=%d edges=%d types=%d programs=%d seeds_md5=%s",
                tag, cns.git_commit(), N, len(d.src), S, D, seeds_md5)

    src, dst = d.src, z["dst"]
    # 1. Fit canonical SeedTopic on real directional edges [L_src ; R_dst]
    pairs = {"real": (src, dst)}
    L_sum = np.asarray(d.L.sum(1)).ravel()
    R_sum = np.asarray(d.R.sum(1)).ravel()
    n_docs = int(((L_sum[src] + R_sum[dst]) > 0).sum())
    n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
    early_stop = n_train >= scs.EARLY_STOP_MIN_DOCS
    t1 = time.time()
    sc_st_dict, st_info = et.seedtopic_pair_scores(
        d.L, d.R, pairs, d.gene_feats, d.seeds, work / "seedtopic", device, n_epochs, early_stop
    )
    shutil.rmtree(work / "seedtopic", ignore_errors=True)
    sc_st = sc_st_dict["real"].astype(np.float32)
    logger.info("SeedTopic done in %.0fs: %s", time.time() - t1, st_info)

    # 2. Non-compositional NB-rate SeedTopic + model_free cognate LR product
    t2 = time.time()
    lr_rate = ch.edge_lr_rate(L_sum, R_sum, lib, src, dst)
    sc_st_rate = (sc_st * lr_rate[:, None]).astype(np.float32)
    Ln, Rn = cs.normalise(d.L, lib), cs.normalise(d.R, lib)
    sc_mf = cs.mf_edge_scores(Ln, Rn, src, dst, d.lig, d.rec, programs).astype(np.float32)
    logger.info("seedtopic_rate + model_free done in %.0fs", time.time() - t2)

    # 3. Per-cell directional communication profiles [N, 2*D] summing to 1
    prof_st_rate = ch.cell_comm_profiles(src, dst, sc_st_rate, N)
    prof_st = ch.cell_comm_profiles(src, dst, sc_st, N)
    prof_mf = ch.cell_comm_profiles(src, dst, sc_mf, N)

    # 4. NicheNet v2 downstream target scores (strictly non-LR genes) when whole-transcriptome genes exist
    nn_pws, nn_stats = [], {}
    Y_nn = np.zeros((N, 0), dtype=np.float32)
    if len(var) >= 2000:
        lr_genes = {g for u in list(z["ligand_units"]) + list(z["receptor_units"]) for g in str(u).split("_")}
        nn_seeds, nn_vocab, nn_stats = rt.build_nichenet_target_seeds(d.seeds, var, det, lr_genes)
        if nn_seeds:
            nn_pws = rt.check_target_seeds(nn_seeds, nn_vocab)
            g2i = {g: i for i, g in enumerate(var)}
            v_cols = np.array([g2i[g] for g in nn_vocab], dtype=np.int64)
            Y_nn = rt.score_model_free_targets(
                sparse.csr_matrix(X[:, v_cols], dtype=np.float32), lib, nn_vocab, nn_seeds
            ).astype(np.float32)
    del X

    # 5. Unpaired patient-level differential communication (case vs ctrl)
    ctrl_pats = sorted(np.unique(patient[condition == ctrl_lbl]).tolist())
    case_pats = sorted(np.unique(patient[condition == case_lbl]).tolist())
    all_pats = ctrl_pats + case_pats
    P_ctrl, P_case, P = len(ctrl_pats), len(case_pats), len(all_pats)
    p2i = {p: i for i, p in enumerate(all_pats)}
    pat_i = np.array([p2i[p] for p in patient], dtype=np.int64)
    src_pat = pat_i[src]
    src_ct, dst_ct = ct[src], ct[dst]
    contrast_name = f"{case_lbl}_vs_{ctrl_lbl}"

    pw_rows, pair_rows = [], []
    for est, sc in (("seedtopic_rate", sc_st_rate), ("seedtopic_mclr", sc_st), ("seedtopic_prop", sc_st), ("model_free", sc_mf)):
        eps = ch.EPS_FRAC * np.maximum(sc.mean(0), 1e-9)
        # (a) Pathway level
        M = np.full((P, D), np.nan)
        for pi in range(P):
            m = (src_pat == pi)
            if m.sum() >= spec["min_pair_edges"]:
                M[pi] = np.log(sc[m].mean(0) + eps)
        if est == "seedtopic_mclr":
            M = ch.mclr_transform(M)
        Y_ctrl, Y_case = M[:P_ctrl], M[P_ctrl:]
        diff, se, n1, n0, t_raw, t_mod, p_mod, d0 = eb_two_sample_t(Y_case, Y_ctrl)
        q_mod = ch.bh(p_mod)
        for dd in range(D):
            if not np.isfinite(p_mod[dd]):
                continue
            wp, lopo = lopo_two_sample(Y_case[:, dd], Y_ctrl[:, dd], diff[dd])
            pw_rows.append({
                "estimator": est, "contrast": contrast_name, "program": program_names[dd],
                "n_case": int(n1[dd]), "n_ctrl": int(n0[dd]),
                "logFC": float(diff[dd]), "se": float(se[dd]),
                "t_raw": float(t_raw[dd]), "t_mod": float(t_mod[dd]),
                "p": float(p_mod[dd]), "q": float(q_mod[dd]),
                "call": bool(q_mod[dd] < ch.FDR_CALL), "lopo_worst_p": wp, "lopo_holds": lopo,
            })

        # (b) Sender -> Receiver x Pathway level
        key = (src_pat * S + src_ct) * S + dst_ct
        nk = P * S * S
        cnt = np.bincount(key, minlength=nk).astype(np.float64)
        V = np.full((nk, D), np.nan)
        ok = cnt >= spec["min_pair_edges"]
        for dd in range(D):
            s_sum = np.bincount(key, weights=sc[:, dd].astype(np.float64), minlength=nk)
            V[ok, dd] = np.log(s_sum[ok] / cnt[ok] + eps[dd])
        if est == "seedtopic_mclr":
            V[ok] = ch.mclr_transform(V[ok])
        V = V.reshape(P, S * S * D)
        Vc, V0 = V[P_ctrl:], V[:P_ctrl]
        ok_col = (np.isfinite(Vc).sum(0) >= spec["min_case_pts"]) & (np.isfinite(V0).sum(0) >= spec["min_ctrl_pts"])
        if ok_col.any():
            sub_c, sub_0 = Vc[:, ok_col], V0[:, ok_col]
            diff, se, n1, n0, t_raw, t_mod, p_mod, d0 = eb_two_sample_t(sub_c, sub_0)
            q_mod = ch.bh(p_mod)
            cols_idx = np.flatnonzero(ok_col)
            s_arr, r_arr, d_arr = np.unravel_index(cols_idx, (S, S, D))
            for k in range(len(cols_idx)):
                if not np.isfinite(p_mod[k]):
                    continue
                is_call = bool(q_mod[k] < ch.FDR_CALL)
                wp, lopo = lopo_two_sample(sub_c[:, k], sub_0[:, k], diff[k]) if is_call else (np.nan, False)
                pair_rows.append({
                    "estimator": est, "contrast": contrast_name,
                    "sender": type_names[int(s_arr[k])], "receiver": type_names[int(r_arr[k])],
                    "program": program_names[int(d_arr[k])],
                    "n_case": int(n1[k]), "n_ctrl": int(n0[k]),
                    "logFC": float(diff[k]), "t_raw": float(t_raw[k]), "t_mod": float(t_mod[k]),
                    "p": float(p_mod[k]), "q": float(q_mod[k]), "call": is_call,
                    "lopo_worst_p": wp, "lopo_holds": lopo,
                })

    # 6. NicheNet downstream target validation (case vs ctrl across patients)
    nn_rows = []
    if len(nn_pws) > 0:
        M_nn = np.full((P, len(nn_pws)), np.nan)
        for pi in range(P):
            m = (pat_i == pi)
            if m.sum() >= 100:
                M_nn[pi] = Y_nn[m].mean(0)
        Y0_nn, Yc_nn = M_nn[:P_ctrl], M_nn[P_ctrl:]
        diff, _, n1, n0, _, t_mod, p_mod, _ = eb_two_sample_t(Yc_nn, Y0_nn)
        q_mod = ch.bh(p_mod)
        for dd, pw in enumerate(nn_pws):
            if np.isfinite(p_mod[dd]):
                wp, lopo = lopo_two_sample(Yc_nn[:, dd], Y0_nn[:, dd], diff[dd])
                nn_rows.append({
                    "contrast": contrast_name, "program": pw,
                    "n_case": int(n1[dd]), "n_ctrl": int(n0[dd]),
                    "nn_diff": float(diff[dd]), "nn_t": float(t_mod[dd]),
                    "nn_p": float(p_mod[dd]), "nn_q": float(q_mod[dd]), "nn_lopo": lopo,
                })

    pd.DataFrame(pw_rows).to_csv(out_dir / "diff_pathways.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out_dir / "diff_pairs.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame(nn_rows).to_csv(out_dir / "nichenet_domain.csv", index=False)

    np.savez_compressed(
        out_dir / "profiles.npz",
        prof_st_rate=prof_st_rate, prof_st=prof_st, prof_mf=prof_mf, Y_nn=Y_nn,
        coords=coords.astype(np.float32), ct=ct.astype(np.int16),
        patient=patient, condition=condition, sample=sample,
        type_names=np.array(type_names), program_names=np.array(program_names),
        nn_pws=np.array(nn_pws),
    )
    shutil.rmtree(work, ignore_errors=True)
    (out_dir / "summary.json").write_text(json.dumps({
        "dataset": tag, "contrast": contrast_name, "ctrl": ctrl_lbl, "case": case_lbl,
        "n_cells": int(N), "n_edges": int(len(d.src)),
        "ctrl_patients": ctrl_pats, "case_patients": case_pats,
        "type_names": type_names, "program_names": program_names,
        "st_info": st_info, "nn_stats": nn_stats, "seeds_md5": seeds_md5,
        "git_commit": cns.git_commit(), "canonical": st.CANONICAL,
        "runtime_score_s": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=1))
    logger.info("Step 1 (--score) finished for %s in %.0fs", tag, time.time() - t0)


# ----------------------------------------------------------------------------- step 2: Harmonics
def _fit_harmonics_unpaired(
    feat_mat: np.ndarray | None,
    ct_str: np.ndarray,
    coords: np.ndarray,
    sample: np.ndarray,
    condition: np.ndarray,
    ctrl_lbl: str,
    case_lbl: str,
    mode: str,
    threshold: float,
    min_slice_cells: int,
    min_cell_per_niche: int,
) -> tuple[np.ndarray, dict]:
    import anndata as ad
    from Harmonics.model import Harmonics_Model

    h = ch.HARMONICS_PARAMS
    samples = sorted(np.unique(sample).tolist())
    ctrl_slices, ctrl_names, ctrl_idx = [], [], []
    case_slices, case_names, case_idx = [], [], []

    for s in samples:
        idx = np.flatnonzero(sample == s)
        if len(idx) < min_slice_cells:
            continue
        cond_vals = np.unique(condition[idx])
        if len(cond_vals) != 1:
            raise ValueError(f"sample {s} spans multiple conditions: {cond_vals}")
        dom = str(cond_vals[0])
        b = ad.AnnData(obs=pd.DataFrame({"cell_type": pd.Categorical(ct_str[idx])},
                                        index=[f"{s}_{k}" for k in range(len(idx))]))
        b.obsm["spatial"] = np.asarray(coords[idx], dtype=np.float64)
        if feat_mat is not None:
            b.obsm[ch.PROFILE_KEY] = sparse.csr_matrix(feat_mat[idx].astype(np.float64))
        if dom == ctrl_lbl:
            ctrl_slices.append(b); ctrl_names.append(s); ctrl_idx.append(idx)
        elif dom == case_lbl:
            case_slices.append(b); case_names.append(s); case_idx.append(idx)

    kw = {"concat_label": "slice_name", "seed": h["seed"], "parallel": True,
          "verbose": True, "light_mode": h["light_mode"],
          "cond_list": case_slices, "cond_name_list": case_names}
    if feat_mat is not None:
        kw["proportion_label"] = ch.PROFILE_KEY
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
    labels = np.full(len(sample), "", dtype=object)
    labels[np.concatenate(ctrl_idx)] = [basic_map[int(x)] for x in model.cn_label_basic]

    n_csn = 0
    try:
        model.initialize_clusters_cond(threshold=threshold,
                                       min_cell_per_niche=min_cell_per_niche,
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


def run_harmonics(tag: str, out_dir: Path):
    spec = DATASET_SPEC[tag]
    ctrl_lbl, case_lbl = spec["ctrl"], spec["case"]
    z = np.load(out_dir / "profiles.npz", allow_pickle=True)
    prof_st_rate = z["prof_st_rate"]
    prof_mf, Y_nn = z["prof_mf"], z["Y_nn"]
    coords, ct = z["coords"], z["ct"]
    patient = z["patient"].astype(str)
    condition = z["condition"].astype(str)
    sample = z["sample"].astype(str)
    type_names = [str(x) for x in z["type_names"]]
    program_names = [str(x) for x in z["program_names"]]
    nn_pws = [str(x) for x in z["nn_pws"]]
    ct_str = np.array([type_names[i] for i in ct])
    D = len(program_names)

    lab_df = pd.DataFrame({"patient": patient, "sample": sample, "condition": condition, "cell_type": ct_str})
    mode_diags, csn_rows = {}, []
    modes = [
        ("seedtopic_rate_thr0025", prof_st_rate, 0.025),
        ("seedtopic_rate_sharp3", ch.sharpen_profiles(prof_st_rate, 3.0), 0.1),
        ("model_free_thr0025", prof_mf, 0.025),
        ("model_free_sharp3", ch.sharpen_profiles(prof_mf, 3.0), 0.1),
        ("celltype_only", None, 0.1),
    ]
    st_pw = prof_st_rate[:, :D] + prof_st_rate[:, D:]

    for mode, feat, thr in modes:
        t0 = time.time()
        labs, diag = _fit_harmonics_unpaired(
            feat, ct_str, coords, sample, condition, ctrl_lbl, case_lbl, mode,
            threshold=thr, min_slice_cells=spec["min_slice_cells"],
            min_cell_per_niche=spec["min_cell_per_niche"],
        )
        diag["runtime_s"] = round(time.time() - t0, 1)
        mode_diags[mode] = diag
        lab_df[mode] = labs
        logger.info("Harmonics %s (%s) done in %.0fs: %s", tag, mode, time.time() - t0, diag)

        case_mask = (condition == case_lbl) & (labs != "")
        basic_mask = case_mask & np.char.startswith(labs.astype(str), "B")
        case_pats = sorted(np.unique(patient[case_mask]).tolist())
        csn_names = sorted({str(x) for x in labs[case_mask] if str(x).startswith("R")})
        for csn in csn_names:
            m = case_mask & (labs == csn)
            pat_shares = [float((m & (patient == p)).sum() / max((case_mask & (patient == p)).sum(), 1))
                          for p in case_pats]
            n_pat_rep = sum(s >= 0.01 for s in pat_shares)
            delta_pw = st_pw[m].mean(0) - (st_pw[basic_mask].mean(0) if basic_mask.any() else st_pw[case_mask].mean(0))
            top_idx = np.argsort(delta_pw)[::-1][:3]
            top_pws = ", ".join(f"{program_names[i]} ({delta_pw[i]:+.3f})" for i in top_idx)
            vc = pd.Series(ct_str[m]).value_counts(normalize=True).head(3)
            top_cts = ", ".join(f"{k} ({v:.0%})" for k, v in vc.items())
            top_prog = program_names[int(top_idx[0])]
            nn_t, nn_p = np.nan, np.nan
            if top_prog in nn_pws and basic_mask.any() and Y_nn.shape[1] > 0:
                ni = nn_pws.index(top_prog)
                diffs = []
                for p in case_pats:
                    mp_c = m & (patient == p)
                    mp_b = basic_mask & (patient == p)
                    if mp_c.sum() >= 15 and mp_b.sum() >= 15:
                        diffs.append(float(Y_nn[mp_c, ni].mean() - Y_nn[mp_b, ni].mean()))
                if len(diffs) >= 3:
                    arr = np.array(diffs)
                    sd = float(arr.std(ddof=1))
                    if sd > 1e-12:
                        nn_t = float(arr.mean() / (sd / np.sqrt(len(arr))))
                        nn_p = float(t_dist.sf(nn_t, df=len(arr) - 1))
            csn_rows.append({
                "mode": mode, "csn": csn, "n_cells": int(m.sum()),
                "case_share": float(m.sum() / case_mask.sum()),
                "patients_ge1pct": f"{n_pat_rep}/{len(case_pats)}",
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
def run_report(tag: str, out_dir: Path):
    pw = pd.read_csv(out_dir / "diff_pathways.csv")
    pairs = pd.read_csv(out_dir / "diff_pairs.csv.gz") if (out_dir / "diff_pairs.csv.gz").stat().st_size > 20 else pd.DataFrame()
    nn_path = out_dir / "nichenet_domain.csv"
    nn = pd.read_csv(nn_path) if nn_path.exists() and nn_path.stat().st_size > 10 else pd.DataFrame()
    csn_path = out_dir / "harmonics_csn_summary.csv"
    csn = pd.read_csv(csn_path) if csn_path.exists() and csn_path.stat().st_size > 10 else pd.DataFrame()
    summ = json.loads((out_dir / "summary.json").read_text())

    txt = [f"# SeedTopic Cell-Pair Topics + Harmonics Communication Niches ({tag}: {summ['contrast']})\n",
           f"git {summ['git_commit']}, {summ['n_cells']} cells, {summ['n_edges']} edges, "
           f"{len(summ['ctrl_patients'])} {summ['ctrl']} vs {len(summ['case_patients'])} {summ['case']} patients\n"]

    txt.append("## 1. Pathway-level differential communication (unpaired EB moderated t across patients)\n")
    if not nn.empty:
        m = pw.merge(nn[["contrast", "program", "nn_diff", "nn_t", "nn_q", "nn_lopo"]],
                     on=["contrast", "program"], how="left")
    else:
        m = pw
    txt.append(ch._md(m.sort_values(["estimator", "q"])))

    txt.append("## 2. Sender -> Receiver x Pathway differential communication summary (BH q < 0.05 & LOPO)\n")
    if not pairs.empty:
        srows = []
        for (est, ctr), g in pairs.groupby(["estimator", "contrast"]):
            lv = g.call & g.lopo_holds
            srows.append({"estimator": est, "contrast": ctr, "tests": len(g),
                          "bh_calls": int(g.call.sum()), "lopo_total": int(lv.sum()),
                          "lopo_pos": int((lv & (g.logFC > 0)).sum()),
                          "lopo_neg": int((lv & (g.logFC < 0)).sum())})
        txt.append(ch._md(pd.DataFrame(srows)))
        top_p = pairs[(pairs.estimator == "seedtopic_mclr") & pairs.call & pairs.lopo_holds & (pairs.logFC > 0)]
        txt.append("### Top 25 positive LOPO-validated seedtopic_mclr sender -> receiver calls\n")
        txt.append(ch._md(top_p.sort_values("t_mod", ascending=False).head(25)[
            ["sender", "receiver", "program", "n_case", "n_ctrl", "logFC", "t_mod", "q", "lopo_worst_p"]]))
    else:
        txt.append("none\n")

    txt.append("## 3. Harmonics Condition-Specific Communication Niches\n")
    txt.append(ch._md(pd.DataFrame(list(summ.get("harmonics", {}).values()))))
    txt.append("### Discovered Condition-Specific Niches (CSNs)\n")
    txt.append(ch._md(csn))

    (out_dir / "REPORT.md").write_text("\n".join(txt))
    logger.info("Wrote %s", out_dir / "REPORT.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", choices=sorted(DATASET_SPEC), required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--score", action="store_true")
    g.add_argument("--harmonics", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_epochs", type=int, default=800)
    ap.add_argument("--out_dir", type=Path, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = args.out_dir or (HERE / "results_cellpair_harmonics" / args.tag)

    if args.score:
        run_score(args.tag, out_dir, args.device, args.n_epochs)
    elif args.harmonics:
        run_harmonics(args.tag, out_dir)
    else:
        run_report(args.tag, out_dir)


if __name__ == "__main__":
    main()
