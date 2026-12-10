#!/usr/bin/env python3
"""Post-hoc check of seedtopic_mclr vs seedtopic_mclr_z and |logFC| floors on saved real-cohort arrays.

Zero model retraining; CPU-only evaluation on already-saved CRC, PF, and HCC arrays:
  1. Paired CRC (matched 306k-cell cache, native.npz):
     - Pathway-level (20 pw) & pair-level (860 pairs) comparison of `seedtopic_mclr` vs
       `seedtopic_mclr_z` = (O - median(O)) / (1.4826 * MAD(O)), plus exact 31-flip null.
     - Effect-size floor sensitivity (|logFC| >= 0.0, 0.10, 0.25) on `seedtopic_mclr` calls.
  2. Xenium Pulmonary Fibrosis (35 donors, K=8) & HCC Anti-PD-1 (7 donors, K=20):
     - Exact `+` vs `-` logFC breakdown and |logFC| >= 0.10 / 0.25 counts on saved diff_pairs & diff_pathways.
     - Patient x cell_type profile-level `mclr` vs `mclr_z` comparison from saved `profiles.npz`
       (tests whether dividing by MAD(O) is stable at K=8 on PF and K=20 on CRC/HCC).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cellpair_harmonics_study as chs
import cellpair_harmonics_unpaired as chu
import external_ccc_crc_benchmark as ext

SCORES_CRC = HERE / "bench_ccc_scores" / "real_crc_wtx" / "seedtopic_matched" / "native.npz"
RES = HERE / "results_cellpair_harmonics"
OUT = RES / "external_ccc_crc" / "mclr_z_and_lfc_real_check.csv"


def mclr_z(x: np.ndarray, axis: int = -1, floor: float = 1e-4) -> np.ndarray:
    """Robust per-profile z-score: (x - median(x)) / max(1.4826 * MAD(x), floor)."""
    med = np.nanmedian(x, axis=axis, keepdims=True)
    dev = x - med
    mad = 1.4826 * np.nanmedian(np.abs(dev), axis=axis, keepdims=True)
    return dev / np.maximum(mad, floor)


def eval_crc_matched() -> pd.DataFrame:
    """Compare seedtopic_mclr vs seedtopic_mclr_z & |logFC| floors on saved CRC native.npz."""
    z = np.load(SCORES_CRC)
    V = z["V"].astype(np.float64)        # [6, 2, 20, 20, 20]
    V_pw = z["V_pw"].astype(np.float64)  # [6, 2, 20]
    eps = z["eps"].astype(np.float64)    # [20]

    U, _, S, _, D = V.shape
    mask_sr = np.all(np.isfinite(V), axis=(0, 1, 4))
    s_idx, r_idx = np.nonzero(mask_sr)

    rows = []
    for mode in ("mclr", "mclr_z"):
        lc_pw = np.log(V_pw[:, 0] + eps[None, :])
        lr_pw = np.log(V_pw[:, 1] + eps[None, :])
        lc_p = np.log(V[:, 0] + eps[None, None, None, :])
        lr_p = np.log(V[:, 1] + eps[None, None, None, :])

        if mode == "mclr":
            lc_pw = lc_pw - np.nanmedian(lc_pw, axis=1, keepdims=True)
            lr_pw = lr_pw - np.nanmedian(lr_pw, axis=1, keepdims=True)
            lc_p = lc_p - np.nanmedian(lc_p, axis=3, keepdims=True)
            lr_p = lr_p - np.nanmedian(lr_p, axis=3, keepdims=True)
        else:
            lc_pw = mclr_z(lc_pw, axis=1)
            lr_pw = mclr_z(lr_pw, axis=1)
            lc_p = mclr_z(lc_p, axis=3)
            lr_p = mclr_z(lr_p, axis=3)

        dpw = lc_pw - lr_pw
        dpair = (lc_p - lr_p)[:, s_idx, r_idx, :].reshape(U, -1)

        r_pw = ext.evaluate_diffs(dpw)
        r_pair = ext.evaluate_diffs(dpair)
        cal_pair = ext.null_signflip_calibration(dpair)

        # Effect-size breakdown of LOPO calls
        lopo_eff = r_pair["mean"][r_pair["lopo_mask"]]
        pos_eff = lopo_eff[lopo_eff > 0]
        neg_eff = lopo_eff[lopo_eff < 0]

        for lfc_thr in ((0.0, 0.10, 0.25) if mode == "mclr" else (0.0,)):
            keep = r_pair["lopo_mask"] & (np.abs(r_pair["mean"]) >= lfc_thr)
            rows.append({
                "cohort": "CRC_matched_306k",
                "level": "edge_pair_860",
                "estimator": f"seedtopic_{mode}" + (f"_lfc>={lfc_thr:.2f}" if lfc_thr > 0 else ""),
                "pw_lopo": r_pw["lopo_total"],
                "pair_tested": r_pair["tests"],
                "pair_lopo_total": int(keep.sum()),
                "pair_lopo_pos": int((keep & (r_pair["mean"] > 0)).sum()),
                "pair_lopo_neg": int((keep & (r_pair["mean"] < 0)).sum()),
                "pos_median_eff": round(float(np.median(pos_eff)), 3) if len(pos_eff) else np.nan,
                "neg_median_eff": round(float(np.median(neg_eff)), 3) if len(neg_eff) else np.nan,
                "null_lopo_max": cal_pair["null_lopo_max"] if lfc_thr == 0.0 else 0,
            })
    return pd.DataFrame(rows)


def inspect_pf_hcc_saved() -> pd.DataFrame:
    """Summarize + vs - logFC breakdown and |logFC| floors on saved PF & HCC diff_pairs."""
    rows = []
    for cohort, contrast in [("xenium_pf", "Disease_vs_Control"), ("hcc_pd1", "R_vs_NR")]:
        df = pd.read_csv(RES / cohort / "diff_pairs.csv.gz")
        sub = df[(df["estimator"] == "seedtopic_mclr") & (df["contrast"] == contrast)]
        lopo = sub[sub["call"] & sub["lopo_holds"]]
        pos = lopo[lopo["logFC"] > 0]["logFC"].to_numpy()
        neg = lopo[lopo["logFC"] < 0]["logFC"].to_numpy()
        for thr in (0.0, 0.10, 0.25):
            keep = lopo[lopo["logFC"].abs() >= thr]
            rows.append({
                "cohort": cohort,
                "level": f"edge_pair_{len(sub)}",
                "estimator": "seedtopic_mclr" + (f"_lfc>={thr:.2f}" if thr > 0 else ""),
                "pw_lopo": np.nan,
                "pair_tested": len(sub),
                "pair_lopo_total": len(keep),
                "pair_lopo_pos": int((keep["logFC"] > 0).sum()),
                "pair_lopo_neg": int((keep["logFC"] < 0).sum()),
                "pos_median_eff": round(float(np.median(pos)), 3) if len(pos) else np.nan,
                "neg_median_eff": round(float(np.median(neg)), 3) if len(neg) else np.nan,
                "null_lopo_max": np.nan,
            })
    return pd.DataFrame(rows)


def eval_profile_mclr_vs_z() -> pd.DataFrame:
    """Compare mCLR vs mCLR_z on saved per-cell profiles across CRC (K=20), PF (K=8), HCC (K=20)."""
    rows = []
    # 1. PF (unpaired, 35 donors, K=8) & HCC (unpaired, 7 donors, K=20)
    for cohort, pos_lbl, neg_lbl in [
        ("xenium_pf", "Disease", "Control"),
        ("hcc_pd1", "R", "NR"),
    ]:
        z = np.load(RES / cohort / "profiles.npz", allow_pickle=True)
        P = z["prof_st"].astype(np.float64)  # [N, 2*D]
        D2 = P.shape[1]
        D = D2 // 2
        pat = z["patient"].astype(str)
        cond = z["condition"].astype(str) if "condition" in z.files else z["niche"].astype(str)
        ct = z["ct"].astype(np.int64)
        S = int(ct.max()) + 1

        pats = sorted(np.unique(pat))
        p_cond = np.array([cond[pat == p][0] for p in pats])
        g1 = p_cond == pos_lbl
        g0 = p_cond == neg_lbl

        # Aggregate patient x cell_type [U, S, 2*D]
        V = np.full((len(pats), S, D2), np.nan, dtype=np.float64)
        for u, p in enumerate(pats):
            mp = pat == p
            for s_i in range(S):
                m = mp & (ct == s_i)
                if m.sum() >= 10:
                    V[u, s_i] = P[m].mean(axis=0)

        pos_vals = P[P > 0]
        eps = 0.05 * float(np.mean(pos_vals)) if len(pos_vals) > 0 else 1e-6
        L = np.log(V + eps)

        for mode in ("mclr", "mclr_z"):
            X = L.copy()
            # Apply separately to send [0:D] and recv [D:2D] halves
            for sl in (slice(0, D), slice(D, D2)):
                if mode == "mclr":
                    X[:, :, sl] = X[:, :, sl] - np.nanmedian(X[:, :, sl], axis=2, keepdims=True)
                else:
                    X[:, :, sl] = mclr_z(X[:, :, sl], axis=2)

            X1 = X[g1].reshape(int(g1.sum()), -1)
            X0 = X[g0].reshape(int(g0.sum()), -1)
            mean_diff, _, n1, n0, _, _, p_mod, _ = chu.eb_two_sample_t(X1, X0)
            q = chs.bh(p_mod)
            tested = np.isfinite(p_mod)
            bh_mask = tested & (q < 0.05)
            lopo_mask = np.zeros(X1.shape[1], dtype=bool)
            for j in np.flatnonzero(bh_mask):
                _, holds = chu.lopo_two_sample(X1[:, j], X0[:, j], mean_diff[j])
                lopo_mask[j] = holds
            rows.append({
                "cohort": f"{cohort} (K={D})",
                "level": "cell_profile_2K",
                "estimator": f"seedtopic_{mode}",
                "tested": int(tested.sum()),
                "bh_calls": int(bh_mask.sum()),
                "lopo_total": int(lopo_mask.sum()),
                "lopo_pos": int((lopo_mask & (mean_diff > 0)).sum()),
                "lopo_neg": int((lopo_mask & (mean_diff < 0)).sum()),
            })
    return pd.DataFrame(rows)


def main() -> None:
    df_crc = eval_crc_matched()
    df_pf_hcc = inspect_pf_hcc_saved()
    df_all = pd.concat([df_crc, df_pf_hcc], ignore_index=True)
    df_all.to_csv(OUT, index=False)

    df_prof = eval_profile_mclr_vs_z()

    print("\n=== 1. Real Cohorts: seedtopic_mclr vs seedtopic_mclr_z & |logFC| Floors ===")
    print(df_all.to_string(index=False))
    print("\n=== 2. Unpaired Cohorts (PF K=8, HCC K=20): mCLR vs mCLR_z on Cell Profiles ===")
    print(df_prof.to_string(index=False))


if __name__ == "__main__":
    main()
