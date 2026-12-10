#!/usr/bin/env python3
"""Post-hoc matched-denominator (N=860) and MIN_PAIR_EDGES sensitivity check on paired CRC.

Uses the already-saved score tensors (`native.npz`) for all 6 CCC methods on the exact
306,478-cell matched paired CRC cache (`real_crc_wtx`, 6 paired patients, 20 pathways, 20 types):
  1. Matched-860 comparison: restricts COMMOT, CellChat v2, LIANA+, and CellPhoneDB to the
     exact same 43 physically contacting directed cell-type pairs (43 x 20 = 860 triples)
     tested by SeedTopic and Raw LxR (MIN_PAIR_EDGES = 50 in both CRC & REF across all 6/6
     patients), and re-runs the identical Smyth EB paired t-test + BH q < 0.05 + LOPO +
     31-flip sign-flip null calibration.
  2. Edge-support census across MIN_PAIR_EDGES in {10, 25, 50, 100, 200} on the 1.82M-edge
     spatial kNN graph, plus SeedTopic call stability at higher thresholds (50, 100, 200)
     where the saved V tensor is exact.

Zero model retraining; CPU-only post-hoc evaluation on saved arrays.
"""
from __future__ import annotations

import json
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
import external_ccc_crc_benchmark as ext

CACHE_DIR = HERE / "bench_ccc_cache" / "real_crc_wtx"
SCORES_DIR = HERE / "bench_ccc_scores" / "real_crc_wtx"
OUT_DIR = HERE / "results_cellpair_harmonics" / "external_ccc_crc"

EPS_FRAC = 0.05


def edge_support_census() -> tuple[pd.DataFrame, np.ndarray]:
    """Count directed (sender, receiver) pairs meeting MIN_PAIR_EDGES in both CRC & REF across all 6 patients."""
    meta = json.loads((CACHE_DIR / "meta.json").read_text())
    S = len(meta["type_names"])
    U = int(meta["n_units"])
    D = len(meta["program_names"])

    import h5py
    with h5py.File(CACHE_DIR / "cells.h5ad", "r") as f:
        obs_g = f["obs"]
        def _read_col(name: str) -> np.ndarray:
            obj = obs_g[name]
            if isinstance(obj, h5py.Group) and "codes" in obj:
                cats = obj["categories"][:]
                return cats[obj["codes"][:]]
            return obj[:]
        ct = _read_col("cell_type_index").astype(np.int64)
        unit = _read_col("unit").astype(np.int64)
        group = _read_col("group").astype(np.int64)

    ez = np.load(CACHE_DIR / "edges.npz")
    src = ez["src"].astype(np.int64)
    dst = ez["dst"].astype(np.int64)

    # cnt[u, g, s, r] = number of directed edges s -> r in patient u, group g
    cnt = np.zeros((U, 2, S, S), dtype=np.int64)
    for g in (0, 1):
        m = group[src] == g
        key = (unit[src[m]] * S + ct[src[m]]) * S + ct[dst[m]]
        c = np.bincount(key, minlength=U * S * S).reshape(U, S, S)
        cnt[:, g] = c

    min_cnt = cnt.min(axis=(0, 1))  # [S, S]: minimum edge count across all 6 pts x 2 groups
    rows = []
    for thr in (10, 25, 50, 100, 200):
        mask_sr = min_cnt >= thr
        n_sr = int(mask_sr.sum())
        rows.append({
            "min_pair_edges": thr,
            "approx_min_cells_per_pat_cond": f"~{max(1, thr // 6)}–{thr // 2}",
            "n_sr_pairs_all6pts": n_sr,
            "n_triples_20pw": n_sr * D,
        })
    return pd.DataFrame(rows), min_cnt


def eval_on_mask(
    V: np.ndarray,
    eps: float | np.ndarray,
    mask_sr: np.ndarray,
    apply_mclr: bool,
    per_pw_eps: bool = False,
) -> tuple[dict, dict]:
    """Evaluate V [6, 2, S, S, D] restricted to directed cell-type pairs in mask_sr [S, S]."""
    U, _, S, _, D = V.shape
    if per_pw_eps:
        eps_arr = np.asarray(eps, dtype=np.float64)[None, None, None, :]
    else:
        eps_arr = float(eps)

    lc = np.log(V[:, 0] + eps_arr)
    lr = np.log(V[:, 1] + eps_arr)
    if apply_mclr:
        lc = lc - np.nanmedian(lc, axis=3, keepdims=True)
        lr = lr - np.nanmedian(lr, axis=3, keepdims=True)

    diff = lc - lr  # [U, S, S, D]
    s_idx, r_idx = np.nonzero(mask_sr)
    sub = diff[:, s_idx, r_idx, :].reshape(U, -1)  # [U, n_sr * D]
    res = ext.evaluate_diffs(sub)
    cal = ext.null_signflip_calibration(sub)
    return res, cal


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    census_df, min_cnt = edge_support_census()
    mask_50 = min_cnt >= 50
    assert int(mask_50.sum()) == 43, f"Expected 43 pairs at MIN_PAIR_EDGES=50, got {mask_50.sum()}"

    # Verify SeedTopic saved V matches mask_50 exactly
    st_z = np.load(SCORES_DIR / "seedtopic_matched" / "native.npz")
    V_st = st_z["V"].astype(np.float64)
    eps_st = st_z["eps"].astype(np.float64)
    st_finite_sr = np.all(np.isfinite(V_st), axis=(0, 1, 4))
    assert np.array_equal(st_finite_sr, mask_50), "SeedTopic finite mask differs from min_cnt >= 50"

    mf_z = np.load(SCORES_DIR / "model_free_matched" / "native.npz")
    V_mf = mf_z["V"].astype(np.float64)
    eps_mf = mf_z["eps"].astype(np.float64)

    # 1. Matched-860 comparison across all 6 methods (native & mCLR)
    m860_rows = []
    # SeedTopic (mCLR)
    res, cal = eval_on_mask(V_st, eps_st, mask_50, apply_mclr=True, per_pw_eps=True)
    m860_rows.append({
        "method": "SeedTopic (mCLR)",
        "tested_860": res["tests"],
        "bh_860": res["bh_calls"],
        "lopo_860": res["lopo_total"],
        "lopo_pos": res["lopo_pos"],
        "lopo_neg": res["lopo_neg"],
        "rate_pct": round(100.0 * res["lopo_total"] / max(res["tests"], 1), 2),
        "null_lopo_max": cal["null_lopo_max"],
        "null_lopo_mean": round(cal["null_lopo_mean"], 3),
    })

    # Raw LxR (native & mCLR)
    for label, apply_mclr in [("Raw LxR (native)", False), ("Raw LxR (mCLR)", True)]:
        res, cal = eval_on_mask(V_mf, eps_mf, mask_50, apply_mclr=apply_mclr, per_pw_eps=True)
        m860_rows.append({
            "method": label,
            "tested_860": res["tests"],
            "bh_860": res["bh_calls"],
            "lopo_860": res["lopo_total"],
            "lopo_pos": res["lopo_pos"],
            "lopo_neg": res["lopo_neg"],
            "rate_pct": round(100.0 * res["lopo_total"] / max(res["tests"], 1), 2),
            "null_lopo_max": cal["null_lopo_max"],
            "null_lopo_mean": round(cal["null_lopo_mean"], 3),
        })

    # External tools on the exact same 43 physically contacting cell-type pairs (860 triples)
    for tool, nice in [
        ("liana", "LIANA+"),
        ("cpdb", "CellPhoneDB"),
        ("commot", "COMMOT"),
        ("cellchat", "CellChat v2"),
    ]:
        V = np.load(SCORES_DIR / tool / "native.npz")["V"].astype(np.float64)
        pos_vals = V[np.isfinite(V) & (V > 0)]
        eps = EPS_FRAC * float(np.mean(pos_vals)) if len(pos_vals) > 0 else 1e-6
        for mode_tag, apply_mclr in [("native", False), ("mCLR", True)]:
            res, cal = eval_on_mask(V, eps, mask_50, apply_mclr=apply_mclr, per_pw_eps=False)
            m860_rows.append({
                "method": f"{nice} ({mode_tag})",
                "tested_860": res["tests"],
                "bh_860": res["bh_calls"],
                "lopo_860": res["lopo_total"],
                "lopo_pos": res["lopo_pos"],
                "lopo_neg": res["lopo_neg"],
                "rate_pct": round(100.0 * res["lopo_total"] / max(res["tests"], 1), 2),
                "null_lopo_max": cal["null_lopo_max"],
                "null_lopo_mean": round(cal["null_lopo_mean"], 3),
            })

    m860_df = pd.DataFrame(m860_rows)
    m860_df.to_csv(OUT_DIR / "matched860_summary.csv", index=False)

    # 2. SeedTopic stability at higher MIN_PAIR_EDGES thresholds (50, 100, 200)
    sens_rows = []
    for thr in (50, 100, 200):
        m_thr = min_cnt >= thr
        res, cal = eval_on_mask(V_st, eps_st, m_thr, apply_mclr=True, per_pw_eps=True)
        sens_rows.append({
            "min_pair_edges": thr,
            "n_sr_pairs": int(m_thr.sum()),
            "tested": res["tests"],
            "bh_calls": res["bh_calls"],
            "lopo_total": res["lopo_total"],
            "lopo_pos": res["lopo_pos"],
            "lopo_neg": res["lopo_neg"],
            "rate_pct": round(100.0 * res["lopo_total"] / max(res["tests"], 1), 2),
            "null_lopo_max": cal["null_lopo_max"],
        })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "min_edges_sensitivity.csv", index=False)

    print("\n=== Edge-Support Census (6 paired CRC patients, CRC & REF) ===")
    print(census_df.to_string(index=False))
    print("\n=== Matched-860 Denominator Comparison (all 6 methods on identical 43 contacting pairs) ===")
    print(m860_df.to_string(index=False))
    print("\n=== SeedTopic Sensitivity at MIN_PAIR_EDGES in {50, 100, 200} ===")
    print(sens_df.to_string(index=False))


if __name__ == "__main__":
    main()
