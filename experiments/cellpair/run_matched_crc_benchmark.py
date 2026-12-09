#!/usr/bin/env python3
"""Strict apples-to-apples matched benchmark of canonical SeedTopic and Raw LxR
on the exact exported 12-sample paired CRC cache (`bench_ccc_cache/real_crc_wtx`:
306,478 cells, 1,824,338 directed k=6 spatial edges, 6 paired patients, REF + CRC only).

Runs SeedTopic (--seedtopic) and Raw LxR (--model-free) in separate processes so
wall-clock runtime and peak memory (MaxRSS, GPU VRAM) are strictly isolated and
directly comparable to LIANA+, CellPhoneDB, CellChat v2, and COMMOT on the exact
same input cache.

Usage:
  python experiments/cellpair/run_matched_crc_benchmark.py --seedtopic --device cuda:0
  python experiments/cellpair/run_matched_crc_benchmark.py --model-free
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cellpair_harmonics_study as chs
import condition_study as cs
import external_ccc_crc_benchmark as ext
import explore_twosided as et
import seedtopic_ccc as scs

CACHE_DIR = HERE / "bench_ccc_cache" / "real_crc_wtx"
SCORES_DIR = HERE / "bench_ccc_scores" / "real_crc_wtx"
CRC_FULL_DIR = HERE / "results_cellpair_harmonics" / "crc_wtx"

MIN_PAIR_EDGES = 50
MIN_PATIENTS = 6
EPS_FRAC = 0.05
FDR_CALL = 0.05

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("matched_crc")


def max_rss_gb() -> float:
    """Peak resident set size of the current process in GB (Linux: ru_maxrss in KB)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def load_matched_cache():
    """Load strictly from bench_ccc_cache/real_crc_wtx (306,478 cells, 1,824,338 edges)."""
    meta = json.loads((CACHE_DIR / "meta.json").read_text())
    a = ad.read_h5ad(CACHE_DIR / "cells.h5ad")
    e = np.load(CACHE_DIR / "edges.npz")
    lr_df = pd.read_csv(CACHE_DIR / "lr.csv")

    var_names = [str(v) for v in a.var_names]
    l_idx = [i for i, v in enumerate(var_names) if v.startswith("L.")]
    r_idx = [i for i, v in enumerate(var_names) if v.startswith("R.")]
    if l_idx != list(range(len(l_idx))) or r_idx != list(range(len(l_idx), len(var_names))):
        raise ValueError("Expected var_names to be contiguous L.* followed by R.*")

    X = sparse.csr_matrix(a.X, dtype=np.float32)
    L = sparse.csr_matrix(X[:, l_idx], dtype=np.float32)
    R = sparse.csr_matrix(X[:, r_idx], dtype=np.float32)
    l_names = [var_names[i] for i in l_idx]
    r_names = [var_names[i] for i in r_idx]
    l_map = {n: i for i, n in enumerate(l_names)}
    r_map = {n: i for i, n in enumerate(r_names)}

    program_names = list(meta["program_names"])
    type_names = list(meta["type_names"])
    seeds = {}
    programs = []
    # Build ordered pair arrays matching lr.csv
    lr_df = lr_df.sort_values("pair").reset_index(drop=True)
    pair_ids = lr_df["pair"].to_numpy(dtype=np.int64)
    if not np.array_equal(pair_ids, np.arange(len(pair_ids))):
        # Remap compact pair indices while preserving exact ligand/receptor pairs
        pair_compact = np.arange(len(lr_df), dtype=np.int64)
    else:
        pair_compact = pair_ids
    lig_arr = np.array([l_map[x] for x in lr_df["ligand"]], dtype=np.int64)
    rec_arr = np.array([r_map[x] for x in lr_df["receptor"]], dtype=np.int64)

    gene_feats = [
        ("L:" + v[2:]) if v.startswith("L.") else ("R:" + v[2:])
        for v in var_names
    ]
    def _to_st_feat(v: str) -> str:
        return ("L:" + v[2:]) if v.startswith("L.") else ("R:" + v[2:])

    for d_idx, pw in enumerate(program_names):
        sub = lr_df[lr_df["pathway"] == pw]
        if len(sub) == 0:
            raise ValueError(f"Pathway {pw} missing from lr.csv")
        genes = sorted(
            {_to_st_feat(x) for x in sub["ligand"].tolist()}
            | {_to_st_feat(x) for x in sub["receptor"].tolist()}
        )
        if len(genes) < 3:
            raise ValueError(f"Type/program collapse: {pw} has <3 seed genes ({len(genes)})")
        p_idx = np.flatnonzero(lr_df["pathway"].to_numpy() == pw).astype(np.int64)
        seeds[pw] = {
            "topic_index": int(d_idx),
            "features": genes,
            "pairs": p_idx.tolist(),
        }
        programs.append(p_idx)

    src = np.asarray(e["src"], dtype=np.int64)
    dst = np.asarray(e["dst"], dtype=np.int64)
    obs = a.obs
    ct = obs["cell_type_index"].to_numpy(dtype=np.int64)
    unit = obs["unit"].to_numpy(dtype=np.int64)
    group = obs["group"].to_numpy(dtype=np.int64)  # 0 = CRC, 1 = REF
    lib = obs["lib"].to_numpy(dtype=np.float64)

    return {
        "meta": meta,
        "L": L,
        "R": R,
        "gene_feats": gene_feats,
        "seeds": seeds,
        "programs": programs,
        "lig": lig_arr,
        "rec": rec_arr,
        "src": src,
        "dst": dst,
        "ct": ct,
        "unit": unit,
        "group": group,
        "lib": lib,
        "type_names": type_names,
        "program_names": program_names,
    }


def aggregate_edge_scores(
    sc: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    ct: np.ndarray,
    unit: np.ndarray,
    group: np.ndarray,
    U: int,
    S: int,
    D: int,
):
    """Aggregate edge scores [E, D] into:
    - V_pair: [U, 2, S, S, D] mean edge score per (unit, group, sender, receiver), NaN if < MIN_PAIR_EDGES
    - V_pw:   [U, 2, D] mean edge score per (unit, group), NaN if < MIN_PAIR_EDGES
    - eps:    [D] = EPS_FRAC * max(mean(sc, axis=0), 1e-9)
    Matches cellpair_harmonics_study.py exactly.
    """
    src_u = unit[src]
    src_g = group[src]
    src_s = ct[src]
    dst_r = ct[dst]
    eps = EPS_FRAC * np.maximum(sc.mean(axis=0).astype(np.float64), 1e-9)

    V_pw = np.full((U, 2, D), np.nan, dtype=np.float64)
    for g in (0, 1):
        for u in range(U):
            m = (src_u == u) & (src_g == g)
            if m.sum() >= MIN_PAIR_EDGES:
                V_pw[u, g] = sc[m].mean(axis=0, dtype=np.float64)

    V_pair = np.full((U, 2, S, S, D), np.nan, dtype=np.float64)
    nk = U * S * S
    for g in (0, 1):
        m = src_g == g
        key = (src_u[m] * S + src_s[m]) * S + dst_r[m]
        cnt = np.bincount(key, minlength=nk).astype(np.float64)
        ok = cnt >= MIN_PAIR_EDGES
        M = np.full((nk, D), np.nan, dtype=np.float64)
        for dd in range(D):
            s_sum = np.bincount(key, weights=sc[m, dd].astype(np.float64), minlength=nk)
            M[ok, dd] = s_sum[ok] / cnt[ok]
        V_pair[:, g] = M.reshape(U, S, S, D)

    return V_pair, V_pw, eps


def evaluate_edge_matrix(
    V_pair: np.ndarray,
    V_pw: np.ndarray,
    eps: np.ndarray,
    type_names: list[str],
    program_names: list[str],
    apply_mclr: bool,
):
    """Exact Smyth EB paired t-test + BH q < 0.05 + LOPO + 31-flip sign-flip calibration."""
    U, _, S, _, D = V_pair.shape
    # Pathway level
    lc_pw = np.log(V_pw[:, 0] + eps[None, :])
    lr_pw = np.log(V_pw[:, 1] + eps[None, :])
    if apply_mclr:
        lc_pw = chs.mclr_transform(lc_pw)
        lr_pw = chs.mclr_transform(lr_pw)
    res_pw = ext.evaluate_diffs(lc_pw - lr_pw)

    # Sender -> Receiver x Pathway level
    lc_p = np.log(V_pair[:, 0] + eps[None, None, None, :])
    lr_p = np.log(V_pair[:, 1] + eps[None, None, None, :])
    if apply_mclr:
        flat_c = lc_p.reshape(-1, D)
        flat_r = lr_p.reshape(-1, D)
        ok_c = np.all(np.isfinite(flat_c), axis=1)
        ok_r = np.all(np.isfinite(flat_r), axis=1)
        flat_c[ok_c] = chs.mclr_transform(flat_c[ok_c])
        flat_r[ok_r] = chs.mclr_transform(flat_r[ok_r])
        lc_p = flat_c.reshape(U, S, S, D)
        lr_p = flat_r.reshape(U, S, S, D)

    pdiff = (lc_p - lr_p).reshape(U, S * S * D)
    ok_col = np.isfinite(pdiff).sum(axis=0) >= MIN_PATIENTS
    sub_d = pdiff[:, ok_col]
    res_pair = ext.evaluate_diffs(sub_d)
    cal_pair = ext.null_signflip_calibration(sub_d)

    # Collect called (sender, receiver, program, sign) tuples for stability comparison
    cols_idx = np.flatnonzero(ok_col)
    s_arr, r_arr, d_arr = np.unravel_index(cols_idx, (S, S, D))
    called_rows = []
    for k in np.flatnonzero(res_pair["lopo_mask"]):
        called_rows.append({
            "sender": type_names[int(s_arr[k])],
            "receiver": type_names[int(r_arr[k])],
            "program": program_names[int(d_arr[k])],
            "logFC": float(res_pair["mean"][k]),
            "p": float(res_pair["p"][k]),
            "q": float(res_pair["q"][k]),
        })

    return {
        "pw_tests": res_pw["tests"],
        "pw_bh": res_pw["bh_calls"],
        "pw_lopo": res_pw["lopo_total"],
        "pair_tests": res_pair["tests"],
        "pair_bh": res_pair["bh_calls"],
        "pair_lopo_total": res_pair["lopo_total"],
        "pair_lopo_pos": res_pair["lopo_pos"],
        "pair_lopo_neg": res_pair["lopo_neg"],
        "calibration": cal_pair,
        "called_pairs": called_rows,
    }


def compare_with_full_crc(called_rows: list[dict], estimator: str) -> dict:
    """Compare matched 12-sample calls against full 19-sample crc_wtx calls."""
    full_path = CRC_FULL_DIR / "diff_pairs.csv.gz"
    if not full_path.exists():
        return {}
    df_full = pd.read_csv(full_path)
    sub = df_full[
        (df_full["contrast"] == "CRC_vs_REF")
        & (df_full["estimator"] == estimator)
        & df_full["call"]
        & df_full["lopo_holds"]
    ]
    full_set = {
        (r.sender, r.receiver, r.program, 1 if r.logFC > 0 else -1)
        for r in sub.itertuples(index=False)
    }
    matched_set = {
        (r["sender"], r["receiver"], r["program"], 1 if r["logFC"] > 0 else -1)
        for r in called_rows
    }
    inter = full_set & matched_set
    union = full_set | matched_set
    return {
        "full_19sample_lopo": len(full_set),
        "matched_12sample_lopo": len(matched_set),
        "exact_sign_overlap": len(inter),
        "jaccard": float(len(inter) / len(union)) if union else 1.0,
    }


def run_seedtopic_matched(device: str) -> None:
    t0 = time.time()
    data = load_matched_cache()
    U = len(data["meta"]["paired_patients"])
    S = len(data["type_names"])
    D = len(data["program_names"])
    N = data["L"].shape[0]
    E = len(data["src"])
    seeds_md5 = hashlib.md5(json.dumps(data["seeds"], sort_keys=True).encode()).hexdigest()

    # Canonical hyperparameter assertions
    assert scs.CANONICAL["use_nb_obs"] is True
    assert scs.CANONICAL["enc_hid_dim"] == 64
    assert scs.CANONICAL["n_epochs"] == 800
    assert scs.CANONICAL["batch_size"] == 8192
    assert scs.CANONICAL["base_alpha"] == 199
    assert scs.CANONICAL["floor"] == 0.8
    assert scs.CANONICAL["temperature"] == 0.8
    assert scs.CANONICAL["representation"] == "idf_lev_seed_spec"
    assert scs.CANONICAL["prior_mode"] == "standard"

    logger.info(
        "Start matched SeedTopic: cells=%d edges=%d U=%d S=%d D=%d seeds_md5=%s device=%s",
        N, E, U, S, D, seeds_md5, device,
    )

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pairs = {"real": (data["src"], data["dst"])}
    n_docs = int(
        (
            np.asarray(data["L"].sum(1)).ravel()[data["src"]]
            + np.asarray(data["R"].sum(1)).ravel()[data["dst"]]
        ) > 0
    ).sum() if False else int(
        (
            (np.asarray(data["L"].sum(1)).ravel()[data["src"]]
             + np.asarray(data["R"].sum(1)).ravel()[data["dst"]]) > 0
        ).sum()
    )
    n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
    early_stop = n_train >= scs.EARLY_STOP_MIN_DOCS
    assert early_stop is True, f"Expected early_stop=True for n_train={n_train}"

    work = Path(tempfile.mkdtemp(prefix="seedtopic_matched_crc_"))
    try:
        t_fit = time.time()
        sc_dict, st_info = et.seedtopic_pair_scores(
            data["L"],
            data["R"],
            pairs,
            data["gene_feats"],
            data["seeds"],
            work,
            device,
            scs.CANONICAL["n_epochs"],
            early_stop,
        )
        fit_score_sec = time.time() - t_fit
    finally:
        shutil.rmtree(work, ignore_errors=True)

    sc_st = sc_dict["real"].astype(np.float32)
    gpu_gb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )

    V_pair, V_pw, eps = aggregate_edge_scores(
        sc_st, data["src"], data["dst"], data["ct"], data["unit"], data["group"], U, S, D
    )
    res_mclr = evaluate_edge_matrix(
        V_pair, V_pw, eps, data["type_names"], data["program_names"], apply_mclr=True
    )
    overlap = compare_with_full_crc(res_mclr["called_pairs"], "seedtopic_mclr")
    total_sec = time.time() - t0
    rss_gb = max_rss_gb()

    out_dir = SCORES_DIR / "seedtopic_matched"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "native.npz",
        V=V_pair,
        V_pw=V_pw,
        eps=eps,
    )
    summary = {
        "method": "seedtopic_mclr_matched",
        "scale_cells": N,
        "scale_edges": E,
        "n_train_docs": n_train,
        "early_stop": early_stop,
        "st_info": st_info,
        "fit_score_sec": round(fit_score_sec, 2),
        "total_sec": round(total_sec, 2),
        "max_rss_gb": round(rss_gb, 3),
        "max_gpu_gb": round(gpu_gb, 3),
        "seeds_md5": seeds_md5,
        "mclr": res_mclr,
        "stability_vs_full_19sample": overlap,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "DONE matched SeedTopic: fit_score=%.1fs total=%.1fs MaxRSS=%.2fGB GPU=%.2fGB | "
        "pair_lopo=%d/%d (+%d/-%d) null_lopo_max=%d | overlap_vs_full=%s",
        fit_score_sec,
        total_sec,
        rss_gb,
        gpu_gb,
        res_mclr["pair_lopo_total"],
        res_mclr["pair_tests"],
        res_mclr["pair_lopo_pos"],
        res_mclr["pair_lopo_neg"],
        res_mclr["calibration"]["null_lopo_max"],
        overlap,
    )


def run_model_free_matched() -> None:
    t0 = time.time()
    data = load_matched_cache()
    U = len(data["meta"]["paired_patients"])
    S = len(data["type_names"])
    D = len(data["program_names"])
    N = data["L"].shape[0]
    E = len(data["src"])
    logger.info("Start matched Raw LxR (model_free): cells=%d edges=%d U=%d S=%d D=%d", N, E, U, S, D)

    t_score = time.time()
    Ln = cs.normalise(data["L"], data["lib"])
    Rn = cs.normalise(data["R"], data["lib"])
    sc_mf = cs.mf_edge_scores(
        Ln, Rn, data["src"], data["dst"], data["lig"], data["rec"], data["programs"]
    ).astype(np.float32)
    score_sec = time.time() - t_score

    V_pair, V_pw, eps = aggregate_edge_scores(
        sc_mf, data["src"], data["dst"], data["ct"], data["unit"], data["group"], U, S, D
    )
    res_native = evaluate_edge_matrix(
        V_pair, V_pw, eps, data["type_names"], data["program_names"], apply_mclr=False
    )
    res_mclr = evaluate_edge_matrix(
        V_pair, V_pw, eps, data["type_names"], data["program_names"], apply_mclr=True
    )
    overlap = compare_with_full_crc(res_native["called_pairs"], "model_free")
    total_sec = time.time() - t0
    rss_gb = max_rss_gb()

    out_dir = SCORES_DIR / "model_free_matched"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "native.npz",
        V=V_pair,
        V_pw=V_pw,
        eps=eps,
    )
    summary = {
        "method": "model_free_matched",
        "scale_cells": N,
        "scale_edges": E,
        "score_sec": round(score_sec, 2),
        "total_sec": round(total_sec, 2),
        "max_rss_gb": round(rss_gb, 3),
        "native": res_native,
        "mclr": res_mclr,
        "stability_vs_full_19sample": overlap,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "DONE matched Raw LxR: score=%.1fs total=%.1fs MaxRSS=%.2fGB | "
        "native pair_lopo=%d/%d (null_max=%d) | mclr pair_lopo=%d/%d (null_max=%d)",
        score_sec,
        total_sec,
        rss_gb,
        res_native["pair_lopo_total"],
        res_native["pair_tests"],
        res_native["calibration"]["null_lopo_max"],
        res_mclr["pair_lopo_total"],
        res_mclr["pair_tests"],
        res_mclr["calibration"]["null_lopo_max"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seedtopic", action="store_true", help="Run matched canonical SeedTopic")
    ap.add_argument("--model-free", action="store_true", help="Run matched Raw LxR (model_free)")
    ap.add_argument("--device", default="cuda:0", help="PyTorch device for SeedTopic")
    args = ap.parse_args()
    if args.seedtopic:
        run_seedtopic_matched(args.device)
    if args.model_free:
        run_model_free_matched()
    if not args.seedtopic and not args.model_free:
        ap.print_help()


if __name__ == "__main__":
    main()
