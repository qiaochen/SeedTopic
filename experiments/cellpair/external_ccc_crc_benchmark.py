#!/usr/bin/env python3
"""External CCC baseline benchmark on paired crc_wtx (6 paired patients, CRC vs REF).

Compares canonical SeedTopic (`seedtopic_mclr`) and Raw LxR (`model_free`) head-to-head
against published external CCC methods on the exact same 6 paired CRC patients, 20 CellChatDB
pathways, and patient-level EB moderated t-test + BH q < 0.05 + LOPO validation:

  - COMMOT        (spatial optimal transport, commot env)
  - CellChat v2   (spatial contact-dependent netP, cellchat env)
  - LIANA+        (consensus rank_aggregate, cccbench env)
  - CellPhoneDB   (squidpy.gr.ligrec, cccbench env)

Also runs an exact sign-flip null-permutation FDR calibration check across the 6 paired
patients for every method (verifying controlled false positives under the null).

Usage:
  1. Export tool-neutral cache (seededntm env):
     python experiments/cellpair/external_ccc_crc_benchmark.py --export
  2. Run external tools (see submit_external_ccc_crc.sbatch):
     bench_ccc_tools.py --run real_crc_wtx --tool {commot,liana,cpdb}
     Rscript bench_ccc_cellchat.R real_crc_wtx
     bench_ccc_tools.py --run real_crc_wtx --tool cellchat
  3. Evaluate all methods + null-permutation calibration (seededntm env):
     python experiments/cellpair/external_ccc_crc_benchmark.py --evaluate
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

RUN_NAME = "real_crc_wtx"
OUT_DIR = HERE / "results_cellpair_harmonics" / "external_ccc_crc"
CRC_DIR = HERE / "results_cellpair_harmonics" / "crc_wtx"
SCORES_DIR = HERE / "bench_ccc_scores" / RUN_NAME
CACHE_DIR = HERE / "bench_ccc_cache" / RUN_NAME
TOOLS = ("commot", "cellchat", "liana", "cpdb")
EPS_FRAC = 0.05
FDR_CALL = 0.05

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("external_ccc_crc")


def export_crc_wtx() -> Path:
    """Export the 6 paired crc_wtx patients (REF vs CRC) to bench_ccc_cache/real_crc_wtx."""
    import anndata as ad
    import bench_ccc_export as bce
    import condition_study as cs
    import run_directions_real as rdr

    d = rdr.Data("crc_wtx")
    z = d.z
    prov = json.loads((cs.RES / "edges" / "crc_wtx" / "provenance.json").read_text())
    a = ad.read_h5ad(prov["input_path"])
    if not np.array_equal(np.asarray(a.obs_names, dtype=str), z["obs_names"]):
        raise ValueError("cells.h5ad and edges.npz cell order differ")

    X_full = sparse.csr_matrix(a.X, dtype=np.float32)
    lib = np.asarray(X_full.sum(1)).ravel().astype(np.float64)
    coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
    patient = a.obs["patient"].astype(str).to_numpy()
    niche = a.obs["niche"].astype(str).to_numpy()
    sample = a.obs["sample"].astype(str).to_numpy()

    # Keep only the 6 patients that have BOTH REF and CRC domains
    paired_pats = sorted(
        p for p in np.unique(patient)
        if np.any((patient == p) & (niche == "REF"))
        and np.any((patient == p) & (niche == "CRC"))
    )
    if len(paired_pats) != 6:
        raise RuntimeError(f"Expected 6 paired CRC patients, found {len(paired_pats)}: {paired_pats}")
    p2u = {p: i for i, p in enumerate(paired_pats)}

    keep = np.isin(patient, paired_pats) & np.isin(niche, ["REF", "CRC"])
    idx = np.flatnonzero(keep)
    old2new = np.full(len(keep), -1, dtype=np.int64)
    old2new[idx] = np.arange(len(idx), dtype=np.int64)

    src_all, dst_all = d.src, z["dst"]
    e_keep = keep[src_all] & keep[dst_all] & (niche[src_all] == niche[dst_all])
    src = old2new[src_all[e_keep]]
    dst = old2new[dst_all[e_keep]]

    # Contact range = 99th percentile of kNN edge lengths
    dists = np.linalg.norm(coords[src_all[e_keep]] - coords[dst_all[e_keep]], axis=1)
    contact_range_um = float(np.percentile(dists, bce.CONTACT_QUANTILE))

    type_names = [str(x) for x in z["celltype_names"]]
    program_names = list(d.topic_names)
    programs = [np.asarray(d.seeds[n]["pairs"]) for n in program_names]
    lig_names = [str(u) for u in z["ligand_units"]]
    rec_names = [str(u) for u in z["receptor_units"]]

    L_sub = sparse.csr_matrix(d.L[idx], dtype=np.float32)
    R_sub = sparse.csr_matrix(d.R[idx], dtype=np.float32)
    X_lr = sparse.hstack([L_sub, R_sub], format="csr", dtype=np.float32)
    var_names = [bce.feature("L", u) for u in lig_names] + [bce.feature("R", u) for u in rec_names]

    ct_sub = d.ct[idx].astype(np.int64)
    unit_sub = np.array([p2u[p] for p in patient[idx]], dtype=np.int64)
    # group: 0 = CRC (niche), 1 = REF (reference) matching bench_ccc convention
    group_sub = np.where(niche[idx] == "CRC", 0, 1).astype(np.int64)
    slide_sub = sample[idx]

    lr_df = bce.lr_table(lig_names, rec_names, d.lig, d.rec, programs, program_names)

    # Dummy decoy slots (not used in paired CRC vs REF evaluation, required by cache schema)
    edges = {
        "src": src.astype(np.int64),
        "dst": dst.astype(np.int64),
        "nl_dst": dst.astype(np.int64),
        "nl2_dst": dst.astype(np.int64),
    }

    c = {
        "X": X_lr,
        "var": var_names,
        "coords": coords[idx],
        "obs": pd.DataFrame({
            "cell_type": [type_names[i] for i in ct_sub],
            "cell_type_index": ct_sub,
            "unit": unit_sub,
            "group": group_sub,
            "slide": slide_sub,
            "lib": lib[idx],
        }),
        "lr": lr_df,
        "edges": edges,
        "contact_range_um": contact_range_um,
    }
    meta = {
        "run": RUN_NAME,
        "kind": "real",
        "dataset": "crc_wtx",
        "paired_patients": paired_pats,
        "type_names": type_names,
        "program_names": program_names,
        "n_units": len(paired_pats),
        "n_groups": 2,
        "niches": [0],
        "ref": 1,
        "group_names": ["CRC", "REF"],
    }
    bce.write(CACHE_DIR, c, meta)
    logger.info("Exported %s -> %s (%d cells, %d edges, contact_range=%.2f um)",
                RUN_NAME, CACHE_DIR, len(idx), len(src), contact_range_um)
    return CACHE_DIR


def evaluate_diffs(diffs: np.ndarray) -> dict:
    """Run exact Smyth EB paired t-test + BH q < 0.05 + LOPO on diffs [U, M]."""
    import cellpair_harmonics_study as chs

    mean, sd, n, t_raw, t_mod, p_mod, d0 = chs.eb_paired_t(diffs)
    q = chs.bh(p_mod)
    tested = np.isfinite(p_mod)
    bh_mask = tested & (q < FDR_CALL)
    lopo_mask = np.zeros(diffs.shape[1], dtype=bool)
    for j in np.flatnonzero(bh_mask):
        _, holds = chs.lopo_check_1d(diffs[:, j], mean[j])
        lopo_mask[j] = holds
    return {
        "tests": int(tested.sum()),
        "bh_calls": int(bh_mask.sum()),
        "lopo_total": int(lopo_mask.sum()),
        "lopo_pos": int((lopo_mask & (mean > 0)).sum()),
        "lopo_neg": int((lopo_mask & (mean < 0)).sum()),
        "mean": mean,
        "p": p_mod,
        "q": q,
        "lopo_mask": lopo_mask,
    }


def null_signflip_calibration(diffs: np.ndarray) -> dict:
    """Exact paired sign-flip null calibration across all 2^(U-1)-1 non-trivial flips.

    For U = 6 paired patients, there are 31 non-trivial sign-flip configurations
    (excluding all-positive and all-negative which reproduce the observed contrast).
    Under a calibrated paired test, mean BH/LOPO calls under random sign flips should be ~0.
    """
    U = diffs.shape[0]
    flips = [
        np.array(s, dtype=np.float64)
        for s in itertools.product([-1.0, 1.0], repeat=U)
        if not (all(x == 1.0 for x in s) or all(x == -1.0 for x in s))
    ]
    # Keep only one from each (+s, -s) mirror pair (31 unique non-trivial flips for U=6)
    unique_flips = [f for f in flips if f[0] == 1.0]
    bh_counts, lopo_counts = [], []
    for f in unique_flips:
        res = evaluate_diffs(diffs * f[:, None])
        bh_counts.append(res["bh_calls"])
        lopo_counts.append(res["lopo_total"])
    return {
        "n_flips": len(unique_flips),
        "null_bh_mean": float(np.mean(bh_counts)),
        "null_bh_median": float(np.median(bh_counts)),
        "null_bh_max": int(np.max(bh_counts)),
        "null_lopo_mean": float(np.mean(lopo_counts)),
        "null_lopo_median": float(np.median(lopo_counts)),
        "null_lopo_max": int(np.max(lopo_counts)),
    }


def _md_table(df: pd.DataFrame) -> str:
    if len(df) == 0:
        return "_No entries._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        vals = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def evaluate_all() -> None:
    """Compare SeedTopic, model_free, and all completed external CCC tools on crc_wtx."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((CACHE_DIR / "meta.json").read_text())
    type_names = meta["type_names"]
    program_names = meta["program_names"]
    S, D = len(type_names), len(program_names)

    # Load SeedTopic & model_free CRC_vs_REF results from completed crc_wtx run
    st_pairs = pd.read_csv(CRC_DIR / "diff_pairs.csv.gz")
    st_pw = pd.read_csv(CRC_DIR / "diff_pathways.csv")

    summary_rows = []
    cal_rows = []

    # 0a. Load strict apples-to-apples matched 12-sample (306,478-cell) SeedTopic & Raw LxR if available
    st_m_path = SCORES_DIR / "seedtopic_matched" / "metrics.json"
    mf_m_path = SCORES_DIR / "model_free_matched" / "metrics.json"
    if st_m_path.exists():
        st_m = json.loads(st_m_path.read_text())
        rm = st_m["mclr"]
        summary_rows.append({
            "method": "SeedTopic (mCLR, matched 306k)",
            "pw_tests": rm["pw_tests"],
            "pw_bh": rm["pw_bh"],
            "pw_lopo": rm["pw_lopo"],
            "pair_tests": rm["pair_tests"],
            "pair_bh": rm["pair_bh"],
            "pair_lopo_total": rm["pair_lopo_total"],
            "pair_lopo_pos": rm["pair_lopo_pos"],
            "pair_lopo_neg": rm["pair_lopo_neg"],
        })
        cal_rows.append({
            "method": "SeedTopic (mCLR, matched 306k)",
            "observed_bh": rm["pair_bh"],
            "observed_lopo": rm["pair_lopo_total"],
            **rm["calibration"],
        })
    if mf_m_path.exists():
        mf_m = json.loads(mf_m_path.read_text())
        for mode_tag, label in [
            ("native", "Raw LxR (native, matched 306k)"),
            ("mclr", "Raw LxR (mCLR, matched 306k)"),
        ]:
            rm = mf_m[mode_tag]
            summary_rows.append({
                "method": label,
                "pw_tests": rm["pw_tests"],
                "pw_bh": rm["pw_bh"],
                "pw_lopo": rm["pw_lopo"],
                "pair_tests": rm["pair_tests"],
                "pair_bh": rm["pair_bh"],
                "pair_lopo_total": rm["pair_lopo_total"],
                "pair_lopo_pos": rm["pair_lopo_pos"],
                "pair_lopo_neg": rm["pair_lopo_neg"],
            })
            cal_rows.append({
                "method": label,
                "observed_bh": rm["pair_bh"],
                "observed_lopo": rm["pair_lopo_total"],
                **rm["calibration"],
            })

    # 0b. Also include full 19-sample (REF+TVA+CRC, 554k cells) SeedTopic & model_free for cross-reference
    for est, label in [("seedtopic_mclr", "SeedTopic (mCLR, full 19-sample)"), ("model_free", "Raw LxR (full 19-sample)")]:
        sub_p = st_pairs[(st_pairs["contrast"] == "CRC_vs_REF") & (st_pairs["estimator"] == est)]
        sub_w = st_pw[(st_pw["contrast"] == "CRC_vs_REF") & (st_pw["estimator"] == est)]
        lv_p = sub_p["call"] & sub_p["lopo_holds"]
        lv_w = sub_w["call"] & sub_w["lopo_holds"]
        summary_rows.append({
            "method": label,
            "pw_tests": len(sub_w),
            "pw_bh": int(sub_w["call"].sum()),
            "pw_lopo": int(lv_w.sum()),
            "pair_tests": len(sub_p),
            "pair_bh": int(sub_p["call"].sum()),
            "pair_lopo_total": int(lv_p.sum()),
            "pair_lopo_pos": int((lv_p & (sub_p["logFC"] > 0)).sum()),
            "pair_lopo_neg": int((lv_p & (sub_p["logFC"] < 0)).sum()),
        })

    # 0. Exact 31-flip sign-flip null calibration for SeedTopic (mCLR) and Raw LxR
    #    using per-cell SeedTopic / model_free profiles [N, 40] aggregated per patient x cell_type
    prof_z = np.load(CRC_DIR / "profiles.npz", allow_pickle=True)
    p_pat = prof_z["patient"].astype(str)
    p_niche = prof_z["niche"].astype(str)
    p_ct = prof_z["ct"].astype(np.int64)
    paired_pats = meta["paired_patients"]
    for prof_key, label, use_mclr in [
        ("prof_st", "SeedTopic (mCLR) [cell-profile]", True),
        ("prof_mf", "Raw LxR (model_free) [cell-profile]", False),
    ]:
        P_mat = prof_z[prof_key].astype(np.float64)  # [N, 2*D]
        # Build [6, S, 2*D] for CRC and REF
        V_crc_c = np.full((6, S, P_mat.shape[1]), np.nan, dtype=np.float64)
        V_ref_c = np.full((6, S, P_mat.shape[1]), np.nan, dtype=np.float64)
        for u, pat in enumerate(paired_pats):
            for s_i in range(S):
                m_c = (p_pat == pat) & (p_niche == "CRC") & (p_ct == s_i)
                m_r = (p_pat == pat) & (p_niche == "REF") & (p_ct == s_i)
                if m_c.sum() >= 10:
                    V_crc_c[u, s_i] = P_mat[m_c].mean(axis=0)
                if m_r.sum() >= 10:
                    V_ref_c[u, s_i] = P_mat[m_r].mean(axis=0)
        pos_c = P_mat[P_mat > 0]
        eps_c = EPS_FRAC * float(np.mean(pos_c)) if len(pos_c) > 0 else 1e-6
        lc = np.log(V_crc_c + eps_c)
        lr = np.log(V_ref_c + eps_c)
        if use_mclr:
            lc = lc - np.nanmedian(lc, axis=2, keepdims=True)
            lr = lr - np.nanmedian(lr, axis=2, keepdims=True)
        diffs_c = (lc - lr).reshape(6, -1)
        obs_c = evaluate_diffs(diffs_c)
        cal_c = null_signflip_calibration(diffs_c)
        cal_rows.append({
            "method": label,
            "observed_bh": obs_c["bh_calls"],
            "observed_lopo": obs_c["lopo_total"],
            **cal_c,
        })

    # Evaluate every completed external CCC tool on the exact same 6 paired patients
    # Report BOTH native log(V + eps) AND mCLR(V) for strict apples-to-apples comparison
    for tool in TOOLS:
        npz_path = SCORES_DIR / tool / "native.npz"
        if not npz_path.exists():
            logger.warning("Skipping %s (not found: %s)", tool, npz_path)
            continue
        V = np.load(npz_path)["V"].astype(np.float64)  # [U=6, G=2 (0=CRC, 1=REF), S, R, D]
        if V.shape[:2] != (6, 2):
            raise ValueError(f"{tool}: unexpected V shape {V.shape}")

        pos_vals = V[np.isfinite(V) & (V > 0)]
        eps = EPS_FRAC * float(np.mean(pos_vals)) if len(pos_vals) > 0 else 1e-6

        for mode_tag, apply_mclr in [("native", False), ("mclr", True)]:
            lc_pair = np.log(V[:, 0] + eps)  # [6, S, R, D]
            lr_pair = np.log(V[:, 1] + eps)  # [6, S, R, D]
            if apply_mclr:
                lc_pair = lc_pair - np.nanmedian(lc_pair, axis=3, keepdims=True)
                lr_pair = lr_pair - np.nanmedian(lr_pair, axis=3, keepdims=True)
            diffs_pair = (lc_pair - lr_pair).reshape(6, -1)
            res_pair = evaluate_diffs(diffs_pair)
            cal_pair = null_signflip_calibration(diffs_pair)

            with np.errstate(invalid="ignore"):
                pw_crc = np.nanmean(V[:, 0], axis=(1, 2))  # [6, D]
                pw_ref = np.nanmean(V[:, 1], axis=(1, 2))  # [6, D]
            lc_pw = np.log(pw_crc + eps)
            lr_pw = np.log(pw_ref + eps)
            if apply_mclr:
                lc_pw = lc_pw - np.nanmedian(lc_pw, axis=1, keepdims=True)
                lr_pw = lr_pw - np.nanmedian(lr_pw, axis=1, keepdims=True)
            diffs_pw = lc_pw - lr_pw
            res_pw = evaluate_diffs(diffs_pw)

            mname = f"{tool}_{mode_tag}"
            summary_rows.append({
                "method": mname,
                "pw_tests": res_pw["tests"],
                "pw_bh": res_pw["bh_calls"],
                "pw_lopo": res_pw["lopo_total"],
                "pair_tests": res_pair["tests"],
                "pair_bh": res_pair["bh_calls"],
                "pair_lopo_total": res_pair["lopo_total"],
                "pair_lopo_pos": res_pair["lopo_pos"],
                "pair_lopo_neg": res_pair["lopo_neg"],
            })
            cal_rows.append({
                "method": mname,
                "observed_bh": res_pair["bh_calls"],
                "observed_lopo": res_pair["lopo_total"],
                **cal_pair,
            })

    df_sum = pd.DataFrame(summary_rows)
    df_cal = pd.DataFrame(cal_rows)
    df_sum.to_csv(OUT_DIR / "comparison_summary.csv", index=False)
    df_cal.to_csv(OUT_DIR / "calibration_summary.csv", index=False)

    lines = [
        "# External CCC Baseline Benchmark on Paired CRC (`crc_wtx`, 6 paired patients, CRC vs REF)",
        "",
        "All methods receive identical cells, raw counts, spatial coordinates, and 20 CellChatDB pathways,",
        "and are evaluated with the exact same paired patient-level EB moderated t-test (BH q < 0.05 & LOPO).",
        "",
        "## 1. Pathway & Sender -> Receiver Discovery Comparison",
        "",
        _md_table(df_sum),
        "",
        "## 2. Exact Sign-Flip Null-Permutation Calibration (31 non-trivial flips, U = 6 patients)",
        "",
        _md_table(df_cal) if len(df_cal) else "_No external tool scores found yet._",
        "",
    ]
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines))
    logger.info("Wrote %s", OUT_DIR / "REPORT.md")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Export crc_wtx cache for external CCC tools")
    ap.add_argument("--evaluate", action="store_true", help="Evaluate all completed external tools vs SeedTopic")
    args = ap.parse_args()
    if args.export:
        export_crc_wtx()
    if args.evaluate:
        evaluate_all()
    if not args.export and not args.evaluate:
        ap.print_help()


if __name__ == "__main__":
    main()
