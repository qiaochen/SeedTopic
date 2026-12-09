#!/usr/bin/env python3
"""External CCC baseline benchmarks across all remaining real-tissue cohorts:
  1. hcc_pd1     (16,128 spots, 7 patients: 4 R vs 3 NR, Visium WTX, 20 pathways)
  2. xenium_pf   (1,109,944 cells, 35 donors: 26 Disease vs 9 Control, Xenium, 8 pathways)
  3. finest_P2CRC (Visium HD P2CRC: 016um, FineST imputed 8um, measured 8um GT, 13 shared pathways)

Exports tool-neutral caches matching bench_ccc_export / bench_ccc_tools / bench_ccc_cellchat.R,
and evaluates all completed external tools (LIANA+, CellPhoneDB, CellChat v2, COMMOT) head-to-head
against canonical SeedTopic (seedtopic_mclr / seedtopic_prop / seedtopic_rate) and Raw LxR
using the exact same statistical tests and ground-truth metrics as the main study.

Usage:
  python experiments/cellpair/external_ccc_multicohort.py --export-unpaired hcc_pd1
  python experiments/cellpair/external_ccc_multicohort.py --export-unpaired xenium_pf
  python experiments/cellpair/external_ccc_multicohort.py --export-finest
  python experiments/cellpair/external_ccc_multicohort.py --eval-unpaired hcc_pd1
  python experiments/cellpair/external_ccc_multicohort.py --eval-unpaired xenium_pf
  python experiments/cellpair/external_ccc_multicohort.py --eval-finest
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

CACHE_ROOT = HERE / "bench_ccc_cache"
SCORES_ROOT = HERE / "bench_ccc_scores"
RES_ROOT = HERE / "results_cellpair_harmonics"
OUT_ROOT = RES_ROOT / "external_ccc_multicohort"

TOOLS = ("liana", "cpdb", "cellchat", "commot")
FINEST_TAGS = ("finest_P2_016um", "finest_P2_imputed", "finest_P2_008um")
EPS_FRAC = 0.05
FDR_CALL = 0.05

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("external_ccc_multi")


def _md_table(df: pd.DataFrame) -> str:
    if len(df) == 0:
        return "_No entries._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        vals = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- Export
def export_unpaired(tag: str) -> Path:
    """Export hcc_pd1 or xenium_pf to bench_ccc_cache/real_<tag>."""
    import anndata as ad
    import bench_ccc_export as bce
    import cellpair_harmonics_unpaired as chu
    import condition_study as cs
    import run_directions_real as rdr

    spec = chu.DATASET_SPEC[tag]
    d = rdr.Data(tag)
    z = d.z
    prov = json.loads((cs.RES / "edges" / tag / "provenance.json").read_text())
    a = ad.read_h5ad(prov["input_path"])
    if not np.array_equal(np.asarray(a.obs_names, dtype=str), z["obs_names"]):
        raise ValueError(f"{tag}: cells.h5ad and edges.npz cell order differ")

    X_full = sparse.csr_matrix(a.X, dtype=np.float32)
    lib = np.asarray(X_full.sum(1)).ravel().astype(np.float64)
    del X_full
    coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
    patient = a.obs["patient"].astype(str).to_numpy()
    condition = a.obs["condition"].astype(str).to_numpy()
    sample = a.obs["sample"].astype(str).to_numpy()

    pats = sorted(np.unique(patient).tolist())
    p2u = {p: i for i, p in enumerate(pats)}
    unit = np.array([p2u[p] for p in patient], dtype=np.int64)
    # group: 0 = case (R / Disease), 1 = ctrl (NR / Control)
    group = np.where(condition == spec["case"], 0, 1).astype(np.int64)

    src = d.src.astype(np.int64)
    dst = z["dst"].astype(np.int64)
    dists = np.linalg.norm(coords[src] - coords[dst], axis=1)
    contact_range_um = float(np.percentile(dists, bce.CONTACT_QUANTILE))

    type_names = [str(x) for x in z["celltype_names"]]
    program_names = list(d.topic_names)
    programs = [np.asarray(d.seeds[n]["pairs"]) for n in program_names]
    lig_names = [str(u) for u in z["ligand_units"]]
    rec_names = [str(u) for u in z["receptor_units"]]

    L_csr = sparse.csr_matrix(d.L, dtype=np.float32)
    R_csr = sparse.csr_matrix(d.R, dtype=np.float32)
    X_lr = sparse.hstack([L_csr, R_csr], format="csr", dtype=np.float32)
    var_names = [bce.feature("L", u) for u in lig_names] + [bce.feature("R", u) for u in rec_names]
    lr_df = bce.lr_table(lig_names, rec_names, d.lig, d.rec, programs, program_names)

    ct = d.ct.astype(np.int64)
    c = {
        "X": X_lr,
        "var": var_names,
        "coords": coords,
        "obs": pd.DataFrame({
            "cell_type": [type_names[i] for i in ct],
            "cell_type_index": ct,
            "unit": unit,
            "group": group,
            "slide": sample,
            "lib": lib,
        }),
        "lr": lr_df,
        "edges": {"src": src, "dst": dst, "nl_dst": dst, "nl2_dst": dst},
        "contact_range_um": contact_range_um,
    }
    pat_cond = {p: str(condition[patient == p][0]) for p in pats}
    run_name = f"real_{tag}"
    cache_dir = CACHE_ROOT / run_name
    meta = {
        "run": run_name,
        "kind": "real_unpaired",
        "dataset": tag,
        "patients": pats,
        "patient_condition": pat_cond,
        "case_label": spec["case"],
        "ctrl_label": spec["ctrl"],
        "type_names": type_names,
        "program_names": program_names,
        "n_units": len(pats),
        "n_groups": 2,
        "niches": [0],
        "ref": 1,
        "group_names": [spec["case"], spec["ctrl"]],
    }
    bce.write(cache_dir, c, meta)
    logger.info(
        "Exported %s -> %s (%d cells, %d edges, %d pts, contact_range=%.2f um)",
        run_name, cache_dir, len(ct), len(src), len(pats), contact_range_um,
    )
    return cache_dir


def export_finest() -> list[Path]:
    """Export finest_P2_016um, finest_P2_imputed, finest_P2_008um on their 13 shared pathways."""
    import anndata as ad
    import bench_ccc_export as bce
    import condition_study as cs
    import run_directions_real as rdr

    data_objs = {tag: rdr.Data(tag) for tag in FINEST_TAGS}
    shared_pws = sorted(set.intersection(*(set(d.topic_names) for d in data_objs.values())))
    logger.info("FineST shared pathways (%d): %s", len(shared_pws), shared_pws)

    out_dirs = []
    for tag in FINEST_TAGS:
        d = data_objs[tag]
        z = d.z
        prov = json.loads((cs.RES / "edges" / tag / "provenance.json").read_text())
        a = ad.read_h5ad(prov["input_path"])
        if not np.array_equal(np.asarray(a.obs_names, dtype=str), z["obs_names"]):
            raise ValueError(f"{tag}: cells.h5ad and edges.npz cell order differ")

        X_full = sparse.csr_matrix(a.X, dtype=np.float32)
        lib = np.asarray(X_full.sum(1)).ravel().astype(np.float64)
        del X_full
        coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
        src = d.src.astype(np.int64)
        dst = z["dst"].astype(np.int64)
        dists = np.linalg.norm(coords[src] - coords[dst], axis=1)
        contact_range_um = float(np.percentile(dists, bce.CONTACT_QUANTILE))

        type_names = [str(x) for x in z["celltype_names"]]
        programs = [np.asarray(d.seeds[n]["pairs"]) for n in shared_pws]
        lig_names = [str(u) for u in z["ligand_units"]]
        rec_names = [str(u) for u in z["receptor_units"]]

        L_csr = sparse.csr_matrix(d.L, dtype=np.float32)
        R_csr = sparse.csr_matrix(d.R, dtype=np.float32)
        X_lr = sparse.hstack([L_csr, R_csr], format="csr", dtype=np.float32)
        var_names = [bce.feature("L", u) for u in lig_names] + [bce.feature("R", u) for u in rec_names]
        lr_df = bce.lr_table(lig_names, rec_names, d.lig, d.rec, programs, shared_pws)

        ct = d.ct.astype(np.int64)
        N = len(ct)
        run_name = f"real_{tag}"
        cache_dir = CACHE_ROOT / run_name
        c = {
            "X": X_lr,
            "var": var_names,
            "coords": coords,
            "obs": pd.DataFrame({
                "cell_type": [type_names[i] for i in ct],
                "cell_type_index": ct,
                "unit": np.zeros(N, dtype=np.int64),
                "group": np.zeros(N, dtype=np.int64),
                "slide": np.full(N, tag, dtype=object),
                "lib": lib,
            }),
            "lr": lr_df,
            "edges": {"src": src, "dst": dst, "nl_dst": dst, "nl2_dst": dst},
            "contact_range_um": contact_range_um,
        }
        meta = {
            "run": run_name,
            "kind": "real_finest",
            "dataset": tag,
            "type_names": type_names,
            "program_names": shared_pws,
            "n_units": 1,
            "n_groups": 1,
            "niches": [0],
            "ref": 0,
            "group_names": [tag],
        }
        bce.write(cache_dir, c, meta)
        logger.info(
            "Exported %s -> %s (%d spots, %d edges, contact_range=%.2f um)",
            run_name, cache_dir, N, len(src), contact_range_um,
        )
        out_dirs.append(cache_dir)
    return out_dirs


# --------------------------------------------------------------------------- Unpaired Eval
def _eval_two_sample(Y_case: np.ndarray, Y_ctrl: np.ndarray, min_case: int, min_ctrl: int) -> dict:
    import cellpair_harmonics_study as ch
    import cellpair_harmonics_unpaired as chu

    ok_col = (np.isfinite(Y_case).sum(0) >= min_case) & (np.isfinite(Y_ctrl).sum(0) >= min_ctrl)
    if not ok_col.any():
        return {"tests": 0, "bh": 0, "lopo_total": 0, "lopo_pos": 0, "lopo_neg": 0, "p_lt_005": 0}
    sub_c = Y_case[:, ok_col]
    sub_0 = Y_ctrl[:, ok_col]
    diff, se, n1, n0, t_raw, t_mod, p_mod, d0 = chu.eb_two_sample_t(sub_c, sub_0)
    q = ch.bh(p_mod)
    tested = np.isfinite(p_mod)
    bh_mask = tested & (q < FDR_CALL)
    lopo_mask = np.zeros(sub_c.shape[1], dtype=bool)
    for k in np.flatnonzero(bh_mask):
        _, holds = chu.lopo_two_sample_1d(sub_c[:, k], sub_0[:, k], diff[k])
        lopo_mask[k] = holds
    return {
        "tests": int(tested.sum()),
        "bh": int(bh_mask.sum()),
        "lopo_total": int(lopo_mask.sum()),
        "lopo_pos": int((lopo_mask & (diff > 0)).sum()),
        "lopo_neg": int((lopo_mask & (diff < 0)).sum()),
        "p_lt_005": int((tested & (p_mod < 0.05)).sum()),
        "diff": diff,
        "p": p_mod,
        "q": q,
        "ok_col": ok_col,
    }


def _unpaired_perm_calibration(
    Y_all: np.ndarray, is_case: np.ndarray, min_case: int, min_ctrl: int, max_perms: int = 100
) -> dict:
    """Exact (when C(U, n_case)-1 <= max_perms) or seeded random label-permutation null test."""
    U = len(is_case)
    n_case = int(is_case.sum())
    obs_idx = tuple(np.flatnonzero(is_case).tolist())

    from math import comb
    n_total = comb(U, n_case) - 1
    if n_total <= max_perms:
        perms = [c for c in itertools.combinations(range(U), n_case) if c != obs_idx]
    else:
        rng = np.random.default_rng(0)
        seen = {obs_idx}
        perms = []
        while len(perms) < max_perms:
            c = tuple(sorted(rng.choice(U, size=n_case, replace=False).tolist()))
            if c not in seen:
                seen.add(c)
                perms.append(c)

    bh_counts, lopo_counts = [], []
    for c in perms:
        mask = np.zeros(U, dtype=bool)
        mask[list(c)] = True
        r = _eval_two_sample(Y_all[mask], Y_all[~mask], min_case, min_ctrl)
        bh_counts.append(r["bh"])
        lopo_counts.append(r["lopo_total"])
    return {
        "n_perms": len(perms),
        "null_bh_mean": float(np.mean(bh_counts)),
        "null_bh_max": int(np.max(bh_counts)),
        "null_lopo_mean": float(np.mean(lopo_counts)),
        "null_lopo_max": int(np.max(lopo_counts)),
    }


def eval_unpaired(tag: str) -> None:
    import cellpair_harmonics_unpaired as chu

    spec = chu.DATASET_SPEC[tag]
    run_name = f"real_{tag}"
    cache_dir = CACHE_ROOT / run_name
    scores_dir = SCORES_ROOT / run_name
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cache_dir / "meta.json").read_text())
    pats = meta["patients"]
    pat_cond = meta["patient_condition"]
    is_case = np.array([pat_cond[p] == spec["case"] for p in pats], dtype=bool)
    S, D = len(meta["type_names"]), len(meta["program_names"])

    # Load SeedTopic & Raw LxR results from completed unpaired study
    st_pairs = pd.read_csv(RES_ROOT / tag / "diff_pairs.csv.gz")
    st_pw = pd.read_csv(RES_ROOT / tag / "diff_pathways.csv")

    summary_rows, cal_rows = [], []
    for est, label in [("seedtopic_mclr", "SeedTopic (mCLR)"), ("model_free", "Raw LxR (model_free)")]:
        sub_p = st_pairs[st_pairs["estimator"] == est]
        sub_w = st_pw[st_pw["estimator"] == est]
        lv_p = sub_p["call"] & sub_p["lopo_holds"]
        lv_w = sub_w["call"] & sub_w["lopo_holds"]
        summary_rows.append({
            "method": label,
            "pw_tests": len(sub_w),
            "pw_p005": int((sub_w["p"] < 0.05).sum()),
            "pw_bh": int(sub_w["call"].sum()),
            "pw_lopo": int(lv_w.sum()),
            "pair_tests": len(sub_p),
            "pair_p005": int((sub_p["p"] < 0.05).sum()),
            "pair_bh": int(sub_p["call"].sum()),
            "pair_lopo_total": int(lv_p.sum()),
            "pair_lopo_pos": int((lv_p & (sub_p["logFC"] > 0)).sum()),
            "pair_lopo_neg": int((lv_p & (sub_p["logFC"] < 0)).sum()),
        })

    for tool in TOOLS:
        npz_path = scores_dir / tool / "native.npz"
        if not npz_path.exists():
            logger.warning("[%s] Skipping %s (not found: %s)", tag, tool, npz_path)
            continue
        V = np.load(npz_path)["V"].astype(np.float64)  # [U, 2, S, S, D]
        # Collapse group axis (each patient belongs to exactly one group)
        U = len(pats)
        V_pat = np.full((U, S, S, D), np.nan, dtype=np.float64)
        for u in range(U):
            g = 0 if is_case[u] else 1
            V_pat[u] = V[u, g]

        pos_vals = V_pat[np.isfinite(V_pat) & (V_pat > 0)]
        eps = EPS_FRAC * float(np.mean(pos_vals)) if len(pos_vals) > 0 else 1e-6

        for mode_tag, apply_mclr in [("native", False), ("mclr", True)]:
            L_pair = np.log(V_pat + eps)  # [U, S, S, D]
            if apply_mclr:
                L_pair = L_pair - np.nanmedian(L_pair, axis=3, keepdims=True)
            Y_pair = L_pair.reshape(U, -1)
            res_p = _eval_two_sample(Y_pair[is_case], Y_pair[~is_case], spec["min_case_pts"], spec["min_ctrl_pts"])
            cal_p = _unpaired_perm_calibration(
                Y_pair, is_case, spec["min_case_pts"], spec["min_ctrl_pts"], max_perms=100
            )

            with np.errstate(invalid="ignore"):
                V_pw = np.nanmean(V_pat, axis=(1, 2))  # [U, D]
            L_pw = np.log(V_pw + eps)
            if apply_mclr:
                L_pw = L_pw - np.nanmedian(L_pw, axis=1, keepdims=True)
            res_w = _eval_two_sample(L_pw[is_case], L_pw[~is_case], spec["min_case_pts"], spec["min_ctrl_pts"])

            mname = f"{tool}_{mode_tag}"
            summary_rows.append({
                "method": mname,
                "pw_tests": res_w["tests"],
                "pw_p005": res_w["p_lt_005"],
                "pw_bh": res_w["bh"],
                "pw_lopo": res_w["lopo_total"],
                "pair_tests": res_p["tests"],
                "pair_p005": res_p["p_lt_005"],
                "pair_bh": res_p["bh"],
                "pair_lopo_total": res_p["lopo_total"],
                "pair_lopo_pos": res_p["lopo_pos"],
                "pair_lopo_neg": res_p["lopo_neg"],
            })
            cal_rows.append({
                "method": mname,
                "observed_bh": res_p["bh"],
                "observed_lopo": res_p["lopo_total"],
                **cal_p,
            })

    df_sum = pd.DataFrame(summary_rows)
    df_cal = pd.DataFrame(cal_rows)
    df_sum.to_csv(out_dir / "comparison_summary.csv", index=False)
    df_cal.to_csv(out_dir / "calibration_summary.csv", index=False)
    lines = [
        f"# External CCC Baseline Benchmark on `{tag}` ({int(is_case.sum())} {spec['case']} vs {int((~is_case).sum())} {spec['ctrl']})",
        "",
        "## 1. Pathway & Sender -> Receiver Discovery Comparison",
        "",
        _md_table(df_sum),
        "",
        "## 2. Label-Permutation Null Calibration",
        "",
        _md_table(df_cal) if len(df_cal) else "_No external tools completed yet._",
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines))
    logger.info("Wrote %s", out_dir / "REPORT.md")
    print("\n".join(lines))


# --------------------------------------------------------------------------- FineST Eval
def eval_finest() -> None:
    """Compare external tools vs SeedTopic & Raw LxR on FineST Visium HD P2CRC (13 shared pathways)."""
    out_dir = OUT_ROOT / "finest_P2CRC"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load SeedTopic & Raw LxR pair-matrix correlations from finest_P2CRC/pair_matrix_recovery.csv
    st_pm = pd.read_csv(RES_ROOT / "finest_P2CRC" / "pair_matrix_recovery.csv")
    rows = []
    for est, label in [
        ("seedtopic_prop", "SeedTopic (theta)"),
        ("seedtopic_rate", "SeedTopic (rate)"),
        ("model_free", "Raw LxR (model_free)"),
    ]:
        r16 = st_pm[(st_pm["estimator"] == est) & (st_pm["source"] == "finest_P2_016um")].iloc[0]
        rim = st_pm[(st_pm["estimator"] == est) & (st_pm["source"] == "finest_P2_imputed")].iloc[0]
        rows.append({
            "method": label,
            "n_entries_16um": int(r16["n_entries"]),
            "pearson_16um_vs_8umGT": float(r16["pearson_r"]),
            "spearman_16um_vs_8umGT": float(r16["spearman_r"]),
            "n_entries_finest": int(rim["n_entries"]),
            "pearson_finest_vs_8umGT": float(rim["pearson_r"]),
            "spearman_finest_vs_8umGT": float(rim["spearman_r"]),
            "delta_pearson": float(rim["pearson_r"] - r16["pearson_r"]),
        })

    # Load type_names per resolution to align (sender, receiver) across 016um / imputed / 008um
    metas = {t: json.loads((CACHE_ROOT / f"real_{t}" / "meta.json").read_text()) for t in FINEST_TAGS}
    shared_types = sorted(set.intersection(*(set(m["type_names"]) for m in metas.values())))
    t_idx = {t: [metas[t]["type_names"].index(ct) for ct in shared_types] for t in FINEST_TAGS}

    for tool in TOOLS:
        paths = {t: SCORES_ROOT / f"real_{t}" / tool / "native.npz" for t in FINEST_TAGS}
        if not all(p.exists() for p in paths.values()):
            logger.warning("[finest] Skipping %s (missing one or more resolutions)", tool)
            continue

        Vs = {}
        for t in FINEST_TAGS:
            V = np.load(paths[t])["V"].astype(np.float64)[0, 0]  # [S, S, D]
            idx = t_idx[t]
            Vs[t] = V[np.ix_(idx, idx, np.arange(V.shape[2]))]

        pos_all = np.concatenate([v[np.isfinite(v) & (v > 0)] for v in Vs.values()])
        eps = EPS_FRAC * float(np.mean(pos_all)) if len(pos_all) > 0 else 1e-6

        for mode_tag, apply_mclr in [("native", False), ("mclr", True)]:
            Ls = {}
            for t in FINEST_TAGS:
                L = np.log(Vs[t] + eps)
                if apply_mclr:
                    L = L - np.nanmedian(L, axis=2, keepdims=True)
                Ls[t] = L

            gt = Ls["finest_P2_008um"].ravel()
            v16 = Ls["finest_P2_016um"].ravel()
            vim = Ls["finest_P2_imputed"].ravel()
            ok = np.isfinite(gt) & np.isfinite(v16) & np.isfinite(vim)
            n_ok = int(ok.sum())
            if n_ok >= 10 and np.std(gt[ok]) > 0 and np.std(v16[ok]) > 0 and np.std(vim[ok]) > 0:
                p16, s16 = float(pearsonr(v16[ok], gt[ok])[0]), float(spearmanr(v16[ok], gt[ok])[0])
                pim, sim = float(pearsonr(vim[ok], gt[ok])[0]), float(spearmanr(vim[ok], gt[ok])[0])
            else:
                p16 = s16 = pim = sim = float("nan")
            rows.append({
                "method": f"{tool}_{mode_tag}",
                "n_entries_16um": n_ok,
                "pearson_16um_vs_8umGT": p16,
                "spearman_16um_vs_8umGT": s16,
                "n_entries_finest": n_ok,
                "pearson_finest_vs_8umGT": pim,
                "spearman_finest_vs_8umGT": sim,
                "delta_pearson": pim - p16,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "finest_external_summary.csv", index=False)
    lines = [
        "# External CCC Baseline Benchmark on FineST Visium HD (`P2CRC`, 13 shared pathways)",
        "",
        "Sender -> Receiver x Pathway matrix recovery (Pearson & Spearman vs measured 8 um Ground Truth).",
        "",
        _md_table(df),
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines))
    logger.info("Wrote %s", out_dir / "REPORT.md")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-unpaired", choices=["hcc_pd1", "xenium_pf"])
    ap.add_argument("--export-finest", action="store_true")
    ap.add_argument("--eval-unpaired", choices=["hcc_pd1", "xenium_pf"])
    ap.add_argument("--eval-finest", action="store_true")
    args = ap.parse_args()
    if args.export_unpaired:
        export_unpaired(args.export_unpaired)
    if args.export_finest:
        export_finest()
    if args.eval_unpaired:
        eval_unpaired(args.eval_unpaired)
    if args.eval_finest:
        eval_finest()


if __name__ == "__main__":
    main()
