#!/usr/bin/env python3
"""Summarize Spatial Gene-Program simulation benchmark and run pre-registered --futility checks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES_ROOT = HERE / "results_sim_gp"
N_SEEDS_TARGET = 5

METRICS = [
    "F1", "Precision", "Recall", "AMI", "ARI", "AUPRC",
    "Pearson", "Spearman", "RMSE", "JSD",
    "beta_auprc", "beta_ndcg", "beta_recall20",
    "morans_i", "diff_power", "diff_fdp", "diff_fpr", "diff_lopo_power", "diff_lopo_fdp", "runtime_s",
]

ACTIVE_SCENARIOS = (
    "gp_overlap_clean",
    "gp_sparse_02x",
    "gp_seed_drop_50",
    "gp_diff_case_ctrl",
    "gp_null",
)

# Pre-registered pass/fail criteria for SeedTopic spatial GP validation
CRITERIA = [
    ("GP.clean_r",    "gp_overlap_clean",   "Pearson",        ">=", 0.70, 1.0),
    ("GP.sparse_r",   "gp_sparse_02x",      "Pearson",        ">=", 0.55, 1.0),
    ("GP.drop50_beta","gp_seed_drop_50",    "beta_auprc",     ">=", 0.50, 1.0),
    ("GP.diff_pow",   "gp_diff_case_ctrl",  "diff_power",     ">=", 0.75, 1.0),
    ("GP.diff_fdp",   "gp_diff_case_ctrl",  "diff_fdp",       "<=", 0.10, 0.0),
    ("GP.null_fpr",   "gp_null",            "diff_fpr",       "<=", 0.05, 0.0),
]


def load_rows(res_root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((res_root / "runs").glob("*/metrics.json")):
        doc = json.loads(p.read_text())
        for r in doc.get("rows", []):
            if r.get("scenario") in ACTIVE_SCENARIOS:
                if "diff_fpr" not in r and "diff_n_calls" in r:
                    r = dict(r)
                    r["diff_fpr"] = float(r["diff_n_calls"]) / 12.0
                rows.append(r)
    return pd.DataFrame(rows)


def check_futility(df: pd.DataFrame, n_target: int = N_SEEDS_TARGET) -> tuple[bool, pd.DataFrame]:
    """Compute best-reachable 5-seed bounds for every criterion; futile iff SeedTopic cannot pass."""
    vrows = []
    st_closed = False
    for cid, scen, metric, op, thr, perfect in CRITERIA:
        sub = df[(df["scenario"] == scen) & (df["method"] == "seedtopic")]
        vals = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy()
        n = len(vals)
        mean = float(np.mean(vals)) if n else float("nan")
        rem = max(n_target - n, 0)
        best = float((vals.sum() + rem * perfect) / n_target) if n else float(perfect)
        can_pass = (best >= thr) if op == ">=" else (best <= thr)
        passed_now = (mean >= thr) if op == ">=" else (mean <= thr)
        if not can_pass:
            verdict = "FAIL (futile)"
            st_closed = True
        elif n >= n_target:
            verdict = "PASS" if passed_now else "FAIL"
        else:
            verdict = "pending"
        vrows.append({
            "criterion": cid, "scenario": scen, "method": "seedtopic",
            "metric": metric, "rule": f"{op} {thr}", "n_seeds": n,
            "mean": round(mean, 4) if np.isfinite(mean) else np.nan,
            "best_reachable": round(best, 4), "verdict": verdict,
        })
    return st_closed, pd.DataFrame(vrows)


def write_summary(res_root: Path) -> tuple[bool, Path]:
    df = load_rows(res_root)
    if df.empty:
        raise RuntimeError(f"No metrics.json files found under {res_root / 'runs'}")

    futile, vdf = check_futility(df)
    vdf.to_csv(res_root / "verdicts.csv", index=False)

    lines = ["# Spatial Gene-Program Simulation Benchmark (Stage 1)\n"]
    for scen, grp in df.groupby("scenario", sort=False):
        lines.append(f"## {scen}\n")
        cols = ["method"] + [m for m in METRICS if grp[m].notna().any()]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for method, mgrp in grp.groupby("method", sort=False):
            vals = [method]
            for m in cols[1:]:
                v = pd.to_numeric(mgrp[m], errors="coerce").dropna()
                if len(v) == 0:
                    vals.append("NaN")
                elif len(v) == 1:
                    vals.append(f"{v.iloc[0]:.3f}")
                else:
                    vals.append(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}")
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    lines.append("## Pre-registered SeedTopic Criteria\n")
    vcols = list(vdf.columns)
    lines.append("| " + " | ".join(vcols) + " |")
    lines.append("|" + "|".join(["---"] * len(vcols)) + "|")
    for _, r in vdf.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in vcols) + " |")
    out_md = res_root / "STAGE1.md"
    out_md.write_text("\n".join(lines) + "\n")
    return futile, out_md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=RES_ROOT)
    ap.add_argument("--futility", action="store_true")
    a = ap.parse_args()
    futile, out_md = write_summary(a.out)
    print(f"Wrote {out_md} (futile={futile})")
    if a.futility and futile:
        print("FUTILE: SeedTopic can no longer pass all pre-registered GP criteria.")
        sys.exit(3)


if __name__ == "__main__":
    main()
