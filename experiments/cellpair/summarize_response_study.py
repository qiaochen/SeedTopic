"""Tables and pre-registered verdicts for response_study.py.

  --stage 1   simulation runs (sim_*): per run and per configuration (mean over seeds);
              V1 calibration (null_confounded: H1 in <= 1 of 6 runs, BH-call share <= FDR)
              and V2 power (clean, rate 16, depth 10: H1 in >= 2 of 3 seeds, AUROC > 0.7)
  --stage 2   real runs (real_*): H1, H2, H3 per dataset and the decision rule

Verdicts use the primary level (program, design revision 1); pair-level results are
reported as pair_* columns.

Outputs: results_response_study/summary/STAGE<k>.md and stage<k>_runs.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results_response_study"
FDR = 0.1
PRIMARY = ("cosmx_nsclc", "vhd_crc")
RUN_COLS = ["n_eligible", "mean_z", "nc1_mean_z_q95", "nc2_mean_z_q95", "p_H1_nc1", "p_H1_nc2",
            "H1", "mean_z_nc3", "p_H2", "H2", "n_bh_calls", "share_bh_calls",
            "mean_z_b1_exposure_rneg", "median_mde_80", "secondary_mean_z_exp_rpos",
            "secondary_p_nc1_exp_rpos", "secondary_n_bh_calls_exp_rpos"]
SIM_COLS = ["auroc_planted", "mean_z_planted", "mean_z_other", "bh_calls_planted",
            "bh_calls_other", "secondary_auroc_planted", "secondary_bh_calls_planted",
            "secondary_bh_calls_other"]
REAL_COLS = ["mean_z_s1", "n_s1"]
PAIR_COLS = ["n_eligible", "mean_z", "p_H1_nc1", "p_H1_nc2", "H1", "p_H2", "H2", "n_bh_calls"]
PAIR_SIM = ["auroc_planted"]
PAIR_REAL = ["n_controls_eligible", "mean_z_controls", "p_H3"]


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    fmt = lambda v: (f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v))  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def load(prefix: str) -> pd.DataFrame:
    rows = []
    for f in sorted(RES.glob(f"{prefix}*/summary.json")):
        s = json.loads(f.read_text())
        if s.get("design_revision") != 1:
            raise ValueError(f"{f}: design revision {s.get('design_revision')}, expected 1")
        prog, pair = s["program"], s["pair"]
        rows.append({"run": s["name"],
                     **{k: prog.get(k, np.nan) for k in RUN_COLS + SIM_COLS + REAL_COLS},
                     **{f"pair_{k}": pair.get(k, np.nan) for k in
                        PAIR_COLS + PAIR_SIM + PAIR_REAL}, "info": s["info"]})
    return pd.DataFrame(rows)


def stage1(out: Path):
    df = load("sim_")
    info = pd.json_normalize(df.pop("info"))
    df = pd.concat([info[["lib_mean", "prog_rate", "scenario", "realistic", "seed"]], df], axis=1)
    df = df.sort_values(["scenario", "realistic", "lib_mean", "prog_rate", "seed"])
    df.to_csv(out / "stage1_runs.csv", index=False)
    keys = ["scenario", "realistic", "lib_mean", "prog_rate"]
    num = [c for c in RUN_COLS + SIM_COLS + [f"pair_{k}" for k in PAIR_COLS + PAIR_SIM]
           if c not in ("H1", "H2", "pair_H1", "pair_H2")]
    agg = df.groupby(keys, sort=False)[num].mean().reset_index()
    agg.insert(len(keys), "runs", df.groupby(keys, sort=False).size().to_numpy())
    agg.insert(len(keys) + 1, "H1_runs", df.groupby(keys, sort=False)["H1"].sum().to_numpy())
    agg.insert(len(keys) + 2, "H2_runs", df.groupby(keys, sort=False)["H2"].sum().to_numpy())
    agg["pair_H1_runs"] = df.groupby(keys, sort=False)["pair_H1"].sum().to_numpy()

    nc = df[(df.scenario == "null_confounded") & ~df.realistic.astype(bool)]
    v1_h1 = int(nc["H1"].sum())
    v1_share = float(nc["share_bh_calls"].mean())
    v1 = len(nc) == 6 and v1_h1 <= 1 and v1_share <= FDR
    pw = df[(df.scenario == "clean") & ~df.realistic.astype(bool) & (df.lib_mean == 10)
            & (df.prog_rate == 16)]
    v2_h1 = int(pw["H1"].sum())
    v2_auc = float(pw["auroc_planted"].mean())
    v2 = len(pw) == 3 and v2_h1 >= 2 and v2_auc > 0.7
    lines = ["# Response study, stage 1: estimator validation on simulation", "",
             "Design revision 1: primary unit = program; pair-level columns are pair_*.", "",
             "## Pre-registered verdicts (primary level)", "",
             f"- V1 calibration (null_confounded, depths 3 and 10, seeds 0-2): H1 in {v1_h1} of "
             f"{len(nc)} runs (allowed <= 1); mean BH-call share {v1_share:.3f} (allowed <= "
             f"{FDR}) -> {'PASS' if v1 else 'FAIL'}",
             f"- V2 power (clean, rate 16, depth 10): H1 in {v2_h1} of {len(pw)} seeds (needed "
             f">= 2); mean AUROC planted {v2_auc:.3f} (needed > 0.7) -> "
             f"{'PASS' if v2 else 'FAIL'}", "",
             "## Per configuration (mean over seeds)", "", md(agg), "",
             "## Per run", "", md(df)]
    (out / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines))


def stage2(out: Path):
    df = load("real_")
    info = pd.json_normalize(df.pop("info"))
    df.insert(1, "neighbours", info["neighbours"])
    df.to_csv(out / "stage2_runs.csv", index=False)
    prim = df[df.run.str.replace("real_", "").isin(PRIMARY)]
    ok = bool(((prim["H1"] == True) & (prim["H2"] == True)).any())  # noqa: E712
    lines = ["# Response study, stage 2: real datasets", "",
             "Design revision 1: primary unit = program; pair-level columns are pair_*.", "",
             f"Decision rule (H1 and H2 in >= 1 primary dataset {PRIMARY}): "
             f"{'MET' if ok else 'NOT MET'} (valid only if stage 1 passed)", "",
             "## Primary level (programs)", "",
             md(df[["run", "neighbours"] + RUN_COLS + REAL_COLS]), "",
             "## Secondary level (pairs)", "",
             md(df[["run"] + [f"pair_{k}" for k in PAIR_COLS + PAIR_REAL]])]
    (out / "STAGE2.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    args = ap.parse_args()
    out = RES / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (stage1 if args.stage == 1 else stage2)(out)


if __name__ == "__main__":
    main()
