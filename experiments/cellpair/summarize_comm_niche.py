"""Verdicts, futility check and tables for comm_niche_study.py (criteria and futility rule are
summarize_niche_contact_study.verdict / futility, unchanged).
  --stage 1      V1/V2 per estimator, per-scenario and per-run tables, descriptive niche
                 recovery and oracle contrast; STAGE1.md, stage1_runs.csv, stage1_verdicts.json
  --futility     exit code 3 if every estimator already has a criterion that cannot pass
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import comm_niche_study as cns  # noqa: E402
import summarize_niche_contact_study as snc  # noqa: E402
from summarize_condition_study import md  # noqa: E402


def check_constants():
    if (snc.SCENARIOS != cns.SCENARIOS or snc.ESTIMATORS != cns.ESTIMATORS
            or len(snc.SEEDS) != len(cns.SEEDS)):
        raise ValueError("comm_niche_study and the shared verdict disagree on the design")


def descriptive(res: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(res.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        for est, e in s["estimators"].items():
            d = s["descriptive"][est]
            o = d["oracle_planted_niche"]
            rows.append({"estimator": est, "scenario": s["info"]["scenario"],
                         "seed": s["info"]["seed"], "harmonics": e["niches"]["status"],
                         "n_basic": e["niches"]["n_basic"], "n_csn": e["n_csn"],
                         **{f"{r}_{k}": d["niche_recovery"][r][k]
                            for r in ("discovery", "test")
                            for k in ("recall", "precision", "jaccard")},
                         "oracle_calls": o["n_calls"], "oracle_false": o["n_false"],
                         "oracle_true_called": o["n_true_called"], "oracle_t_true": o["t_true"]})
    return pd.DataFrame(rows)


def stage1(res: Path, out: Path):
    check_constants()
    d = snc.runs(res).sort_values(["estimator", "scenario", "seed"])
    d.to_csv(out / "stage1_runs.csv", index=False)
    verdicts, lines = {}, ["# Communication-niche study, stage 1: validation on simulation", ""]
    for est in cns.ESTIMATORS:
        e = d[d.estimator == est]
        if e.empty:
            continue
        v = verdicts[est] = snc.verdict(e)
        lines += [f"## {est}", ""]
        for sc, x in v["V1"].items():
            what = (f"seeds with any call {x['seeds_with_calls']} of {x['seeds']} (allowed <= "
                    f"{snc.MAX_SEEDS_WITH_CALLS})" if sc in snc.NO_TRUTH else
                    f"mean family FDP {x['mean_fdp']:.3f} over {x['seeds']} seeds (<= {snc.FDR})")
            lines.append(f"- V1 {sc}: {what} -> {'PASS' if x['pass'] else 'FAIL'}")
        lines += [f"- V2 {snc.POWER_SCENARIO}: true cell called in {v['V2']['seeds_called']} of "
                  f"{v['V2']['seeds']} seeds (needed >= {snc.MIN_SEEDS_CALLED}) -> "
                  f"{'PASS' if v['V2']['pass'] else 'FAIL'}",
                  f"- interpretable on real data: {'yes' if v['interpretable'] else 'no'}", ""]
        agg = e.groupby("scenario").agg(
            seeds=("seed", "size"), seeds_with_calls=("n_calls", lambda x: int((x > 0).sum())),
            mean_calls=("n_calls", "mean"), mean_false=("n_false", "mean"),
            mean_fdp=("fdp", "mean"), seeds_true_called=("n_true_called", "sum"),
            mean_t_true=("t_true", "mean"), mean_tests=("n_tests", "mean"),
            mean_C_nc_calls=("C_nc_calls", "mean")).reindex(list(cns.SCENARIOS)).dropna(how="all")
        lines += ["### Per scenario", "", md(agg.reset_index()), ""]
    lines += ["## Per run", "", md(d), "",
              "## Descriptive: niches found, overlap with the planted niche, oracle contrast",
              "", md(descriptive(res).sort_values(["estimator", "scenario", "seed"]))]
    (out / "stage1_verdicts.json").write_text(json.dumps(verdicts, indent=1))
    (out / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", type=int, choices=(1,))
    g.add_argument("--futility", action="store_true")
    ap.add_argument("--out_root", type=Path, default=cns.OUT)
    args = ap.parse_args()
    if args.futility:
        check_constants()
        sys.exit(3 if snc.futility(args.out_root) else 0)
    out = args.out_root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    stage1(args.out_root, out)


if __name__ == "__main__":
    main()
