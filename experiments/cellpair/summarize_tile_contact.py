"""Verdicts, futility check and tables for tile_contact_study.py (criteria: its docstring; the
same V1/V2 as split_contact_study, summarize_split_contact.verdict).
  --stage 1      V1/V2 per estimator (H), per-scenario and per-run tables for H and DvC,
                 localisation; STAGE1.md, stage1_runs.csv, stage1_verdicts.json
  --futility     exit code 3 if every estimator already has a criterion that cannot pass
                 (remaining runs assumed perfect: no false calls, true cell called), else 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize_split_contact as ssc  # noqa: E402
import tile_contact_study as tcs  # noqa: E402
from summarize_condition_study import md  # noqa: E402


def runs(res: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(res.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        for est, e in s["estimators"].items():
            loc = e.get("localisation", {})
            rows.append({"estimator": est, "scenario": s["info"]["scenario"],
                         "seed": s["info"]["seed"], **e["evaluation"],
                         **{f"dvc_{k}": v for k, v in e["evaluation_dvc"].items()},
                         "loc_purity": loc.get("purity_median"),
                         "loc_recall": loc.get("recall_median"),
                         "epochs_run": ",".join(str(x.get("n_epochs_run", "")) for x in e["fits"])
                         if e.get("fits") else "", "runtime_s": e["runtime_s"]})
    return pd.DataFrame(rows)


def verdict(d: pd.DataFrame) -> dict:
    return ssc.verdict(d, n_seeds=len(tcs.SEEDS))


def futility(res: Path) -> bool:
    d = runs(res)
    if d.empty:
        print("no finished runs")
        return False
    closed = {}
    for est in tcs.ESTIMATORS:
        v = verdict(d[d.estimator == est])
        closed[est] = not v["possible"]
        fails = [sc for sc, x in v["V1"].items() if not x["possible"]]
        if not v["V2"]["possible"]:
            fails.append("V2")
        print(f"{est}: finished runs {int((d.estimator == est).sum())}; closed criteria: "
              f"{', '.join(fails) or 'none'}")
    futile = all(closed.get(e, False) for e in tcs.ESTIMATORS)
    print("FUTILE" if futile else "continue")
    return futile


def stage1(res: Path, out: Path):
    d = runs(res).sort_values(["estimator", "scenario", "seed"])
    d.to_csv(out / "stage1_runs.csv", index=False)
    verdicts = {}
    lines = ["# Locate-then-test with a checkerboard split of the cells, stage 1: validation on "
             "simulation", "",
             f"Fixed setting: locate on the real score, k {tcs.K_NEIGH}, frac {tcs.FRAC}, tiles "
             f"{tcs.BLOCK_FACTOR:g} x median edge length. Criteria on H (component C).", ""]
    for est in tcs.ESTIMATORS:
        e = d[d.estimator == est]
        if e.empty:
            continue
        v = verdicts[est] = verdict(e)
        lines += [f"## {est}", ""]
        for sc, x in v["V1"].items():
            what = (f"seeds with any false call {x['seeds_with_false']} of {x['seeds']} (allowed "
                    f"<= {ssc.MAX_SEEDS_WITH_FALSE})" if sc in ssc.NO_TRUTH else
                    f"mean FDP {x['mean_fdp']:.3f} over {x['seeds']} seeds (<= {ssc.FDR})")
            lines.append(f"- V1 {sc}: {what} -> {'PASS' if x['pass'] else 'FAIL'}")
        lines += [f"- V2 {ssc.POWER_SCENARIO}: true cell called in {v['V2']['seeds_called']} of "
                  f"{v['V2']['seeds']} seeds (needed >= {ssc.MIN_SEEDS_CALLED}) -> "
                  f"{'PASS' if v['V2']['pass'] else 'FAIL'}",
                  f"- interpretable on real data: {'yes' if v['interpretable'] else 'no'}", ""]
        for qn, pre in (("H", ""), ("DvC (descriptive)", "dvc_")):
            agg = e.groupby("scenario").agg(
                seeds=("seed", "size"),
                seeds_with_false=(f"{pre}n_false", lambda x: int((x > 0).sum())),
                mean_calls=(f"{pre}n_calls", "mean"), mean_false=(f"{pre}n_false", "mean"),
                mean_fdp=(f"{pre}fdp", "mean"),
                mean_background_calls=(f"{pre}n_background_calls", "mean"),
                seeds_true_called=(f"{pre}n_true_called", "sum"),
                mean_t_true=(f"{pre}t_true", "mean"), mean_tests=(f"{pre}n_tests", "mean"),
                mean_C_nc_calls=(f"{pre}C_nc_calls", "mean"),
            ).reindex(list(tcs.SCENARIOS)).dropna(how="all")
            lines += [f"### Per scenario, {qn}", "", md(agg.reset_index()), ""]
    lines += ["## Per run", "", md(d)]
    (out / "stage1_verdicts.json").write_text(json.dumps(verdicts, indent=1))
    (out / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", type=int, choices=(1,))
    g.add_argument("--futility", action="store_true")
    ap.add_argument("--out_root", type=Path, default=tcs.OUT)
    args = ap.parse_args()
    if args.futility:
        sys.exit(3 if futility(args.out_root) else 0)
    out = args.out_root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    stage1(args.out_root, out)


if __name__ == "__main__":
    main()
