"""Verdicts, futility check and tables for split_contact_study.py (criteria: its docstring).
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
import split_contact_study as scs  # noqa: E402
from summarize_condition_study import md  # noqa: E402

FDR = 0.1
NO_TRUTH = ("null", "expr", "comp", "depth")
POWER_SCENARIO = "contact_16"
MIN_SEEDS_CALLED = 3
MAX_SEEDS_WITH_FALSE = 1


def runs(res: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(res.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        for est, e in s["estimators"].items():
            loc = e.get("localisation", {})
            rows.append({"estimator": est, "scenario": s["info"]["scenario"],
                         "seed": s["info"]["seed"], **e["evaluation"],
                         **{f"dvc_{k}": v for k, v in e["evaluation_dvc"].items()},
                         "loc_auroc": loc.get("auroc_median"),
                         "loc_region_share": loc.get("region_share_in_niche"),
                         "loc_overall_share": loc.get("overall_share_in_niche"),
                         "epochs_run": ",".join(str(x.get("n_epochs_run", "")) for x in e["fits"])
                         if e.get("fits") else "", "runtime_s": e["runtime_s"]})
    return pd.DataFrame(rows)


def verdict(d: pd.DataFrame, n_seeds: int = len(scs.SEEDS)) -> dict:
    """Current verdict (H) and whether each criterion can still pass (remaining runs perfect)."""
    out = {"V1": {}, "V2": {}}
    for sc in scs.SCENARIOS:
        r = d[d.scenario == sc]
        if sc in NO_TRUTH:
            bad = int((r.n_false > 0).sum())
            out["V1"][sc] = {"seeds": len(r), "seeds_with_false": bad,
                             "pass": len(r) == n_seeds and bad <= MAX_SEEDS_WITH_FALSE,
                             "possible": bad <= MAX_SEEDS_WITH_FALSE}
        else:
            fdp_sum = float(r.fdp.sum())
            out["V1"][sc] = {"seeds": len(r), "mean_fdp": fdp_sum / max(len(r), 1),
                             "pass": len(r) == n_seeds and fdp_sum / n_seeds <= FDR,
                             "possible": fdp_sum / n_seeds <= FDR}
    p = d[d.scenario == POWER_SCENARIO]
    hits = int((p.n_true_called > 0).sum())
    out["V2"] = {"seeds": len(p), "seeds_called": hits,
                 "pass": len(p) == n_seeds and hits >= MIN_SEEDS_CALLED,
                 "possible": hits + (n_seeds - len(p)) >= MIN_SEEDS_CALLED}
    out["V1_pass"] = all(v["pass"] for v in out["V1"].values())
    out["possible"] = all(v["possible"] for v in out["V1"].values()) and out["V2"]["possible"]
    out["interpretable"] = bool(out["V1_pass"] and out["V2"]["pass"])
    return out


def futility(res: Path) -> bool:
    d = runs(res)
    if d.empty:
        print("no finished runs")
        return False
    closed = {}
    for est in scs.ESTIMATORS:
        v = verdict(d[d.estimator == est])
        closed[est] = not v["possible"]
        fails = [sc for sc, x in v["V1"].items() if not x["possible"]]
        if not v["V2"]["possible"]:
            fails.append("V2")
        print(f"{est}: finished runs {int((d.estimator == est).sum())}; closed criteria: "
              f"{', '.join(fails) or 'none'}")
    futile = all(closed.get(e, False) for e in scs.ESTIMATORS)
    print("FUTILE" if futile else "continue")
    return futile


def stage1(res: Path, out: Path):
    d = runs(res).sort_values(["estimator", "scenario", "seed"])
    d.to_csv(out / "stage1_runs.csv", index=False)
    verdicts = {}
    lines = ["# Locate-then-test with count splitting, stage 1: validation on simulation", "",
             f"Fixed setting: k {scs.K_NEIGH}, frac {scs.FRAC}. Criteria on H (component C).", ""]
    for est in scs.ESTIMATORS:
        e = d[d.estimator == est]
        if e.empty:
            continue
        v = verdicts[est] = verdict(e)
        lines += [f"## {est}", ""]
        for sc, x in v["V1"].items():
            what = (f"seeds with any false call {x['seeds_with_false']} of {x['seeds']} (allowed "
                    f"<= {MAX_SEEDS_WITH_FALSE})" if sc in NO_TRUTH else
                    f"mean FDP {x['mean_fdp']:.3f} over {x['seeds']} seeds (<= {FDR})")
            lines.append(f"- V1 {sc}: {what} -> {'PASS' if x['pass'] else 'FAIL'}")
        lines += [f"- V2 {POWER_SCENARIO}: true cell called in {v['V2']['seeds_called']} of "
                  f"{v['V2']['seeds']} seeds (needed >= {MIN_SEEDS_CALLED}) -> "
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
            ).reindex(list(scs.SCENARIOS)).dropna(how="all")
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
    ap.add_argument("--out_root", type=Path, default=scs.OUT)
    args = ap.parse_args()
    if args.futility:
        sys.exit(3 if futility(args.out_root) else 0)
    out = args.out_root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    stage1(args.out_root, out)


if __name__ == "__main__":
    main()
