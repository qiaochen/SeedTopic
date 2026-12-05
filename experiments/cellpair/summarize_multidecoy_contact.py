"""Verdicts, futility check and tables for multidecoy_contact_study.py (criteria: its docstring).
  --stage 1      V1-V4 per estimator (primary arm, H); per-scenario and per-run tables for H and
                 DvC of both arms, localisation; STAGE1.md, stage1_runs.csv, stage1_verdicts.json
  --futility     exit code 3 if every estimator already has a criterion that cannot pass
                 (remaining runs assumed perfect), else 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import multidecoy_contact_study as mcs  # noqa: E402
import summarize_split_contact as ssc  # noqa: E402
from summarize_condition_study import md  # noqa: E402

GAIN_SCENARIO = "contact_4"
MIN_SEEDS_GAIN = 3
MAX_SEEDS_WITH_NC = 1
PREFIX = {"evaluation": "", "evaluation_dvc": "dvc_", "evaluation_one_draw": "one_",
          "evaluation_dvc_one_draw": "one_dvc_"}


def runs(res: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(res.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        for est, e in s["estimators"].items():
            loc = e.get("localisation", {})
            row = {"estimator": est, "scenario": s["info"]["scenario"], "seed": s["info"]["seed"]}
            for key, pre in PREFIX.items():
                row.update({f"{pre}{k}": v for k, v in e.get(key, {}).items()})
            rows.append({**row, "loc_purity": loc.get("purity_median"),
                         "loc_recall": loc.get("recall_median"),
                         "epochs_run": ",".join(str(x.get("n_epochs_run", "")) for x in e["fits"])
                         if e.get("fits") else "", "runtime_s": e["runtime_s"]})
    return pd.DataFrame(rows)


def verdict(d: pd.DataFrame) -> dict:
    n = len(mcs.SEEDS)
    out = ssc.verdict(d, n_seeds=n)
    p = d[d.scenario == GAIN_SCENARIO]
    hits = int((p.n_true_called > 0).sum())
    out["V3"] = {"seeds": len(p), "seeds_called": hits,
                 "pass": len(p) == n and hits >= MIN_SEEDS_GAIN,
                 "possible": hits + (n - len(p)) >= MIN_SEEDS_GAIN}
    out["V4"] = {}
    for sc in mcs.SCENARIOS:
        r = d[d.scenario == sc]
        bad = int((r.C_nc_calls > 0).sum())
        out["V4"][sc] = {"seeds": len(r), "seeds_with_nc_call": bad,
                         "pass": len(r) == n and bad <= MAX_SEEDS_WITH_NC,
                         "possible": bad <= MAX_SEEDS_WITH_NC}
    v4_pass = all(x["pass"] for x in out["V4"].values())
    out["possible"] = (out["possible"] and out["V3"]["possible"]
                       and all(x["possible"] for x in out["V4"].values()))
    out["interpretable"] = bool(out["V1_pass"] and out["V2"]["pass"] and v4_pass)
    out["gain_shown"] = bool(out["interpretable"] and out["V3"]["pass"])
    return out


def closed(v: dict) -> list:
    fails = [f"V1 {sc}" for sc, x in v["V1"].items() if not x["possible"]]
    fails += [c for c in ("V2", "V3") if not v[c]["possible"]]
    return fails + [f"V4 {sc}" for sc, x in v["V4"].items() if not x["possible"]]


def futility(res: Path) -> bool:
    d = runs(res)
    if d.empty:
        print("no finished runs")
        return False
    shut = {}
    for est in mcs.ESTIMATORS:
        v = verdict(d[d.estimator == est])
        shut[est] = not v["possible"]
        print(f"{est}: finished runs {int((d.estimator == est).sum())}; closed criteria: "
              f"{', '.join(closed(v)) or 'none'}")
    futile = all(shut.get(e, False) for e in mcs.ESTIMATORS)
    print("FUTILE" if futile else "continue")
    return futile


def stage1(res: Path, out: Path):
    d = runs(res).sort_values(["estimator", "scenario", "seed"])
    d.to_csv(out / "stage1_runs.csv", index=False)
    verdicts = {}
    lines = ["# Two-draw look-alike denominator, stage 1: validation on simulation", "",
             f"Checkerboard locate-then-test (k {mcs.tcs.K_NEIGH}, frac {mcs.tcs.FRAC}); "
             f"denominator = mean of {mcs.N_DENOM} null_local draws, C_nc = mean of 2 further "
             "draws vs it. Criteria on H of this primary arm; the one-draw arm (same fit) is "
             "descriptive.", ""]
    for est in mcs.ESTIMATORS:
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
        for c, sc, need in (("V2", ssc.POWER_SCENARIO, ssc.MIN_SEEDS_CALLED),
                            ("V3", GAIN_SCENARIO, MIN_SEEDS_GAIN)):
            lines.append(f"- {c} {sc}: true cell called in {v[c]['seeds_called']} of "
                         f"{v[c]['seeds']} seeds (needed >= {need}) -> "
                         f"{'PASS' if v[c]['pass'] else 'FAIL'}")
        for sc, x in v["V4"].items():
            lines.append(f"- V4 {sc}: seeds with any C_nc call {x['seeds_with_nc_call']} of "
                         f"{x['seeds']} (allowed <= {MAX_SEEDS_WITH_NC}) -> "
                         f"{'PASS' if x['pass'] else 'FAIL'}")
        lines += [f"- interpretable on real data (V1, V2, V4): "
                  f"{'yes' if v['interpretable'] else 'no'}",
                  f"- power gain shown (and V3): {'yes' if v['gain_shown'] else 'no'}", ""]
        for qn, pre in (("H, two draws", ""), ("DvC, two draws (descriptive)", "dvc_"),
                        ("H, one draw (descriptive)", "one_"),
                        ("DvC, one draw (descriptive)", "one_dvc_")):
            if f"{pre}n_calls" not in e:
                continue
            agg = e.groupby("scenario").agg(
                seeds=("seed", "size"),
                seeds_with_false=(f"{pre}n_false", lambda x: int((x > 0).sum())),
                mean_calls=(f"{pre}n_calls", "mean"), mean_false=(f"{pre}n_false", "mean"),
                mean_fdp=(f"{pre}fdp", "mean"),
                mean_background_calls=(f"{pre}n_background_calls", "mean"),
                seeds_true_called=(f"{pre}n_true_called", "sum"),
                mean_t_true=(f"{pre}t_true", "mean"), mean_tests=(f"{pre}n_tests", "mean"),
                seeds_with_C_nc_call=(f"{pre}C_nc_calls", lambda x: int((x > 0).sum())),
                mean_C_nc_calls=(f"{pre}C_nc_calls", "mean"),
            ).reindex(list(mcs.SCENARIOS)).dropna(how="all")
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
    ap.add_argument("--out_root", type=Path, default=mcs.OUT)
    args = ap.parse_args()
    if args.futility:
        sys.exit(3 if futility(args.out_root) else 0)
    out = args.out_root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    stage1(args.out_root, out)


if __name__ == "__main__":
    main()
