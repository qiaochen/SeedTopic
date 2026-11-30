"""Verdicts, futility check and tables for niche_contact_study.py.

  --stage 1      simulation runs: V1/V2 per estimator, power curve, per-run table, verdicts json
  --futility     exit code 3 if every estimator already has a criterion that cannot pass
                 (remaining runs assumed perfect), else 0; prints the bounds
  --stage 2      real runs: C calls per estimator with niche, type and program names

Outputs: results_niche_contact_study/summary/STAGE<k>.md (+ stage1_runs.csv,
stage1_verdicts.json, stage2_calls.csv)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from summarize_condition_study import md

HERE = Path(__file__).resolve().parent
RES = HERE / "results_niche_contact_study"
FDR = 0.1
ESTIMATORS = ("seedtopic", "model_free")
SCENARIOS = ("null", "expr", "comp", "depth", "contact_4", "contact_16", "contact_64")
NO_TRUTH = ("null", "expr", "comp", "depth")
SEEDS = (5, 6, 7, 8, 9)
POWER_SCENARIO = "contact_16"
MIN_SEEDS_CALLED = 3
MAX_SEEDS_WITH_CALLS = 1


def runs(res: Path = RES) -> pd.DataFrame:
    rows = []
    for f in sorted(res.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        for est, e in s["estimators"].items():
            rows.append({"estimator": est, "scenario": s["info"]["scenario"],
                         "seed": s["info"]["seed"], **e["evaluation"],
                         "runtime_s": e["runtime_s"]})
    return pd.DataFrame(rows)


def verdict(d: pd.DataFrame, n_seeds: int = len(SEEDS)) -> dict:
    """Current verdict and whether each criterion can still pass (remaining runs perfect)."""
    out = {"V1": {}, "V2": {}}
    for sc in SCENARIOS:
        r = d[d.scenario == sc]
        if sc in NO_TRUTH:
            with_calls = int((r.n_calls > 0).sum())
            out["V1"][sc] = {"seeds": len(r), "seeds_with_calls": with_calls,
                             "pass": len(r) == n_seeds and with_calls <= MAX_SEEDS_WITH_CALLS,
                             "possible": with_calls <= MAX_SEEDS_WITH_CALLS}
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


def futility(res: Path = RES) -> bool:
    d = runs(res)
    if d.empty:
        print("no finished runs")
        return False
    closed = {}
    for est in ESTIMATORS:
        v = verdict(d[d.estimator == est])
        closed[est] = not v["possible"]
        fails = [sc for sc, x in v["V1"].items() if not x["possible"]]
        if not v["V2"]["possible"]:
            fails.append("V2")
        print(f"{est}: finished runs {int((d.estimator == est).sum())}; closed criteria: "
              f"{', '.join(fails) or 'none'}")
    futile = all(closed.get(e, False) for e in ESTIMATORS)
    print("FUTILE" if futile else "continue")
    return futile


def stage1(out: Path):
    d = runs().sort_values(["estimator", "scenario", "seed"])
    d.to_csv(out / "stage1_runs.csv", index=False)
    verdicts, lines = {}, ["# Contact-only niche study, stage 1: validation on simulation", ""]
    for est in ESTIMATORS:
        e = d[d.estimator == est]
        if e.empty:
            continue
        v = verdicts[est] = verdict(e)
        lines += [f"## {est}", ""]
        for sc, x in v["V1"].items():
            what = (f"seeds with any call {x['seeds_with_calls']} of {x['seeds']} (allowed <= "
                    f"{MAX_SEEDS_WITH_CALLS})" if sc in NO_TRUTH else
                    f"mean family FDP {x['mean_fdp']:.3f} over {x['seeds']} seeds (<= {FDR})")
            lines.append(f"- V1 {sc}: {what} -> {'PASS' if x['pass'] else 'FAIL'}")
        lines += [f"- V2 {POWER_SCENARIO}: true cell called in {v['V2']['seeds_called']} of "
                  f"{v['V2']['seeds']} seeds (needed >= {MIN_SEEDS_CALLED}) -> "
                  f"{'PASS' if v['V2']['pass'] else 'FAIL'}",
                  f"- interpretable on real data: {'yes' if v['interpretable'] else 'no'}", ""]
        agg = e.groupby("scenario").agg(
            seeds=("seed", "size"), seeds_with_calls=("n_calls", lambda x: int((x > 0).sum())),
            mean_calls=("n_calls", "mean"), mean_false=("n_false", "mean"),
            mean_fdp=("fdp", "mean"), seeds_true_called=("n_true_called", "sum"),
            mean_t_true=("t_true", "mean"), mean_tests=("n_tests", "mean"),
            mean_C_nc_calls=("C_nc_calls", "mean")).reindex(SCENARIOS).dropna(how="all")
        lines += ["### Per scenario", "", md(agg.reset_index()), ""]
    lines += ["## Per run", "", md(d)]
    (out / "stage1_verdicts.json").write_text(json.dumps(verdicts, indent=1))
    (out / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines))


def stage2(out: Path):
    vf = out / "stage1_verdicts.json"
    if not vf.exists():
        raise SystemExit("stage 1 verdicts missing")
    verdicts = json.loads(vf.read_text())
    lines = ["# Contact-only niche study, stage 2: xenium_pf", "",
             "C is interpreted only for estimators that passed stage 1; CNiche primary, "
             "TNiche sensitivity.", ""]
    allc = []
    for f in sorted(RES.glob("real_*/summary.json")):
        s = json.loads(f.read_text())
        info = s["info"]
        tn, pn, dn = info["type_names"], info["program_names"], info["disease_niches"]
        df = pd.read_csv(f.parent / "tests.csv.gz")
        df["niche_name"] = [dn[i] for i in df["niche"]]
        df["sender"] = [tn[i] for i in df["s"]]
        df["receiver"] = [tn[i] for i in df["r"]]
        df["program"] = [pn[i] for i in df["d"]]
        df.insert(0, "niche_column", info["niche_column"])
        rows = [{"estimator": est, "component": c,
                 "interpretable": (verdicts.get(est, {}).get("interpretable", False)
                                   if c == "C" else "control"),
                 "n_tests": e[f"n_tests_{c}"], "n_calls": e[f"n_calls_{c}"]}
                for est, e in s["estimators"].items() for c in ("C", "C_nc")]
        calls = df[df["call"]].sort_values(["estimator", "component", "q"])
        allc.append(calls)
        lines += [f"## {info['niche_column']} ({len(info['units'])} disease patients; disease "
                  f"niches {', '.join(dn)}; reference {', '.join(info['reference_niches'])})", "",
                  md(pd.DataFrame(rows)), "", "### Calls", "",
                  md(calls[["estimator", "component", "niche_name", "sender", "receiver",
                            "program", "n_units", "effect", "t", "p", "q"]])
                  if len(calls) else "none", ""]
    if allc:
        pd.concat(allc).to_csv(out / "stage2_calls.csv", index=False)
    (out / "STAGE2.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", type=int, choices=(1, 2))
    g.add_argument("--futility", action="store_true")
    args = ap.parse_args()
    if args.futility:
        sys.exit(3 if futility() else 0)
    out = RES / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (stage1 if args.stage == 1 else stage2)(out)


if __name__ == "__main__":
    main()
