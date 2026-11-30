"""Tables and pre-registered verdicts for niche_study.py.

  --stage 1   simulation runs (sim_*): per estimator and analysis (N niche contrast, P pathology
              slope), per scenario (mean over seeds) and per run; V1 calibration per analysis
              (family FDP <= FDR in every non-null scenario; null: <= 1 seed with a call) and V2 power per
              analysis and component (A in comp [P only], X in expr: mean true share called
              >= 0.5; C in contact_16: true cell called in >= 3 of 5 seeds); stage1_verdicts.json
  --stage 2   real runs (real_*): calls per estimator, analysis and component, interpretability
              from stage1_verdicts.json, all calls with niche, type and program names, C_nc calls

Outputs: results_niche_study/summary/STAGE<k>.md (+ stage1_runs.csv, stage1_verdicts.json,
stage2_calls.csv)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from summarize_condition_study import md

HERE = Path(__file__).resolve().parent
RES = HERE / "results_niche_study"
FDR = 0.1
ANALYSES = {"N": ("X", "C"), "P": ("A", "X", "C")}
ESTIMATORS = ("seedtopic", "model_free")
POWER = {"A": "comp", "X": "expr", "C": "contact_16"}
N_SEEDS = 5
N_SCENARIOS = 7


def stage1_runs() -> pd.DataFrame:
    rows = []
    for f in sorted(RES.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        for est, e in s["estimators"].items():
            for a, comps in ANALYSES.items():
                ev = e["evaluation"][a]
                r = {"estimator": est, "analysis": a, "scenario": s["info"]["scenario"],
                     "seed": s["info"]["seed"], "family_calls": ev["family"]["n_calls"],
                     "family_false": ev["family"]["n_false"], "family_fdp": ev["family"]["fdp"],
                     "C_nc_tests": ev["C_nc"]["n_tests"], "C_nc_calls": ev["C_nc"]["n_calls"],
                     "runtime_s": e["runtime_s"]}
                for c in comps:
                    for k in ("n_tests", "n_calls", "n_false", "n_true", "n_true_tested",
                              "n_true_called", "power"):
                        r[f"{c}_{k}"] = ev[c][k]
                rows.append(r)
    return pd.DataFrame(rows)


def stage1(out: Path):
    df = stage1_runs().sort_values(["estimator", "analysis", "scenario", "seed"])
    df.to_csv(out / "stage1_runs.csv", index=False)
    verdicts, lines = {}, ["# Niche study, stage 1: estimator validation on simulation", ""]
    for est in ESTIMATORS:
        for a, comps in ANALYSES.items():
            d = df[(df.estimator == est) & (df.analysis == a)]
            if d.empty:
                continue
            agg = d.groupby("scenario").agg(
                seeds=("seed", "size"),
                runs_with_calls=("family_calls", lambda x: int((x > 0).sum())),
                mean_family_fdp=("family_fdp", "mean"), mean_family_calls=("family_calls", "mean"),
                **{f"mean_{c}_false": (f"{c}_n_false", "mean") for c in comps},
                **{f"mean_{c}_calls": (f"{c}_n_calls", "mean") for c in comps},
                **{f"mean_{c}_tests": (f"{c}_n_tests", "mean") for c in comps},
                **{f"mean_{c}_true_tested": (f"{c}_n_true_tested", "mean") for c in comps},
                mean_C_nc_calls=("C_nc_calls", "mean")).reset_index()
            fdp_ok = bool((agg.loc[agg.scenario != "null", "mean_family_fdp"] <= FDR).all())
            nul = agg[agg.scenario == "null"]
            null_ok = len(nul) == 1 and int(nul["runs_with_calls"].iloc[0]) <= 1
            complete = bool((agg["seeds"] == N_SEEDS).all()) and len(agg) == N_SCENARIOS
            v1 = fdp_ok and null_ok and complete
            v2 = {}
            for c in comps:
                p = d[d.scenario == POWER[c]]
                if c == "C":
                    hits = int((p["C_n_true_called"] >= 1).sum())
                    v2[c] = {"pass": len(p) == N_SEEDS and hits >= 3, "seeds_called": hits,
                             "seeds": int(len(p))}
                else:
                    share = float(p[f"{c}_power"].mean()) if len(p) else float("nan")
                    v2[c] = {"pass": len(p) == N_SEEDS and share >= 0.5, "mean_power": share,
                             "seeds": int(len(p))}
            curve = d[d.scenario.str.startswith("contact_")].groupby("scenario").agg(
                seeds=("seed", "size"), seeds_true_C_called=("C_n_true_called", "sum"),
                mean_family_fdp=("family_fdp", "mean")).reset_index()
            verdicts.setdefault(est, {})[a] = {
                "V1": v1, "V1_family_fdp_ok": fdp_ok, "V1_null_ok": null_ok,
                "complete": complete, "V2": v2,
                "interpretable": {c: bool(v1 and v2[c]["pass"]) for c in comps}}
            lines += [f"## {est}, analysis {a}", "",
                      f"- V1 calibration: mean family FDP <= {FDR} in every non-null scenario: "
                      f"{'yes' if fdp_ok else 'no'}; null: runs with any call "
                      f"{int(nul['runs_with_calls'].iloc[0]) if len(nul) else 'NA'} of "
                      f"{int(nul['seeds'].iloc[0]) if len(nul) else 'NA'} (allowed <= 1); "
                      f"complete {complete} -> {'PASS' if v1 else 'FAIL'}"]
            for c in comps:
                r = v2[c]
                what = (f"true cell called in {r['seeds_called']} of {r['seeds']} seeds "
                        "(needed >= 3)" if c == "C" else
                        f"mean share of true cells called {r['mean_power']:.3f} over "
                        f"{r['seeds']} seeds (needed >= 0.5)")
                lines.append(f"- V2 power {c} ({POWER[c]}): {what} -> "
                             f"{'PASS' if r['pass'] else 'FAIL'}")
            lines += ["- interpretable on real data: " + ", ".join(
                          f"{c} {'yes' if verdicts[est][a]['interpretable'][c] else 'no'}"
                          for c in comps), "",
                      "### Per scenario (mean over seeds)", "", md(agg), "",
                      "### Contact power curve", "", md(curve), ""]
    lines += ["## Per run", "", md(df)]
    (out / "stage1_verdicts.json").write_text(json.dumps(verdicts, indent=1))
    (out / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines[:60]))


def stage2(out: Path):
    vf = out / "stage1_verdicts.json"
    if not vf.exists():
        raise SystemExit("stage 1 verdicts missing")
    verdicts = json.loads(vf.read_text())
    lines = ["# Niche study, stage 2: xenium_pf", "",
             "Components are interpreted only for estimators that passed stage 1 for them in "
             "that analysis (stage1_verdicts.json); CNiche primary, TNiche sensitivity.", ""]
    allc = []
    for f in sorted(RES.glob("real_*/summary.json")):
        s = json.loads(f.read_text())
        info = s["info"]
        tn, pn, dn = info["type_names"], info["program_names"], info["disease_niches"]
        df = pd.read_csv(f.parent / "tests.csv.gz")
        df["niche_name"] = [dn[i] if i >= 0 else "slide" for i in df["niche"]]
        df["sender"] = [tn[i] for i in df["s"]]
        df["receiver"] = [tn[i] for i in df["r"]]
        df["program"] = [pn[i] if i >= 0 else "-" for i in df["d"]]
        df.insert(0, "niche_column", info["niche_column"])
        rows = []
        for est, e in s["estimators"].items():
            for a, comps in ANALYSES.items():
                for c in comps + ("C_nc",):
                    rows.append({
                        "estimator": est, "analysis": a, "component": c,
                        "interpretable": (verdicts.get(est, {}).get(a, {}).get("interpretable", {})
                                          .get(c, False) if c != "C_nc" else "control"),
                        "n_tests": e[f"{a}_n_tests_{c}"], "n_calls": e[f"{a}_n_calls_{c}"]})
        calls = df[df["call"]].sort_values(["estimator", "analysis", "component", "q"])
        allc.append(calls)
        roles = pd.DataFrame(info["roles"])
        lines += [f"## {info['niche_column']} ({len(info['units'])} disease patients; disease "
                  f"niches {', '.join(dn)}; reference {', '.join(info['reference_niches'])})", "",
                  "### Niche roles", "", md(roles), "",
                  md(pd.DataFrame(rows)), "", "### Calls", "",
                  md(calls[["estimator", "analysis", "component", "niche_name", "sender",
                            "receiver", "program", "n_units", "effect", "t", "p", "q"]])
                  if len(calls) else "none", ""]
    if allc:
        pd.concat(allc).to_csv(out / "stage2_calls.csv", index=False)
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
