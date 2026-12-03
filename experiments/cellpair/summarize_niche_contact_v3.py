"""Verdicts, futility check and tables for niche_contact_v3.py.

  --stage 1      simulation runs: V1/V2 per estimator (calls at BH 0.05, FDP bar 0.10), power
                 curve, per-run table, verdicts json; descriptive re-scoring at BH 0.10
  --futility     exit code 3 if every estimator already has a criterion that cannot pass
                 (remaining runs assumed perfect), else 0; prints the bounds
  --stage 2      real runs: C calls per estimator with niche, type and program names

Outputs: results_niche_contact_v3/summary/STAGE<k>.md (+ stage1_runs.csv,
stage1_verdicts.json, stage2_calls.csv)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import condition_study as cs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import summarize_niche_contact_study as snc  # noqa: E402
from summarize_condition_study import md  # noqa: E402

RES = v3.OUT
SEEDS = v3.SEEDS


def runs(res: Path = RES) -> pd.DataFrame:
    return snc.runs(res)


def futility(res: Path = RES) -> bool:
    return snc.futility(res)


def rescored(res: Path, fdr: float) -> pd.DataFrame:
    """Per run and estimator: C calls, false calls, FDP and true-cell call at BH q < fdr."""
    rows = []
    for f in sorted(res.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        sc, seed = s["info"]["scenario"], s["info"]["seed"]
        s_c, r_c = s["info"]["type_pairs"][cs.CONTACT_PROGRAM]
        df = pd.read_csv(f.parent / "tests.csv.gz")
        for est, g in df[df.component == "C"].groupby("estimator"):
            call = g["q"].to_numpy() < fdr
            true = ((g.s == s_c) & (g.r == r_c) & (g.d == cs.CONTACT_PROGRAM)).to_numpy()
            aff = (((g.s == s_c) | (g.r == r_c)).to_numpy() & ~true
                   if sc.startswith("contact_") else np.zeros(len(g), bool))
            n_calls, n_false = int(call.sum()), int((call & ~true & ~aff).sum())
            rows.append({"estimator": est, "scenario": sc, "seed": seed, "n_calls": n_calls,
                         "n_false": n_false, "fdp": n_false / max(n_calls, 1),
                         "n_true_called": int((call & true & sc.startswith("contact_")).sum())})
    return pd.DataFrame(rows)


def aggregate(e: pd.DataFrame) -> pd.DataFrame:
    cols = {"seeds": ("seed", "size"),
            "seeds_with_calls": ("n_calls", lambda x: int((x > 0).sum())),
            "mean_calls": ("n_calls", "mean"), "mean_false": ("n_false", "mean"),
            "mean_fdp": ("fdp", "mean"), "seeds_true_called": ("n_true_called", "sum")}
    for c, how in (("mean_t_true", "t_true"), ("mean_tests", "n_tests"),
                   ("mean_C_nc_calls", "C_nc_calls")):
        if how in e:
            cols[c] = (how, "mean")
    return e.groupby("scenario").agg(**cols).reindex(snc.SCENARIOS).dropna(how="all")


def stage1(out: Path, res: Path = RES):
    d = runs(res).sort_values(["estimator", "scenario", "seed"])
    d.to_csv(out / "stage1_runs.csv", index=False)
    desc = rescored(res, v3.DESCRIPTIVE_FDR)
    verdicts = {}
    lines = ["# Contact-only niche study v3, stage 1: validation on simulation (seeds "
             f"{', '.join(map(str, SEEDS))})", "",
             f"Calls at BH q < {v3.FDR_CALL}; V1 bar: mean family FDP <= {v3.FDP_BAR}.", ""]
    for est in snc.ESTIMATORS:
        e = d[d.estimator == est]
        if e.empty:
            continue
        v = verdicts[est] = snc.verdict(e, len(SEEDS))
        lines += [f"## {est}", ""]
        for sc, x in v["V1"].items():
            what = (f"seeds with any call {x['seeds_with_calls']} of {x['seeds']} (allowed <= "
                    f"{snc.MAX_SEEDS_WITH_CALLS})" if sc in snc.NO_TRUTH else
                    f"mean family FDP {x['mean_fdp']:.3f} over {x['seeds']} seeds "
                    f"(<= {v3.FDP_BAR})")
            lines.append(f"- V1 {sc}: {what} -> {'PASS' if x['pass'] else 'FAIL'}")
        lines += [f"- V2 {snc.POWER_SCENARIO}: true cell called in {v['V2']['seeds_called']} of "
                  f"{v['V2']['seeds']} seeds (needed >= {snc.MIN_SEEDS_CALLED}) -> "
                  f"{'PASS' if v['V2']['pass'] else 'FAIL'}",
                  f"- interpretable on real data: {'yes' if v['interpretable'] else 'no'}", "",
                  f"### Per scenario (BH {v3.FDR_CALL}, criteria)", "",
                  md(aggregate(e).reset_index()), ""]
        de = desc[desc.estimator == est]
        if len(de):
            lines += [f"### Per scenario (BH {v3.DESCRIPTIVE_FDR}, descriptive)", "",
                      md(aggregate(de).reset_index()), ""]
    lines += ["## Per run", "", md(d)]
    (out / "stage1_verdicts.json").write_text(json.dumps(verdicts, indent=1))
    (out / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines))


def stage2(out: Path, res: Path = RES):
    """Real runs: C calls (BH q < FDR_CALL) per estimator, interpreted only for estimators
    interpretable in v3 stage 1."""
    snc.RES = res
    snc.stage2(out)
    f = out / "STAGE2.md"
    f.write_text(f.read_text().replace(
        "# Contact-only niche study, stage 2: xenium_pf",
        f"# Contact-only niche study v3, stage 2: xenium_pf (calls at BH q < {v3.FDR_CALL})", 1))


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
