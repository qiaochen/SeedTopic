"""Post-hoc diagnosis of condition_study stage 1 (failed): effect size versus between-patient
spread for the true cells, per scenario, component and estimator (CPU only, reads saved runs).

  python experiments/cellpair/diagnose_condition_failures.py --seeds 0 1 2

Outputs: results_condition_study/diagnosis/{true_cells.csv, summary.md}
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

RES = HERE / "results_condition_study"
SCEN = {"comp": "A", "expr": "X", "contact_16": "C", "contact_64": "C"}


def pooled_sd(V, case):
    a, b = V[~case], V[case]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, len(a), len(b)
    s2 = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    return float(np.sqrt(s2)), len(a), len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    out = RES / "diagnosis"
    out.mkdir(exist_ok=True)
    rows = []
    for seed in args.seeds:
        for sc, comp in SCEN.items():
            run = RES / f"sim_{sc}_s{seed}"
            sim = cs.CondSim(sc, seed)
            truth = sim.truth()
            z = np.load(run / "units.npz")
            tests = pd.read_csv(run / "tests.csv.gz")
            case = z["case"].astype(bool)
            comps = [comp] + (["X"] if sc.startswith("contact") else [])
            for c in comps:
                cells = truth[c][0] if c == comp else truth["X"][1] & {
                    (*sim.type_pairs[cs.CONTACT_PROGRAM], cs.CONTACT_PROGRAM)}
                for est in ("seedtopic", "model_free"):
                    key = "A" if c == "A" else f"{est}_{c}"
                    t_est = tests[(tests.estimator == est) & (tests.component == c)]
                    t_est = t_est.set_index(["s", "r", "d"])
                    for (s, r, d) in sorted(cells):
                        V = z[key][:, s, r] if c == "A" else z[key][:, s, r, d]
                        sd, na, nb = pooled_sd(V, case)
                        diff = np.nanmean(V[case]) - np.nanmean(V[~case])
                        k = (s, r, d)
                        row = {"seed": seed, "scenario": sc, "component": c, "estimator": est,
                               "s": sim.ct_names[s], "r": sim.ct_names[r], "d": d,
                               "n_ctrl": na, "n_case": nb, "diff": diff, "sd": sd,
                               "std_effect": diff / sd if sd else np.nan,
                               "median_edges": float(np.median(z["n_edges"][:, s, r])),
                               "tested": k in t_est.index}
                        if k in t_est.index:
                            row.update(t=float(t_est.loc[k, "t"]), q=float(t_est.loc[k, "q"]),
                                       call=bool(t_est.loc[k, "call"]))
                        rows.append(row)
            print(f"seed {seed} {sc} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "true_cells.csv", index=False)
    g = df[df.tested].groupby(["scenario", "component", "estimator"])
    summ = g.agg(n=("t", "size"), called=("call", "sum"),
                 median_abs_diff=("diff", lambda x: x.abs().median()),
                 median_sd=("sd", "median"),
                 median_abs_std_effect=("std_effect", lambda x: x.abs().median()),
                 max_abs_t=("t", lambda x: x.abs().max()),
                 median_abs_t=("t", lambda x: x.abs().median())).reset_index()
    untested = df[~df.tested].groupby(["scenario", "component", "estimator"]).size()
    print(summ.to_string(index=False))
    print("untested true cells:\n", untested.to_string())
    (out / "summary.txt").write_text(summ.to_string(index=False))


if __name__ == "__main__":
    main()
