"""Pre-registered contact-only niche study (xenium_pf), version 2 of niche_study.py.

WHY (diagnosis of niche_study and condition_study stage 1, both failed)
  Between-patient contrasts were dominated by crop-to-crop heterogeneity; the expression
  component X was moved by sequencing depth and by the location of background programs; the
  composition component is circular for composition-defined niches; whole-slide dose-response
  had no power for niche-localised effects. In the 12 finished niche_study runs (seeds 0-1,
  exploratory), the within-slide contact component C alone found the planted contact in 4 of 4
  contact runs with seedtopic (including rate 4) and 2 of 4 with model_free, with 1 negligible
  false call per estimator in runs without a planted contact. Seeds 0-1 shaped this design and
  are excluded from its validation.

ESTIMAND AND TEST
  Within each diseased slide (unit = patient), per disease niche k, ordered type pair s->r and
  program d: Delta_u = C(u, k) - C(u, reference niches), where C = log(O + eps) - log(X0 + eps)
  (real edges versus matched null_local edges, condition_study). One-sample t-test of Delta
  over units (>= MIN_UNITS, each niche cell with >= MIN_EDGES edges); BH over all niches and
  cells (C only), FDR 0.1. Negative control C_nc (second null_local draw) with its own BH.
  Estimators: seedtopic (primary; canonical fit on all edges), model_free (reference).

STAGE 1: VALIDATION ON SIMULATION (niche_study.NicheSim, unchanged; fresh SEEDS 5-9)
  Truth: the CONTACT_PROGRAM type pair is the true C cell in contact_<r>; cells sharing its
  sender or receiver type are affected (not counted); every other call is false.
  V1 (per estimator): scenarios without a true C cell (null, expr, comp, depth): at most 1 of
     the 5 seeds with any C call, in each scenario; contact scenarios: mean family FDP <= FDR.
  V2 (per estimator): contact_16: true cell called in >= 3 of 5 seeds.
  Reported: power curve over contact_4, contact_16, contact_64.
  Early stop for futility (.cursor/rules/early-stop-futility.mdc): after each finished run, the
  best reachable outcome is computed; the stage stops when every estimator has a criterion
  that can no longer pass.
  C on real data is interpreted only for an estimator passing V1 and V2.

STAGE 2: xenium_pf, CNiche (primary) and TNiche (sensitivity), niche roles as niche_study.

Outputs: results_niche_contact_study/<run>/{tests.csv.gz, summary.json}

Usage:
  python experiments/cellpair/niche_contact_study.py --sim --scenario contact_16 --seed 5
  python experiments/cellpair/niche_contact_study.py --real --niche CNiche
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import condition_study as cs  # noqa: E402
import niche_study as ns  # noqa: E402
from build_edges import git_commit  # noqa: E402

logger = logging.getLogger("niche_contact_study")
OUT = HERE / "results_niche_contact_study"
SCENARIOS = cs.SCENARIOS
SEEDS = (5, 6, 7, 8, 9)
NO_TRUTH = ("null", "expr", "comp", "depth")
POWER_SCENARIO = "contact_16"
MIN_SEEDS_CALLED = 3
MAX_SEEDS_WITH_CALLS = 1


def contact_table(df: pd.DataFrame) -> pd.DataFrame:
    """Within-slide niche contrast rows of C and C_nc; BH per estimator, over C and over C_nc
    separately."""
    d = df[(df["analysis"] == "N") & df["component"].isin(["C", "C_nc"])].copy()
    d["q"] = np.nan
    for (_, _), g in d.groupby(["estimator", "component"]):
        d.loc[g.index, "q"] = cs.bh(g["p"].to_numpy())
    d["call"] = d["q"] < cs.FDR
    return d.drop(columns="analysis").reset_index(drop=True)


def evaluate(df: pd.DataFrame, truth: tuple[set, set]) -> dict:
    true, aff = truth
    g = df[df["component"] == "C"]
    keys = list(zip(g["s"], g["r"], g["d"]))
    is_true = np.array([k in true for k in keys], bool)
    is_aff = np.array([k in aff for k in keys], bool)
    call = g["call"].to_numpy(bool)
    n_calls, n_false = int(call.sum()), int((call & ~is_true & ~is_aff).sum())
    t_true = g.loc[is_true, "t"]
    nc = df[df["component"] == "C_nc"]
    return {"n_tests": int(len(g)), "n_calls": n_calls, "n_false": n_false,
            "fdp": n_false / max(n_calls, 1), "n_true": len(true),
            "n_true_tested": int(is_true.sum()), "n_true_called": int((call & is_true).sum()),
            "t_true": float(t_true.iloc[0]) if len(t_true) else None,
            "C_nc_tests": int(len(nc)), "C_nc_calls": int(nc["call"].sum())}


def constants() -> dict:
    return {"SEEDS": SEEDS, "NO_TRUTH": NO_TRUTH, "POWER_SCENARIO": POWER_SCENARIO,
            "MIN_SEEDS_CALLED": MIN_SEEDS_CALLED, "MAX_SEEDS_WITH_CALLS": MAX_SEEDS_WITH_CALLS,
            "niche_study": ns.constants()}


def run(name: str, data, info: dict, estimators, out_root: Path, device: str, n_epochs: int,
        truth: tuple[set, set] | None = None):
    import seedtopic_ccc as st

    out = out_root / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    seeds_md5 = hashlib.md5(json.dumps(data.seeds, sort_keys=True).encode()).hexdigest()
    logger.info("Start %s git=%s cells=%d edges=%d units=%d analysed=%d groups=%d types=%d "
                "seeds_md5=%s canonical=%s constants=%s", name, git_commit(), len(data.ct),
                len(data.src), data.n_units, int(data.unit_mask.sum()), data.n_groups,
                data.n_types, seeds_md5, st.CANONICAL, constants())
    frames, summ = [], {}
    for est in estimators:
        t1 = time.time()
        df, est_info = ns.analyse(data, est, out, device, n_epochs)
        df = contact_table(df)
        frames.append(df)
        s = {"runtime_s": round(time.time() - t1, 1), **est_info,
             "n_tests_C": int((df.component == "C").sum()),
             "n_calls_C": int(df.loc[df.component == "C", "call"].sum()),
             "n_tests_C_nc": int((df.component == "C_nc").sum()),
             "n_calls_C_nc": int(df.loc[df.component == "C_nc", "call"].sum())}
        if truth is not None:
            s["evaluation"] = evaluate(df, truth)
        summ[est] = s
        logger.info("%s %s done in %.0fs: %s", name, est, time.time() - t1,
                    s.get("evaluation", {k: v for k, v in s.items() if k.startswith("n_")}))
    pd.concat(frames, ignore_index=True).to_csv(out / "tests.csv.gz", index=False,
                                                float_format="%.6g")
    (out / "summary.json").write_text(json.dumps({
        "name": name, "estimators": summ, "info": info, "constants": constants(),
        "canonical": st.CANONICAL, "n_epochs": n_epochs, "seeds_md5": seeds_md5,
        "git_commit": git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "packages": {p: version(p) for p in ("numpy", "scipy", "torch", "pyro-ppl")},
        "runtime_s": round(time.time() - t0, 1)}, indent=1, default=lambda o: (
            o.tolist() if isinstance(o, np.ndarray) else int(o) if isinstance(o, np.integer)
            else float(o) if isinstance(o, np.floating) else str(o))))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--real", action="store_true")
    g.add_argument("--sim", action="store_true")
    ap.add_argument("--niche", choices=ns.NICHE_COLUMNS, default="CNiche")
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--estimators", nargs="+", default=list(cs.ESTIMATORS),
                    choices=cs.ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import seedtopic_ccc as st
    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    if n_epochs != st.CANONICAL["n_epochs"]:
        logger.warning("n_epochs %d differs from canonical (tests only)", n_epochs)
    if args.sim:
        if args.scenario is None or args.seed is None:
            ap.error("--sim needs --scenario and --seed")
        sim = ns.NicheSim(args.scenario, args.seed)
        info = {"scenario": args.scenario, "seed": args.seed, "n_cells": int(len(sim.ct)),
                "crop_tries": sim.crop_tries, "niche_frac": sim.niche_frac,
                "type_names": sim.ct_names, "type_pairs": sim.type_pairs,
                "pathology": sim.pathology.tolist()}
        run(f"sim_{args.scenario}_s{args.seed}", sim, info, args.estimators, args.out_root,
            args.device, n_epochs, truth=sim.truth()["N"]["C"])
    else:
        data, info = ns.real_data(args.niche)
        run(f"real_{ns.TAG}_{args.niche}", data, info, args.estimators, args.out_root,
            args.device, n_epochs)


if __name__ == "__main__":
    main()
