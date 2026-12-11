"""Summarise the ground-truth simulation benchmark (results_sim_gt/runs/*/metrics.json).

Outputs (results_sim_gt/): STAGE1.md, sim_gt_rows.csv (one row per run x estimator),
sim_gt_summary.csv / .json (mean, sd, n per scenario x estimator x metric), verdicts.csv.

Pre-registered criteria (5 seeds; mean over seeds; a finished run with a missing estimator row
or a NaN criterion metric counts as the worst value: FDP 1, power 0, F1 0, CSN fraction 1):
  Pillar 1 (every pathway-level estimator; BH q < 0.05 calls)
    P1.null_fdp      null               pw_fdp     <= 0.10
    P1.depth_fdp     depth_shift        pw_fdp     <= 0.10
    P1.comp_fdp      comp_shift         pw_fdp     <= 0.10
    P1.closure_fdp   closure_trap       pw_fdp     <= 0.10
    P1.closure_pow   closure_trap       pw_power   >= 0.80
    P1.med_pow       planted_2pw_med    pw_power   >= 0.50
    P1.med_fdp       planted_2pw_med    pw_fdp     <= 0.10
    P1.mixed_fdp     planted_4pw_mixed  pw_fdp     <= 0.10
  Pillar 2 (every Harmonics mode)
    P2.null_frac     niche_null         csn_cell_frac <= 0.10
    P2.pure_f1       niche_pure_comm    f1            >= 0.50
  Pillar 3 (every pathway-level estimator)
    P3.s03_pow / P3.s03_fdp     sparse_03x    pw_power >= 0.50 / pw_fdp <= 0.10
    P3.d30_pow / P3.d30_fdp     gene_drop_30  pw_power >= 0.50 / pw_fdp <= 0.10
  sparse_01x, gene_drop_50, niche_comm_plus_noise and all other metrics are descriptive.

Futility (--futility; .cursor/rules/early-stop-futility.mdc): for each criterion the best mean
still reachable if every remaining seed is perfect (FDP 0 / CSN fraction 0, power 1 / F1 1).
A pillar is futile when every one of its paths to a usable result (the SeedTopic analyses in
FUTILITY_PATHS; baselines are comparators and never keep a pillar open) has at least one
criterion that can no longer pass. Never stops for success. Writes futility.json; exit status 3
and the word FUTILE when every pillar is futile, otherwise 0.

Usage:
  python experiments/cellpair/summarize_sim_gt.py
  python experiments/cellpair/summarize_sim_gt.py --futility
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
import sim_gt_generator as gen  # noqa: E402

RES = HERE / "results_sim_gt"
SEEDS = (0, 1, 2, 3, 4)
FUTILE_EXIT = 3

P1_EST = ["seedtopic_mclr_z", "seedtopic_mclr", "seedtopic_rate", "seedtopic_prop", "model_free",
          "model_free_mclr", "cellchat", "cellchat_mclr", "commot", "commot_mclr", "cpdb",
          "cpdb_mclr", "liana", "liana_mclr"]
P2_EST = ["harmonics_seedtopic", "harmonics_model_free", "harmonics_commot", "harmonics_celltype"]
ESTIMATORS = {1: P1_EST, 2: P2_EST, 3: P1_EST}
FUTILITY_PATHS = {1: ["seedtopic_mclr_z", "seedtopic_mclr", "seedtopic_rate"],
                  2: ["harmonics_seedtopic"],
                  3: ["seedtopic_mclr_z", "seedtopic_mclr", "seedtopic_rate"]}

# (id, pillar, scenario, metric, op, threshold)
CRITERIA = [
    ("P1.null_fdp", 1, "null", "pw_fdp", "<=", 0.10),
    ("P1.depth_fdp", 1, "depth_shift", "pw_fdp", "<=", 0.10),
    ("P1.comp_fdp", 1, "comp_shift", "pw_fdp", "<=", 0.10),
    ("P1.closure_fdp", 1, "closure_trap", "pw_fdp", "<=", 0.10),
    ("P1.closure_pow", 1, "closure_trap", "pw_power", ">=", 0.80),
    ("P1.med_pow", 1, "planted_2pw_med", "pw_power", ">=", 0.50),
    ("P1.med_fdp", 1, "planted_2pw_med", "pw_fdp", "<=", 0.10),
    ("P1.mixed_fdp", 1, "planted_4pw_mixed", "pw_fdp", "<=", 0.10),
    ("P2.null_frac", 2, "niche_null", "csn_cell_frac", "<=", 0.10),
    ("P2.pure_f1", 2, "niche_pure_comm", "f1", ">=", 0.50),
    ("P3.s03_pow", 3, "sparse_03x", "pw_power", ">=", 0.50),
    ("P3.s03_fdp", 3, "sparse_03x", "pw_fdp", "<=", 0.10),
    ("P3.d30_pow", 3, "gene_drop_30", "pw_power", ">=", 0.50),
    ("P3.d30_fdp", 3, "gene_drop_30", "pw_fdp", "<=", 0.10),
]
# best attainable and worst value of each criterion metric
BEST = {"<=": 0.0, ">=": 1.0}
WORST = {"<=": 1.0, ">=": 0.0}

P1_METRICS = ["pw_n_calls", "pw_power", "pw_fdp", "pw_null_call_rate", "pw_lopo_power",
              "pw_lopo_fdp", "pw_auroc", "pw_auprc", "pw_spearman", "srp_power", "srp_fdp",
              "srp_auroc", "srp_auprc", "edge_auroc", "edge_auprc"]
P2_METRICS = ["f1", "precision", "recall", "ami", "ari", "n_basic", "n_csn", "csn_cell_frac",
              "replicated_patients", "false_csn"]
METRICS = {1: P1_METRICS, 2: P2_METRICS, 3: P1_METRICS}


# ----------------------------------------------------------------------------- loading
def load_rows(runs: Path, allow_smoke: bool = False) -> pd.DataFrame:
    """One row per finished run (DONE marker) x estimator."""
    rows = []
    for rd in sorted(runs.glob("*_s*")):
        if not (rd / "DONE").exists():
            continue
        m = json.loads((rd / "metrics.json").read_text())
        if m.get("smoke") and not allow_smoke:
            raise RuntimeError(f"{rd} is a smoke run (non-canonical epochs); clean start needed")
        for r in m["rows"]:
            rows.append({k: v for k, v in r.items() if not isinstance(v, list)})
    cols = ["scenario", "seed", "pillar", "estimator"]
    return pd.DataFrame(rows, columns=None) if rows else pd.DataFrame(columns=cols)


def finished_seeds(runs: Path) -> dict[str, list[int]]:
    out = {s: [] for s in gen.SCENARIOS}
    for rd in runs.glob("*_s*"):
        if (rd / "DONE").exists():
            scen, seed = rd.name.rsplit("_s", 1)
            if scen in out:
                out[scen].append(int(seed))
    return {k: sorted(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- futility
def criterion_values(df: pd.DataFrame, scenario: str, estimator: str, metric: str,
                     op: str, seeds_done: list[int]) -> list[float]:
    """Finished-seed values of a criterion metric; missing or NaN -> worst value."""
    vals = []
    for s in seeds_done:
        sub = df[(df.scenario == scenario) & (df.seed == s) & (df.estimator == estimator)] \
            if len(df) else df
        v = float(sub[metric].iloc[0]) if len(sub) and metric in sub else np.nan
        vals.append(v if np.isfinite(v) else WORST[op])
    return vals


def bound(vals: list[float], op: str, n_total: int) -> float:
    """Best mean over n_total seeds still reachable given the finished values."""
    remaining = n_total - len(vals)
    if remaining < 0:
        raise ValueError("more finished seeds than planned")
    return (float(np.sum(vals)) + remaining * BEST[op]) / n_total


def passes(value: float, op: str, thr: float) -> bool:
    return value <= thr + 1e-12 if op == "<=" else value >= thr - 1e-12


def futility(df: pd.DataFrame, done: dict[str, list[int]], n_total: int = len(SEEDS)) -> dict:
    out = {}
    for pillar in (1, 2, 3):
        crit = [c for c in CRITERIA if c[1] == pillar]
        paths = {}
        for est in FUTILITY_PATHS[pillar]:
            failed = []
            for cid, _, scen, metric, op, thr in crit:
                vals = criterion_values(df, scen, est, metric, op, done.get(scen, []))
                b = bound(vals, op, n_total)
                if not passes(b, op, thr):
                    failed.append({"criterion": cid, "scenario": scen, "metric": metric,
                                   "op": op, "threshold": thr, "best_reachable_mean": b,
                                   "finished_values": vals})
            paths[est] = {"possible": not failed, "failed": failed}
        status = "futile" if all(not p["possible"] for p in paths.values()) else "open"
        out[f"pillar{pillar}"] = {"status": status, "paths": paths}
    out["all_futile"] = all(out[f"pillar{p}"]["status"] == "futile" for p in (1, 2, 3))
    return out


# ----------------------------------------------------------------------------- summary
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for pillar in (1, 2, 3):
        for scen in gen.PILLARS[pillar]:
            for est in ESTIMATORS[pillar]:
                sub = df[(df.scenario == scen) & (df.estimator == est)] if len(df) else df
                if not len(sub):
                    continue
                for m in METRICS[pillar]:
                    v = pd.to_numeric(sub[m], errors="coerce") if m in sub else pd.Series(dtype=float)
                    recs.append({"pillar": pillar, "scenario": scen, "estimator": est,
                                 "metric": m, "mean": float(v.mean()) if v.notna().any() else np.nan,
                                 "sd": float(v.std(ddof=1)) if v.notna().sum() > 1 else np.nan,
                                 "n": int(v.notna().sum())})
    return pd.DataFrame(recs)


def verdicts(df: pd.DataFrame, done: dict[str, list[int]], n_total: int = len(SEEDS)) -> pd.DataFrame:
    recs = []
    for cid, pillar, scen, metric, op, thr in CRITERIA:
        for est in ESTIMATORS[pillar]:
            vals = criterion_values(df, scen, est, metric, op, done.get(scen, []))
            mean = float(np.mean(vals)) if vals else np.nan
            b = bound(vals, op, n_total)
            if len(vals) == n_total:
                verdict = "PASS" if passes(mean, op, thr) else "FAIL"
            else:
                verdict = "pending" if passes(b, op, thr) else "FAIL (futile)"
            recs.append({"criterion": cid, "pillar": pillar, "scenario": scen, "estimator": est,
                         "metric": metric, "rule": f"{op} {thr}", "n_seeds": len(vals),
                         "mean": mean, "best_reachable_mean": b, "verdict": verdict})
    return pd.DataFrame(recs)


def _fmt(mean, sd, n):
    if not np.isfinite(mean):
        return "NaN"
    return f"{mean:.3f} ± {sd:.3f}" if np.isfinite(sd) else f"{mean:.3f}"


def write_md(summ: pd.DataFrame, verd: pd.DataFrame, done: dict, out: Path):
    lines = ["# Ground-truth CCC simulation benchmark: stage 1", "",
             "Mean ± sd over finished seeds (n per cell in the CSV). Generated by "
             "`summarize_sim_gt.py`.", "",
             "Finished seeds: " + ", ".join(f"{k} {v}" for k, v in done.items()), ""]
    for pillar in (1, 2, 3):
        lines += [f"## Pillar {pillar}", ""]
        for scen in gen.PILLARS[pillar]:
            s = summ[(summ.pillar == pillar) & (summ.scenario == scen)]
            if not len(s):
                continue
            mets = [m for m in METRICS[pillar] if m in set(s.metric)]
            lines += [f"### {scen}", "", "| estimator | " + " | ".join(mets) + " |",
                      "|---|" + "---|" * len(mets)]
            for est in ESTIMATORS[pillar]:
                e = s[s.estimator == est].set_index("metric")
                if not len(e):
                    continue
                cells = [_fmt(e.loc[m, "mean"], e.loc[m, "sd"], e.loc[m, "n"]) if m in e.index
                         else "NaN" for m in mets]
                lines.append(f"| {est} | " + " | ".join(cells) + " |")
            lines.append("")
    lines += ["## Pre-registered criteria", "",
              "| criterion | scenario | estimator | rule | n seeds | mean | best reachable | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for r in verd.itertuples():
        lines.append(f"| {r.criterion} | {r.scenario} | {r.estimator} | {r.metric} {r.rule} | "
                     f"{r.n_seeds} | {r.mean:.3f} | {r.best_reachable_mean:.3f} | {r.verdict} |")
    out.write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=Path, default=RES)
    ap.add_argument("--futility", action="store_true")
    ap.add_argument("--allow_smoke", action="store_true")
    args = ap.parse_args(argv)
    runs = args.res / "runs"
    df = load_rows(runs, args.allow_smoke)
    done = finished_seeds(runs)
    if args.futility:
        f = futility(df, done)
        (args.res / "futility.json").write_text(json.dumps(f, indent=1))
        for p in (1, 2, 3):
            st = f[f"pillar{p}"]
            print(f"pillar{p}: {st['status']}")
            for est, info in st["paths"].items():
                for x in info["failed"]:
                    print(f"  {est}: {x['criterion']} best reachable mean "
                          f"{x['best_reachable_mean']:.3f} vs {x['op']} {x['threshold']} "
                          f"(finished {x['finished_values']})")
        if f["all_futile"]:
            print("FUTILE")
            return FUTILE_EXIT
        return 0
    args.res.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.res / "sim_gt_rows.csv", index=False)
    summ = summarise(df)
    summ.to_csv(args.res / "sim_gt_summary.csv", index=False)
    (args.res / "sim_gt_summary.json").write_text(summ.to_json(orient="records", indent=1))
    verd = verdicts(df, done)
    verd.to_csv(args.res / "verdicts.csv", index=False)
    write_md(summ, verd, done, args.res / "STAGE1.md")
    print(f"wrote {args.res / 'STAGE1.md'} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
