"""Pre-registered benchmark of published cell-cell communication methods on the contact-only
niche question of niche_contact_v3.py; verdicts, futility check and tables (seededntm env).

QUESTION (identical to niche_contact_v3)
  Within each diseased patient, per disease niche, ordered sender type -> receiver type and
  ligand-receptor program: is contact communication higher or lower in the niche than in the
  reference niches? One-sample t over units (>= MIN_UNITS), BH per estimator, call at
  q < FDR_CALL = 0.05.

METHODS (every tool gets the same cache from bench_ccc_export.py: raw counts of the seeded
ligand and receptor units, cell types, micrometre coordinates, slides, patients, niche groups,
size factor lib, the seeded pairs with their program, contact range = 99th percentile of
k-nearest-neighbour edge lengths)
  cpdb_native      CellPhoneDB statistical method (squidpy.gr.ligrec)
  liana_native     LIANA+ rank_aggregate consensus (directional, non-spatial)
  liana_biv_native_recv  LIANA+ bivariate local cosine score (spatial, not directional):
                   receiver-type score per (receiver type, program); its truth is the planted
                   cell's (receiver type, program), with the planted sender and receiver types
                   affected (bench_ccc_analyse.recv_truth)
  commot_native    COMMOT cluster-level communication (spatial optimal transport, dis_thr =
                   contact range)
  cellchat_native  CellChat v2 spatial, contact-dependent, contact.range = contact range
  harmonics_adjacency  Harmonics (Liu et al., bioRxiv 2026.10.12.758505) cell type adjacency
                   enrichment per niche (cell types and coordinates only; no genes, no
                   program, unordered pairs), authors' test and calls; truth at the unordered
                   type-pair level (bench_ccc_analyse.adjacency_truth). An adjacency method,
                   reported for completeness: by design it has no power in the contact
                   scenarios (the planted signal changes expression, not positions)
  commot_plugin    COMMOT per-edge transport through the C decoy contrast of SeedTopic
  model_free_plugin  pipeline reference; must reproduce v3 model_free exactly
  Native: Delta = log(V_niche + eps) - log(V_ref + eps) of the tool's own type-pair score.
  Plug-in: only COMMOT defines a cell-pair score. Settings in bench_ccc_tools.py and
  bench_ccc_cellchat.R (authors' defaults or tutorial values; nothing tuned on these data).
  SeedTopic and model_free of niche_contact_v3 (same seeds, same simulated data) are shown
  alongside, read from results_niche_contact_v3.

STAGE 1: SIMULATION (NicheSim, v3 seeds 10-14, seven scenarios, seed-major)
  Truth = contact estimand of v3: the planted contact cell is true, cells sharing its sender or
  receiver type are affected (not counted), every other call is false. Criteria per estimator
  (v3, unchanged): V1 no-truth scenarios (null, expr, comp, depth) at most 1 of 5 seeds with
  any call; contact scenarios mean family FDP <= FDP_BAR = 0.10. V2 contact_16 true cell
  called in >= 3 of 5 seeds. Descriptive: calls on expression-true cells (truth_X) per run.
  Early stop for futility after every finished run: stop when every benchmarked estimator
  (not model_free_plugin, not the v3 ones) has a criterion that can no longer pass.
STAGE 2: xenium_pf CNiche and TNiche, calls reported for every estimator, interpreted only for
  estimators passing stage 1.

REVISION LOG
  2026-12-03 STAGE 1 STOPPED FOR FUTILITY at 7 of 35 runs (null, expr, comp seeds 10-11;
  depth seed 10), before any contact scenario finished. Every benchmarked estimator had a
  criterion that could no longer pass (at most 1 of 5 seeds with any call in a no-truth
  scenario, so two seeds with calls close it):
    cpdb_native, commot_native, cellchat_native: >1000 false calls in null, expr and comp,
      both seeds (all calls false).
    liana_native: calls in expr in both seeds (6 and 12, all false); also 1954 in depth s10.
    liana_biv_native_recv: comp both seeds (10 and 9 false); depth s10 128 of 128 tests.
    harmonics_adjacency: comp both seeds (2 and 2 false).
    commot_plugin: comp both seeds (9 and 8 false).
  model_free_plugin reproduced v3 model_free in all 7 runs (pipeline check). v3 seedtopic
  and model_free made 0 calls in the same 7 datasets. Finished runs kept in
  _backups/bench_ccc_stage1_partial_7runs; no stage 2 for the benchmarked estimators.

Outputs: results_bench_ccc/summary/STAGE<k>.md (+ stage1_runs.csv, stage1_verdicts.json)

Usage:
  python experiments/cellpair/bench_ccc.py --futility
  python experiments/cellpair/bench_ccc.py --stage 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import niche_contact_v3 as v3  # noqa: E402
import summarize_niche_contact_study as snc  # noqa: E402
import summarize_niche_contact_v3 as snv3  # noqa: E402
from summarize_condition_study import md  # noqa: E402

RES = HERE / "results_bench_ccc"
SEEDS = v3.SEEDS
SCENARIOS = snc.SCENARIOS
ESTIMATORS = ("cpdb_native", "liana_native", "liana_biv_native_recv", "commot_native",
              "cellchat_native", "harmonics_adjacency", "commot_plugin", "model_free_plugin")
FUTILITY_ESTIMATORS = ESTIMATORS[:-1]
TOOL_RUNS = {"cpdb": ("native",), "liana": ("native",), "liana_biv": ("native_recv",),
             "commot": ("native", "plugin"), "harmonics": ("adjacency",),
             "cellchat": ("native",), "model_free": ("plugin",)}
N_RUNS = len(SEEDS) * len(SCENARIOS)


def runs(res: Path = RES) -> pd.DataFrame:
    rows = []
    for f in sorted(res.glob("sim_*/*/summary.json")):
        s = json.loads(f.read_text())
        rows.append({"estimator": f"{s['tool']}_{s['mode']}", "scenario": s["info"]["scenario"],
                     "seed": s["info"]["seed"], **s["evaluation"],
                     "runtime_s": s["tool_info"].get("runtime_s")})
    return pd.DataFrame(rows)


def futility(res: Path = RES) -> bool:
    d = runs(res)
    if d.empty:
        print("no finished runs")
        return False
    closed = {}
    for est in FUTILITY_ESTIMATORS:
        e = d[d.estimator == est]
        v = snc.verdict(e, len(SEEDS))
        closed[est] = not v["possible"]
        fails = [sc for sc, x in v["V1"].items() if not x["possible"]]
        if not v["V2"]["possible"]:
            fails.append("V2")
        print(f"{est}: finished runs {len(e)}; closed criteria: {', '.join(fails) or 'none'}")
    futile = all(closed.values())
    print("FUTILE" if futile else "continue")
    return futile


def model_free_check(d: pd.DataFrame) -> pd.DataFrame:
    """Per run: model_free_plugin versus v3 model_free (calls, false calls, true-cell t)."""
    v = snv3.runs()
    v = v[v.estimator == "model_free"]
    m = d[d.estimator == "model_free_plugin"].merge(v, on=["scenario", "seed"],
                                                    suffixes=("", "_v3"))
    m["identical"] = ((m.n_calls == m.n_calls_v3) & (m.n_false == m.n_false_v3)
                      & ((m.t_true - m.t_true_v3).abs().fillna(0) < 1e-4))
    return m[["scenario", "seed", "n_calls", "n_calls_v3", "n_false", "n_false_v3", "t_true",
              "t_true_v3", "identical"]]


def stage1(out: Path, res: Path = RES):
    d = runs(res).sort_values(["estimator", "scenario", "seed"])
    v3runs = snv3.runs().assign(estimator=lambda x: "v3_" + x.estimator)
    allr = pd.concat([d, v3runs[v3runs.seed.isin(SEEDS)]], ignore_index=True)
    allr.to_csv(out / "stage1_runs.csv", index=False)
    verdicts = {}
    lines = [f"# Benchmark of published CCC methods, stage 1 (seeds {', '.join(map(str, SEEDS))})",
             "", f"Calls at BH q < {v3.FDR_CALL}; V1 bar: mean family FDP <= {v3.FDP_BAR}.", ""]
    for est in ESTIMATORS + ("v3_seedtopic", "v3_model_free"):
        e = allr[allr.estimator == est]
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
                  md(snv3.aggregate(e).reset_index()), ""]
    if (d.estimator == "model_free_plugin").any():
        lines += ["## Pipeline check: model_free_plugin versus v3 model_free", "",
                  md(model_free_check(d)), ""]
    lines += ["## Per run", "", md(allr)]
    (out / "stage1_verdicts.json").write_text(json.dumps(verdicts, indent=1))
    (out / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", type=int, choices=(1,))
    g.add_argument("--futility", action="store_true")
    ap.add_argument("--res", type=Path, default=RES)
    args = ap.parse_args()
    if args.futility:
        sys.exit(3 if futility(args.res) else 0)
    out = args.res / "summary"
    out.mkdir(parents=True, exist_ok=True)
    stage1(out, args.res)


if __name__ == "__main__":
    main()
