"""Summarize pair_scorers.json over all finished SeedTopic-CCC sweeps (seeds as run).

Per cell (direction, depth, realistic sim; complete cells only, EXPECTED_RUNS runs) and scorer:
  r16 clean     delta AUPRC mean ± sd over sim seeds, and the C4 rule with that scorer
                (> base rate + 2 sd and > the canonical direction of the same simulator scored
                the same way; the model-free baseline gets the 2-sd part only)
  all planted   mean delta AUPRC over the 12 planted conditions (rates 4/16/64 x 4 scenarios)
                and seeds: the selection statistic (less noisy than the single C4 condition)
  > baseline    share of planted runs whose delta AUPRC exceeds the model-free co-expression
                baseline's on the same run
Universal scorer: SeedTopic scorers (not the baseline) ranked by "all planted" within every
cell, ranks averaged over all cells. Selection uses the seeds already run; a chosen scorer
must be confirmed on fresh sim seeds before any claim.

Simulator groups and their canonical reference:
  results_sim_directions, results_sim_variants/<v>, results_sim_response/<ef>: own canonical
  results_sim_ext: response extensions -> results_sim_response/ef1.0, others -> directions

Usage:
  python experiments/cellpair/summarize_pair_scorers.py [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPECTED_RUNS = 39
SCORERS = ("original", "pair_gated", "prog_gated", "attributed", "coexpr_baseline")
MODEL_FREE = "coexpr_baseline"
PLANTED_SCEN = ("clean", "spill20", "field_indep", "field_shared")


def load(root: Path) -> dict:
    cells: dict = {}
    for f in sorted(root.glob("*/*/seed*/result.json")):
        ps = f.parent / "pair_scorers.json"
        r = json.loads(f.read_text())
        name = r["direction"] + (f"_B{r['n_background']}" if r["n_background"] else "")
        key = (name, float(r["lib_mean"]), bool(r["realistic"]))
        cells.setdefault(key, {"runs": [], "missing": 0})
        if not ps.exists():
            cells[key]["missing"] += 1
            continue
        p = json.loads(ps.read_text())
        if "skipped" in p:
            cells[key]["skipped"] = p["skipped"]
            continue
        cells[key]["runs"].append({"rate": float(r["prog_rate"]), "scenario": r["scenario"],
                                   "base": p["pair_base_rate"],
                                   **{s: p["scores"][s]["delta_topk"]["auprc"] for s in SCORERS}})
    return cells


def stats(runs: list, canon_runs: list | None, is_canonical: bool) -> dict:
    r16 = [x for x in runs if x["rate"] == 16.0 and x["scenario"] == "clean"]
    pl = [x for x in runs if x["scenario"] in PLANTED_SCEN]
    out = {}
    for s in SCORERS:
        a = np.array([x[s] for x in r16], float)
        base = float(np.mean([x["base"] for x in r16])) if r16 else np.nan
        m, sd = float(np.nanmean(a)) if len(a) else np.nan, float(np.nanstd(a, ddof=1)) if len(a) > 1 else 0.0
        c16 = [x[s] for x in (canon_runs or []) if x["rate"] == 16.0 and x["scenario"] == "clean"]
        cm = float(np.mean(c16)) if c16 else np.nan
        two_sd = bool(m - base > 2 * sd)
        if s == MODEL_FREE:
            c4 = two_sd
        elif is_canonical:
            c4 = two_sd
        else:
            c4 = (two_sd and m > cm) if c16 else None
        allp = float(np.nanmean([x[s] for x in pl])) if pl else np.nan
        beat = (float(np.mean([x[s] > x[MODEL_FREE] for x in pl])) if pl and s != MODEL_FREE
                else None)
        out[s] = {"r16_mean": m, "r16_sd": sd, "base": base, "canonical_r16": cm, "C4": c4,
                  "all_planted_mean": allp, "beats_baseline_share": beat}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HERE,
                    help="dir holding results_sim_{directions,variants,response,ext} "
                         "(results_sim_holdout for the fresh-seed confirmation)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    root = a.root
    out_dir = a.out or root / "pair_scorer_summary"
    groups = [("directions", root / "results_sim_directions", None)]
    groups += [(f"variants/{d.name}", d, None) for d in sorted((root / "results_sim_variants").glob("*/"))]
    groups += [(f"response/{d.name}", d, None) for d in sorted((root / "results_sim_response").glob("ef*/"))]
    canon = {g: load(p) for g, p, _ in groups}
    ext = load(root / "results_sim_ext")

    def canon_of(group_cells, lib, real):
        c = group_cells.get(("canonical", lib, real))
        return c["runs"] if c else None

    rows = []
    for g, _, _ in groups:
        for (name, lib, real), c in sorted(canon[g].items()):
            rows.append((g, name, lib, real, c, canon_of(canon[g], lib, real)))
    for (name, lib, real), c in sorted(ext.items()):
        ref = canon.get("response/ef1.0", {}) if "response" in name else canon["directions"]
        rows.append(("extensions", name, lib, real, c, canon_of(ref, lib, real)))

    lines = ["# Pair-score exploration (post-hoc on finished runs; seeds as run)", "",
             f"Scorers: {', '.join(SCORERS)} ({MODEL_FREE} is model-free: reference only).", ""]
    table = ["| group | direction | depth | realistic | runs | scorer | r16 clean ΔAUPRC | base | "
             "canonical r16 (same scorer) | C4 rule | all-planted mean ΔAUPRC | > baseline share |",
             "|---" * 12 + "|"]
    ranks, js = {s: [] for s in SCORERS if s != MODEL_FREE}, []
    incomplete = []
    for g, name, lib, real, c, cref in rows:
        n = len(c["runs"])
        if c.get("skipped"):
            incomplete.append(f"{g} {name} lib{lib:g} realistic={real}: skipped ({c['skipped']})")
            continue
        if n != EXPECTED_RUNS:
            incomplete.append(f"{g} {name} lib{lib:g} realistic={real}: {n}/{EXPECTED_RUNS} scored, "
                              f"{c['missing']} without pair_scorers.json")
            continue
        st = stats(c["runs"], cref, name == "canonical")
        js.append({"group": g, "direction": name, "lib": lib, "realistic": real, "stats": st})
        model = [s for s in SCORERS if s != MODEL_FREE]
        order = sorted(model, key=lambda s: -st[s]["all_planted_mean"])
        for s in model:
            ranks[s].append(order.index(s) + 1)
        for s in SCORERS:
            x = st[s]
            c4 = "–" if x["C4"] is None else ("✓" if x["C4"] else "✗")
            beat = "–" if x["beats_baseline_share"] is None else f"{x['beats_baseline_share']:.2f}"
            table.append(f"| {g} | {name} | {lib:g} | {real} | {n} | {s} | {x['r16_mean']:.3f} ± "
                         f"{x['r16_sd']:.3f} | {x['base']:.3f} | {x['canonical_r16']:.3f} | {c4} | "
                         f"{x['all_planted_mean']:.3f} | {beat} |")
    lines += ["## Average rank of SeedTopic scorers (by all-planted mean ΔAUPRC, over cells)", "",
              "| scorer | average rank | cells |", "|---|---|---|"]
    for s, rk in sorted(ranks.items(), key=lambda kv: np.mean(kv[1]) if kv[1] else 99):
        lines.append(f"| {s} | {np.mean(rk):.3f} | {len(rk)} |" if rk else f"| {s} | – | 0 |")
    lines += ["", "## Per cell", ""] + table
    if incomplete:
        lines += ["", "## Not summarized", ""] + [f"- {x}" for x in incomplete]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "PAIR_SCORERS.md").write_text("\n".join(lines) + "\n")
    (out_dir / "pair_scorers_summary.json").write_text(json.dumps(
        {"cells": js, "average_rank": {s: (float(np.mean(r)) if r else None) for s, r in ranks.items()},
         "incomplete": incomplete}, indent=1))
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
