"""Summarize the SeedTopic-CCC direction sweeps: full tables and the four pass criteria.

Pass criteria (fixed in the plan, per direction and depth; realistic sim reported apart):
  C1  clean: planted (member share - uniform) minus decoy (member share - uniform) > 0 at
      every program rate, and the planted value increases with rate (r4 < r16 < r64)
  C2  clean, rate 16: real minus null_local edge AUROC within the type pair > 0.05
  C3  null_confounded: every program's |mean real - null_local usage| <= its sd over seeds
  C4  clean, rate 16: real-minus-null pair AUPRC (top-k) exceeds the base rate by > 2 sd and
      exceeds the canonical direction's value at the same depth
A direction passes only if all EXPECTED_RUNS runs finished (a diverged fit is a failure).
C4 is undetermined (PASS None) when the canonical direction is missing from --res.

Supplementary reliability checks (reported; PASS_strict additionally requires them):
  C2 seeds    number of sim seeds whose own real - null_local AUROC gap exceeds 0.05
              (strict: all seeds)
  C3 equiv    equivalence: for every program |mean delta usage| + t(0.975, n-1) * sd / sqrt(n)
              < C3_MARGIN (the plan's C3 rule passes a truly null program with probability
              ~0.78 per program at n = 3 and favours noisy directions)
  detectable  clean, rate 16: mean planted real - null_local usage > C3_MARGIN (C3 is only
              meaningful if the method responds to planted signal at that scale)
  C1 lr / C1 targets   C1 on the ligand/receptor and target parts of the vocab separately
              (when member_share_lr / member_share_targets are present; reported only)

Signal-carrying-document checks (reported only; need active_doc_usage.json from
active_doc_usage.py, else "-"). The all-document usage above is diluted by the ~0.5% of
documents that carry a planted interaction, so "detectable" cannot exceed C3_MARGIN:
  detectable (active docs)  clean, rate 16: mean planted real - null_local usage on the
              program's active documents > C3_MARGIN
  C3 equiv (gated docs)     null_confounded: C3 equiv on documents where a seeded cognate
              pair of the program is detected
  PASS_strict_active        PASS and C2 all seeds and both checks above

Gated pair-score checks (reported only; need gated_pair_score.json from gated_pair_score.py,
for the direction AND the canonical reference, else "-"): the C4 rule with the pair score
computed from usage on the documents where the pair is detected (C4 gated, declared before
the full evaluation) or where any seeded pair of the program is detected (C4 prog-gated,
diagnostic), compared against the canonical direction scored the same way.

Usage:
  python experiments/cellpair/summarize_directions.py [--res <results dir>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parent
RES = HERE / "results_sim_directions"
EXPECTED_RUNS = 39  # 3 rates x 4 scenarios + null_confounded, x 3 sim seeds
C3_MARGIN = 0.01  # absolute usage difference (fixed before the response sweeps ran)


def ms(x) -> str:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return "nan" if len(x) == 0 else f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}"


def mean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def sd(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _prog(r, es, planted, key):
    xs = [p[key] for p in r[f"programs_{es}"] if p["planted"] == planted]
    return float(np.mean(xs)) if xs else float("nan")


def excess(r, es, planted, part: str = ""):
    k = f"member_share_{part}" if part else "member_share"
    xs = [p[k] - p[f"{k}_uniform"] for p in r[f"programs_{es}"]
          if p["planted"] == planted and k in p]
    return float(np.mean(xs)) if xs else float("nan")


def _adu_mean(r, key, programs) -> float:
    xs = [r["_adu"][key][d] for d in programs]
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def c4(rs16: list, canon: list, direction: str, key) -> tuple[bool | None, str]:
    """C4 rule on per-run delta AUPRC key(r); canonical reference scored the same way."""
    a = [key(r) for r in rs16]
    base = mean([r["pair_base_rate"] for r in rs16])
    c_auprc = mean([key(r) for r in canon]) if canon else np.nan
    ok = None
    if direction == "canonical" or canon:
        ok = bool(mean(a) - base > 2 * sd(a) and (direction == "canonical" or mean(a) > c_auprc))
    det = (f"delta AUPRC = {mean(a):.3f} ± {sd(a):.3f}, base {base:.3f}, canonical {c_auprc:.3f}"
           + ("" if direction == "canonical" or canon else " (canonical missing: undetermined)"))
    return ok, det


def c1(clean: dict, part: str = "") -> tuple[bool, str]:
    gap = {rate: mean([excess(r, "real", True, part) - excess(r, "real", False, part)
                       for r in rs]) for rate, rs in clean.items()}
    pl = [mean([excess(r, "real", True, part) for r in clean[rate]]) for rate in (4.0, 16.0, 64.0)]
    ok = bool(all(v > 0 for v in gap.values()) and pl[0] < pl[1] < pl[2])
    return ok, (f"gap r4/r16/r64 = {gap[4.0]:.3f}/{gap[16.0]:.3f}/{gap[64.0]:.3f}; "
                f"planted excess = {pl[0]:.3f}/{pl[1]:.3f}/{pl[2]:.3f}")


def row(rs: list[dict]) -> dict:
    out = {}
    for es in ["real", "null_local"]:
        out[f"{es}: docs kept"] = ms([r["doc_stats"][es]["n_kept"] for r in rs])
        out[f"{es}: zero docs dropped"] = ms([r["doc_stats"][es]["n_zero_dropped"] for r in rs])
        out[f"{es}: active frac of docs"] = ms([r["doc_stats"][es]["active_frac"] for r in rs])
        out[f"{es}: background usage"] = ms([r["doc_stats"][es]["background_usage"] for r in rs])
        if "contrast_pathway_usage" in rs[0]["doc_stats"][es]:
            out[f"{es}: contrast docs pathway usage"] = ms(
                [r["doc_stats"][es]["contrast_pathway_usage"] for r in rs])
        out[f"{es}: AUROC in type pair (planted)"] = ms(
            [_prog(r, es, True, "edge_auroc_within_type_pair") for r in rs])
        out[f"{es}: AUROC all docs (planted)"] = ms(
            [_prog(r, es, True, "edge_auroc_all_edges") for r in rs])
        out[f"{es}: member share - uniform (planted)"] = ms([excess(r, es, True) for r in rs])
        out[f"{es}: member share - uniform (decoy)"] = ms([excess(r, es, False) for r in rs])
    planted = [{p["program"] for p in r["programs_real"] if p["planted"]} for r in rs]
    out["usage real - null_local (planted)"] = ms(
        [np.mean([r["delta_usage_real_minus_null_local"][d] for d in pl]) if pl else np.nan
         for r, pl in zip(rs, planted)])
    out["usage real - null_local (unplanted)"] = ms(
        [np.mean([v for d, v in enumerate(r["delta_usage_real_minus_null_local"])
                  if d not in pl]) for r, pl in zip(rs, planted)])
    if all("_adu" in r for r in rs):
        out["usage real - null_local, active docs (planted)"] = ms(
            [_adu_mean(r, "delta_usage_active", pl) for r, pl in zip(rs, planted)])
        out["usage real - null_local, gated docs (planted)"] = ms(
            [_adu_mean(r, "delta_usage_gated", pl) for r, pl in zip(rs, planted)])
        out["usage real - null_local, gated docs (unplanted)"] = ms(
            [_adu_mean(r, "delta_usage_gated", [d for d in range(len(
                r["delta_usage_real_minus_null_local"])) if d not in pl])
             for r, pl in zip(rs, planted)])
    for key in ["pairs_real_score_topk", "pairs_delta_topk", "pairs_delta_gt0"]:
        for m in ["precision", "recall", "f1", "auprc"]:
            out[f"{key} {m}"] = ms([r[key][m] for r in rs])
    out["pair base rate"] = ms([r["pair_base_rate"] for r in rs])
    for name in ["differential_crossfit_uncalibrated"]:
        for m in ["n_tests", "n_calls", "planted_recall", "n_false_calls", "fdp"]:
            out[f"{name} {m}"] = ms([r[name].get(m, np.nan) for r in rs])
    if rs[0].get("differential_within_fit"):
        for es in ["real", "null_local"]:
            for m in ["n_tests", "n_calls", "planted_recall", "n_false_calls", "fdp",
                      "false_calls_on_decoy_programs"]:
                out[f"within-fit differential [{es}] {m}"] = ms(
                    [r["differential_within_fit"][es].get(m, np.nan) for r in rs])
    out["signal: lig frac active / inactive"] = ms(
        [np.mean([s["lig_frac_active"] / max(s["lig_frac_inactive"], 1e-12)
                  for s in r["signal_strength"]]) if r["signal_strength"] else np.nan
         for r in rs])
    out["n seeds"] = str(len(rs))
    return out


def criteria(groups: dict, direction: str, lib: float, realistic: bool,
             canon_groups: dict | None = None) -> dict:
    g = lambda rate, sc: groups.get((direction, lib, realistic, rate, sc), [])  # noqa: E731
    res = {}
    clean = {rate: g(rate, "clean") for rate in (4.0, 16.0, 64.0)}
    if all(clean.values()):
        res["C1"], res["C1 detail"] = c1(clean)
        for part in ("lr", "targets"):
            if all(f"member_share_{part}" in p for rs in clean.values() for r in rs
                   for p in r["programs_real"]):
                ok, det = c1(clean, part)
                res[f"supp C1 {part}"] = ok
                res[f"supp C1 {part} detail"] = det
    rs16 = clean.get(16.0, [])
    if rs16:
        per_seed = [_prog(r, "real", True, "edge_auroc_within_type_pair")
                    - _prog(r, "null_local", True, "edge_auroc_within_type_pair") for r in rs16]
        d = mean(per_seed)
        res["C2"] = bool(d > 0.05)
        res["C2 detail"] = f"AUROC real - null_local = {d:.3f}"
        n_ok = int(sum(1 for x in per_seed if np.isfinite(x) and x > 0.05))
        res["supp C2 seeds"] = f"{n_ok}/{len(per_seed)}"
        res["supp C2 all seeds"] = bool(n_ok == len(per_seed))
        du = []
        for r in rs16:
            pl = [p["program"] for p in r["programs_real"] if p["planted"]]
            du.append(np.mean([r["delta_usage_real_minus_null_local"][k] for k in pl]))
        res["supp detectable"] = bool(mean(du) > C3_MARGIN)
        res["supp detectable detail"] = (f"planted delta usage clean r16 = {mean(du):.4f} "
                                         f"(must exceed {C3_MARGIN})")
        if all("_adu" in r for r in rs16):
            da = [_adu_mean(r, "delta_usage_active",
                            [p["program"] for p in r["programs_real"] if p["planted"]])
                  for r in rs16]
            res["supp detectable active"] = bool(mean(da) > C3_MARGIN)
            res["supp detectable active detail"] = (
                f"planted delta usage on active docs clean r16 = {mean(da):.4f} ± {sd(da):.4f} "
                f"(must exceed {C3_MARGIN})")
        a = [r["pairs_delta_topk"]["auprc"] for r in rs16]
        base = mean([r["pair_base_rate"] for r in rs16])
        canon = (canon_groups if canon_groups is not None else groups).get(
            ("canonical", lib, realistic, 16.0, "clean"), [])
        c_auprc = mean([r["pairs_delta_topk"]["auprc"] for r in canon]) if canon else np.nan
        if direction == "canonical" or canon:
            ok = mean(a) - base > 2 * sd(a) and (direction == "canonical" or mean(a) > c_auprc)
            res["C4"] = bool(ok)
        res["C4 detail"] = (f"delta AUPRC = {mean(a):.3f} ± {sd(a):.3f}, base {base:.3f}, "
                            f"canonical {c_auprc:.3f}"
                            + ("" if direction == "canonical" or canon else
                               " (canonical missing: C4 undetermined)"))
        if all("_gps" in r for r in rs16 + canon):
            for lab, k in (("C4 gated", "pairs_delta_gated_topk"),
                           ("C4 proggated", "pairs_delta_proggated_topk")):
                ok, det = c4(rs16, canon, direction, lambda r, k=k: r["_gps"][k]["auprc"])
                if ok is not None:
                    res[f"supp {lab}"] = ok
                res[f"supp {lab} detail"] = f"{lab}: {det}"
    nulls = [rs for (dd, lb, rl, _, sc), rs in groups.items()
             if dd == direction and lb == lib and rl == realistic and sc == "null_confounded"]
    if nulls:
        rs = nulls[0]
        D = np.array([r["delta_usage_real_minus_null_local"] for r in rs])
        m, s = np.abs(D.mean(0)), D.std(0, ddof=1) if len(D) > 1 else np.zeros(D.shape[1])
        res["C3"] = bool((m <= s).all())
        res["C3 detail"] = (f"max |mean delta usage| = {m.max():.4f}; "
                            f"programs beyond sd: {int((m > s).sum())}")
        n = len(D)
        if n > 1:
            upper = m + t_dist.ppf(0.975, n - 1) * s / np.sqrt(n)
            res["supp C3 equiv"] = bool((upper < C3_MARGIN).all())
            res["supp C3 equiv detail"] = (f"max 95% upper |delta usage| = {upper.max():.4f} "
                                           f"(margin {C3_MARGIN})")
        if n > 1 and all("_adu" in r for r in rs):
            G = np.array([[np.nan if x is None else x for x in r["_adu"]["delta_usage_gated"]]
                          for r in rs], float)
            mg, sg = np.abs(G.mean(0)), G.std(0, ddof=1)
            ug = mg + t_dist.ppf(0.975, n - 1) * sg / np.sqrt(n)
            res["supp C3 equiv gated"] = bool(np.isfinite(ug).all() and (ug < C3_MARGIN).all())
            res["supp C3 equiv gated detail"] = (
                f"gated docs: max 95% upper |delta usage| = {np.nanmax(ug):.4f} "
                f"(margin {C3_MARGIN})")
    keys = ["C1", "C2", "C3", "C4"]
    n_runs = sum(len(rs) for (dd, lb, rl, _, _), rs in groups.items()
                 if dd == direction and lb == lib and rl == realistic)
    res["runs"] = f"{n_runs}/{EXPECTED_RUNS}"
    res["PASS"] = bool(n_runs == EXPECTED_RUNS and all(res.get(k, False) for k in keys)) \
        if all(k in res for k in keys) else None
    strict = ["supp C2 all seeds", "supp C3 equiv", "supp detectable"]
    res["PASS_strict"] = (bool(res["PASS"] and all(res.get(k, False) for k in strict))
                          if res["PASS"] is not None and all(k in res for k in strict) else None)
    strict_a = ["supp C2 all seeds", "supp C3 equiv gated", "supp detectable active"]
    res["PASS_strict_active"] = (bool(res["PASS"] and all(res.get(k, False) for k in strict_a))
                                 if res["PASS"] is not None and all(k in res for k in strict_a)
                                 else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=RES)
    ap.add_argument("--canon_res", type=Path, default=None,
                    help="take the canonical direction for C4 from this results dir")
    a = ap.parse_args()
    res_dir = a.res
    canon_groups = None
    if a.canon_res is not None:
        canon_groups = {}
        for f in sorted(a.canon_res.glob("canonical_lib*_r*/*/seed*/result.json")):
            r = json.loads(f.read_text())
            if r["direction"] != "canonical":
                continue
            gps = f.parent / "gated_pair_score.json"
            if gps.exists():
                r["_gps"] = json.loads(gps.read_text())
            canon_groups.setdefault(("canonical", r["lib_mean"], r["realistic"], r["prog_rate"],
                                     r["scenario"]), []).append(r)
    groups: dict[tuple, list] = {}
    for f in sorted(res_dir.glob("*/*/seed*/result.json")):
        r = json.loads(f.read_text())
        adu = f.parent / "active_doc_usage.json"
        if adu.exists():
            r["_adu"] = json.loads(adu.read_text())
        gps = f.parent / "gated_pair_score.json"
        if gps.exists():
            r["_gps"] = json.loads(gps.read_text())
        name = r["direction"] + (f"_B{r['n_background']}" if r["n_background"] else "")
        key = (name, r["lib_mean"], r["realistic"], r["prog_rate"], r["scenario"])
        groups.setdefault(key, []).append(r)
    if not groups:
        raise SystemExit(f"no results under {res_dir}")
    cells = sorted({k[:3] for k in groups}, key=lambda k: (k[2], k[1], k[0]))
    lines = ["# SeedTopic-CCC direction sweeps (mean ± sd over sim seeds)", "",
             "## Pass criteria", "",
             "| direction | lib | realistic sim | runs | C1 | C2 | C3 | C4 | PASS "
             "| C2 seeds > 0.05 | C3 equiv | detectable | PASS_strict "
             "| detectable (active docs) | C3 equiv (gated docs) | PASS_strict_active "
             "| C1 lr | C1 targets | C4 gated | C4 prog-gated (diagnostic) | details |",
             "|---" * 21 + "|"]
    crit = {}
    for d, lib, real in cells:
        c = criteria(groups, d, lib, real, canon_groups)
        crit[f"{d}|lib{lib:g}|{'realistic' if real else 'default'}"] = c
        det = "; ".join(c[k] for k in ["C1 detail", "C2 detail", "C3 detail", "C4 detail",
                                       "supp C3 equiv detail", "supp detectable detail",
                                       "supp detectable active detail",
                                       "supp C3 equiv gated detail",
                                       "supp C1 lr detail", "supp C1 targets detail",
                                       "supp C4 gated detail", "supp C4 proggated detail"]
                       if k in c)
        lines.append(f"| {d} | {lib:g} | {real} | " + " | ".join(
            str(c.get(k, "-")) for k in ["runs", "C1", "C2", "C3", "C4", "PASS",
                                         "supp C2 seeds", "supp C3 equiv", "supp detectable",
                                         "PASS_strict", "supp detectable active",
                                         "supp C3 equiv gated", "PASS_strict_active",
                                         "supp C1 lr", "supp C1 targets", "supp C4 gated",
                                         "supp C4 proggated"]) + f" | {det} |")
    lines.append("")
    all_rows = {}
    for d, lib, real in cells:
        rows = {f"r{rate:g} / {sc}": row(rs)
                for (dd, lb, rl, rate, sc), rs in sorted(groups.items())
                if (dd, lb, rl) == (d, lib, real)}
        all_rows[f"{d}|lib{lib:g}|{real}"] = rows
        cols = list(rows)
        metrics = list(dict.fromkeys(m for r in rows.values() for m in r))
        lines += [f"## {d}, lib_mean = {lib:g}, realistic sim = {real}", "",
                  "| metric | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for m in metrics:
            lines.append(f"| {m} | " + " | ".join(rows[c].get(m, "-") for c in cols) + " |")
        lines.append("")
    out_dir = res_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "DIRECTIONS_RESULTS.md").write_text("\n".join(lines) + "\n")
    (out_dir / "criteria.json").write_text(json.dumps(crit, indent=1))
    (out_dir / "rows.json").write_text(json.dumps(all_rows, indent=1))
    print("\n".join(lines[:len(cells) + 6]))


if __name__ == "__main__":
    main()
