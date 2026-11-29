"""Soundness audit: simulated CCC data (simulate_ccc_directions.Sim) vs real edge data.

The same statistics, computed by the same code, for simulated datasets (lib_mean, prog_rate,
scenario, realism, sim seed as in the sweeps) and the real datasets in results_ccc/edges:

  structure   cells, ligand / receptor units, pairs, seeded pairs, programs, edges per cell
  depth       ligand / receptor counts per cell (mean, median, CV, share of cells with 0);
              mean count per seeded unit per cell (the depth a seed feature sees)
  units       per unit: detection rate (cells >= 1), var/mean (Poisson = 1), cell-type
              eta^2 of log1p counts; medians and 10/90% quantiles over seeded units
  gate        share of edges with any seeded pair detected (L >= 1 in sender, R >= 1 in
              receiver) and median per-pair co-detection rate
  coupling    per seeded pair: co-detection rate and mean min(L, R) on real edges divided by
              the same on null_local edges (receiver permuted within type and block) and
              on null edges; quantiles over pairs. Simulation: split into planted member
              pairs (the signal) and other seeded pairs; real: all seeded pairs and the
              positive controls (evaluate_ccc.POSITIVE_CONTROLS).
  confounding null_local / null co-detection ratio (type + regional co-location without
              contact; the simulation's field / typepair confounders)

Outputs: results_audit/audit_<group>.csv, audit_pairs.csv.gz, AUDIT.md

Usage:
  python experiments/cellpair/audit_simulation.py [--real xenium_pf ...] [--skip_real]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seedtopic_ccc as st  # noqa: E402
from build_edges import git_commit  # noqa: E402
from evaluate_ccc import POSITIVE_CONTROLS  # noqa: E402

logger = logging.getLogger("audit_simulation")
HERE = Path(__file__).resolve().parent
RES = HERE / "results_ccc"
OUT = HERE / "results_audit"
REAL = ["xenium_pf", "cosmx_nsclc", "vhd_crc", "hcc_pd1"]
SIM_LIBS = (3.0, 10.0)
SIM_RATES = (4.0, 16.0, 64.0)
SIM_SEEDS = (0, 1, 2)
QS = (0.1, 0.5, 0.9)


def unit_stats(M: np.ndarray, ct: np.ndarray, units: np.ndarray) -> dict:
    """Detection, var/mean and cell-type eta^2 per unit (columns `units` of M)."""
    X = M[:, units].astype(np.float64)
    det = (X >= 1).mean(0)
    mu, var = X.mean(0), X.var(0)
    vm = np.where(mu > 0, var / np.maximum(mu, 1e-12), np.nan)
    lx = np.log1p(X)
    _, inv, cnt = np.unique(ct, return_inverse=True, return_counts=True)
    gm = np.zeros((len(cnt), X.shape[1]))
    np.add.at(gm, inv, lx)
    gm /= cnt[:, None]
    tot = ((lx - lx.mean(0)) ** 2).sum(0)
    between = (cnt[:, None] * (gm - lx.mean(0)) ** 2).sum(0)
    eta2 = np.where(tot > 0, between / np.maximum(tot, 1e-12), np.nan)
    return {"det": det, "mean": mu, "var_mean": vm, "eta2": eta2}


def q(x, prefix: str) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {f"{prefix}_q{int(p * 100)}": float("nan") for p in QS}
    return {f"{prefix}_q{int(p * 100)}": float(np.quantile(x, p)) for p in QS}


def pair_coupling(L, R, src, dsts: dict, lig, rec, pairs) -> pd.DataFrame:
    """Per pair: co-detection rate and mean min(L, R) per edge set."""
    rows = []
    for p in pairs:
        lv = L[src, lig[p]]
        row = {"pair_idx": int(p)}
        for es, dst in dsts.items():
            rv = R[dst, rec[p]]
            row[f"codet_{es}"] = float(((lv >= 1) & (rv >= 1)).mean())
            row[f"cmin_{es}"] = float(np.minimum(lv, rv).mean(dtype=np.float64))
        rows.append(row)
    df = pd.DataFrame(rows)
    for kind in ("codet", "cmin"):
        for es in ("null_local", "null"):
            df[f"{kind}_ratio_real_{es}"] = df[f"{kind}_real"] / df[f"{kind}_{es}"]
        df[f"{kind}_ratio_null_local_null"] = df[f"{kind}_null_local"] / df[f"{kind}_null"]
    return df


def dataset_row(d: SimpleNamespace, pc: pd.DataFrame) -> dict:
    seeded = d.seeded_pairs
    lig_u = np.unique(d.lig[seeded])
    rec_u = np.unique(d.rec[seeded])
    libL, libR = d.L.sum(1), d.R.sum(1)
    uL, uR = unit_stats(d.L, d.ct, lig_u), unit_stats(d.R, d.ct, rec_u)
    gate = st.coexpressed_edges(d.L, d.R, d.src, d.dst, d.A_L, d.A_R, seeded)
    row = {"n_cells": int(len(d.ct)), "n_cell_types": int(len(np.unique(d.ct))),
           "n_lig_units": int(d.L.shape[1]), "n_rec_units": int(d.R.shape[1]),
           "n_pairs": int(d.A_L.shape[1]), "n_seeded_pairs": int(len(seeded)),
           "n_programs": int(d.n_programs), "edges_per_cell": len(d.src) / len(d.ct),
           "L_per_cell_mean": float(libL.mean()), "L_per_cell_median": float(np.median(libL)),
           "L_per_cell_cv": float(libL.std() / max(libL.mean(), 1e-12)),
           "L_zero_cells": float((libL == 0).mean()),
           "R_per_cell_mean": float(libR.mean()), "R_per_cell_median": float(np.median(libR)),
           "R_per_cell_cv": float(libR.std() / max(libR.mean(), 1e-12)),
           "R_zero_cells": float((libR == 0).mean()),
           "seeded_L_unit_mean_count": float(uL["mean"].mean()),
           "seeded_R_unit_mean_count": float(uR["mean"].mean()),
           "gate_frac_edges": float(gate.mean()),
           "pair_codet_real_median": float(pc["codet_real"].median())}
    for side, u in (("L", uL), ("R", uR)):
        for k in ("det", "var_mean", "eta2"):
            row.update(q(u[k], f"{side}_{k}"))
    return row


def coupling_rows(name: str, pc: pd.DataFrame, groups: dict) -> list[dict]:
    rows = []
    for g, sel in groups.items():
        sub = pc[sel]
        r = {"dataset": name, "pair_group": g, "n_pairs": int(len(sub))}
        for c in ("codet_ratio_real_null_local", "cmin_ratio_real_null_local",
                  "codet_ratio_real_null", "codet_ratio_null_local_null"):
            r.update(q(sub[c], c))
        r["frac_codet_ratio_gt_1.1"] = float((sub["codet_ratio_real_null_local"] > 1.1).mean())
        r["codet_excess_share_median"] = float(np.median(
            1 - sub["codet_null_local"] / sub["codet_real"].clip(lower=1e-12)))
        rows.append(r)
    return rows


def real_dataset(tag: str) -> tuple[SimpleNamespace, dict, np.ndarray]:
    z = np.load(RES / "edges" / tag / "edges.npz", allow_pickle=False)
    seeds = json.loads((RES / "edges" / tag / "seeds_F1.json").read_text())
    A_L, A_R = z["A_L"], z["A_R"]
    d = SimpleNamespace(L=z["L"], R=z["R"], A_L=A_L, A_R=A_R, lig=A_L.argmax(0),
                        rec=A_R.argmax(0), src=z["src"], dst=z["dst"], ct=z["celltype"],
                        seeded_pairs=np.array(sorted({int(p) for r in seeds.values()
                                                      for p in r["pairs"]})),
                        n_programs=len(seeds))
    names = np.array([str(p) for p in z["pair_names"]])
    return d, {"real": z["dst"], "null_local": z["null_local_dst"], "null": z["null_dst"]}, names


def sim_dataset(lib: float, rate: float, scenario: str, seed: int, realistic: bool):
    import simulate_ccc_directions as sd
    from build_edges_ccc import repair_null, stratified_permutation
    from simulate_ccc import null_local_edges
    args = SimpleNamespace(seed=seed, scenario=scenario, prog_rate=rate, lib_mean=lib,
                           disk_radius=sd.DISK_RADIUS, realistic=realistic)
    sim = sd.Sim(args)
    nl_dst, _, _ = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst, seed)
    one = np.zeros(len(sim.dst), dtype=np.int64)
    nu_dst, _ = repair_null(sim.src, stratified_permutation(sim.dst, one, seed + 500), one,
                            None, seed + 500)
    d = SimpleNamespace(L=sim.L, R=sim.R, A_L=sim.A_L, A_R=sim.A_R, lig=sim.lig, rec=sim.rec,
                        src=sim.src, dst=sim.dst, ct=sim.ct, seeded_pairs=sim.seeded_pairs,
                        n_programs=sim.mask.shape[0])
    planted = (sim.member[sim.truth["planted_programs"]].any(0)
               if sim.truth["planted_programs"] else np.zeros(sim.member.shape[1], bool))
    decoy_member = sim.member[sd.N_PLANTABLE:].any(0)
    return d, {"real": sim.dst, "null_local": nl_dst, "null": nu_dst}, planted, decoy_member


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", nargs="+", default=REAL)
    ap.add_argument("--skip_real", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    ds_rows, cp_rows, pair_tabs = [], [], []

    configs = [(lib, rate, "clean", s, False) for lib in SIM_LIBS for rate in SIM_RATES
               for s in SIM_SEEDS]
    configs += [(lib, 16.0, scen, 0, False) for lib in SIM_LIBS
                for scen in ("field_shared", "spill20", "null_confounded")]
    configs += [(lib, rate, "clean", 0, True) for lib in SIM_LIBS for rate in SIM_RATES]
    for lib, rate, scen, seed, realistic in configs:
        t0 = time.time()
        name = f"sim_lib{lib:g}_rate{rate:g}_{scen}{'_realistic' if realistic else ''}_s{seed}"
        d, dsts, planted, decoy_member = sim_dataset(lib, rate, scen, seed, realistic)
        pc = pair_coupling(d.L, d.R, d.src, dsts, d.lig, d.rec, d.seeded_pairs)
        pl = planted[d.seeded_pairs]
        ds_rows.append({"dataset": name, "kind": "sim", "lib_mean": lib, "prog_rate": rate,
                        "scenario": scen, "realistic": realistic, "seed": seed,
                        **dataset_row(d, pc)})
        groups = {"planted_member": pl, "other_seeded": ~pl,
                  "decoy_member": decoy_member[d.seeded_pairs]}
        cp_rows += [{**r, "kind": "sim", "lib_mean": lib, "prog_rate": rate, "scenario": scen,
                     "realistic": realistic, "seed": seed}
                    for r in coupling_rows(name, pc, groups)]
        pair_tabs.append(pc.assign(dataset=name, planted=pl))
        logger.info("%s done in %.1fs", name, time.time() - t0)

    if not args.skip_real:
        for tag in args.real:
            t0 = time.time()
            d, dsts, names = real_dataset(tag)
            pc = pair_coupling(d.L, d.R, d.src, dsts, d.lig, d.rec, d.seeded_pairs)
            ctrl = np.isin(names[d.seeded_pairs], POSITIVE_CONTROLS)
            ds_rows.append({"dataset": tag, "kind": "real", **dataset_row(d, pc)})
            cp_rows += [{**r, "kind": "real"} for r in coupling_rows(
                tag, pc, {"all_seeded": np.ones(len(pc), bool), "positive_controls": ctrl})]
            pair_tabs.append(pc.assign(dataset=tag, pair=names[d.seeded_pairs],
                                       positive_control=ctrl))
            logger.info("%s done in %.1fs", tag, time.time() - t0)

    dsd, cpd = pd.DataFrame(ds_rows), pd.DataFrame(cp_rows)
    dsd.to_csv(args.out / "audit_datasets.csv", index=False)
    cpd.to_csv(args.out / "audit_coupling.csv", index=False)
    pd.concat(pair_tabs, ignore_index=True).to_csv(args.out / "audit_pairs.csv.gz", index=False)
    (args.out / "audit_provenance.json").write_text(json.dumps({
        "git_commit": git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sim_configs": configs, "real": [] if args.skip_real else args.real,
        "null_sim": "receiver permuted over all cells (seed + 500), repaired",
        "null_real": "edges.npz null_dst"}, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        print(dsd.to_string())
        print(cpd.to_string())


if __name__ == "__main__":
    main()
