"""Export one niche-contact dataset (simulation run or xenium_pf) to a tool-neutral cache for the
published-method benchmark (bench_ccc.py). Runs in the seededntm environment; the tools read the
cache from their own environments, so every method receives identical input.

Cache: bench_ccc_cache/<run>/
  cells.h5ad   X = raw counts [ligand units | receptor units] (float32, CSR), var names
               L.<unit> / R.<unit> ('_' in complex names -> '.'); obs: cell_type, unit (analysed-unit index, -1 if not
               analysed), group, slide, lib (total counts over all genes, the size factor);
               obsm["spatial"] in micrometres (simulation layout is in mm: x 1000)
  lr.csv       one row per seeded pair: pair, ligand, receptor (var names), program, pathway
  edges.npz    src, dst, nl_dst, nl2_dst (cell indices of the h5ad)
  meta.json    run, type/program names, groups, contact range, truth, checksums, provenance

Only cells of analysed units (simulation: all 26 patients; xenium_pf: the 26 disease patients)
are exported; edges and decoys are kept when the sender is exported (decoy and real receivers
share the sender's slide).

Usage:
  python experiments/cellpair/bench_ccc_export.py --sim --scenario contact_16 --seed 10
  python experiments/cellpair/bench_ccc_export.py --real --niche CNiche
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import condition_study as cs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import niche_study as ns  # noqa: E402
from build_edges import git_commit  # noqa: E402

logger = logging.getLogger("bench_ccc_export")
CACHE = HERE / "bench_ccc_cache"
SIM_MM_TO_UM = 1000.0
CONTACT_QUANTILE = 99


def md5(a: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def feature(kind: str, unit: str) -> str:
    """Tool feature name of a ligand (L) or receptor (R) unit. No '_': the tools read '_' as a
    complex delimiter, and a unit (gene or complex) is one feature for every method."""
    return f"{kind}.{unit.replace('_', '.')}"


def lr_table(lig_names, rec_names, lig, rec, programs, program_names) -> pd.DataFrame:
    """Seeded pairs with their program; fails if a pair is seeded in two programs."""
    rows = []
    for d, P in enumerate(programs):
        for p in np.asarray(P, int):
            rows.append({"pair": int(p), "ligand": feature("L", lig_names[lig[p]]),
                         "receptor": feature("R", rec_names[rec[p]]), "program": d,
                         "pathway": program_names[d]})
    df = pd.DataFrame(rows)
    if df["pair"].duplicated().any():
        raise ValueError(f"pairs seeded in more than one program: "
                         f"{sorted(df.loc[df.pair.duplicated(), 'pair'].tolist())}")
    if df[["ligand", "receptor"]].duplicated().any():
        raise ValueError("duplicate ligand-receptor unit pairs in the seeded programs")
    return df


def build(data, coords_um: np.ndarray, slide: np.ndarray, type_names, program_names,
          lig_names, rec_names) -> dict:
    """Subset to cells of analysed units and assemble the cache contents."""
    keep_cell = data.unit_mask[data.unit]
    idx = np.flatnonzero(keep_cell)
    new = np.full(len(keep_cell), -1)
    new[idx] = np.arange(len(idx))
    e = keep_cell[data.src]
    src, dst, nl, nl2 = (new[a[e]] for a in (data.src, data.dst, data.nl_dst, data.nl2_dst))
    if (np.r_[dst, nl, nl2] < 0).any():
        raise ValueError("an exported sender has a receiver or decoy outside the export")
    for a in (dst, nl, nl2):
        if not np.array_equal(slide[idx][src], slide[idx][a]):
            raise ValueError("receiver or decoy on a different slide than its sender")
    remap = np.full(data.n_units, -1)
    remap[np.flatnonzero(data.unit_mask)] = np.arange(int(data.unit_mask.sum()))
    L = sparse.csr_matrix(data.L)[idx] if sparse.issparse(data.L) else data.L[idx]
    R = sparse.csr_matrix(data.R)[idx] if sparse.issparse(data.R) else data.R[idx]
    X = sparse.hstack([sparse.csr_matrix(L, dtype=np.float32),
                       sparse.csr_matrix(R, dtype=np.float32)]).tocsr()
    lr = lr_table(lig_names, rec_names, data.lig, data.rec, data.programs, program_names)
    d_edge = np.linalg.norm(coords_um[idx][src] - coords_um[idx][dst], axis=1)
    return {"X": X, "var": [feature("L", u) for u in lig_names] + [feature("R", u) for u in rec_names],
            "obs": pd.DataFrame({"cell_type": np.asarray(type_names, dtype=object)[data.ct[idx]],
                                 "cell_type_index": data.ct[idx],
                                 "unit": remap[data.unit[idx]], "group": data.group[idx],
                                 "slide": slide[idx].astype(str),
                                 "lib": np.asarray(data.lib, dtype=np.float64)[idx]}),
            "coords": coords_um[idx], "edges": {"src": src, "dst": dst, "nl_dst": nl,
                                                "nl2_dst": nl2},
            "lr": lr, "contact_range_um": float(np.percentile(d_edge, CONTACT_QUANTILE)),
            "cells": idx}


def write_slides(root: Path, X, obs: pd.DataFrame, coords: np.ndarray, var: list[str]):
    """Per slide, for R tools: counts (genes x cells, MatrixMarket gz), obs with coordinates and
    the global cell index."""
    import gzip

    from scipy.io import mmwrite

    root.mkdir()
    (root / "var.txt").write_text("\n".join(var) + "\n")
    for s in obs["slide"].cat.categories:
        i = np.flatnonzero((obs["slide"] == s).to_numpy())
        d = root / str(s)
        d.mkdir()
        with gzip.open(d / "X.mtx.gz", "wb") as f:
            mmwrite(f, X[i].T.tocoo(), field="integer")
        o = obs.iloc[i][["cell_type", "unit", "group", "lib"]].copy()
        o.insert(0, "cell", i)
        o["x"], o["y"] = coords[i, 0], coords[i, 1]
        o.to_csv(d / "obs.csv", index=False)


def write(out: Path, c: dict, meta: dict):
    import anndata as ad

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    obs = c["obs"].copy()
    obs.index = [f"c{i}" for i in range(len(obs))]
    for k in ("cell_type", "slide"):
        obs[k] = obs[k].astype("category")
    a = ad.AnnData(X=c["X"], obs=obs, var=pd.DataFrame(index=c["var"]))
    a.obsm["spatial"] = c["coords"].astype(np.float64)
    a.write_h5ad(out / "cells.h5ad", compression="gzip")
    write_slides(out / "slides", c["X"], obs, c["coords"], c["var"])
    c["lr"].to_csv(out / "lr.csv", index=False)
    np.savez_compressed(out / "edges.npz", **c["edges"])
    meta = {**meta, "n_cells": int(c["X"].shape[0]), "n_edges": int(len(c["edges"]["src"])),
            "contact_range_um": c["contact_range_um"], "contact_quantile": CONTACT_QUANTILE,
            "md5": {"X_data": md5(c["X"].data), "X_indices": md5(c["X"].indices),
                    "src": md5(c["edges"]["src"]), "dst": md5(c["edges"]["dst"]),
                    "nl_dst": md5(c["edges"]["nl_dst"]), "nl2_dst": md5(c["edges"]["nl2_dst"])},
            "git_commit": git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=lambda o: (
        o.tolist() if isinstance(o, np.ndarray) else int(o) if isinstance(o, np.integer)
        else float(o) if isinstance(o, np.floating) else str(o))))
    logger.info("wrote %s: %d cells, %d edges, contact range %.2f um, md5 %s", out,
                meta["n_cells"], meta["n_edges"], meta["contact_range_um"], meta["md5"])


def truth_lists(t: tuple) -> dict:
    true, aff = t
    return {"true": sorted(map(list, true)), "affected": sorted(map(list, aff))}


def export_sim(scenario: str, seed: int, root: Path = CACHE) -> Path:
    if seed not in v3.SEEDS:
        raise SystemExit(f"seed {seed} is not a v3 validation seed {v3.SEEDS}")
    sim = ns.NicheSim(scenario, seed)
    n_l, n_r = sim.A_L.shape[0], sim.A_R.shape[0]
    pnames = [f"P{d}" for d in range(sim.mask.shape[0])]
    c = build(sim, sim.coords * SIM_MM_TO_UM, sim.unit, sim.ct_names, pnames,
              [f"l{i}" for i in range(n_l)], [f"r{j}" for j in range(n_r)])
    tr = sim.truth()["N"]
    name = f"sim_{scenario}_s{seed}"
    meta = {"run": name, "kind": "sim", "scenario": scenario, "seed": seed,
            "type_names": sim.ct_names, "program_names": pnames,
            "n_units": int(sim.unit_mask.sum()), "n_groups": sim.n_groups, "niches": sim.niches,
            "ref": sim.ref, "group_names": ["niche", "rest"],
            "truth_C": truth_lists(tr["C"]), "truth_X": truth_lists(tr["X"]),
            "type_pairs": sim.type_pairs, "niche_frac": sim.niche_frac}
    out = root / name
    write(out, c, meta)
    return out


def export_real(niche_col: str, root: Path = CACHE) -> Path:
    data, info = ns.real_data(niche_col)
    z = np.load(data.edges_path, allow_pickle=False)
    slide = np.asarray(z["sample_names"]).astype(str)[z["sample"]]
    c = build(data, np.asarray(z["coords"], dtype=np.float64), slide, data.type_names,
              data.program_names, [str(u) for u in z["ligand_units"]],
              [str(u) for u in z["receptor_units"]])
    name = f"real_{ns.TAG}_{niche_col}"
    meta = {"run": name, "kind": "real", "niche_column": niche_col,
            "type_names": data.type_names, "program_names": data.program_names,
            "n_units": int(data.unit_mask.sum()), "n_groups": data.n_groups,
            "niches": data.niches, "ref": data.ref,
            "group_names": info["disease_niches"] + ["reference", "other"],
            "units": info["units"], "edges_path": data.edges_path,
            "input_path": data.input_path}
    out = root / name
    write(out, c, meta)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--scenario", choices=cs.SCENARIOS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--niche", choices=ns.NICHE_COLUMNS, default="CNiche")
    ap.add_argument("--root", type=Path, default=CACHE)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.sim:
        if args.scenario is None or args.seed is None:
            ap.error("--sim needs --scenario and --seed")
        export_sim(args.scenario, args.seed, args.root)
    else:
        export_real(args.niche, args.root)


if __name__ == "__main__":
    main()
