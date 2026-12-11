#!/usr/bin/env python3
"""Run an isolated-environment GP baseline (nichecompass or spectra) on a saved sim run
and merge its evaluation row directly into `<run_dir>/metrics.json`.

This lets NicheCompass (Nature Genetics 2025) and Spectra (Nature Biotech 2023) run in
their own clean micromamba environments while evaluating on the EXACT same simulated
AnnData, seed JSON, and metrics function as SeedTopic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO, HERE, REPO / "experiments" / "cellpair"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb
import run_gp_benchmark as runner
import sim_gp_generator as gen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--method", choices=("nichecompass", "spectra"), required=True)
    a = ap.parse_args()

    meta = json.loads((a.run_dir / "meta.json").read_text())
    sim = gen.simulate(
        meta["scenario"],
        int(meta["seed"]),
        n_patients=int(meta["params"]["n_patients"]),
        cells_per_slice=int(meta["params"]["cells_per_slice"]),
    )
    adata = ad.AnnData(
        X=sim.X.astype(np.float32),
        obs=pd.DataFrame({
            "cell_type": [sim.type_names[i] for i in sim.ct],
            "unit": sim.unit,
            "group": sim.group,
            "slide": sim.slide,
        }),
        var=pd.DataFrame(index=sim.gene_names),
    )
    adata.obsm["spatial"] = sim.coords.copy()

    if a.method == "nichecompass":
        res = gpb.run_nichecompass(adata, sim.seeds_dict, n_unseeded=sim.n_unseeded)
    else:
        res = gpb.run_spectra(adata, sim.seeds_dict, n_unseeded=sim.n_unseeded)

    row = runner.evaluate_gp_result(res, sim)
    mpath = a.run_dir / "metrics.json"
    doc = json.loads(mpath.read_text())
    doc["rows"] = [r for r in doc["rows"] if r["method"] != a.method] + [row]
    mpath.write_text(json.dumps(doc, indent=2))
    print(f"Merged {a.method} into {mpath}: Pearson={row['Pearson']:.3f} F1={row['F1']:.3f} AUPRC={row['AUPRC']:.3f}")


if __name__ == "__main__":
    main()
