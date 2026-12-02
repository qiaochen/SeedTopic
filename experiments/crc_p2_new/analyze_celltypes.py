#!/usr/bin/env python
"""Assign P2CRC reference cell types to Epithelial / Immune / Stromal by marker expression (env: seededntm).

Each cell is scored (sc.tl.score_genes, log-normalised counts) on canonical compartment markers.
Per Level1 and Level2 type: mean score per compartment, the best compartment (call), the margin
to the runner-up, and the fraction of the type's cells whose own best compartment equals the call.

Writes celltype_analysis/level1_compartments.csv and level2_compartments.csv.

Usage:
    python experiments/crc_p2_new/analyze_celltypes.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

OUT = C.EXP_DIR / "celltype_analysis"
MARKERS = {
    "Epithelial": ["EPCAM", "KRT8", "KRT19", "KRT20", "CDH1"],
    "Immune": ["PTPRC", "CD3E", "CD79A", "LYZ", "CD68", "JCHAIN"],
    "Stromal": ["COL1A1", "COL1A2", "DCN", "ACTA2", "DES", "MYH11", "PECAM1", "VWF"],
}


def summarise(scores, labels):
    comps = list(MARKERS)
    d = scores.groupby(labels.values).mean()
    d["n_cells"] = labels.value_counts()
    top2 = np.sort(d[comps].values, axis=1)
    d["call"] = d[comps].idxmax(axis=1)
    d["margin"] = top2[:, -1] - top2[:, -2]
    cell_call = scores.idxmax(axis=1).values
    d["cell_agreement"] = [(cell_call[(labels == t).values] == d.loc[t, "call"]).mean() for t in d.index]
    return d.sort_values(["call", "n_cells"], ascending=[True, False]).round(3)


def main():
    import anndata as ad
    import scanpy as sc

    backed = ad.read_h5ad(C.REFERENCE_RAW, backed="r")
    ref = backed[(backed.obs[C.REF_SAMPLE_COL].astype(str) == C.REF_SAMPLE).values].to_memory()
    backed.file.close()
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)
    for comp, genes in MARKERS.items():
        missing = [g for g in genes if g not in ref.var_names]
        assert not missing, f"markers missing from reference: {missing}"
        sc.tl.score_genes(ref, genes, score_name=comp, random_state=0)
    scores = ref.obs[list(MARKERS)]

    OUT.mkdir(exist_ok=True)
    for col in ("Level1", "Level2"):
        d = summarise(scores, ref.obs[col].astype(str))
        d.index.name = col
        d.to_csv(OUT / f"{col.lower()}_compartments.csv")
        print(d.to_string(), "\n")


if __name__ == "__main__":
    main()
