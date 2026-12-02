#!/usr/bin/env python
"""Assign P2CRC reference cell types to Epithelial / Immune / Stromal by marker expression (env: seededntm).

Each cell is scored (sc.tl.score_genes, log-normalised counts) on common.COMPARTMENT_MARKERS.
Per Level1 and Level2 type: mean score per compartment, the best compartment (call), the margin
to the runner-up, and the fraction of the type's cells whose own best compartment equals the call.
prepare_data.py applies the same table to choose the clean Level2 types.

Writes celltype_analysis/level1_compartments.csv and level2_compartments.csv.

Usage:
    python experiments/crc_p2_new/analyze_celltypes.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

OUT = C.EXP_DIR / "celltype_analysis"


def main():
    import anndata as ad

    backed = ad.read_h5ad(C.REFERENCE_RAW, backed="r")
    ref = backed[(backed.obs[C.REF_SAMPLE_COL].astype(str) == C.REF_SAMPLE).values].to_memory()
    backed.file.close()
    scores = C.compartment_scores(ref)

    OUT.mkdir(exist_ok=True)
    for col in ("Level1", "Level2"):
        d = C.compartment_table(scores, ref.obs[col].astype(str).values).round(3)
        d.index.name = col
        d.to_csv(OUT / f"{col.lower()}_compartments.csv")
        print(d.to_string(), "\n")


if __name__ == "__main__":
    main()
