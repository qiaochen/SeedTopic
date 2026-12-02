#!/usr/bin/env python
"""Export the reference-based methods' per-cell cell-type proportions for sharing.

Writes outputs/export/crc_p2_refbased_proportions/:
  <Method>.csv                       cell_id, Epithelial, Immune, Stromal (one file per method)
  all_methods.csv                    method, cell_id, Epithelial, Immune, Stromal (stacked)
  celltype_mapping.csv               reference Level2 type -> exported cell type (or dropped, with reason)
and a zip of that directory. Reference-free SeedTopic and STAMP (failed) are not included.

Usage:
    python experiments/crc_p2_new/export_proportions.py
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

EXPORT_METHODS = {
    "flashdeconv": "FlashDeconv",
    "rctd": "RCTD",
    "cell2location": "Cell2Location",
    "stereoscope": "Stereoscope",
    "marker_scoring": "MarkerScore",
    "seedtopic": "SeedTopic_800epochs",
    "seedtopic_blend": "SeedTopic+blend_800epochs",
    "seedtopic_es": "SeedTopic_earlystop",
    "seedtopic_blend_es": "SeedTopic+blend_earlystop",
}


def celltype_mapping():
    t = pd.read_csv(C.PROCESSED_DIR / "reference_type_filter.csv")
    reasons = []
    for r in t.itertuples():
        if r.keep:
            reasons.append("")
            continue
        why = []
        if r.call != r.expected:
            why.append(f"marker call {r.call} != expected {r.expected}")
        if r.margin < C.CLEAN_MIN_MARGIN:
            why.append(f"margin {r.margin:.2f} < {C.CLEAN_MIN_MARGIN}")
        if r.cell_agreement < C.CLEAN_MIN_AGREEMENT:
            why.append(f"cell agreement {r.cell_agreement:.2f} < {C.CLEAN_MIN_AGREEMENT}")
        reasons.append("; ".join(why))
    excluded = pd.DataFrame({"Level2": C.EXCLUDED_TYPES, "expected": "", "keep": False,
                             "n_cells": np.nan, "n_kept": 0, "reason": "excluded (QC / unknown)"})
    out = t.assign(reason=reasons)[["Level2", "expected", "keep", "n_cells", "n_kept", "reason"]]
    out = pd.concat([out, excluded], ignore_index=True)
    out["exported_cell_type"] = np.where(out["keep"], out["expected"], "dropped")
    return out.rename(columns={"Level2": "reference_Level2", "expected": "expected_compartment",
                               "n_cells": "n_reference_cells", "n_kept": "n_reference_cells_used"})[
        ["reference_Level2", "exported_cell_type", "expected_compartment", "n_reference_cells",
         "n_reference_cells_used", "reason"]].sort_values(
        ["exported_cell_type", "n_reference_cells_used"], ascending=[True, False])


def main():
    import anndata as ad

    out = C.OUT_DIR / "export" / "crc_p2_refbased_proportions"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    types = C.load_target_types()
    st = ad.read_h5ad(C.SPATIAL_PATH, backed="r")
    cell_ids = st.obs_names.astype(str).tolist()
    st.file.close()

    long_parts = []
    for method, name in EXPORT_METHODS.items():
        df = C.load_proportions(method)
        df.index = df.index.astype(str)
        assert list(df.index) == cell_ids, f"{method}: cell order differs from spatial_adata"
        assert list(df.columns) == list(types), f"{method}: columns {list(df.columns)} != {types}"
        assert np.allclose(df.sum(axis=1), 1.0, atol=1e-4), f"{method}: rows do not sum to 1"
        df.to_csv(out / f"{name}.csv")
        long_parts.append(df.reset_index().assign(method=name)[["method", "cell_id", *types]])
        print(f"{name}: {df.shape}")

    pd.concat(long_parts).to_csv(out / "all_methods.csv", index=False)
    celltype_mapping().to_csv(out / "celltype_mapping.csv", index=False)
    zip_path = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    print(f"Wrote {out} and {zip_path}")


if __name__ == "__main__":
    main()
