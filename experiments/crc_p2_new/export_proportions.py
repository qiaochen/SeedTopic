#!/usr/bin/env python
"""Export the reference-based methods' per-cell cell-type proportions for sharing.

Writes outputs/export/crc_p2_refbased_proportions/:
  <Method>.csv                       cell_id, Epithelial, Immune, Stromal (one file per method)
  all_methods.csv                    method, cell_id, Epithelial, Immune, Stromal (stacked)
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
    zip_path = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    print(f"Wrote {out} and {zip_path}")


if __name__ == "__main__":
    main()
