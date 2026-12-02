#!/usr/bin/env python
"""Build the processed inputs shared by every method (env: seededntm).

Spatial (all segmented cells of section P2):
  filter_genes(min_cells=3) -> 5000 HVGs (seurat_v3, raw counts) -> drop cells with 0 counts
  on the panel (listed in dropped_cells.csv). Raw counts stay in .X; coordinates in obsm['spatial'].

Reference (matched patient P2CRC; obs['Cluster'] = compartment Epithelial / Immune / Stromal):
  drop Level2 QC_Filtered / Unknown III (SM) / Epithelial and Level1 Neuronal -> map Level1 to
  compartment (common.COMPARTMENTS; unmapped labels are fatal) -> filter_cells(min_genes=3),
  filter_genes(min_cells=3) -> keep types with >= 10 cells.
  Saved with all filtered genes (for RCTD, FlashDeconv, ...).

Seeds (identical recipe to the original CRC pipeline):
  reference restricted to the spatial HVG panel -> normalize_total + log1p
  -> Wilcoxon rank_genes_groups -> top 20 genes per type; topic_index = alphabetical order.

Adaptation: the original pipeline used fine cell types; here K = 3 compartments as requested.

Usage:
    python experiments/crc_p2_new/prepare_data.py --clean
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

logger = C.get_logger(__name__)


def prepare_spatial():
    import anndata as ad
    import scanpy as sc

    logger.info(f"Loading spatial: {C.SPATIAL_RAW}")
    st = ad.read_h5ad(C.SPATIAL_RAW)
    st.obs_names = st.obs["cell_id"].astype(str).values
    assert st.obs_names.is_unique, "cell_id is not unique"
    assert not st.var_names.duplicated().any(), "duplicated gene names in spatial data"
    st.obsm["spatial"] = st.obs[["cx_px", "cy_px"]].to_numpy(dtype=np.float64)
    n_raw = st.n_obs
    logger.info(f"  raw spatial: {st.shape}")

    sc.pp.filter_genes(st, min_cells=3)
    sc.pp.highly_variable_genes(st, flavor="seurat_v3", n_top_genes=C.N_HVG)
    st = st[:, st.var["highly_variable"].values].copy()
    logger.info(f"  after HVG selection: {st.shape}")

    panel_counts = np.asarray(st.X.sum(axis=1)).ravel()
    zero = panel_counts == 0
    dropped = pd.DataFrame({
        "cell_id": st.obs_names[zero],
        "n_umis_all_genes": st.obs["n_umis"].values[zero],
        "reason": "zero counts on the HVG panel",
    })
    st = st[~zero].copy()
    logger.info(f"  dropped {int(zero.sum())} cells with 0 panel counts; kept {st.n_obs}/{n_raw}")

    st.obs = st.obs[["cell_id", "cx_px", "cy_px", "n_bins", "n_umis"]].copy()
    st.obs["panel_counts"] = panel_counts[~zero]
    st.layers["counts"] = st.X.copy()
    return st, dropped, n_raw


def prepare_reference(hvg_genes):
    import anndata as ad
    import scanpy as sc

    logger.info(f"Loading reference: {C.REFERENCE_RAW}")
    backed = ad.read_h5ad(C.REFERENCE_RAW, backed="r")
    mask = (backed.obs[C.REF_SAMPLE_COL].astype(str) == C.REF_SAMPLE).values
    ref = backed[mask].to_memory()
    backed.file.close()
    logger.info(f"  {C.REF_SAMPLE} cells: {ref.n_obs}")

    keep = ~(ref.obs[C.REF_EXCLUDE_COL].astype(str).isin(C.EXCLUDED_TYPES)
             | ref.obs[C.REF_LABEL_COL].astype(str).isin(C.EXCLUDED_LEVEL1))
    ref = ref[keep.values].copy()
    level1 = ref.obs[C.REF_LABEL_COL].astype(str)
    unmapped = sorted(set(level1) - set(C.LEVEL1_TO_COMPARTMENT))
    if unmapped:
        raise SystemExit(f"Level1 labels without a compartment: {unmapped}")
    ref.obs[C.CELL_TYPE_KEY] = level1.map(C.LEVEL1_TO_COMPARTMENT).values
    logger.info(f"  excluded {int((~keep).sum())} cells (Level2 {C.EXCLUDED_TYPES}, Level1 {C.EXCLUDED_LEVEL1})")
    logger.info("  Level1 -> compartment cell counts:\n"
                + pd.crosstab(level1.values, ref.obs[C.CELL_TYPE_KEY].values).to_string())
    sc.pp.filter_cells(ref, min_genes=3)
    sc.pp.filter_genes(ref, min_cells=3)

    counts = ref.obs[C.CELL_TYPE_KEY].value_counts()
    target_types = sorted(counts[counts >= C.MIN_TYPE_CELLS].index.tolist())
    dropped_types = {k: int(v) for k, v in counts[counts < C.MIN_TYPE_CELLS].items()}
    ref = ref[ref.obs[C.CELL_TYPE_KEY].isin(target_types)].copy()
    ref.obs = ref.obs[[C.CELL_TYPE_KEY]].copy()
    ref.obs[C.CELL_TYPE_KEY] = pd.Categorical(ref.obs[C.CELL_TYPE_KEY], categories=target_types)
    logger.info(f"  reference subset: {ref.shape}, K={len(target_types)}; dropped types (<{C.MIN_TYPE_CELLS} cells): {dropped_types}")

    # Seeds: DE on the reference restricted to the spatial HVG panel
    de = ref[:, ref.var_names.isin(hvg_genes)].copy()
    sc.pp.normalize_total(de)
    sc.pp.log1p(de)
    sc.tl.rank_genes_groups(de, groupby=C.CELL_TYPE_KEY, method="wilcoxon", use_raw=False)
    seeds = {}
    for i, ct in enumerate(target_types):
        genes = sc.get.rank_genes_groups_df(de, group=ct).iloc[:C.N_SEED_GENES]["names"].astype(str).tolist()
        seeds[ct] = {"features": genes, "topic_index": i}
    return ref, seeds, target_types, dropped_types, {k: int(v) for k, v in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean", action="store_true",
                        help="Delete processed data, outputs and logs before running")
    args = parser.parse_args()

    t0 = time.time()
    if args.clean:
        for d in [C.PROCESSED_DIR, C.OUT_DIR]:
            if d.exists():
                logger.info(f"--clean: removing {d}")
                shutil.rmtree(d)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    import scanpy as sc
    logger.info(f"git commit: {C.git_hash()}")
    logger.info(f"packages: {C.package_versions(['scanpy', 'anndata', 'numpy', 'pandas'])}")

    st, dropped_cells, n_raw = prepare_spatial()
    ref, seeds, target_types, dropped_types, ref_type_counts = prepare_reference(set(st.var_names))

    assert target_types == sorted(C.COMPARTMENTS), f"expected {sorted(C.COMPARTMENTS)}, got {target_types}"
    problems = C.type_collapse_problems(seeds, target_types, st.var_names)
    if problems:
        raise SystemExit("TYPE COLLAPSE / seed failure in reference-based seeds:\n  " + "\n  ".join(problems))
    logger.info(f"Type-collapse check PASSED: all {len(target_types)} types have {C.N_SEED_GENES} seed genes in the panel")

    st.write_h5ad(C.SPATIAL_PATH)
    ref.write_h5ad(C.REFERENCE_PATH)
    with open(C.SEEDS_PATH, "w") as f:
        json.dump(seeds, f, indent=2)
    dropped_cells.to_csv(C.PROCESSED_DIR / "dropped_cells.csv", index=False)

    provenance = {
        "git_commit": C.git_hash(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": {
            "spatial_raw": str(C.SPATIAL_RAW), "spatial_raw_md5": C.file_md5(C.SPATIAL_RAW),
            "reference_raw": str(C.REFERENCE_RAW), "reference_raw_md5": C.file_md5(C.REFERENCE_RAW),
        },
        "spatial": {"n_cells_raw": int(n_raw), "n_cells_kept": int(st.n_obs),
                    "n_cells_dropped": int(len(dropped_cells)), "n_genes": int(st.n_vars)},
        "reference": {"sample": C.REF_SAMPLE, "label_col": C.REF_LABEL_COL, "shape": list(ref.shape),
                      "excluded_level2": C.EXCLUDED_TYPES, "excluded_level1": C.EXCLUDED_LEVEL1,
                      "compartments": C.COMPARTMENTS,
                      "min_type_cells": C.MIN_TYPE_CELLS,
                      "type_counts_after_qc": ref_type_counts, "dropped_types": dropped_types},
        "K": len(target_types),
        "target_types": target_types,
        "n_hvg": C.N_HVG, "n_seed_genes": C.N_SEED_GENES,
        "seeds_md5": C.file_md5(C.SEEDS_PATH),
        "outputs": {"spatial": str(C.SPATIAL_PATH), "reference": str(C.REFERENCE_PATH), "seeds": str(C.SEEDS_PATH)},
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(C.PROVENANCE_PATH, "w") as f:
        json.dump(provenance, f, indent=2)
    logger.info(json.dumps(provenance, indent=2))
    logger.info("Done.")


if __name__ == "__main__":
    main()
