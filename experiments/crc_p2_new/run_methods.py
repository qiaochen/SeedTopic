#!/usr/bin/env python
"""Run one benchmark method on every cell of the CRC P2 section and export its proportions.

Method implementations are reused from the previous fair benchmark:
  experiments/benchmark_fair/run_fair_benchmark.py        flashdeconv, rctd, marker_scoring,
                                                          seedtopic, seedtopic_reffree, stamp
  experiments/benchmark_fair/run_seedtopic_blend_nosmooth.py   seedtopic_blend (NNLS + dslevel_entgate)
  experiments/benchmark_cell2loc/run_cell2loc_benchmark.py     cell2location, stereoscope

Environments:
  transpa    flashdeconv rctd marker_scoring
  seededntm  seedtopic seedtopic_reffree seedtopic_blend stamp (and the *_es variants)
  cell2loc   cell2location stereoscope

seedtopic_blend reuses the theta written by the seedtopic run (outputs/proportions/
seedtopic_proportions.csv) instead of retraining.

Scale adaptations (the previous datasets had ~2.5k spots; this one has ~221k cells):
  cell2location  N_cells_per_location=1 (segmented cells, as for xenium_BC); posterior sampling in
                 batches of 2500 cells instead of all cells at once. Training unchanged
                 (30000 epochs, full batch) unless --c2l-batch-size is given.
  stereoscope    spatial stage batch_size 8192 instead of 128 (2500 epochs x 128 would be ~4.3M steps).
  rctd           pixel batch_size 10000 instead of "auto" (GPU memory only; results unchanged).
SeedTopic hyperparameters are the canonical ones and are asserted by run_fair_benchmark.run_seedtopic.

Revision log:
  2026-12-02  The seedtopic / seedtopic_reffree runs (Slurm 5936148 / 5936150) used early_stop=False
              and trained all 800 epochs (early stop was then keyed on dataset name == xenium_BC).
              run_fair_benchmark now enables early stop for n_obs >= 50,000. Added seedtopic_es,
              seedtopic_reffree_es and seedtopic_blend_es (theta from seedtopic_es), which use that
              canonical size-based early stop; the plain seedtopic* methods keep reproducing the
              800-epoch runs by disabling it (EARLY_STOP_MIN_CELLS=inf). Both are kept and evaluated.

Output: outputs/proportions/<method>_proportions.csv (index cell_id, one column per cell type;
STAMP columns are topic_0..topic_{K-1}) and outputs/results/<method>.json (provenance).

Usage:
    python experiments/crc_p2_new/run_methods.py --method seedtopic
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

sys.path.insert(0, str(C.PROJECT_ROOT))

logger = C.get_logger(__name__)

STEREOSCOPE_PARAMS = {"rna_max_epochs": 300, "rna_batch_size": 128,
                      "spatial_max_epochs": 2500, "spatial_batch_size": 8192}
C2L_PARAMS = {"ref_max_epochs": 250, "ref_batch_size": 2500, "N_cells_per_location": 1,
              "detection_alpha": 200, "max_epochs": 30000, "train_batch_size": None,
              "posterior_num_samples": 1000, "posterior_batch_size": 2500}
# "auto" sizes batches from free VRAM at start-up (200000 here) and OOMs once other jobs share the GPU.
# Pixels are solved independently, so the batch size does not change the weights.
RCTD_BATCH_SIZE = 10000


def fair_module(target_types):
    from experiments.benchmark_fair import run_fair_benchmark as rfb
    rfb.DATASETS[C.DATASET] = {
        "processed_dir": C.PROCESSED_DIR,
        "ref_cell_type_key": C.CELL_TYPE_KEY,
        "ground_label": None,
        "target_types": list(target_types),
        "K": len(target_types),
    }
    rfb.RAW_OUTPUT_DIR = C.ARTIFACT_DIR
    return rfb


def load_spatial():
    import scanpy as sc
    adata = sc.read_h5ad(C.SPATIAL_PATH)
    adata.var_names_make_unique()
    return adata


def load_reference():
    import scanpy as sc
    return sc.read_h5ad(C.REFERENCE_PATH)


def run_rctd(adata_st, adata_ref, device):
    """run_fair_benchmark.run_rctd with a fixed pixel batch size instead of "auto"."""
    from rctd import RCTDConfig, Reference, run_rctd as _run_rctd

    reference = Reference(adata_ref, cell_type_col=C.CELL_TYPE_KEY, cell_min=1)
    config = RCTDConfig(compile=False, device=device, UMI_min=0, counts_MIN=0)
    result = _run_rctd(adata_st, reference, mode="full", config=config, batch_size=RCTD_BATCH_SIZE)
    weights = result.weights
    if result.pixel_mask is not None:
        assert int((~result.pixel_mask).sum()) == 0, "RCTD filtered spots with UMI_min=0, counts_MIN=0"
    assert weights.shape[0] == adata_st.n_obs
    row_sums = weights.sum(axis=1, keepdims=True)
    return weights / np.where(row_sums > 0, row_sums, 1.0), result.cell_type_names


def run_stereoscope(adata_st, adata_ref, p):
    from scvi.external import RNAStereoscope, SpatialStereoscope

    shared = sorted(set(adata_st.var_names) & set(adata_ref.var_names))
    logger.info(f"  Stereoscope: {len(shared)} shared genes")
    sc_adata = adata_ref[:, shared].copy()
    st_adata = adata_st[:, shared].copy()
    RNAStereoscope.setup_anndata(sc_adata, labels_key=C.CELL_TYPE_KEY)
    sc_model = RNAStereoscope(sc_adata)
    sc_model.train(max_epochs=p["rna_max_epochs"], batch_size=p["rna_batch_size"], train_size=1)
    SpatialStereoscope.setup_anndata(st_adata)
    spatial_model = SpatialStereoscope.from_rna_model(st_adata, sc_model)
    spatial_model.train(max_epochs=p["spatial_max_epochs"], batch_size=p["spatial_batch_size"])
    prop_df = spatial_model.get_proportions()
    return prop_df.values.astype(np.float64), prop_df.columns.tolist()


def run_cell2location(adata_st, adata_ref, p):
    import cell2location
    from cell2location.models import RegressionModel

    shared = sorted(set(adata_st.var_names) & set(adata_ref.var_names))
    logger.info(f"  cell2location: {len(shared)} shared genes")
    sc_adata = adata_ref[:, shared].copy()
    st_adata = adata_st[:, shared].copy()

    RegressionModel.setup_anndata(sc_adata, labels_key=C.CELL_TYPE_KEY)
    mod_ref = RegressionModel(sc_adata)
    mod_ref.train(max_epochs=p["ref_max_epochs"], batch_size=p["ref_batch_size"], train_size=1)
    sc_adata = mod_ref.export_posterior(
        sc_adata, sample_kwargs={"num_samples": p["posterior_num_samples"], "batch_size": p["ref_batch_size"]})
    ref_types = sorted(sc_adata.obs[C.CELL_TYPE_KEY].unique().tolist())
    inf_aver = sc_adata.varm["means_per_cluster_mu_fg"]
    inf_aver.columns = [next(t for t in sorted(ref_types, key=len, reverse=True) if str(c).endswith(t))
                        for c in inf_aver.columns]

    cell2location.models.Cell2location.setup_anndata(st_adata)
    mod_st = cell2location.models.Cell2location(
        st_adata, cell_state_df=inf_aver,
        N_cells_per_location=p["N_cells_per_location"], detection_alpha=p["detection_alpha"])
    mod_st.train(max_epochs=p["max_epochs"], batch_size=p["train_batch_size"], train_size=1)
    st_adata = mod_st.export_posterior(
        st_adata, sample_kwargs={"num_samples": p["posterior_num_samples"], "batch_size": p["posterior_batch_size"]})

    ab = st_adata.obsm["q05_cell_abundance_w_sf"]
    names = [next(t for t in sorted(ref_types, key=len, reverse=True) if str(c).endswith(t)) for c in ab.columns]
    ab = ab.values.astype(np.float64)
    rs = ab.sum(axis=1, keepdims=True)
    return ab / np.where(rs > 0, rs, 1.0), names


def run_blend(rfb, target_types, cell_ids, theta_method, art_name):
    from experiments.benchmark_fair import run_seedtopic_blend_nosmooth as bl

    theta_df = C.load_proportions(theta_method)
    assert list(theta_df.index) == list(cell_ids), f"{theta_method}_proportions.csv cell order != spatial_adata"
    assert list(theta_df.columns) == list(target_types), f"{theta_method}_proportions.csv columns != target types"
    theta = theta_df.to_numpy(dtype=np.float32)

    adata = load_spatial()
    adata_ref = load_reference()
    seeds = C.load_seeds(C.SEEDS_PATH)
    nnls_prior, stability, max_prop, n_common = bl.compute_nnls_no_smoothing(adata, adata_ref, C.CELL_TYPE_KEY, seeds)
    blended, w_per_spot, diagnostics = bl.apply_dslevel_entgate_blend(theta, nnls_prior, stability, max_prop, len(target_types))

    art = C.ARTIFACT_DIR / art_name
    art.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(nnls_prior, columns=target_types, index=pd.Index(cell_ids, name="cell_id")).to_csv(art / "nnls_proportions.csv")
    np.save(art / "stability.npy", stability)
    np.save(art / "max_prop.npy", max_prop)
    np.save(art / "blend_weights.npy", w_per_spot)
    diagnostics["n_common_genes"] = int(n_common)
    with open(art / "blend_diagnostics.json", "w") as f:
        json.dump(diagnostics, f, indent=2)
    return blended.astype(np.float64), list(target_types), {
        "blend_params": bl.BLEND_PARAMS, "diagnostics": diagnostics, "theta_method": theta_method}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=C.ALL_METHODS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--c2l-batch-size", type=int, default=None,
                        help="cell2location spatial training batch size (default: full batch)")
    args = parser.parse_args()

    method = args.method
    device = args.device
    if method != "marker_scoring":
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")

    target_types = C.load_target_types()
    K = len(target_types)
    rfb = fair_module(target_types)

    import anndata as ad
    st_backed = ad.read_h5ad(C.SPATIAL_PATH, backed="r")
    cell_ids = st_backed.obs_names.astype(str).tolist()
    n_cells, n_genes = st_backed.shape
    st_backed.file.close()

    logger.info("=" * 70)
    logger.info(f"CRC P2 whole-section benchmark: method={method}")
    logger.info(f"  git commit: {C.git_hash()}")
    logger.info(f"  spatial: {C.SPATIAL_PATH} ({n_cells} cells x {n_genes} genes)")
    logger.info(f"  reference: {C.REFERENCE_PATH}")
    logger.info(f"  seeds: {C.SEEDS_PATH} (md5 {C.file_md5(C.SEEDS_PATH)})")
    logger.info(f"  K={K}: {target_types}")
    logger.info(f"  SeedTopic config: {json.dumps(rfb.SEEDTOPIC_CONFIG)}")
    logger.info(f"  numpy: {np.__version__} from {np.__file__}")
    logger.info(f"  packages: {C.package_versions(['torch', 'pyro', 'scanpy', 'anndata', 'scvi', 'cell2location', 'flashdeconv', 'rctd'])}")
    logger.info("=" * 70)

    t0 = time.time()
    extra = {}
    named = True
    if method in ("flashdeconv", "rctd"):
        adata_st = load_spatial()
        adata_ref = load_reference()
        assert sorted(adata_ref.obs[C.CELL_TYPE_KEY].unique()) == sorted(target_types), "reference types != seeds types"
        if method == "flashdeconv":
            props, names = rfb.run_flashdeconv(adata_st, adata_ref, C.CELL_TYPE_KEY)
            props = np.asarray(props, dtype=np.float64)
            # FlashDeconv returns all-zero rows for cells with no signal on its selected genes;
            # these carry no information and are set to the uniform distribution.
            zero = props.sum(axis=1) <= 0
            props[zero] = 1.0 / props.shape[1]
            C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
            pd.Series(np.asarray(cell_ids)[zero], name="cell_id").to_csv(
                C.ARTIFACT_DIR / "flashdeconv_zero_rows.csv", index=False)
            extra["n_zero_rows_set_uniform"] = int(zero.sum())
            logger.info(f"  {int(zero.sum())} all-zero rows set to uniform 1/K")
        else:
            props, names = run_rctd(adata_st, adata_ref, device)
            extra["rctd_batch_size"] = RCTD_BATCH_SIZE
    elif method == "marker_scoring":
        props, names = rfb.run_marker_scoring(C.DATASET)
    elif method in ("seedtopic", "seedtopic_reffree", "seedtopic_es", "seedtopic_reffree_es"):
        if method in C.SEEDTOPIC_ES_METHODS:
            assert n_cells >= rfb.EARLY_STOP_MIN_CELLS, "early-stop run requested on a dataset below the threshold"
            early_stop = True
        else:
            # Reproduces the 800-epoch runs made before early stop was keyed on dataset size.
            rfb.EARLY_STOP_MIN_CELLS = float("inf")
            early_stop = False
        extra["early_stop"] = early_stop
        extra["early_stop_min_cells"] = rfb.EARLY_STOP_MIN_CELLS
        logger.info(f"  early_stop={early_stop} (EARLY_STOP_MIN_CELLS={rfb.EARLY_STOP_MIN_CELLS})")
        if method.startswith("seedtopic_reffree"):
            if not C.SEEDS_REFFREE_PATH.exists():
                raise SystemExit(f"{C.SEEDS_REFFREE_PATH} missing (ref-free seed derivation failed or not run)")
            seeds_path = C.SEEDS_REFFREE_PATH
            extra["seeds_reffree_md5"] = C.file_md5(C.SEEDS_REFFREE_PATH)
        else:
            seeds_path = C.SEEDS_PATH
        props, names = rfb.run_seedtopic(C.DATASET, device, seeds_path=seeds_path)
    elif method == "seedtopic_blend":
        props, names, extra = run_blend(rfb, target_types, cell_ids, "seedtopic", "seedtopic_blend")
    elif method == "seedtopic_blend_es":
        props, names, extra = run_blend(rfb, target_types, cell_ids, "seedtopic_es", "seedtopic_blend_es")
    elif method == "stamp":
        # run_stamp imports sctm inside patch.dict(sys.modules), which unloads every module first
        # imported there; these must already be loaded or their later re-import crashes.
        import scanpy, squidpy, pyro  # noqa: F401
        props, _ = rfb.run_stamp(C.DATASET, device)
        if props is None:
            raise SystemExit("STAMP unavailable (sctm import failed)")
        names = [f"topic_{i}" for i in range(K)]
        named = False
    elif method == "stereoscope":
        props, names = run_stereoscope(load_spatial(), load_reference(), STEREOSCOPE_PARAMS)
        extra["params"] = STEREOSCOPE_PARAMS
    elif method == "cell2location":
        p = dict(C2L_PARAMS)
        if args.c2l_batch_size is not None:
            p["train_batch_size"] = args.c2l_batch_size
        props, names = run_cell2location(load_spatial(), load_reference(), p)
        extra["params"] = p
    else:
        raise ValueError(method)

    props = np.asarray(props, dtype=np.float64)
    if named:
        props = C.reorder_columns(props, names, target_types)
        names = list(target_types)
    C.validate_proportions(method, props, names, n_cells, target_types, named=named)
    path = C.save_proportions(method, props, names, cell_ids)
    elapsed = round(time.time() - t0, 1)
    logger.info(f"Saved {path} ({props.shape}); runtime {elapsed}s")

    labels = np.array(names)[props.argmax(axis=1)]
    composition = pd.Series(labels).value_counts(normalize=True).round(4).to_dict()
    logger.info(f"Predicted composition (argmax): {composition}")

    C.save_result(method, {
        "method": method, "dataset": C.DATASET, "status": "success",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": C.git_hash(),
        "runtime_s": elapsed, "n_cells": n_cells, "n_genes": n_genes, "K": K,
        "columns": names, "named_types": named, "proportions_path": str(path),
        "seeds_md5": C.file_md5(C.SEEDS_PATH),
        "seedtopic_config": rfb.SEEDTOPIC_CONFIG if method.startswith("seedtopic") else None,
        "argmax_composition": composition, **extra,
    })
    gc.collect()


if __name__ == "__main__":
    main()
