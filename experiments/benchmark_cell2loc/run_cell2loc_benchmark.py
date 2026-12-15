"""Cell2location and Stereoscope Benchmark — Full Reference.

Runs cell2location and Stereoscope on all 4 datasets with full reference,
using the EXACT same data loading, evaluation, and result format as
experiments/benchmark_fair/run_fair_benchmark.py.

Usage:
    python experiments/benchmark_cell2loc/run_cell2loc_benchmark.py --dataset visium_NPC --methods stereoscope cell2location --device cuda
    python experiments/benchmark_cell2loc/run_cell2loc_benchmark.py --dataset visium_NPC --methods stereoscope --device cuda
"""
import argparse
import fcntl
import gc
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "experiments" / "benchmark_fair" / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "benchmark_fair"
RAW_OUTPUT_DIR = OUTPUT_DIR / "raw_outputs"
RESULTS_PATH = OUTPUT_DIR / "fair_benchmark_results.json"

DATASETS = {
    "visium_NPC": {
        "processed_dir": PROCESSED_DIR / "visium_NPC",
        "ref_cell_type_key": "Cluster",
        "ground_label": "cell_type",
        "target_types": ["B", "Myeloid", "T", "Treg", "fibroblast", "normal", "tumor"],
        "K": 7,
        "n_cells_per_location": 30,
    },
    "xenium_BC": {
        "processed_dir": PROCESSED_DIR / "xenium_BC",
        "ref_cell_type_key": "Annotation",
        "ground_label": "cell_type",
        "target_types": [
            "B_Cells", "CD4+_T_Cells", "CD8+_T_Cells", "DCIS_1", "DCIS_2",
            "Endothelial", "IRF7+_DCs", "Invasive_Tumor", "LAMP3+_DCs",
            "Macrophages_1", "Macrophages_2", "Mast_Cells", "Myoepi_ACTA2+",
            "Myoepi_KRT15+", "Perivascular-Like", "Prolif_Invasive_Tumor",
            "Stromal", "Stromal_&_T_Cell_Hybrid", "T_Cell_&_Tumor_Hybrid",
        ],
        "K": 19,
        "n_cells_per_location": 1,
    },
    "visiumHD_CRC_I": {
        "processed_dir": PROCESSED_DIR / "visiumHD_CRC_I",
        "ref_cell_type_key": "Cluster",
        "ground_label": "cell_type",
        "target_types": ["CAF", "Endothelial", "Macrophage", "Pericytes", "Tumor III"],
        "K": 5,
        "n_cells_per_location": 5,
    },
    "visiumHD_CRC_II": {
        "processed_dir": PROCESSED_DIR / "visiumHD_CRC_II",
        "ref_cell_type_key": "Cluster",
        "ground_label": "cell_type",
        "target_types": ["CAF", "Endothelial", "Macrophage", "Neutrophil", "Pericytes", "Tumor III"],
        "K": 6,
        "n_cells_per_location": 5,
    },
    "atera_BC": {
        "processed_dir": PROCESSED_DIR / "atera_BC",
        "ref_cell_type_key": "Cluster",
        "ground_label": "cell_type",
        "target_types": [
            "B_Plasma_Cells", "DCIS_Tumor", "Dendritic_Cells", "Endothelial",
            "Fibroblast_CAF", "Macrophages", "Mast_Cells", "Myoepithelial",
            "Pericytes", "T_Cells",
        ],
        "K": 10,
        "n_cells_per_location": 1,
    },
    "xenium5k_OC": {
        "processed_dir": PROCESSED_DIR / "xenium5k_OC",
        "ref_cell_type_key": "Cluster",
        "ground_label": "cell_type",
        "target_types": [
            "Ciliated_Epithelial", "Endothelial", "Fallopian_Epithelium",
            "Inflammatory_Tumor", "Macrophages", "Malignant_Cyst", "Pericytes",
            "Proliferative_Tumor", "Smooth_Muscle", "Stromal_Fibroblasts",
            "T_NK_Cells", "Tumor_Cells", "Tumor_Fibroblasts", "VEGFA_Tumor",
        ],
        "K": 14,
        "n_cells_per_location": 1,
    },
    "atera_CC": {
        "processed_dir": PROCESSED_DIR / "atera_CC",
        "ref_cell_type_key": "Cluster",
        "ground_label": "cell_type",
        "target_types": [
            "B_Cells", "Endothelial", "Fibroblasts", "Mast_Cells",
            "Myeloid_Macro_DC", "Neutrophils", "Plasma_Cells",
            "Smooth_Muscle_Stroma", "T_Cells", "Tumor_Squamous",
        ],
        "K": 10,
        "n_cells_per_location": 1,
    },
}

ALL_METHODS = ["stereoscope", "cell2location"]


# ============================================================
# Metrics — inlined from run_fair_benchmark.py lines 166-272
# ============================================================

def compute_metrics(proportions, cell_type_names, ground_truth_labels):
    """Compute all evaluation metrics (direct label matching)."""
    from sklearn.metrics import (
        adjusted_mutual_info_score, adjusted_rand_score,
        average_precision_score, f1_score, precision_score,
        recall_score,
    )
    from scipy.stats import pearsonr, spearmanr
    from scipy.spatial.distance import jensenshannon

    predicted_labels = np.array(cell_type_names)[np.argmax(proportions, axis=1)]
    all_labels = sorted(set(ground_truth_labels.tolist()) | set(predicted_labels.tolist()))
    cls2id = {cls: idx for idx, cls in enumerate(all_labels)}
    gt_ids = np.array([cls2id[x] for x in ground_truth_labels])
    pred_ids = np.array([cls2id[x] for x in predicted_labels])

    n_classes = len(all_labels)
    gt_onehot = np.zeros((len(gt_ids), n_classes), dtype=np.float64)
    gt_onehot[np.arange(len(gt_ids)), gt_ids] = 1.0

    prop_aligned = np.zeros((len(gt_ids), n_classes), dtype=np.float64)
    for i, ct_name in enumerate(cell_type_names):
        if ct_name in cls2id:
            prop_aligned[:, cls2id[ct_name]] = proportions[:, i]

    gt_classes_present = np.where(gt_onehot.sum(axis=0) > 0)[0]
    gt_onehot_f = gt_onehot[:, gt_classes_present]
    prop_f = prop_aligned[:, gt_classes_present]

    try:
        auprc = float(average_precision_score(gt_onehot_f, prop_f, average="macro"))
    except ValueError:
        auprc = float("nan")

    prop_flat = prop_f.ravel()
    gt_flat = gt_onehot_f.ravel()
    try:
        pearson_r = float(pearsonr(prop_flat, gt_flat)[0])
    except (ValueError, FloatingPointError):
        pearson_r = float("nan")
    try:
        spearman_r = float(spearmanr(prop_flat, gt_flat)[0])
    except (ValueError, FloatingPointError):
        spearman_r = float("nan")

    rmse = float(np.sqrt(np.mean((prop_f - gt_onehot_f) ** 2)))

    jsd_vals = []
    for i in range(len(gt_ids)):
        p = gt_onehot_f[i]
        q = prop_f[i]
        q_safe = np.clip(q, 1e-10, None)
        q_safe = q_safe / q_safe.sum()
        jsd_vals.append(jensenshannon(p, q_safe) ** 2)
    mean_jsd = float(np.mean(jsd_vals))

    return {
        "F1": float(f1_score(gt_ids, pred_ids, average="macro", zero_division=0)),
        "Precision": float(precision_score(gt_ids, pred_ids, average="macro", zero_division=0)),
        "Recall": float(recall_score(gt_ids, pred_ids, average="macro", zero_division=0)),
        "AMI": float(adjusted_mutual_info_score(gt_ids, pred_ids)),
        "ARI": float(adjusted_rand_score(gt_ids, pred_ids)),
        "AUPRC": auprc,
        "Pearson": pearson_r,
        "Spearman": spearman_r,
        "RMSE": rmse,
        "JSD": mean_jsd,
    }


def compute_per_class_metrics(proportions, cell_type_names, ground_truth_labels):
    """Compute per-class F1, precision, recall, and AUPRC."""
    from sklearn.metrics import average_precision_score, classification_report

    predicted_labels = np.array(cell_type_names)[np.argmax(proportions, axis=1)]
    gt_classes = sorted(set(ground_truth_labels.tolist()))
    report = classification_report(
        ground_truth_labels, predicted_labels,
        labels=gt_classes, output_dict=True, zero_division=0,
    )

    ct_to_idx = {ct: i for i, ct in enumerate(cell_type_names)}
    dist = Counter(ground_truth_labels.tolist())

    rows = []
    for ct in gt_classes:
        r = report.get(ct, {})
        ap = 0.0
        if ct in ct_to_idx:
            idx = ct_to_idx[ct]
            y_true_bin = (np.array(ground_truth_labels) == ct).astype(int)
            y_score = proportions[:, idx]
            if y_true_bin.sum() > 0:
                ap = float(average_precision_score(y_true_bin, y_score))
        rows.append({
            "cell_type": ct,
            "count": dist.get(ct, 0),
            "pct": 100 * dist.get(ct, 0) / len(ground_truth_labels),
            "f1": r.get("f1-score", 0),
            "precision": r.get("precision", 0),
            "recall": r.get("recall", 0),
            "auprc": ap,
        })
    return pd.DataFrame(rows)


# ============================================================
# Data loading — same as run_fair_benchmark.py
# ============================================================

def load_spatial_data(dataset_name):
    """Load preprocessed spatial transcriptomics AnnData from processed dir."""
    import scanpy as sc
    cfg = DATASETS[dataset_name]
    st_path = cfg["processed_dir"] / "spatial_adata.h5ad"
    logger.info(f"Loading ST data: {st_path}")
    adata_st = sc.read_h5ad(str(st_path))
    adata_st.var_names_make_unique()
    logger.info(f"  ST shape: {adata_st.shape}")
    return adata_st


def load_reference(dataset_name):
    """Load reference from processed dir."""
    import scanpy as sc
    cfg = DATASETS[dataset_name]
    ref_path = cfg["processed_dir"] / "reference_subset.h5ad"
    logger.info(f"Loading reference: {ref_path}")
    adata_ref = sc.read_h5ad(str(ref_path))
    ct_key = cfg["ref_cell_type_key"]
    remaining_types = sorted(adata_ref.obs[ct_key].unique().tolist())
    type_counts = adata_ref.obs[ct_key].value_counts()
    logger.info(f"  Reference: {adata_ref.shape}, {len(remaining_types)} types")
    for t in sorted(remaining_types):
        logger.info(f"    {t}: {type_counts.get(t, 0)}")
    return adata_ref


# ============================================================
# Method runners
# ============================================================

def run_stereoscope(adata_st, adata_ref, cell_type_key):
    """Run Stereoscope (scvi-tools implementation) for spatial deconvolution."""
    import scvi
    from scvi.external import RNAStereoscope, SpatialStereoscope

    shared_genes = sorted(set(adata_st.var_names) & set(adata_ref.var_names))
    logger.info(f"  Stereoscope: {len(shared_genes)} shared genes "
                f"(ref={adata_ref.n_vars}, st={adata_st.n_vars})")

    sc_adata = adata_ref[:, shared_genes].copy()
    st_adata = adata_st[:, shared_genes].copy()

    # Stage 1: learn reference gene expression parameters
    logger.info("  Stage 1: Training RNAStereoscope on reference...")
    RNAStereoscope.setup_anndata(sc_adata, labels_key=cell_type_key)
    sc_model = RNAStereoscope(sc_adata)
    sc_model.train(max_epochs=300, batch_size=128, train_size=1)
    logger.info("  Stage 1 complete.")

    # Stage 2: deconvolve spatial data
    logger.info("  Stage 2: Training SpatialStereoscope...")
    SpatialStereoscope.setup_anndata(st_adata)
    spatial_model = SpatialStereoscope.from_rna_model(st_adata, sc_model)
    spatial_model.train(max_epochs=2500, batch_size=128)
    logger.info("  Stage 2 complete.")

    prop_df = spatial_model.get_proportions()
    proportions = prop_df.values.astype(np.float64)
    ct_names = prop_df.columns.tolist()

    logger.info(f"  Stereoscope done: {proportions.shape}, types={ct_names}")
    return proportions, ct_names


def run_cell2location(adata_st, adata_ref, cell_type_key, n_cells_per_location=30):
    """Run cell2location for spatial deconvolution."""
    from cell2location.models import RegressionModel
    import cell2location

    shared_genes = sorted(set(adata_st.var_names) & set(adata_ref.var_names))
    logger.info(f"  cell2location: {len(shared_genes)} shared genes "
                f"(ref={adata_ref.n_vars}, st={adata_st.n_vars})")

    sc_adata = adata_ref[:, shared_genes].copy()
    st_adata = adata_st[:, shared_genes].copy()

    # Stage 1: NB regression on reference to estimate per-type signatures
    logger.info("  Stage 1: Training RegressionModel on reference...")
    RegressionModel.setup_anndata(sc_adata, labels_key=cell_type_key)
    mod_ref = RegressionModel(sc_adata)
    mod_ref.train(max_epochs=250, batch_size=2500, train_size=1)
    logger.info("  Stage 1 complete. Exporting posterior...")

    sc_adata = mod_ref.export_posterior(
        sc_adata,
        sample_kwargs={"num_samples": 1000, "batch_size": 2500}
    )

    if "means_per_cluster_mu_fg" in sc_adata.varm:
        inf_aver = sc_adata.varm["means_per_cluster_mu_fg"]
    else:
        inf_aver = sc_adata.varm.get(
            "means_per_cluster_mu_fg",
            pd.DataFrame(
                mod_ref.module.model.guide_median["per_cluster_mu_fg"].cpu().numpy(),
                index=sc_adata.var_names,
                columns=sorted(sc_adata.obs[cell_type_key].unique()),
            )
        )
    logger.info(f"  Reference signatures shape: {inf_aver.shape}")

    # Stage 2: spatial mapping
    logger.info(f"  Stage 2: Training Cell2location (N_cells_per_location={n_cells_per_location})...")
    Cell2loc_model = cell2location.models.Cell2location
    Cell2loc_model.setup_anndata(st_adata)
    mod_st = Cell2loc_model(
        st_adata,
        cell_state_df=inf_aver,
        N_cells_per_location=n_cells_per_location,
        detection_alpha=200,
    )
    n_post_samples = 200 if st_adata.n_obs > 100_000 else 1000
    if st_adata.n_obs > 200_000:
        # Minibatch SVI to fit 80 GB GPU VRAM (~30,000 total gradient steps)
        mb_size = 25_000
        steps_per_epoch = max(1, int(np.ceil(st_adata.n_obs / mb_size)))
        mb_epochs = max(1000, int(np.ceil(30_000 / steps_per_epoch)))
        logger.info(
            f"  Large dataset ({st_adata.n_obs} obs): minibatch Cell2location "
            f"(batch_size={mb_size}, max_epochs={mb_epochs}, num_samples={n_post_samples})"
        )
        mod_st.train(max_epochs=mb_epochs, batch_size=mb_size, train_size=1)
        logger.info("  Stage 2 complete. Exporting posterior...")
        st_adata = mod_st.export_posterior(
            st_adata,
            sample_kwargs={"num_samples": n_post_samples, "batch_size": mb_size}
        )
    else:
        mod_st.train(max_epochs=30000, batch_size=None, train_size=1)
        logger.info("  Stage 2 complete. Exporting posterior...")
        st_adata = mod_st.export_posterior(
            st_adata,
            sample_kwargs={"num_samples": n_post_samples, "batch_size": min(st_adata.n_obs, 25_000)}
        )

    # Extract proportions from estimated cell abundances
    abundance_key = "q05_cell_abundance_w_sf"
    if abundance_key not in st_adata.obsm:
        available_keys = list(st_adata.obsm.keys())
        for k in available_keys:
            if "abundance" in k or "q05" in k:
                abundance_key = k
                break
        else:
            raise RuntimeError(
                f"Cannot find abundance key in st_adata.obsm. Available: {available_keys}"
            )

    abundances_df = st_adata.obsm[abundance_key]
    if isinstance(abundances_df, pd.DataFrame):
        abundances = abundances_df.values.astype(np.float64)
        ct_names = abundances_df.columns.tolist()
    else:
        abundances = np.asarray(abundances_df, dtype=np.float64)
        ct_names = sorted(sc_adata.obs[cell_type_key].unique().tolist())

    # cell2location prefixes column names — strip the prefix to get bare cell type names
    # Sort by length descending to match longest suffix first (avoids e.g. "Invasive_Tumor"
    # incorrectly matching "Prolif_Invasive_Tumor")
    ref_types = sorted(sc_adata.obs[cell_type_key].unique().tolist(), key=len, reverse=True)
    cleaned_names = []
    for name in ct_names:
        matched = False
        for rt in ref_types:
            if name.endswith(rt):
                cleaned_names.append(rt)
                matched = True
                break
        if not matched:
            cleaned_names.append(name)
    ct_names = cleaned_names

    row_sums = abundances.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    proportions = abundances / row_sums

    logger.info(f"  cell2location done: {proportions.shape}, types={ct_names}")
    return proportions, ct_names


# ============================================================
# Result saving — same file-lock pattern as run_fair_benchmark.py
# ============================================================

def _load_results_locked(results_path):
    """Load results JSON with shared file lock."""
    if not results_path.exists():
        return []
    lock_path = results_path.with_suffix(".lock")
    with open(lock_path, "a+") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_SH)
        try:
            with open(results_path) as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, IOError):
            return []
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def _save_results_locked(results_path, new_results, datasets, methods):
    """Save results JSON with exclusive file lock, merging with existing."""
    lock_path = results_path.with_suffix(".lock")
    with open(lock_path, "a+") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            existing = []
            if results_path.exists():
                try:
                    with open(results_path) as f:
                        existing = json.load(f)
                    if not isinstance(existing, list):
                        existing = []
                except (json.JSONDecodeError, IOError):
                    existing = []

            current_combos = {(d, m) for d in datasets for m in methods}
            merged = [
                r for r in existing
                if (r.get("dataset"), r.get("method")) not in current_combos
            ]
            merged.extend(new_results)

            with open(results_path, "w") as f:
                json.dump(merged, f, indent=2)

            logger.info(f"  Saved {len(new_results)} results to {results_path} "
                        f"(total: {len(merged)})")
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


# ============================================================
# Startup logging
# ============================================================

def log_startup_info(dataset_name, methods):
    """Log reproducibility information at the start of a run."""
    logger.info("=" * 70)
    logger.info("STARTUP PROVENANCE LOG — cell2location/Stereoscope Benchmark")
    logger.info("=" * 70)

    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL
        ).decode().strip()
        logger.info(f"  Git commit: {git_hash}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.info("  Git commit: UNKNOWN")

    pkg_versions = {}
    for pkg_name in ["torch", "scvi", "cell2location", "scanpy", "anndata", "pyro"]:
        try:
            mod = __import__(pkg_name)
            pkg_versions[pkg_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            pkg_versions[pkg_name] = "NOT INSTALLED"
    logger.info(f"  Package versions: {pkg_versions}")

    cfg = DATASETS[dataset_name]
    processed_dir = cfg["processed_dir"]
    files_to_check = {
        "spatial_adata": processed_dir / "spatial_adata.h5ad",
        "reference_subset": processed_dir / "reference_subset.h5ad",
        "ground_truth": processed_dir / "ground_truth.csv",
    }
    for name, path in files_to_check.items():
        exists = path.exists()
        logger.info(f"  {name}: {path} [{'EXISTS' if exists else 'MISSING'}]")

    logger.info(f"  Dataset: {dataset_name}, K={cfg['K']}, "
                f"n_cells_per_location={cfg['n_cells_per_location']}")
    logger.info(f"  Methods: {methods}")
    logger.info("=" * 70)


# ============================================================
# Main runner
# ============================================================

def run_single_dataset(dataset_name, methods, device="cuda"):
    """Run all requested methods on one dataset and save results."""
    cfg = DATASETS[dataset_name]
    K = cfg["K"]
    processed_dir = cfg["processed_dir"]

    log_startup_info(dataset_name, methods)

    logger.info(f"\n{'='*70}")
    logger.info(f"CELL2LOC BENCHMARK: {dataset_name} (K={K} types)")
    logger.info(f"Target types: {cfg['target_types']}")
    logger.info(f"Methods: {methods}")
    logger.info(f"{'='*70}")

    if not processed_dir.exists():
        logger.error(f"Processed data not found: {processed_dir}")
        return []

    out_dir = RAW_OUTPUT_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    adata_st = load_spatial_data(dataset_name)
    adata_ref = load_reference(dataset_name)

    logger.info(f"  Spatial adata shape: {adata_st.shape}")
    logger.info(f"  Reference adata shape: {adata_ref.shape}")

    gt_csv = processed_dir / "ground_truth.csv"
    gt_df = pd.read_csv(str(gt_csv))
    gt_labels = gt_df["ground_truth"].values.astype(str)
    logger.info(f"  Ground truth: {len(gt_labels)} spots, "
                f"{len(set(gt_labels))} unique types")

    results = []

    for method in methods:
        logger.info(f"\n--- {method} on {dataset_name} ---")
        t0 = time.time()
        result = {"dataset": dataset_name, "method": method, "K": K}

        try:
            if method == "stereoscope":
                proportions, ct_names = run_stereoscope(
                    adata_st, adata_ref, cfg["ref_cell_type_key"]
                )
            elif method == "cell2location":
                proportions, ct_names = run_cell2location(
                    adata_st, adata_ref, cfg["ref_cell_type_key"],
                    n_cells_per_location=cfg["n_cells_per_location"],
                )
            else:
                raise ValueError(f"Unknown method: {method}")

            gt_eval = gt_labels

            # Compute metrics (direct label matching)
            metrics = compute_metrics(proportions, ct_names, gt_eval)
            result.update(metrics)
            result["status"] = "success"
            result["n_output_types"] = len(ct_names)
            result["output_types"] = ct_names
            result["matching"] = "direct"

            # Save proportions
            prop_df = pd.DataFrame(proportions, columns=ct_names)
            prop_df.to_csv(out_dir / f"{method}_proportions.csv", index=False)
            logger.info(f"  Saved: {out_dir / method}_proportions.csv")

            logger.info(f"  Results: F1={metrics['F1']:.4f} AUPRC={metrics['AUPRC']:.4f} "
                        f"ARI={metrics['ARI']:.4f} AMI={metrics['AMI']:.4f} "
                        f"Pearson={metrics['Pearson']:.4f} JSD={metrics['JSD']:.4f}")

            # Per-class metrics
            per_class_df = compute_per_class_metrics(proportions, ct_names, gt_eval)
            per_class_df["method"] = method
            per_class_df["dataset"] = dataset_name
            per_class_path = out_dir / f"{method}_per_class_metrics.csv"
            per_class_df.to_csv(per_class_path, index=False)
            logger.info(f"  Per-class F1 saved: {per_class_path}")
            for _, row in per_class_df.iterrows():
                logger.info(f"    {row['cell_type']:20s} F1={row['f1']:.3f} "
                            f"AUPRC={row['auprc']:.3f} ({row['count']:>5d} spots, {row['pct']:.1f}%)")

            # Evaluate on RCTD-filtered subset if mask exists
            rctd_mask_path = out_dir / "rctd_pixel_mask.npy"
            if rctd_mask_path.exists():
                rctd_mask = np.load(rctd_mask_path)
                if len(rctd_mask) == len(gt_labels):
                    subset_metrics = compute_metrics(
                        proportions[rctd_mask], ct_names, gt_labels[rctd_mask]
                    )
                    subset_result = dict(result)
                    subset_result["eval_set"] = "rctd_subset"
                    subset_result.update(subset_metrics)
                    results.append(subset_result)

        except Exception as e:
            logger.error(f"  FAILED: {e}", exc_info=True)
            result["status"] = "error"
            result["error"] = str(e)

        elapsed = time.time() - t0
        result["elapsed_seconds"] = round(elapsed, 1)
        result["eval_set"] = result.get("eval_set", "full")
        results.append(result)
        gc.collect()

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Cell2location and Stereoscope benchmark (full reference)")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=list(DATASETS.keys()))
    parser.add_argument("--methods", type=str, nargs="+", default=ALL_METHODS,
                        choices=ALL_METHODS)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    results = run_single_dataset(args.dataset, args.methods, args.device)

    if results:
        _save_results_locked(RESULTS_PATH, results, [args.dataset], args.methods)

    logger.info("\n" + "=" * 70)
    logger.info("DONE. Summary:")
    for r in results:
        if r.get("status") == "success":
            logger.info(f"  {r['method']:15s} | {r['dataset']:15s} | "
                        f"eval={r.get('eval_set','full'):12s} | "
                        f"F1={r.get('F1', 0):.4f} | AUPRC={r.get('AUPRC', 0):.4f}")
        else:
            logger.info(f"  {r['method']:15s} | {r['dataset']:15s} | "
                        f"STATUS={r.get('status', 'unknown')}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
