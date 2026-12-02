"""Shared configuration and helpers for the CRC P2 whole-section cell-level benchmark.

Inputs (from experiments/OneDrive_1_02-12-2026.zip, extracted to data/raw/):
  sr_d8_P2_cells.h5ad   Visium HD section P2, Space Ranger cell segmentation (sr_rule_d8), raw counts
  paired_merged.h5ad    Flex scRNA-seq atlas (5 patients, CRC + NAT), Level1 / Level2 labels, raw counts

Cell types: K = 3 compartments (Epithelial, Immune, Stromal), built from the clean Level2 types of
the matched patient (COMPARTMENTS and the clean-type filter below). Every segmented cell is annotated by every method. There is no cell-level ground truth, so
evaluation is label-free (see evaluate.py).
"""

import hashlib
import json
import logging
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent

RAW_DIR = EXP_DIR / "data" / "raw"
SPATIAL_RAW = RAW_DIR / "sr_d8_P2_cells.h5ad"
REFERENCE_RAW = RAW_DIR / "paired_merged.h5ad"

DATASET = "crc_p2_cells"
PROCESSED_DIR = EXP_DIR / "data" / "processed" / DATASET
SPATIAL_PATH = PROCESSED_DIR / "spatial_adata.h5ad"
REFERENCE_PATH = PROCESSED_DIR / "reference_subset.h5ad"
SEEDS_PATH = PROCESSED_DIR / "seeds.json"
SEEDS_REFFREE_PATH = PROCESSED_DIR / "seeds_leiden_chatgpt.json"
PROVENANCE_PATH = PROCESSED_DIR / "provenance.json"

OUT_DIR = EXP_DIR / "outputs"
PROP_DIR = OUT_DIR / "proportions"
RESULT_DIR = OUT_DIR / "results"
ARTIFACT_DIR = OUT_DIR / "method_artifacts"
EVAL_DIR = OUT_DIR / "eval"
REFFREE_WORK_DIR = OUT_DIR / "reffree_annotation"
LOG_DIR = EXP_DIR / "logs"

# Reference selection: matched patient; clean Level2 types assigned to three compartments.
REF_SAMPLE_COL = "flex_sample"
REF_SAMPLE = "P2CRC"
REF_LABEL_COL = "Level2"
REF_LINEAGE_COL = "Level1"
CELL_TYPE_KEY = "Cluster"
# QC_Filtered / Unknown III (SM) as in the original CRC seed pipeline.
EXCLUDED_TYPES = ["QC_Filtered", "Unknown III (SM)"]
# Expected compartment of every Level2 type (by cell-type identity). "Epithelial" is the Level2 label.
COMPARTMENTS = {
    "Epithelial": ["Tumor I", "Tumor II", "Tumor III", "Tumor IV", "Tumor V", "Enterocyte", "Goblet",
                   "Tuft", "Neuroendocrine", "Epithelial"],
    "Immune": ["CD4 T cell", "CD8 T cell", "NK", "Mature B", "Memory B", "Plasma", "Proliferating Immune II",
               "Macrophage", "Proliferating Macrophages", "Mast", "Neutrophil", "cDC I", "mRegDC", "pDC"],
    "Stromal": ["CAF", "Fibroblast", "Myofibroblast", "Proliferating Fibroblast", "Vascular Fibroblast",
                "Pericytes", "Adipocyte", "Endothelial", "Lymphatic Endothelial", "Smooth Muscle",
                "SM Stress Response", "vSM", "Enteric Glial"],
}
LEVEL2_TO_COMPARTMENT = {l2: comp for comp, l2s in COMPARTMENTS.items() for l2 in l2s}
# Level1 lineage compartments; Neuronal (glia + neuroendocrine) carries no compartment information.
LEVEL1_TO_COMPARTMENT = {"Tumor": "Epithelial", "Intestinal Epithelial": "Epithelial",
                         "T": "Immune", "B": "Immune", "Myeloid": "Immune",
                         "Fibroblast": "Stromal", "Smooth Muscle": "Stromal", "Endothelial": "Stromal"}
# Clean-type filter: canonical compartment markers scored per cell (sc.tl.score_genes, log-normalised).
# A Level2 type is kept if its mean-score call equals its expected compartment, the margin to the
# runner-up is >= CLEAN_MIN_MARGIN, and >= CLEAN_MIN_AGREEMENT of its cells individually agree.
COMPARTMENT_MARKERS = {
    "Epithelial": ["EPCAM", "KRT8", "KRT19", "KRT20", "CDH1"],
    "Immune": ["PTPRC", "CD3E", "CD79A", "LYZ", "CD68", "JCHAIN"],
    "Stromal": ["COL1A1", "COL1A2", "DCN", "ACTA2", "DES", "MYH11", "PECAM1", "VWF"],
}
CLEAN_MIN_MARGIN = 0.3
CLEAN_MIN_AGREEMENT = 0.6
MIN_TYPE_CELLS = 10
N_HVG = 5000
N_SEED_GENES = 20

NAMED_METHODS = [
    "flashdeconv", "rctd", "cell2location", "stereoscope", "marker_scoring",
    "seedtopic", "seedtopic_blend", "seedtopic_reffree",
    "seedtopic_es", "seedtopic_blend_es", "seedtopic_reffree_es",
]
# Plain seedtopic* methods train the full n_epochs; *_es use the canonical size-based early stop.
SEEDTOPIC_ES_METHODS = ["seedtopic_es", "seedtopic_blend_es", "seedtopic_reffree_es"]
UNNAMED_METHODS = ["stamp"]
ALL_METHODS = NAMED_METHODS + UNNAMED_METHODS

METHOD_LABELS = {
    "flashdeconv": "FlashDeconv",
    "rctd": "RCTD",
    "cell2location": "Cell2Location",
    "stereoscope": "Stereoscope",
    "marker_scoring": "MarkerScore",
    "stamp": "STAMP",
    "seedtopic_blend": "SeedTopic+blend",
    "seedtopic": "SeedTopic (topic-only)",
    "seedtopic_reffree": "SeedTopic (ref-free)",
    "seedtopic_blend_es": "SeedTopic+blend (early stop)",
    "seedtopic_es": "SeedTopic (topic-only, early stop)",
    "seedtopic_reffree_es": "SeedTopic (ref-free, early stop)",
}


def get_logger(name):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(name)


def git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL
        ).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "UNKNOWN"


def package_versions(names):
    out = {}
    for name in names:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name] = "NOT INSTALLED"
    return out


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_seeds(path):
    with open(path) as f:
        return json.load(f)


def target_types_from_seeds(seeds):
    """Cell-type names ordered by topic_index (never by dict order)."""
    K = len(seeds)
    names = [None] * K
    for name, info in seeds.items():
        idx = info["topic_index"]
        assert 0 <= idx < K and names[idx] is None, f"Bad/duplicate topic_index {idx} for {name}"
        names[idx] = name
    return names


def load_target_types():
    return target_types_from_seeds(load_seeds(SEEDS_PATH))


def type_collapse_problems(seeds, target_types, var_names, min_genes=3):
    """Return a list of problems; empty means every expected type has >= min_genes valid seeds."""
    var_set = set(var_names)
    problems = []
    for ct in target_types:
        if ct not in seeds:
            problems.append(f"{ct}: missing from seeds")
            continue
        genes = seeds[ct].get("features", [])
        missing = [g for g in genes if g not in var_set]
        if missing:
            problems.append(f"{ct}: seed genes not in spatial var_names: {missing}")
        if len(genes) < min_genes:
            problems.append(f"{ct}: only {len(genes)} seed genes (< {min_genes})")
    extra = sorted(set(seeds) - set(target_types))
    if extra:
        problems.append(f"unexpected seed types: {extra}")
    return problems


def compartment_scores(adata):
    """Per-cell compartment marker scores (DataFrame, cells x compartments) on a normalised copy."""
    import scanpy as sc
    tmp = adata.copy()
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    for comp, genes in COMPARTMENT_MARKERS.items():
        missing = [g for g in genes if g not in tmp.var_names]
        assert not missing, f"compartment markers missing from reference: {missing}"
        sc.tl.score_genes(tmp, genes, score_name=comp, random_state=0)
    return tmp.obs[list(COMPARTMENT_MARKERS)].copy()


def compartment_table(scores, labels):
    """Per label: mean scores, call, margin to runner-up, fraction of cells agreeing with the call."""
    comps = list(COMPARTMENT_MARKERS)
    labels = pd.Series(np.asarray(labels).astype(str), index=scores.index)
    d = scores.groupby(labels.values).mean()
    d["n_cells"] = labels.value_counts()
    top2 = np.sort(d[comps].values, axis=1)
    d["call"] = d[comps].idxmax(axis=1)
    d["margin"] = top2[:, -1] - top2[:, -2]
    cell_call = scores.idxmax(axis=1).values
    d["cell_agreement"] = [(cell_call[(labels == t).values] == d.loc[t, "call"]).mean() for t in d.index]
    return d.sort_values(["call", "n_cells"], ascending=[True, False])


def validate_proportions(method, proportions, columns, n_cells, target_types, named=True):
    assert proportions.shape[0] == n_cells, (
        f"{method}: {proportions.shape[0]} rows, expected {n_cells} (all cells)")
    assert proportions.shape[1] == len(target_types), (
        f"{method}: {proportions.shape[1]} columns, expected K={len(target_types)}")
    if named:
        assert list(columns) == list(target_types), (
            f"{method}: columns {list(columns)} != target types {list(target_types)}")
    assert np.isfinite(proportions).all(), f"{method}: NaN/Inf in proportions"
    assert (proportions >= -1e-6).all(), f"{method}: negative proportions"
    dev = np.abs(proportions.sum(axis=1) - 1.0)
    assert (dev <= 0.05).all(), f"{method}: {(dev > 0.05).sum()} rows do not sum to 1 (max dev {dev.max():.4f})"


def reorder_columns(proportions, columns, target_types):
    col_idx = {c: i for i, c in enumerate(columns)}
    missing = [t for t in target_types if t not in col_idx]
    assert not missing, f"Output is missing cell types: {missing}"
    return proportions[:, [col_idx[t] for t in target_types]]


def save_proportions(method, proportions, columns, cell_ids):
    PROP_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(proportions, columns=columns, index=pd.Index(cell_ids, name="cell_id"))
    path = PROP_DIR / f"{method}_proportions.csv"
    df.to_csv(path)
    return path


def load_proportions(method):
    path = PROP_DIR / f"{method}_proportions.csv"
    df = pd.read_csv(path, index_col="cell_id")
    df.index = df.index.astype(str)
    return df


def save_result(method, payload):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_DIR / f"{method}.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)
