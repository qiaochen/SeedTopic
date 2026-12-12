"""Shared, benchmark-agnostic spatial transcriptomics utilities.

Strictly contains ONLY dataset-level raw-count loaders and generic evaluation-level
metrics shared between:
  - `experiments/gene_programs/` (Spatial Gene Programs — MSigDB Hallmarks)
  - `experiments/pathways/`      (Signaling Pathway Activity — PROGENy 14 signed pathways)

Never place gene-program-specific or pathway-specific logic here.
"""
from .visium_loaders import (
    GBM_PAIRED_PATIENTS,
    GBM_SLIDE_META,
    load_gbm_raw,
    load_hcc_pd1_raw,
    load_perturbmap_raw,
)
from .metrics import (
    eval_gene_level_heldout,
    eval_patient_slide_auroc,
    eval_spot_binary_auroc,
)

__all__ = [
    "GBM_PAIRED_PATIENTS",
    "GBM_SLIDE_META",
    "load_perturbmap_raw",
    "load_hcc_pd1_raw",
    "load_gbm_raw",
    "eval_gene_level_heldout",
    "eval_patient_slide_auroc",
    "eval_spot_binary_auroc",
]
