#!/usr/bin/env python3
"""Exposure-ready spatial activity readouts for SeedTopic (K + B).

Public readout modes (`readout` parameter):
  - `"proportion"` (default): Canonical universal posterior topic proportion
    `theta[:, :K]` with per-slide k=6 kNN spatial smoothing. Zero thresholds,
    zero branching, 100% universal across all simulations and real cohorts.
  - `"bg_normalized"`: Bounded background-normalized activation
    `theta_k / (theta_k + theta_bg)` in `(0, 1)` with per-slide k=6 kNN spatial
    smoothing. Isolates each program/pathway against tissue background to remove
    simplex-closure crowding during multi-program co-activation.
  - `"auto"`: Label-free adaptive readout that inspects only the trained posterior
    `theta[:, :(K+B)]` on the analyzed spots (zero labels, zero retraining):
      1. Intact normal-tissue background: `median(theta_bg) >= 0.15`
         (excludes within-compartment contrasts lacking normal parenchyma, e.g.
         tumor-vs-tumor perturbations where background reflects stromal purity), AND
      2. Tissue-scale co-activation crowding:
         `IQR(theta_bg) >= 0.15` AND `PC1_var(log(theta_k / theta_bg)) >= 0.85`
         (excludes balanced multi-niche tissues and homogeneous patient cohorts).
    Selects `"bg_normalized"` when both hold, and `"proportion"` otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import anndata as ad
import numpy as np
from scipy.spatial import cKDTree

ReadoutMode = Literal["proportion", "bg_normalized", "auto"]
ResolvedReadout = Literal["proportion", "bg_normalized"]


@dataclass
class ReadoutDecision:
    readout: ResolvedReadout
    usage: np.ndarray
    median_bg: float
    iqr_bg: float
    pc1_alr: float
    regime: str


def spatial_smooth_within_slide(U: np.ndarray, adata: ad.AnnData, k: int = 6) -> np.ndarray:
    """Canonical per-slide k=6 kNN spatial smoothing (zero cross-slide edges)."""
    U = np.asarray(U, dtype=np.float32)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    slide_col = "slide" if "slide" in adata.obs.columns else ("sample" if "sample" in adata.obs.columns else None)
    slides = adata.obs[slide_col].astype(str).to_numpy() if slide_col else np.zeros(adata.n_obs, dtype=str)
    out = np.empty_like(U)
    for s in np.unique(slides):
        idx = np.where(slides == s)[0]
        if len(idx) <= 1:
            out[idx] = U[idx]
            continue
        k_eff = min(k, len(idx) - 1)
        _, nn = cKDTree(coords[idx]).query(coords[idx], k=k_eff + 1)
        out[idx] = U[idx[nn]].mean(axis=1)
    return out


def compute_regime_diagnostics(
    theta: np.ndarray,
    n_seeded: int,
    subset_mask: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Compute label-free (median_bg, iqr_bg, pc1_alr) from trained posterior theta [N, K + B]."""
    th = np.asarray(theta, dtype=np.float64)
    if subset_mask is not None:
        th = th[np.asarray(subset_mask, dtype=bool)]
    th_k = th[:, :n_seeded]
    th_bg = th[:, n_seeded:].sum(axis=1)
    med_bg = float(np.median(th_bg))
    iqr_bg = float(np.quantile(th_bg, 0.75) - np.quantile(th_bg, 0.25))
    log_alr = np.log(np.clip(th_k, 1e-6, None)) - np.log(np.clip(th_bg[:, None], 1e-6, None))
    Xc = log_alr - log_alr.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    pc1_alr = float((sv[0] ** 2) / max(float((sv**2).sum()), 1e-12))
    return med_bg, iqr_bg, pc1_alr


def compute_seedtopic_readout(
    theta: np.ndarray,
    adata: ad.AnnData,
    n_seeded: int,
    readout: ReadoutMode = "proportion",
    subset_mask: np.ndarray | None = None,
    k_neighbors: int = 6,
    min_median_bg: float = 0.15,
    min_iqr_bg: float = 0.15,
    min_pc1_alr: float = 0.85,
) -> ReadoutDecision:
    """Compute SeedTopic spatial activity readout (`"proportion"`, `"bg_normalized"`, or `"auto"`)."""
    if readout not in ("proportion", "bg_normalized", "auto"):
        raise ValueError(f"Unsupported readout={readout!r}; expected 'proportion', 'bg_normalized', or 'auto'.")

    th = np.asarray(theta, dtype=np.float64)
    th_k = th[:, :n_seeded]
    th_bg = th[:, n_seeded:].sum(axis=1, keepdims=True)
    med_bg, iqr_bg, pc1_alr = compute_regime_diagnostics(th, n_seeded, subset_mask=subset_mask)

    if readout == "proportion":
        u = spatial_smooth_within_slide(th_k.astype(np.float32), adata, k=k_neighbors)
        return ReadoutDecision("proportion", u, med_bg, iqr_bg, pc1_alr, "explicit_proportion")

    if readout == "bg_normalized":
        cond = th_k / np.clip(th_k + th_bg, 1e-6, None)
        u = spatial_smooth_within_slide(cond.astype(np.float32), adata, k=k_neighbors)
        return ReadoutDecision("bg_normalized", u, med_bg, iqr_bg, pc1_alr, "explicit_bg_normalized")

    # readout == "auto"
    if med_bg < min_median_bg:
        u = spatial_smooth_within_slide(th_k.astype(np.float32), adata, k=k_neighbors)
        return ReadoutDecision(
            "proportion", u, med_bg, iqr_bg, pc1_alr,
            f"within_compartment(med_bg={med_bg:.3f}<{min_median_bg})",
        )

    if iqr_bg >= min_iqr_bg and pc1_alr >= min_pc1_alr:
        cond = th_k / np.clip(th_k + th_bg, 1e-6, None)
        u = spatial_smooth_within_slide(cond.astype(np.float32), adata, k=k_neighbors)
        return ReadoutDecision(
            "bg_normalized", u, med_bg, iqr_bg, pc1_alr,
            f"coactivation_crowding(med_bg={med_bg:.3f},iqr_bg={iqr_bg:.3f},pc1={pc1_alr:.3f})",
        )

    u = spatial_smooth_within_slide(th_k.astype(np.float32), adata, k=k_neighbors)
    return ReadoutDecision(
        "proportion", u, med_bg, iqr_bg, pc1_alr,
        f"balanced_multiniche(iqr_bg={iqr_bg:.3f},pc1={pc1_alr:.3f})",
    )


select_seedtopic_readout = compute_seedtopic_readout
