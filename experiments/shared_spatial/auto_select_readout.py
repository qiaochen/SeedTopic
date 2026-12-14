#!/usr/bin/env python3
"""Universal default (`simplex_sp6`) + optional label-free `auto_select` readout for SeedTopic (K + B).

Design:
  - Default (`auto_select=False`): returns the canonical universal `simplex_sp6` readout
    (posterior topic proportions theta[:, :K] with per-slide k=6 kNN spatial smoothing).
    Zero thresholds, zero branching, 100% universal across all simulations and real datasets.
  - Optional (`auto_select=True`): uses ONLY the trained posterior theta[:, :(K+B)] on the
    analyzed spot subset (zero ground-truth labels, zero retraining) to detect whether the
    comparison exhibits BOTH:
      1. Intact background compartment: median(theta_bg) >= 0.15
         (rules out background-depleted compartments such as pure tumor-vs-tumor KO contrasts,
         where dividing by theta_bg amplifies stromal/purity drift), AND
      2. Strong tissue-scale co-activation causing simplex-closure crowding:
         IQR(theta_bg) >= 0.15 AND PC1_var(log(theta_k / theta_bg)) >= 0.85
         (rules out balanced multi-program simulations and low-heterogeneity cohorts).
    When both hold, switches to the bounded background-conditioned probability
    `cond_k_sp6 = sp6(theta_k / (theta_k + theta_bg))` in (0, 1), removing simplex-closure
    crowding among co-activated programs without unbounded log-ratio tails.
"""
from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class ReadoutDecision:
    readout_name: str
    usage: np.ndarray
    median_bg: float
    iqr_bg: float
    pc1_alr: float
    reason: str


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


def compute_regime_diagnostics(theta: np.ndarray, n_seeded: int, subset_mask: np.ndarray | None = None) -> tuple[float, float, float]:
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


def select_seedtopic_readout(
    theta: np.ndarray,
    adata: ad.AnnData,
    n_seeded: int,
    auto_select: bool = False,
    subset_mask: np.ndarray | None = None,
    k_neighbors: int = 6,
    min_median_bg: float = 0.15,
    min_iqr_bg: float = 0.15,
    min_pc1_alr: float = 0.85,
) -> ReadoutDecision:
    """Return universal `simplex_sp6` by default, or auto-select `cond_k_sp6` when `auto_select=True`."""
    th = np.asarray(theta, dtype=np.float64)
    th_k = th[:, :n_seeded]
    th_bg = th[:, n_seeded:].sum(axis=1, keepdims=True)
    med_bg, iqr_bg, pc1_alr = compute_regime_diagnostics(th, n_seeded, subset_mask=subset_mask)

    if not auto_select:
        u = spatial_smooth_within_slide(th_k.astype(np.float32), adata, k=k_neighbors)
        return ReadoutDecision("simplex_sp6", u, med_bg, iqr_bg, pc1_alr, "default_universal")

    if med_bg < min_median_bg:
        u = spatial_smooth_within_slide(th_k.astype(np.float32), adata, k=k_neighbors)
        return ReadoutDecision("simplex_sp6", u, med_bg, iqr_bg, pc1_alr, f"bg_depleted(med_bg={med_bg:.3f}<{min_median_bg})")

    if iqr_bg >= min_iqr_bg and pc1_alr >= min_pc1_alr:
        cond = th_k / np.clip(th_k + th_bg, 1e-6, None)
        u = spatial_smooth_within_slide(cond.astype(np.float32), adata, k=k_neighbors)
        return ReadoutDecision(
            "cond_k_sp6", u, med_bg, iqr_bg, pc1_alr,
            f"coactivation_crowding(med_bg={med_bg:.3f},iqr_bg={iqr_bg:.3f},pc1={pc1_alr:.3f})",
        )

    u = spatial_smooth_within_slide(th_k.astype(np.float32), adata, k=k_neighbors)
    return ReadoutDecision(
        "simplex_sp6", u, med_bg, iqr_bg, pc1_alr,
        f"balanced_regime(iqr_bg={iqr_bg:.3f},pc1={pc1_alr:.3f})",
    )
