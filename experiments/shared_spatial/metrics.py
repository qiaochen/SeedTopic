"""Benchmark-agnostic evaluation helpers explicitly organized by evaluation level.

Every metric belongs to one of three non-overlapping evaluation levels:
  1. Spot / cell level   (`eval_spot_binary_auroc`)
  2. Patient / slide level (`eval_patient_slide_auroc`) — zero spot pseudoreplication
  3. Gene level          (`eval_gene_level_heldout`)    — held-out target recovery on non-seed genes
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score


def eval_spot_binary_auroc(scores: np.ndarray, y_binary: np.ndarray) -> float:
    """Spot/cell-level binary AUROC."""
    if len(np.unique(y_binary)) < 2 or np.std(scores) == 0:
        return float("nan")
    return float(roc_auc_score(y_binary, scores))


def eval_patient_slide_auroc(
    scores: np.ndarray, slide_ids: np.ndarray, y_spot_binary: np.ndarray
) -> float:
    """Patient/slide-level AUROC (averages spot scores per slide first — zero pseudoreplication)."""
    s_means, s_labels = [], []
    for s in sorted(np.unique(slide_ids)):
        m = slide_ids == s
        s_means.append(float(np.mean(scores[m])))
        s_labels.append(int(y_spot_binary[m][0]))
    if len(np.unique(s_labels)) < 2 or np.std(s_means) == 0:
        return float("nan")
    return float(roc_auc_score(s_labels, s_means))


def eval_gene_level_heldout(
    loadings: np.ndarray | None,
    feature_names: list[str],
    var_names: list[str],
    seeds_obs: dict[str, dict],
    heldout: dict[str, list[str]],
    target_names: list[str],
) -> dict[str, float]:
    """Gene-level recovery of withheld target genes among all non-seed candidate genes."""
    if loadings is None:
        return {"beta_auprc": float("nan"), "beta_ndcg": float("nan"), "beta_recall20": float("nan")}
    B = np.asarray(loadings, dtype=np.float64)
    p2i = {p: i for i, p in enumerate(feature_names)}
    g2i = {g: i for i, g in enumerate(var_names)}
    G = len(var_names)
    aps, ndcgs, recs = [], [], []
    for name in target_names:
        if name not in p2i:
            continue
        k = p2i[name]
        s_set = {g2i[g] for g in seeds_obs[name]["genes"] if g in g2i}
        h_set = {g2i[g] for g in heldout.get(name, []) if g in g2i}
        if not h_set:
            continue
        cand = np.array([g for g in range(G) if g not in s_set], dtype=int)
        y_true = np.array([1 if g in h_set else 0 for g in cand], dtype=int)
        sc_v = B[k, cand]
        if y_true.sum() > 0 and np.isfinite(sc_v).all() and np.std(sc_v) > 0:
            aps.append(float(average_precision_score(y_true, sc_v)))
            ndcgs.append(float(ndcg_score(y_true[None, :], sc_v[None, :], k=50)))
            recs.append(float(y_true[np.argsort(-sc_v)[:20]].sum() / y_true.sum()))
    return {
        "beta_auprc": float(np.mean(aps)) if aps else float("nan"),
        "beta_ndcg": float(np.mean(ndcgs)) if ndcgs else float("nan"),
        "beta_recall20": float(np.mean(recs)) if recs else float("nan"),
    }
