#!/usr/bin/env python3
"""Universal SeedTopic Readout & Background-Anchoring Ablation across ALL 5 Real Spatial GP Datasets.

Tests whether ONE single universal (non-conditional) SeedTopic configuration can excel across all 5
real spatial benchmarks simultaneously without scenario-dependent readout switching:
  Model A (`unseeded_bg`): Canonical SeedTopic with `log1p` z-scored prior + 1 unseeded `Background` topic.
    Readouts:
      1. `unseeded_simplex`     : theta[:, :K]
      2. `unseeded_alr`         : log(theta[:, :K]) - log(theta[:, bg])
      3. `unseeded_clr`         : log(theta[:, :K]) - mean_j log(theta[:, j])  (all K+1 topics)
      4. `unseeded_clr_sp6`     : within-slide k=6 spatial smoothing of `unseeded_clr`
      5. `unseeded_alr_sp6`     : within-slide k=6 spatial smoothing of `unseeded_alr`
      6. `unseeded_simplex_sp6` : within-slide k=6 spatial smoothing of `unseeded_simplex`
  Model B (`hk_bg`): Canonical SeedTopic with `log1p` z-scored prior + 1 **Housekeeping-Anchored `Background` topic**
    (seeded with top 50 most stably expressed non-pathway genes — highest mean/(std+eps) outside all seed sets,
    computed purely unsupervised from the expression matrix; zero labels, zero conditional logic).
    Readouts:
      7. `hk_simplex`           : theta[:, :K]
      8. `hk_alr`               : log(theta[:, :K]) - log(theta[:, bg])
      9. `hk_clr`               : log(theta[:, :K]) - mean_j log(theta[:, j])
     10. `hk_alr_sp6`           : within-slide k=6 spatial smoothing of `hk_alr`
     11. `hk_clr_sp6`           : within-slide k=6 spatial smoothing of `hk_clr`

Computes cross-dataset average rank across ALL 5 real datasets (`perturbmap`, `hcc_pd1`, `gbm`, `vhd_crc`,
`xenium_pf`) x (`full`, `drop50`) to select ONE universal winner by data alone.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import softmax as scipy_softmax
from scipy.stats import entropy as scipy_entropy

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb
import eval_gp_alr_all5 as alr5
import run_gbm_gp as gbm
import run_hcc_gp as hcc
import run_perturbmap_gp as pmap
import run_vhd_crc_gp as vhd
import run_xenium_pf_gp as xpf

OUT_ROOT = HERE / "results_universal_ablation"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("eval_gp_universal")


CANONICAL_HK_EXACT = {
    "ACTB", "GAPDH", "B2M", "EEF1A1", "TUBA1B", "TUBB", "H3F3B", "UBC",
    "PPIA", "OAZ1", "FTL", "FTH1", "HSP90AB1", "RACK1", "TMSB4X", "TMSB10",
    "EEF2", "EIF1", "FAU", "UBB", "UBA52", "HPRT1", "TBP", "GUSB", "YWHAZ",
}


def select_housekeeping_genes(
    X_dense: np.ndarray, var_names: list[str], seeds_dict: dict[str, dict], n_hk: int = 50
) -> list[str]:
    """Select up to `n_hk` canonical housekeeping/ribosomal non-seed genes (human/mouse case-insensitive),
    falling back to stably expressed non-seed genes on targeted panels lacking canonical HK genes."""
    seed_genes = {g for info in seeds_dict.values() for g in info["genes"]}
    non_seed = [i for i, g in enumerate(var_names) if g not in seed_genes]
    if len(non_seed) < 3:
        return []
    canon_idx = [
        i for i in non_seed
        if var_names[i].upper().startswith(("RPL", "RPS")) or var_names[i].upper() in CANONICAL_HK_EXACT
    ]
    cand_idx = canon_idx if len(canon_idx) >= 10 else non_seed
    lib = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_dense[:, cand_idx] / lib * 1e4)
    det_rate = (X_dense[:, cand_idx] > 0).mean(axis=0)
    mu = X_log.mean(axis=0)
    sd = X_log.std(axis=0)
    mask = det_rate >= 0.10
    if mask.sum() < min(n_hk, len(cand_idx)):
        mask = np.ones(len(cand_idx), dtype=bool)
    score = np.where(mask, mu / (sd + 0.1), -1e9)
    order = np.argsort(-score)[: min(n_hk, len(cand_idx))]
    return [var_names[cand_idx[i]] for i in order]


def spatial_smooth_within_slide(U: np.ndarray, adata: ad.AnnData, k: int = 6) -> np.ndarray:
    """Canonical k=6 spatial kNN average strictly within each tissue slide/sample."""
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    out = np.empty_like(U, dtype=np.float32)
    slide_col = next((c for c in ("slide", "sample", "sample_id", "library_id", "batch") if c in adata.obs.columns), None)
    if slide_col is not None:
        groups = adata.obs[slide_col].astype(str).to_numpy()
        for g in np.unique(groups):
            idx_g = np.where(groups == g)[0]
            c_g = coords[idx_g]
            k_eff = min(k + 1, len(idx_g))
            _, nn = cKDTree(c_g).query(c_g, k=k_eff, workers=1)
            if nn.ndim == 1:
                nn = nn[:, None]
            out[idx_g] = U[idx_g][nn].mean(axis=1).astype(np.float32)
    else:
        k_eff = min(k + 1, coords.shape[0])
        _, nn = cKDTree(coords).query(coords, k=k_eff, workers=1)
        if nn.ndim == 1:
            nn = nn[:, None]
        out[:] = U[nn].mean(axis=1).astype(np.float32)
    return out


def fit_and_extract_readouts(
    adata: ad.AnnData,
    seeds_dict: dict[str, dict],
    anchor_hk: bool,
    device: str = "cuda:0",
    n_epochs: int = gpb.CANONICAL_ST["n_epochs"],
) -> list[gpb.GPResult]:
    """Train ONE canonical SeedTopic (K+1) model and return all readout variants."""
    import torch
    from seededntm.experiment import preprocess_ST
    from experiments.run_seedtopic import compute_representation
    from experiments.benchmark_fair import run_rep_prior_ablation as rpa

    t0 = time.time()
    var_names = list(adata.var_names.astype(str))
    seeded_names = gpb.validate_seeds(seeds_dict, var_names)
    K_seeded = len(seeded_names)
    K_model = K_seeded + 1

    a = adata.copy()
    if sparse.issparse(a.X):
        X_dense = np.asarray(a.X.todense(), dtype=np.float32)
        a.X = a.X.tocsr().astype(np.float32)
    else:
        X_dense = np.asarray(a.X, dtype=np.float32)
        a.X = X_dense.copy()
    a.obsm["rna_count"] = X_dense

    seeds_full = {}
    for idx, pname in enumerate(seeded_names):
        glist = list(seeds_dict[pname]["genes"])
        seeds_full[pname] = {"features": glist, "genes": glist, "topic_index": idx}

    hk_genes = select_housekeeping_genes(X_dense, var_names, seeds_dict, n_hk=50) if anchor_hk else []
    seeds_for_rep = dict(seeds_full)
    if anchor_hk and len(hk_genes) >= 3:
        seeds_for_rep["Background"] = {"features": hk_genes, "genes": hk_genes, "topic_index": K_seeded}
        rep = compute_representation(a.X, np.array(var_names), seeds_for_rep, gpb.CANONICAL_ST["representation"], K_model)
    else:
        rep = compute_representation(a.X, np.array(var_names), seeds_full, gpb.CANONICAL_ST["representation"], K_seeded)
    a.obsm["seedtopic_input_rep"] = rep

    lib_p = np.maximum(X_dense.sum(axis=1, keepdims=True), 1.0)
    X_log_p = np.log1p(X_dense / lib_p * 1e4)
    g2i_p = {g: i for i, g in enumerate(var_names)}
    raw_s = np.zeros((a.n_obs, K_seeded), dtype=np.float64)
    for idx, pname in enumerate(seeded_names):
        fidx = [g2i_p[g] for g in seeds_full[pname]["genes"]]
        raw_s[:, idx] = X_log_p[:, fidx].mean(axis=1)
    z_s = (raw_s - raw_s.mean(axis=0, keepdims=True)) / np.maximum(raw_s.std(axis=0, keepdims=True), 1e-8)

    if anchor_hk and len(hk_genes) >= 3:
        hk_idx = [g2i_p[g] for g in hk_genes]
        hk_raw = X_log_p[:, hk_idx].mean(axis=1, keepdims=True)
        z_bg = (hk_raw - hk_raw.mean(axis=0, keepdims=True)) / np.maximum(hk_raw.std(axis=0, keepdims=True), 1e-8)
        seeds_full["Background"] = {"features": hk_genes, "genes": hk_genes, "topic_index": K_seeded}
    else:
        z_bg = np.zeros((a.n_obs, 1), dtype=np.float64)
        seeds_full["Background"] = {"features": [], "genes": [], "topic_index": K_seeded}

    z_all = np.hstack([z_s, z_bg])
    topic_prior = scipy_softmax(z_all / gpb.CANONICAL_ST["temperature"], axis=1)

    per_spot_ent = scipy_entropy(topic_prior, axis=1)
    max_ent = np.log(K_model)
    confidence = np.clip(1.0 - per_spot_ent / max_ent, 0.0, 1.0)
    alpha_np = (
        gpb.CANONICAL_ST["base_alpha"]
        * (gpb.CANONICAL_ST["floor"] + (1.0 - gpb.CANONICAL_ST["floor"]) * confidence)
    ).astype(np.float32)

    early_stop = a.n_obs >= gpb.CANONICAL_ST["early_stop_min_cells"]
    run_device = "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    tmp = Path(tempfile.mkdtemp(prefix="st_univ_"))
    try:
        seeds_json = tmp / "seeds.json"
        seeds_json.write_text(json.dumps(seeds_full))
        exp_data = preprocess_ST(
            adata=a, n_topics=K_model, input_rep=rep, out_counts=X_dense, out_normal=None,
            condition_feat_path=str(seeds_json), topic_prior=topic_prior.astype(np.float32),
        )
        df_topic = rpa.run_perspot_dirichlet(
            exp_data, K_model, str(tmp), alpha_np, run_device,
            early_stop=early_stop, n_epochs=int(n_epochs),
            batch_size=gpb.CANONICAL_ST["batch_size"], seed=gpb.CANONICAL_ST["seed"],
        )
        theta_raw = df_topic.to_numpy(dtype=np.float32)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rt = round(time.time() - t0, 2)
    eps = 1e-6
    log_all = np.log(np.clip(theta_raw, eps, None))
    log_k = log_all[:, :K_seeded]
    log_bg = log_all[:, K_seeded : K_seeded + 1]
    u_simplex = theta_raw[:, :K_seeded].astype(np.float32)
    u_alr = (log_k - log_bg).astype(np.float32)
    u_alr_half = (log_k - 0.5 * log_bg).astype(np.float32)
    z_logk = (log_k - log_k.mean(axis=0, keepdims=True)) / np.maximum(log_k.std(axis=0, keepdims=True), 1e-8)
    z_alr = (u_alr - u_alr.mean(axis=0, keepdims=True)) / np.maximum(u_alr.std(axis=0, keepdims=True), 1e-8)
    u_zmix = (0.5 * z_logk + 0.5 * z_alr).astype(np.float32)
    u_clr = (log_k - log_all.mean(axis=1, keepdims=True)).astype(np.float32)

    k_nn = int(gpb.CANONICAL_ST["k_neighbors"])
    u_simplex_sp6 = spatial_smooth_within_slide(u_simplex, adata, k=k_nn)
    u_alr_sp6 = spatial_smooth_within_slide(u_alr, adata, k=k_nn)
    u_alr_half_sp6 = spatial_smooth_within_slide(u_alr_half, adata, k=k_nn)
    u_zmix_sp6 = spatial_smooth_within_slide(u_zmix, adata, k=k_nn)
    u_clr_sp6 = spatial_smooth_within_slide(u_clr, adata, k=k_nn)

    prefix = "hk" if anchor_hk else "unseeded"
    beta_simplex = alr5._compute_beta(X_dense, u_simplex)
    variants = [
        (f"{prefix}_simplex", u_simplex, beta_simplex),
        (f"{prefix}_alr", u_alr, alr5._compute_beta(X_dense, u_alr)),
        (f"{prefix}_alr_half", u_alr_half, alr5._compute_beta(X_dense, u_alr_half)),
        (f"{prefix}_zmix", u_zmix, alr5._compute_beta(X_dense, u_zmix)),
        (f"{prefix}_clr", u_clr, alr5._compute_beta(X_dense, u_clr)),
        (f"{prefix}_simplex_sp6", u_simplex_sp6, beta_simplex),
        (f"{prefix}_alr_sp6", u_alr_sp6, alr5._compute_beta(X_dense, u_alr_sp6)),
        (f"{prefix}_alr_half_sp6", u_alr_half_sp6, alr5._compute_beta(X_dense, u_alr_half_sp6)),
        (f"{prefix}_zmix_sp6", u_zmix_sp6, alr5._compute_beta(X_dense, u_zmix_sp6)),
        (f"{prefix}_clr_sp6", u_clr_sp6, alr5._compute_beta(X_dense, u_clr_sp6)),
    ]
    return [
        gpb.GPResult(method=name, usage=U, loadings=B, program_names=seeded_names, runtime_s=rt, meta={"anchor_hk": anchor_hk})
        for name, U, B in variants
    ]


def write_summary(out_dir: Path) -> Path:
    datasets = [
        ("perturbmap", "Perturb-map (KO)", "mean_ko_auroc", "beta_auprc"),
        ("gbm", "Human GBM (Core)", "mean_core_vs_inf_auroc", "beta_auprc"),
        ("hcc_pd1", "HCC anti-PD-1 (Slide)", "mean_r_vs_nr_slide_auroc", "beta_auprc"),
        ("vhd_crc", "Visium HD CRC (All)", "mean_all_crc_vs_nat_auroc", "beta_auprc"),
        ("xenium_pf", "Xenium PF (Slide)", "mean_pf_slide_auroc", "beta_auprc"),
    ]
    lines = ["# Universal SeedTopic Readout & Housekeeping-Background Ablation (All 5 Real Datasets)\n"]
    # Collect full-task primary score matrix for universal cross-dataset average rank
    score_table: dict[str, dict[str, float]] = {}
    for task in ("full", "drop50"):
        lines.append(f"## Task: `{task}`\n")
        header = "| Variant | " + " | ".join(label for _, label, _, _ in datasets) + " | Mean Rank |"
        lines.append(header)
        lines.append("|" + "|".join(["---"] * (len(datasets) + 2)) + "|")
        ds_dfs = {}
        for ds, _, col, _ in datasets:
            p = out_dir / f"{ds}_{task}.json"
            if p.exists():
                ds_dfs[ds] = pd.DataFrame(json.loads(p.read_text())["rows"]).set_index("method")
        if not ds_dfs:
            continue
        methods = list(next(iter(ds_dfs.values())).index)
        ranks = {m: [] for m in methods}
        for ds, _, col, _ in datasets:
            if ds not in ds_dfs or col not in ds_dfs[ds].columns:
                continue
            s = ds_dfs[ds][col].rank(ascending=False)
            for m in methods:
                if m in s.index and pd.notna(s[m]):
                    ranks[m].append(float(s[m]))
        order = sorted(methods, key=lambda m: float(np.mean(ranks[m])) if ranks[m] else 999.0)
        for m in order:
            cells = []
            for ds, _, col, bcol in datasets:
                if ds in ds_dfs and m in ds_dfs[ds].index and col in ds_dfs[ds].columns:
                    v = float(ds_dfs[ds].loc[m, col])
                    if task == "drop50" and bcol in ds_dfs[ds].columns:
                        bv = float(ds_dfs[ds].loc[m, bcol])
                        cells.append(f"{v:.3f} (b={bv:.3f})")
                    else:
                        cells.append(f"{v:.3f}")
                else:
                    cells.append("—")
            mr = f"{np.mean(ranks[m]):.2f}" if ranks[m] else "—"
            lines.append(f"| `{m}` | " + " | ".join(cells) + f" | {mr} |")
        lines.append("")

    md = out_dir / "UNIVERSAL_ABLATION.md"
    md.write_text("\n".join(lines) + "\n")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["perturbmap", "hcc_pd1", "gbm", "vhd_crc", "xenium_pf"])
    ap.add_argument("--tasks", nargs="+", default=["full", "drop50"])
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        if ds == "perturbmap":
            adata, hm = pmap.load_perturbmap_adata(n_hvg=2000)
            build_fn, eval_fn = pmap.build_seeds, pmap.evaluate_perturbmap
        elif ds == "hcc_pd1":
            adata, hm = hcc.load_hcc_adata(n_hvg=2000)
            build_fn, eval_fn = hcc.build_seeds, hcc.evaluate_hcc
        elif ds == "gbm":
            adata, hm = gbm.load_gbm_adata(n_hvg=2000)
            build_fn, eval_fn = gbm.build_seeds, gbm.evaluate_gbm
        elif ds == "vhd_crc":
            adata, hm = vhd.load_vhd_crc_adata(bins_per_sample=10_000, n_hvg=2000)
            build_fn, eval_fn = vhd.build_seeds, vhd.evaluate_vhd_crc
        elif ds == "xenium_pf":
            adata, hm = xpf.load_xenium_pf_adata(cells_per_sample=1500)
            build_fn, eval_fn = xpf.build_seeds, xpf.evaluate_xenium_pf
        else:
            raise ValueError(ds)

        for task in a.tasks:
            seeds_obs, heldout = build_fn(hm, task=task, seed=0)
            logger.info("=== %s / %s (shape=%s) ===", ds, task, adata.shape)
            rows = []
            for anchor_hk in (False, True):
                results = fit_and_extract_readouts(adata, seeds_obs, anchor_hk=anchor_hk, device=a.device)
                for res in results:
                    rows.append(eval_fn(res, adata, seeds_obs, heldout, task=task))
            mpath = a.out / f"{ds}_{task}.json"
            mpath.write_text(json.dumps({
                "dataset": ds, "task": task, "shape": list(adata.shape),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows,
            }, indent=2))
            md = write_summary(a.out)
            logger.info("Updated %s and %s", mpath, md)


if __name__ == "__main__":
    main()
