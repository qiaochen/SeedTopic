"""Clean user-facing workflow API for SeedTopic (cell typing, hybrid reference blend, and spatial CCC).

Delegates directly to the verified canonical SeedTopic implementations without modifying core `seededntm/`.
All canonical hyperparameters are applied by default.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "experiments" / "cellpair")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _ordered_topic_names(seeds: dict[str, dict[str, Any]]) -> list[str]:
    names = [None] * len(seeds)
    for name, info in seeds.items():
        names[info["topic_index"]] = name
    return names


def derive_ref_seeds(
    ref_adata,
    spatial_adata,
    cell_type_key: str = "Cluster",
    top_n_genes: int = 20,
) -> dict[str, dict[str, Any]]:
    """Derive reference-based cell-type seed genes using Yanai tau^2-weighted Wilcoxon DE.

    Ranks genes restricted to `spatial_adata.var_names` by:
        score(k, g) = max(z_wilcoxon(k, g), 0) * tau(g)^2 * w_rel(k, g)
    where `tau(g) in [0, 1]` is the Yanai tissue-specificity index across the K reference
    cell types (suppressing pan-lineage/ubiquitous genes that otherwise inflate topic priors),
    and `w_rel(k, g) = 1.0` if `mu[k, g] >= 0.8 * max_j mu[j, g]` else `0.1`.
    100% parameter-free and uses zero spatial labels (zero leakage).
    """
    import scanpy as sc
    from scipy import sparse

    sp_set = set(str(g) for g in spatial_adata.var_names)
    shared = [str(g) for g in ref_adata.var_names if str(g) in sp_set]
    ref = ref_adata[:, shared].copy()
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)

    types = sorted(ref.obs[cell_type_key].astype(str).unique().tolist())
    K, G = len(types), len(shared)
    X_r = ref.X.tocsr() if sparse.issparse(ref.X) else sparse.csr_matrix(ref.X)
    labels = ref.obs[cell_type_key].astype(str).values
    mu = np.zeros((K, G), dtype=np.float64)
    for k, ct in enumerate(types):
        mu[k] = np.asarray(X_r[labels == ct].mean(axis=0)).ravel()

    mu_max = mu.max(axis=0) + 1e-8
    tau = np.sum(1.0 - mu / mu_max[None, :], axis=0) / max(1, K - 1)
    rel_expr = mu / mu_max[None, :]

    ref.obs[cell_type_key] = ref.obs[cell_type_key].astype("category")
    sc.tl.rank_genes_groups(ref, groupby=cell_type_key, method="wilcoxon", n_genes=G)
    g2i = {g: i for i, g in enumerate(shared)}
    zmat = np.zeros((K, G), dtype=np.float64)
    for k, ct in enumerate(types):
        names = ref.uns["rank_genes_groups"]["names"][ct]
        scores = ref.uns["rank_genes_groups"]["scores"][ct]
        for g, s in zip(names, scores):
            zmat[k, g2i[str(g)]] = max(0.0, float(s))

    seeds: dict[str, dict[str, Any]] = {}
    for k, ct in enumerate(types):
        w_rel = np.where(rel_expr[k] >= 0.8, 1.0, 0.1)
        sv = zmat[k] * (tau ** 2) * w_rel
        feats = [shared[i] for i in np.argsort(-sv)[:top_n_genes]]
        assert len(feats) >= 3, f"Type collapse for {ct}: only {len(feats)} seed genes"
        seeds[ct] = {"features": feats, "topic_index": k}
    return seeds


def derive_reffree_seeds(
    adata,
    target_types: list[str],
    tissue_desc: str,
    top_n_genes: int = 20,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Derive reference-free cell-type seed genes using the default Seed-Derivation Agent (v4.1).

    100% reference-free (uses only `adata` raw counts, target cell-type names, and tissue context):
      - Targeted single-cell panels (`n_vars <= 600`): auto-tuned Leiden over-clustering ->
        two-pass LLM cluster-to-type annotation -> grouped Wilcoxon DE + anchor recovery.
      - Whole-transcriptome spatial data (`n_vars > 600`): multi-res Leiden context ->
        organ-agnostic LLM canonical anchors -> margin-purified spot expansion ->
        cross-lineage de-contamination -> KxK diagnostic audit & LLM Critic QC.

    Returns `(seeds_dict, trace_dict)` ready for `fit_celltypes(adata, seeds_dict, mode="seedtopic_reffree")`.
    """
    from experiments.reffree_seed_agent import seed_agent as sa

    var_names = [str(g) for g in adata.var_names]
    var_set = set(var_names)

    if adata.n_vars <= 600:
        refined_seeds, trace = sa.run_targeted_panel_pipeline(
            adata=adata,
            target_types=list(target_types),
            tissue_desc=tissue_desc,
            top_n_genes=top_n_genes,
            seed=seed,
        )
    else:
        cluster_de = sa.explore_multires_leiden_wt(adata, resolutions=(0.6, 1.5), seed=seed)
        anchor_info = sa.propose_anchors_wt(list(target_types), tissue_desc, var_names, cluster_de)
        X_log = sa.compute_log1p_cp10k(adata)
        init_seeds, cand_tables, diag_before, purified_masks = sa.expand_and_purify_seeds(
            X_log=X_log, var_names=var_names, target_types=list(target_types),
            anchor_info=anchor_info, top_n_genes=top_n_genes,
        )
        warnings_before, summary_before = sa.build_diagnostic_report(
            list(target_types), init_seeds, diag_before, anchor_info
        )
        refined_seeds, critic_log = sa.critic_refine_seeds(
            target_types=list(target_types), tissue_desc=tissue_desc,
            seeds=init_seeds, candidate_tables=cand_tables,
            warnings_list=warnings_before, var_set=var_set, top_n_genes=top_n_genes,
        )
        purified_means = np.vstack([X_log[purified_masks[ct]].mean(axis=0) for ct in target_types])
        diag_after = sa.compute_diagnostic_matrix(purified_means, var_names, list(target_types), refined_seeds)
        _, summary_after = sa.build_diagnostic_report(list(target_types), refined_seeds, diag_after, anchor_info)
        trace = {
            "agent_version": "v4.1",
            "regime": "B_whole_transcriptome_anchor_purified",
            "diagnostics_before": summary_before,
            "diagnostics_after": summary_after,
            "critic_edits": critic_log,
        }

    seeds_dict = {
        ct: {"features": refined_seeds[ct], "topic_index": idx}
        for idx, ct in enumerate(target_types)
    }
    return seeds_dict, trace


def fit_celltypes(
    adata,
    seeds: dict[str, dict[str, Any]] | str | Path,
    device: str = "cuda",
    mode: str = "seedtopic",
    prior_type: str | None = None,
    sgcn_alpha: float | None = None,
    n_bg: int | None = None,
    smooth_theta: bool | None = None,
    n_epochs: int = 800,
    batch_size: int = 8192,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Fit canonical SeedTopic for spatial cell typing / deconvolution.

    Universal cross-dataset #1 mode defaults (from 4-dataset deconvolution sweep):
      - `mode="seedtopic"`         : `log1p_mean`, `sgcn_alpha=0.2`, `n_bg=0`, `smooth_theta=False`
      - `mode="seedtopic_blend"`   : `log1p_mean`, `sgcn_alpha=0.2`, `n_bg=3` (`bg_logit="auto"`), `smooth_theta=False`
      - `mode="seedtopic_reffree"` : `log1p_mean`, `sgcn_alpha=0.0`, `n_bg=0`, `smooth_theta=False`

    Returns `(proportions, cell_type_names)` projected onto the K-type simplex `(n_obs, K)`.
    """
    import torch
    from scipy.sparse import issparse
    from scipy.stats import entropy

    from experiments.benchmark_fair.run_deconv_settings_sweep import (
        apply_sgcn,
        augment_seeds_with_bg,
        build_knn_row_stochastic,
        compute_log1p_cp10k,
        compute_sweep_topic_prior,
        project_to_k_simplex,
        smooth_proportions_knn,
    )
    from experiments.benchmark_fair.run_fair_benchmark import DECONV_MODE_DEFAULTS
    from experiments.benchmark_fair.run_rep_prior_ablation import run_perspot_dirichlet
    from experiments.run_seedtopic import compute_representation
    from seededntm.experiment import preprocess_ST

    if mode not in DECONV_MODE_DEFAULTS:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {sorted(DECONV_MODE_DEFAULTS)}")
    mcfg = DECONV_MODE_DEFAULTS[mode]
    eff_prior = prior_type if prior_type is not None else mcfg["prior_type"]
    eff_sgcn = float(sgcn_alpha if sgcn_alpha is not None else mcfg["sgcn_alpha"])
    eff_nbg = int(n_bg if n_bg is not None else mcfg["n_bg"])
    eff_smooth = bool(smooth_theta if smooth_theta is not None else mcfg["smooth_theta"])

    if isinstance(seeds, (str, Path)):
        seeds_dict = json.loads(Path(seeds).read_text())
    else:
        seeds_dict = seeds

    ct_names = _ordered_topic_names(seeds_dict)
    K = len(ct_names)
    missing = {
        ct: [g for g in info.get("features", info.get("genes", [])) if g not in adata.var_names]
        for ct, info in seeds_dict.items()
    }
    missing = {k: v for k, v in missing.items() if v}
    if missing:
        raise ValueError(f"Seed genes missing from adata.var_names: {missing}")

    var_names = np.asarray(adata.var_names)
    raw_counts = np.asarray(adata.X.todense() if issparse(adata.X) else adata.X, dtype=np.float32)
    X_log1p = compute_log1p_cp10k(adata.X)

    W_knn = None
    if (eff_sgcn > 0.0 or eff_smooth) and "spatial" in adata.obsm:
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        W_knn = build_knn_row_stochastic(coords, k_neighbors=6)

    rep_base = compute_representation(adata.X, var_names, seeds_dict, "idf_lev_seed_spec", K)
    rep = apply_sgcn(rep_base, W_knn, eff_sgcn)
    prior, _ = compute_sweep_topic_prior(
        X_raw_dense=raw_counts,
        X_log1p_dense=X_log1p,
        var_names=var_names,
        seeds=seeds_dict,
        prior_type=eff_prior,
        n_bg=eff_nbg,
        temperature=0.8,
        W_knn=W_knn,
        sgcn_alpha=eff_sgcn,
    )

    n_topics_total = K + eff_nbg
    conf = np.clip(1.0 - entropy(prior, axis=1) / np.log(n_topics_total), 0.0, 1.0)
    alpha = (199.0 * (0.8 + 0.2 * conf)).astype(np.float32)

    seeds_aug = augment_seeds_with_bg(seeds_dict, eff_nbg)
    fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(seeds_aug, fh)
    fh.close()
    tmp_seed_file = Path(fh.name)

    try:
        exp_data = preprocess_ST(
            adata=adata,
            n_topics=n_topics_total,
            input_rep=rep,
            out_counts=raw_counts,
            out_normal=None,
            condition_feat_path=str(tmp_seed_file),
            topic_prior=prior.astype(np.float32),
        )

        work_dir = Path(tempfile.mkdtemp(prefix="seedtopic_fit_"))
        try:
            df_theta = run_perspot_dirichlet(
                exp_data,
                n_topics_total,
                str(work_dir),
                alpha,
                torch.device(device),
                early_stop=(adata.n_obs >= 50_000),
                n_epochs=n_epochs,
                batch_size=batch_size,
                seed=seed,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        props = project_to_k_simplex(df_theta.to_numpy(dtype=np.float32), K)
        if eff_smooth and W_knn is not None:
            props = smooth_proportions_knn(props, W_knn)
        return props, ct_names
    finally:
        if tmp_seed_file.exists():
            tmp_seed_file.unlink()


def blend_with_reference(
    adata,
    adata_ref,
    ref_celltype_key: str,
    seeds: dict[str, dict[str, Any]],
    theta: np.ndarray,
    n_splits: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the default entropy-gated reference NNLS blend to SeedTopic proportions.

    Returns `(blended_proportions, diagnostics)`.
    """
    from experiments.benchmark_fair.run_seedtopic_blend_nosmooth import (
        apply_dslevel_entgate_blend,
        compute_nnls_no_smoothing,
    )

    K = len(seeds)
    nnls_prior, stability, max_prop, n_common = compute_nnls_no_smoothing(
        adata, adata_ref, ref_celltype_key, seeds, n_splits=n_splits
    )
    blended, _w, diag = apply_dslevel_entgate_blend(theta, nnls_prior, stability, max_prop, K)
    diag["n_common_genes"] = int(n_common)
    return blended, diag


def fit_spatial_ccc(
    L: np.ndarray,
    R: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    feature_names: list[str],
    seeds: dict[str, dict[str, Any]],
    device: str = "cuda:0",
    n_epochs: int = 800,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit canonical SeedTopic on directed spatial cell-pair documents x_ij = [L_i ; R_j].

    Returns `(theta_edges, info)` where `theta_edges` has shape `(n_edges, P)`.
    """
    import condition_study as cs
    import explore_twosided as et
    import split_contact_study as scs

    L_sum = np.asarray(L.sum(1)).ravel()
    R_sum = np.asarray(R.sum(1)).ravel()
    n_docs = int(((L_sum[src] + R_sum[dst]) > 0).sum())
    early_stop = min(n_docs, cs.MAX_TRAIN_DOCS) >= scs.EARLY_STOP_MIN_DOCS

    work_dir = Path(tempfile.mkdtemp(prefix="seedtopic_ccc_"))
    try:
        sc_dict, info = et.seedtopic_pair_scores(
            L, R, {"real": (src, dst)}, feature_names, seeds,
            work_dir, device, n_epochs=n_epochs, early_stop=early_stop,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return sc_dict["real"].astype(np.float32), info


def differential_ccc(
    theta_edges: np.ndarray,
    edge_patients: np.ndarray,
    ctrl_patients: list[str],
    case_patients: list[str],
    pathway_names: list[str],
) -> pd.DataFrame:
    """Patient-level Median-Centered Log-Ratio (mCLR) + Empirical Bayes moderated t-test."""
    import cellpair_harmonics_study as ch
    import cellpair_harmonics_unpaired as chu

    all_pts = list(ctrl_patients) + list(case_patients)
    M = np.vstack([theta_edges[edge_patients == pt].mean(axis=0) for pt in all_pts])
    M_mclr = ch.mclr_transform(M)
    Y_ctrl = M_mclr[: len(ctrl_patients)]
    Y_case = M_mclr[len(ctrl_patients) :]

    diff, _se, _n1, _n0, _t_raw, t_mod, p_mod, _d0 = chu.eb_two_sample_t(Y_case, Y_ctrl)
    return pd.DataFrame(
        {"pathway": list(pathway_names), "logFC_mCLR": diff, "t_mod": t_mod, "p_mod": p_mod}
    ).sort_values("logFC_mCLR", ascending=False).reset_index(drop=True)


def build_niche_profiles(
    src: np.ndarray,
    dst: np.ndarray,
    edge_rates: np.ndarray,
    n_cells: int,
    power: float = 3.0,
) -> np.ndarray:
    """Pool outgoing & incoming edges into power-sharpened 2P per-cell profiles for Harmonics."""
    P = edge_rates.shape[1]
    send = np.zeros((n_cells, P), dtype=np.float32)
    recv = np.zeros((n_cells, P), dtype=np.float32)
    np.add.at(send, src, edge_rates)
    np.add.at(recv, dst, edge_rates)
    prof = np.concatenate([send, recv], axis=1)
    prof /= np.maximum(prof.sum(axis=1, keepdims=True), 1e-12)
    prof = prof ** power
    prof /= np.maximum(prof.sum(axis=1, keepdims=True), 1e-12)
    return prof


def run_harmonics(
    features: np.ndarray | None,
    cell_type: np.ndarray,
    coords: np.ndarray,
    sample: np.ndarray,
    condition: np.ndarray,
    ctrl: str,
    case: str,
    threshold: float = 0.1,
    min_slice_cells: int = 200,
    min_cell_per_niche: int = 20,
    harmonics_env: str = "harmonics",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run Harmonics condition-specific niche discovery (raw cell types or SeedTopic 2P profiles).

    Pass `features=None` for Raw Harmonics (cell-type composition only), or `features=niche_profiles`
    from `build_niche_profiles(...)` for SeedTopic + Harmonics. If `Harmonics` is not installed in
    the current Python environment, automatically bridges via `micromamba run -n <harmonics_env>`.
    """
    import subprocess

    mode = "celltype_only" if features is None else "seedtopic_profiles"
    try:
        import Harmonics  # noqa: F401
        import cellpair_harmonics_unpaired as chu

        return chu._fit_harmonics_unpaired(
            features,
            np.asarray(cell_type, dtype=str),
            np.asarray(coords, dtype=np.float64),
            np.asarray(sample, dtype=str),
            np.asarray(condition, dtype=str),
            ctrl,
            case,
            mode=mode,
            threshold=threshold,
            min_slice_cells=min_slice_cells,
            min_cell_per_niche=min_cell_per_niche,
        )
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parent
    work_dir = Path(tempfile.mkdtemp(prefix="seedtopic_harmonics_"))
    try:
        in_npz = work_dir / "in.npz"
        out_npz = work_dir / "out.npz"
        out_json = work_dir / "diag.json"
        save_kw = {
            "has_feat": np.array([features is not None]),
            "cell_type": np.asarray(cell_type, dtype=str),
            "coords": np.asarray(coords, dtype=np.float64),
            "sample": np.asarray(sample, dtype=str),
            "condition": np.asarray(condition, dtype=str),
        }
        if features is not None:
            save_kw["features"] = np.asarray(features, dtype=np.float32)
        np.savez(in_npz, **save_kw)

        helper_py = work_dir / "run.py"
        helper_py.write_text(
            f"import json, sys, numpy as np\n"
            f"sys.path.insert(0, {str(repo_root)!r})\n"
            f"sys.path.insert(0, {str(repo_root / 'experiments' / 'cellpair')!r})\n"
            f"import cellpair_harmonics_unpaired as chu\n"
            f"z = np.load({str(in_npz)!r}, allow_pickle=False)\n"
            f"feat = z['features'] if bool(z['has_feat'][0]) else None\n"
            f"labs, diag = chu._fit_harmonics_unpaired("
            f"feat, z['cell_type'], z['coords'], z['sample'], z['condition'], "
            f"{ctrl!r}, {case!r}, mode={mode!r}, threshold={float(threshold)!r}, "
            f"min_slice_cells={int(min_slice_cells)}, min_cell_per_niche={int(min_cell_per_niche)})\n"
            f"np.savez({str(out_npz)!r}, labels=np.asarray(labs, dtype=str))\n"
            f"open({str(out_json)!r}, 'w').write(json.dumps(diag))\n"
        )
        cmd = f'eval "$(micromamba shell hook -s bash)" && micromamba activate {harmonics_env} && python "{helper_py}"'
        res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Harmonics subprocess failed:\n{res.stderr[-1500:]}")
        labels = np.load(out_npz)["labels"].astype(object)
        diag = json.loads(out_json.read_text())
        return labels, diag
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
