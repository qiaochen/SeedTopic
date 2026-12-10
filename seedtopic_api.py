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


def fit_celltypes(
    adata,
    seeds: dict[str, dict[str, Any]] | str | Path,
    device: str = "cuda",
    n_epochs: int = 800,
    batch_size: int = 8192,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Fit canonical SeedTopic for spatial cell typing / deconvolution.

    Works identically for reference-based seeds and reference-free seeds.
    Returns `(proportions, cell_type_names)` with shape `(n_obs, K)`.
    """
    import torch
    from scipy.sparse import issparse
    from scipy.stats import entropy

    from experiments.benchmark_fair.run_rep_prior_ablation import run_perspot_dirichlet
    from experiments.run_seedtopic import compute_representation
    from seededntm.experiment import preprocess_ST
    from seededntm.util import compute_topic_prior

    if isinstance(seeds, (str, Path)):
        seeds_path = Path(seeds)
        seeds_dict = json.loads(seeds_path.read_text())
        tmp_seed_file = None
    else:
        seeds_dict = seeds
        fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(seeds_dict, fh)
        fh.close()
        seeds_path = Path(fh.name)
        tmp_seed_file = seeds_path

    try:
        ct_names = _ordered_topic_names(seeds_dict)
        K = len(ct_names)
        missing = {
            ct: [g for g in info.get("features", info.get("genes", [])) if g not in adata.var_names]
            for ct, info in seeds_dict.items()
        }
        missing = {k: v for k, v in missing.items() if v}
        if missing:
            raise ValueError(f"Seed genes missing from adata.var_names: {missing}")

        rep = compute_representation(adata.X, np.asarray(adata.var_names), seeds_dict, "idf_lev_seed_spec", K)
        prior = compute_topic_prior(adata, seeds_dict, temperature=0.8)
        conf = np.clip(1.0 - entropy(prior, axis=1) / np.log(K), 0.0, 1.0)
        alpha = (199.0 * (0.8 + 0.2 * conf)).astype(np.float32)

        raw_counts = np.asarray(adata.X.todense() if issparse(adata.X) else adata.X, dtype=np.float32)
        exp_data = preprocess_ST(
            adata=adata,
            n_topics=K,
            input_rep=rep,
            out_counts=raw_counts,
            out_normal=None,
            condition_feat_path=str(seeds_path),
            topic_prior=prior.astype(np.float32),
        )

        work_dir = Path(tempfile.mkdtemp(prefix="seedtopic_fit_"))
        try:
            df_theta = run_perspot_dirichlet(
                exp_data,
                K,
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
        return df_theta.to_numpy(dtype=np.float32), ct_names
    finally:
        if tmp_seed_file is not None and tmp_seed_file.exists():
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
