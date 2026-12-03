"""Stage B: build directed spatial kNN cell-pair edges with LR features.

For each dataset this writes `{out_dir}/{dataset}/edges.npz` with
  - real directed kNN edges (sender i -> receiver j, j in N_k(i)),
  - a cell-type-stratified shuffled-receiver null (same senders, same receiver
    type composition, spatial adjacency destroyed),
  - ligand / receptor unit counts per cell,
and per feature variant (F0 pooled, F1 directed, F2 bidirectional) a seed JSON
in SeedTopic format plus a provenance JSON.

Usage:
  python experiments/cellpair/build_edges.py --dataset visium_NPC --clean
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lr_db import (DEFAULT_DB_PATH, build_lr_universe, check_seed_collapse,  # noqa: E402
                   collapse_units, file_md5, load_lr_db, pathway_seeds)

logger = logging.getLogger("build_edges")

REPO = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO / "experiments" / "benchmark_fair" / "data" / "processed"
DEFAULT_OUT = REPO / "experiments" / "cellpair" / "results" / "edges"
DATASETS = ["visium_NPC", "visiumHD_CRC_I", "visiumHD_CRC_II", "xenium_BC"]
VARIANTS = ["F0", "F1", "F2"]

K_NEIGHBORS = 6
N_PATHWAY_TOPICS = 20
NULL_SEED = 0
CELLTYPE_KEY = "cell_type"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                       text=True).strip()
    except Exception:
        return "unknown"


def knn_edges(coords: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directed edges i -> j for the k nearest spatial neighbours (self excluded)."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    dist, idx = nn.kneighbors(coords)
    n = coords.shape[0]
    src = np.repeat(np.arange(n), k)
    dst = np.empty(n * k, dtype=np.int64)
    dd = np.empty(n * k, dtype=np.float32)
    for i in range(n):
        nbr = [(j, d) for j, d in zip(idx[i], dist[i]) if j != i][:k]
        if len(nbr) < k:
            raise ValueError(f"cell {i} has fewer than {k} non-self neighbours")
        dst[i * k:(i + 1) * k] = [j for j, _ in nbr]
        dd[i * k:(i + 1) * k] = [d for _, d in nbr]
    return src, dst, dd


def shuffled_null(src: np.ndarray, dst: np.ndarray, celltype: np.ndarray,
                  seed: int) -> np.ndarray:
    """Permute receivers among edges whose receiver has the same cell type.

    Preserves every sender, the receiver type of every edge, and each cell's
    total in-degree; destroys spatial adjacency.
    """
    rng = np.random.default_rng(seed)
    null_dst = dst.copy()
    rtype = celltype[dst]
    for t in np.unique(rtype):
        sel = np.where(rtype == t)[0]
        null_dst[sel] = dst[sel][rng.permutation(len(sel))]
    return null_dst


def edge_features(variant: str, L: np.ndarray, R: np.ndarray, src: np.ndarray,
                  dst: np.ndarray) -> np.ndarray:
    if variant == "F0":
        return np.concatenate([L[src] + L[dst], R[src] + R[dst]], axis=1)
    if variant == "F1":
        return np.concatenate([L[src], R[dst]], axis=1)
    if variant == "F2":
        return np.concatenate([L[src], R[src], L[dst], R[dst]], axis=1)
    raise ValueError(variant)


def feature_names(variant: str, lig_units: list[str], rec_units: list[str]) -> list[str]:
    if variant == "F0":
        return [f"L:{u}" for u in lig_units] + [f"R:{u}" for u in rec_units]
    if variant == "F1":
        return [f"L:{u}" for u in lig_units] + [f"R:{u}" for u in rec_units]
    if variant == "F2":
        return ([f"S_L:{u}" for u in lig_units] + [f"S_R:{u}" for u in rec_units]
                + [f"T_L:{u}" for u in lig_units] + [f"T_R:{u}" for u in rec_units])
    raise ValueError(variant)


def seeds_for_variant(variant: str, seeds: list[dict], lig_units: list[str],
                      rec_units: list[str]) -> dict:
    """SeedTopic-format seeds. Directed variants seed sender ligands + receiver receptors."""
    lp, rp = ("S_L:", "T_R:") if variant == "F2" else ("L:", "R:")
    out = {}
    for s in seeds:
        feats = [f"{lp}{lig_units[l]}" for l in s["ligands"]] + \
                [f"{rp}{rec_units[r]}" for r in s["receptors"]]
        out[s["name"]] = {"topic_index": s["topic_index"], "features": feats,
                          "pairs": [int(p) for p in s["pairs"]]}
    return out


def build(dataset: str, out_dir: Path, lr_db_path: Path, k: int, n_topics: int,
          null_seed: int) -> Path:
    import anndata as ad

    t0 = time.time()
    adata_path = PROCESSED_DIR / dataset / "spatial_adata.h5ad"
    adata = ad.read_h5ad(adata_path)
    if "spatial" not in adata.obsm:
        raise KeyError(f"{adata_path} has no obsm['spatial']")
    if CELLTYPE_KEY not in adata.obs:
        raise KeyError(f"{adata_path} has no obs['{CELLTYPE_KEY}']")
    X = adata.X
    xmax = X.max()
    if hasattr(X, "data"):
        is_int = np.allclose(X.data, np.round(X.data))
    else:
        is_int = np.allclose(X, np.round(X))
    if not is_int:
        raise ValueError(f"{adata_path} .X is not raw counts")

    lr_df = load_lr_db(lr_db_path)
    uni = build_lr_universe(lr_df, adata.var_names)
    L = collapse_units(X, uni.ligand_subunit_idx)
    R = collapse_units(X, uni.receptor_subunit_idx)
    seeds = pathway_seeds(uni, L, R, n_topics=n_topics)

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    src, dst, dist = knn_edges(coords, k)
    celltype = adata.obs[CELLTYPE_KEY].astype(str).to_numpy()
    ct_names, ct_codes = np.unique(celltype, return_inverse=True)
    null_dst = shuffled_null(src, dst, ct_codes, seed=null_seed)
    null_dist = np.linalg.norm(coords[src] - coords[null_dst], axis=1).astype(np.float32)

    real_set = set(zip(src.tolist(), dst.tolist()))
    frac_null_spatial = float(np.mean([(a, b) in real_set for a, b in zip(src, null_dst)]))
    frac_self = float(np.mean(src == null_dst))
    assert np.array_equal(ct_codes[dst], ct_codes[null_dst]), "null changed receiver types"

    ds_out = out_dir / dataset
    ds_out.mkdir(parents=True, exist_ok=True)
    A_L, A_R = uni.incidence()
    np.savez_compressed(
        ds_out / "edges.npz",
        src=src, dst=dst, dist=dist, null_dst=null_dst, null_dist=null_dist,
        L=L, R=R, A_L=A_L, A_R=A_R, celltype=ct_codes, celltype_names=ct_names,
        ligand_units=np.array(uni.ligand_units), receptor_units=np.array(uni.receptor_units),
        pair_names=np.array(uni.pair_names()),
        obs_names=np.asarray(adata.obs_names, dtype=str),
        coords=coords,
    )

    seed_md5 = {}
    for v in VARIANTS:
        sj = seeds_for_variant(v, seeds, uni.ligand_units, uni.receptor_units)
        names = set(feature_names(v, uni.ligand_units, uni.receptor_units))
        missing = [f for rec in sj.values() for f in rec["features"] if f not in names]
        if missing:
            raise ValueError(f"Seed features absent from {v} feature space: {missing[:10]}")
        check_seed_collapse(sj)
        p = ds_out / f"seeds_{v}.json"
        p.write_text(json.dumps(sj, indent=1))
        seed_md5[v] = file_md5(p)

    prov = {
        "dataset": dataset,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit(),
        "adata_path": str(adata_path),
        "adata_shape": list(adata.shape),
        "adata_max_count": float(xmax),
        "lr_db_path": str(lr_db_path),
        "lr_db_md5": file_md5(lr_db_path),
        "n_pairs_db": uni.n_pairs_db,
        "n_pairs_measured": uni.n_pairs,
        "n_pairs_excluded_unmeasured": uni.n_pairs_missing_genes,
        "n_unmeasured_genes": len(uni.missing_genes),
        "n_ligand_units": len(uni.ligand_units),
        "n_receptor_units": len(uni.receptor_units),
        "k_neighbors": k,
        "n_edges": int(len(src)),
        "n_pathway_topics": n_topics,
        "pathway_topics": [s["name"] for s in seeds],
        "null_seed": null_seed,
        "null_frac_edges_still_spatial_neighbours": frac_null_spatial,
        "null_frac_self_edges": frac_self,
        "median_real_edge_dist": float(np.median(dist)),
        "median_null_edge_dist": float(np.median(null_dist)),
        "celltypes": ct_names.tolist(),
        "seed_md5": seed_md5,
        "packages": {p: version(p) for p in ["numpy", "scikit-learn", "anndata", "omnipath"]},
        "runtime_s": round(time.time() - t0, 1),
    }
    (ds_out / "provenance.json").write_text(json.dumps(prov, indent=1))
    logger.info("%s: %s", dataset, json.dumps({k_: prov[k_] for k_ in [
        "n_edges", "n_pairs_measured", "n_ligand_units", "n_receptor_units",
        "null_frac_edges_still_spatial_neighbours", "pathway_topics"]}))
    return ds_out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--lr_db", type=Path, default=DEFAULT_DB_PATH)
    ap.add_argument("--clean", action="store_true", help="delete existing outputs first")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.clean and (args.out_dir / args.dataset).exists():
        shutil.rmtree(args.out_dir / args.dataset)
    build(args.dataset, args.out_dir, args.lr_db, K_NEIGHBORS, N_PATHWAY_TOPICS, NULL_SEED)


if __name__ == "__main__":
    main()
