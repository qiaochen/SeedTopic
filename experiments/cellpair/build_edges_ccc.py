"""Stage D: directed kNN cell-pair edges for the CCC validation datasets.

Same edge / feature / seed definitions as build_edges.py (Stages B-C), with:
  - multiple samples per dataset: kNN edges are built within each sample;
  - two nulls, both preserving every sender and each edge's receiver type:
      null        receivers permuted within (sample, receiver type)
      null_local  receivers permuted within (sample, receiver type, spatial block),
                  block side = BLOCK_FACTOR x median kNN distance of the sample.
                  Keeps regional composition, removes contact; this is the
                  stricter null (separates juxtacrine signal from co-localization).
  - both nulls are repaired to contain no self-loops or repeated edges (repair_null);
  - cells sharing obs['parent'] (FineST sub-spots of one bin) are never connected.

Input  : data/processed/{dataset}/cells.h5ad (prepare_ccc_data.py) or --input
Output : results_ccc/edges/{tag}/edges.npz, seeds_F{0,1,2}.json, provenance.json

Usage:
  python experiments/cellpair/build_edges_ccc.py --dataset hcc_pd1 --clean
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_edges import (K_NEIGHBORS, N_PATHWAY_TOPICS, VARIANTS, feature_names,  # noqa: E402
                         git_commit, knn_edges, seeds_for_variant)
from lr_db import (DEFAULT_DB_PATH, build_lr_universe, check_seed_collapse,  # noqa: E402
                   collapse_units, file_md5, load_lr_db, pathway_seeds)

logger = logging.getLogger("build_edges_ccc")

HERE = Path(__file__).resolve().parent
PROCESSED = HERE / "data" / "processed"
EDGES_DIR = HERE / "results_ccc" / "edges"
BLOCK_FACTOR = 8.0
NULL_SEED = 0
NULL_LOCAL_SEED = 1
MIN_TOPICS = 3
GROUP_KEY = "parent"
# Rarely detected units let the LogNormal guide scale of their NB dispersion grow
# until 1/disp^2 overflows (NaN by epoch ~55 unfiltered, ~374 at 0.1%; stable to
# 800 epochs at 1% on hcc_pd1).
MIN_UNIT_DETECT = 1e-2


def restrict_universe(uni, L: np.ndarray, R: np.ndarray, min_detect: float):
    """Drop pairs whose ligand or receptor unit is detected in < min_detect of cells."""
    ok_l = (L > 0).mean(0) >= min_detect
    ok_r = (R > 0).mean(0) >= min_detect
    pair_ok = ok_l[uni.pair_ligand] & ok_r[uni.pair_receptor]
    if not pair_ok.any():
        raise ValueError(f"No LR pair passes unit detection >= {min_detect}")
    used_l = np.unique(uni.pair_ligand[pair_ok])
    used_r = np.unique(uni.pair_receptor[pair_ok])
    map_l = -np.ones(len(uni.ligand_units), dtype=np.int64)
    map_r = -np.ones(len(uni.receptor_units), dtype=np.int64)
    map_l[used_l] = np.arange(len(used_l))
    map_r[used_r] = np.arange(len(used_r))
    new = replace(
        uni,
        ligand_units=[uni.ligand_units[i] for i in used_l],
        receptor_units=[uni.receptor_units[i] for i in used_r],
        ligand_subunit_idx=[uni.ligand_subunit_idx[i] for i in used_l],
        receptor_subunit_idx=[uni.receptor_subunit_idx[i] for i in used_r],
        pair_ligand=map_l[uni.pair_ligand[pair_ok]],
        pair_receptor=map_r[uni.pair_receptor[pair_ok]],
        pair_pathways=[pw for pw, o in zip(uni.pair_pathways, pair_ok) if o],
    )
    stats = {"min_unit_detect": min_detect, "n_pairs_before_detect": int(len(pair_ok)),
             "n_pairs_dropped_detect": int((~pair_ok).sum()),
             "n_ligand_units_dropped_detect": int(len(uni.ligand_units) - len(used_l)),
             "n_receptor_units_dropped_detect": int(len(uni.receptor_units) - len(used_r))}
    logger.info("Unit detection filter: %s", json.dumps(stats))
    return new, L[:, used_l], R[:, used_r], stats


def stratified_permutation(dst: np.ndarray, strata: np.ndarray, seed: int) -> np.ndarray:
    """Permute dst among edges sharing the same stratum label."""
    rng = np.random.default_rng(seed)
    out = dst.copy()
    order = np.argsort(strata, kind="stable")
    s_sorted = strata[order]
    bounds = np.flatnonzero(np.diff(s_sorted)) + 1
    for grp in np.split(order, bounds):
        if len(grp) > 1:
            out[grp] = dst[grp][rng.permutation(len(grp))]
    return out


def invalid_edges(src: np.ndarray, dst: np.ndarray, group: np.ndarray | None) -> np.ndarray:
    """Self-loops, repeated (src, dst) pairs after their first occurrence, same-group edges."""
    code = src.astype(np.int64) * (int(max(src.max(), dst.max())) + 1) + dst
    dup = np.ones(len(code), dtype=bool)
    dup[np.unique(code, return_index=True)[1]] = False
    bad = (src == dst) | dup
    if group is not None:
        bad |= group[src] == group[dst]
    return bad


def repair_null(src: np.ndarray, dst: np.ndarray, strata: np.ndarray,
                group: np.ndarray | None, seed: int, max_rounds: int = 100):
    """Swap receivers between edges of the same stratum until no edge is invalid.

    Swaps keep every stratum's receiver multiset (hence receiver type, sample, block and
    each cell's in-degree). A permuted null otherwise contains self-loops, which give the
    cross / cognate pair model a cell's own counts at distance 0.
    """
    rng = np.random.default_rng(seed)
    out = dst.copy()
    order = np.argsort(strata, kind="stable")
    bounds = np.flatnonzero(np.diff(strata[order])) + 1
    members = dict(zip(strata[order][np.r_[0, bounds]], np.split(order, bounds)))
    before = {"self_loops": int((src == out).sum()), "invalid": int(invalid_edges(src, out, group).sum())}
    for _ in range(max_rounds):
        bad = np.flatnonzero(invalid_edges(src, out, group))
        if not len(bad):
            break
        for e in bad:
            grp = members[strata[e]]
            if len(grp) < 2:
                continue
            f = grp[rng.integers(len(grp))]
            ok = out[f] != src[e] and out[e] != src[f]
            if ok and group is not None:
                ok = group[out[f]] != group[src[e]] and group[out[e]] != group[src[f]]
            if ok:
                out[e], out[f] = out[f], out[e]
    left = invalid_edges(src, out, group)
    n_self = int((src == out).sum())
    n_group = 0 if group is None else int((group[src] == group[out]).sum())
    if n_self or n_group:
        raise ValueError(f"null repair left {n_self} self-loops, {n_group} same-group edges")
    return out, {"before": before, "after_invalid": int(left.sum())}


def knn_edges_excluding(coords: np.ndarray, k: int, group: np.ndarray | None):
    """kNN edges with self and (optionally) same-group cells excluded."""
    if group is None:
        return knn_edges(coords, k)
    from sklearn.neighbors import NearestNeighbors

    extra = int(np.bincount(group).max())
    dist, idx = NearestNeighbors(n_neighbors=k + extra).fit(coords).kneighbors(coords)
    keep = group[idx] != group[:, None]
    if np.any(keep.sum(1) < k):
        raise ValueError(f"cells with fewer than {k} neighbours outside their group")
    rank = np.cumsum(keep, 1)
    sel = keep & (rank <= k)
    src = np.repeat(np.arange(len(coords)), k)
    return src, idx[sel], dist[sel].astype(np.float32)


def null_strata(dst: np.ndarray, sample: np.ndarray, celltype: np.ndarray,
                block: np.ndarray | None) -> np.ndarray:
    """Integer stratum id per edge from receiver sample, type and (optional) block."""
    keys = [sample[dst], celltype[dst]] + ([block[dst]] if block is not None else [])
    _, sid = np.unique(np.stack(keys, 1), axis=0, return_inverse=True)
    return sid.ravel()


def spatial_blocks(coords: np.ndarray, sample: np.ndarray, med_dist: dict) -> np.ndarray:
    """Square-block id per cell; block side = BLOCK_FACTOR x the sample's median kNN distance."""
    blk = np.zeros(len(coords), dtype=np.int64)
    off = 0
    for s in np.unique(sample):
        idx = np.where(sample == s)[0]
        side = BLOCK_FACTOR * med_dist[s]
        g = np.floor((coords[idx] - coords[idx].min(0)) / side).astype(np.int64)
        _, b = np.unique(g, axis=0, return_inverse=True)
        blk[idx] = b.ravel() + off
        off += b.max() + 1
    return blk


def build(dataset: str, input_path: Path, tag: str, out_dir: Path, lr_db_path: Path,
          k: int = K_NEIGHBORS, n_topics: int = N_PATHWAY_TOPICS) -> Path:
    import anndata as ad
    import scipy.sparse as sp

    t0 = time.time()
    adata = ad.read_h5ad(input_path)
    for key in ["cell_type", "sample", "condition", "patient"]:
        if key not in adata.obs:
            raise KeyError(f"{input_path} lacks obs['{key}']")
    X = sp.csc_matrix(adata.X)
    if not np.allclose(X.data, np.round(X.data)):
        raise ValueError(f"{input_path} .X is not integer counts")

    lr_df = load_lr_db(lr_db_path)
    uni = build_lr_universe(lr_df, adata.var_names)
    L = collapse_units(X, uni.ligand_subunit_idx)
    R = collapse_units(X, uni.receptor_subunit_idx)
    uni, L, R, detect_stats = restrict_universe(uni, L, R, MIN_UNIT_DETECT)
    seeds = pathway_seeds(uni, L, R, n_topics=n_topics, min_topics=MIN_TOPICS)

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    sample_names, sample = np.unique(adata.obs["sample"].astype(str).to_numpy(),
                                     return_inverse=True)
    ct_names, ct = np.unique(adata.obs["cell_type"].astype(str).to_numpy(), return_inverse=True)
    # FineST sub-spots split from one parent bin share its counts by construction;
    # edges between them would carry a correlation made by the disaggregation.
    group = (np.unique(adata.obs[GROUP_KEY].astype(str).to_numpy(), return_inverse=True)[1]
             if GROUP_KEY in adata.obs else None)
    srcs, dsts, dists, med = [], [], [], {}
    for s in range(len(sample_names)):
        idx = np.where(sample == s)[0]
        if len(idx) <= k:
            raise ValueError(f"sample {sample_names[s]} has only {len(idx)} cells")
        a, b, d = knn_edges_excluding(coords[idx], k, None if group is None else group[idx])
        srcs.append(idx[a]); dsts.append(idx[b]); dists.append(d)
        med[s] = float(np.median(d))
    src, dst, dist = np.concatenate(srcs), np.concatenate(dsts), np.concatenate(dists)
    assert np.all(sample[src] == sample[dst])
    if invalid_edges(src, dst, group).any():
        raise ValueError("real kNN edges contain self-loops, duplicates or same-group edges")

    s_null = null_strata(dst, sample, ct, None)
    null_dst, null_rep = repair_null(src, stratified_permutation(dst, s_null, NULL_SEED),
                                     s_null, group, NULL_SEED)
    blocks = spatial_blocks(coords, sample, med)
    s_loc = null_strata(dst, sample, ct, blocks)
    loc_dst, loc_rep = repair_null(src, stratified_permutation(dst, s_loc, NULL_LOCAL_SEED),
                                   s_loc, group, NULL_LOCAL_SEED)
    logger.info("null repair: null %s, null_local %s", null_rep, loc_rep)
    for nd in (null_dst, loc_dst):
        assert np.array_equal(ct[nd], ct[dst]) and np.array_equal(sample[nd], sample[dst])
        assert np.array_equal(np.bincount(nd, minlength=len(ct)), np.bincount(dst, minlength=len(ct)))
    null_dist = np.linalg.norm(coords[src] - coords[null_dst], axis=1).astype(np.float32)
    loc_dist = np.linalg.norm(coords[src] - coords[loc_dst], axis=1).astype(np.float32)

    def frac_spatial(nd):
        code = src.astype(np.int64) * len(coords) + dst
        return float(np.isin(src.astype(np.int64) * len(coords) + nd, code).mean())

    ds_out = out_dir / tag
    ds_out.mkdir(parents=True, exist_ok=True)
    A_L, A_R = uni.incidence()
    obs = adata.obs
    np.savez_compressed(
        ds_out / "edges.npz",
        src=src, dst=dst, dist=dist.astype(np.float32),
        null_dst=null_dst, null_dist=null_dist,
        null_local_dst=loc_dst, null_local_dist=loc_dist,
        L=L, R=R, A_L=A_L, A_R=A_R, celltype=ct,
        celltype_names=np.asarray(ct_names, dtype=str),
        sample=sample, sample_names=np.asarray(sample_names, dtype=str),
        condition=np.asarray(obs["condition"].astype(str), dtype=str),
        patient=np.asarray(obs["patient"].astype(str), dtype=str),
        ligand_units=np.array(uni.ligand_units), receptor_units=np.array(uni.receptor_units),
        pair_names=np.array(uni.pair_names()),
        obs_names=np.asarray(adata.obs_names, dtype=str), coords=coords,
        **({} if group is None else {"group": group}),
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
        "dataset": dataset, "tag": tag, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit(), "input_path": str(input_path),
        "input_md5": file_md5(input_path), "adata_shape": list(adata.shape),
        "lr_db_path": str(lr_db_path), "lr_db_md5": file_md5(lr_db_path),
        "n_pairs_db": uni.n_pairs_db, "n_pairs_measured": uni.n_pairs,
        "n_ligand_units": len(uni.ligand_units), "n_receptor_units": len(uni.receptor_units),
        **detect_stats,
        "k_neighbors": k, "n_edges": int(len(src)), "n_samples": len(sample_names),
        "median_knn_dist_per_sample": {str(sample_names[s]): v for s, v in med.items()},
        "block_factor": BLOCK_FACTOR, "n_blocks": int(blocks.max() + 1),
        "null_seed": NULL_SEED, "null_local_seed": NULL_LOCAL_SEED,
        "null_frac_still_neighbours": frac_spatial(null_dst),
        "null_local_frac_still_neighbours": frac_spatial(loc_dst),
        "null_local_frac_unchanged": float(np.mean(loc_dst == dst)),
        "exclude_same_group": GROUP_KEY if group is not None else None,
        "null_repair": null_rep, "null_local_repair": loc_rep,
        "median_dist": {"real": float(np.median(dist)), "null": float(np.median(null_dist)),
                        "null_local": float(np.median(loc_dist))},
        "n_pathway_topics": len(seeds), "pathway_topics": [s["name"] for s in seeds],
        "celltypes": ct_names.tolist(), "seed_md5": seed_md5,
        "packages": {p: version(p) for p in ["numpy", "scikit-learn", "anndata"]},
        "runtime_s": round(time.time() - t0, 1),
    }
    (ds_out / "provenance.json").write_text(json.dumps(prov, indent=1))
    logger.info("%s: %s", tag, json.dumps({k_: prov[k_] for k_ in [
        "n_edges", "n_samples", "n_pairs_measured", "n_ligand_units", "n_receptor_units",
        "null_local_frac_still_neighbours", "null_local_frac_unchanged", "median_dist",
        "pathway_topics"]}))
    return ds_out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--input", type=Path, default=None, help="default processed cells.h5ad")
    ap.add_argument("--tag", default=None, help="output name (default = dataset)")
    ap.add_argument("--out_dir", type=Path, default=EDGES_DIR)
    ap.add_argument("--lr_db", type=Path, default=DEFAULT_DB_PATH)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tag = args.tag or args.dataset
    inp = args.input or PROCESSED / args.dataset / "cells.h5ad"
    if args.clean and (args.out_dir / tag).exists():
        shutil.rmtree(args.out_dir / tag)
    build(args.dataset, inp, tag, args.out_dir, args.lr_db)


if __name__ == "__main__":
    main()
