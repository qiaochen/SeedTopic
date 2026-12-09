"""FineST track: three matched P2CRC inputs on FineST's LR genes and one window.

  finest_P2_016um   measured 16um bins (FineST input, adata_count.h5ad)
  finest_P2_imputed FineST 8um sub-spots (adata_imput.h5ad) as integer pseudo-counts
  finest_P2_008um   measured 8um bins (processed vhd_crc, sample P2CRC)

Window = bounding box of the processed vhd_crc P2CRC bins (centre crop). Genes =
FineST's gene list (all present in vhd_crc). Coordinates in microns (same full-res
image, microns_per_pixel from the 16um scalefactors).

Pseudo-counts: the observed counts of each 16um bin (over FineST genes) are split
multinomially over its 4 sub-spots x genes with probabilities proportional to
expm1(imputed). Bin totals are conserved; FineST sets the within-bin allocation.
Sub-spots are placed at parent centre +/- 4um (FineST stores them at +/-8 px).

Cell types: 8um bins keep their vhd_crc label; sub-spots take the label of the
nearest 8um bin, 16um bins the majority label of the 8um bins within their
footprint; units without a labelled 8um bin within MAX_LABEL_DIST are dropped.

Usage: python experiments/cellpair/prepare_finest_track.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_edges import git_commit  # noqa: E402
from lr_db import file_md5  # noqa: E402

logger = logging.getLogger("prepare_finest_track")

FINEST_DIR = HERE / "data" / "finest" / "vhd_P2CRC"
SAVE = FINEST_DIR / "SaveData"
VHD = HERE / "data" / "processed" / "vhd_crc" / "cells.h5ad"
OUT = HERE / "data" / "processed"
SAMPLE = "P2CRC"
SUB_OFFSET_UM = 4.0
MAX_LABEL_DIST = 8.0
SEED = 0


def assign_subspots(sub_xy: np.ndarray, parent_xy: np.ndarray, max_px: float) -> np.ndarray:
    """Parent index of each sub-spot (nearest parent centre); every parent must get exactly 4."""
    from scipy.spatial import cKDTree

    d, idx = cKDTree(parent_xy).query(sub_xy)
    if (d > max_px).any():
        raise ValueError(f"{(d > max_px).sum()} sub-spots farther than {max_px} px from a parent")
    cnt = np.bincount(idx, minlength=len(parent_xy))
    if not (cnt == 4).all():
        raise ValueError(f"parents with != 4 sub-spots: {np.unique(cnt, return_counts=True)}")
    return idx


def disaggregate(parent_counts: sp.csr_matrix, weights: np.ndarray, parent: np.ndarray,
                 seed: int = SEED) -> sp.csr_matrix:
    """Split each parent's counts over its children x genes, multinomial in `weights`."""
    rng = np.random.default_rng(seed)
    n_sub, n_gene = weights.shape
    tot = np.asarray(parent_counts.sum(1)).ravel().astype(np.int64)
    order = np.argsort(parent, kind="stable")
    rows, cols, vals = [], [], []
    starts = np.searchsorted(parent[order], np.arange(len(tot)))
    ends = np.searchsorted(parent[order], np.arange(len(tot)), side="right")
    for b in range(len(tot)):
        if tot[b] == 0:
            continue
        kids = order[starts[b]:ends[b]]
        w = weights[kids].ravel()
        s = w.sum()
        if not np.isfinite(s) or s <= 0:
            raise ValueError(f"invalid FineST weights for parent {b}")
        draw = rng.multinomial(tot[b], w / s)
        nz = np.flatnonzero(draw)
        rows.append(kids[nz // n_gene])
        cols.append(nz % n_gene)
        vals.append(draw[nz])
    out = sp.csr_matrix((np.concatenate(vals).astype(np.float32),
                         (np.concatenate(rows), np.concatenate(cols))), shape=(n_sub, n_gene))
    assert np.array_equal(np.bincount(parent, weights=np.asarray(out.sum(1)).ravel(),
                                      minlength=len(tot)).astype(np.int64), tot)
    return out


def subspot_offsets(sub_px: np.ndarray, parent_px: np.ndarray, um: float) -> np.ndarray:
    """Sub-spot coordinates in microns at parent +/- SUB_OFFSET_UM along each image axis."""
    sign = np.sign(sub_px - parent_px)
    if (sign == 0).any():
        raise ValueError("sub-spot shares a coordinate with its parent centre")
    return parent_px * um + sign * SUB_OFFSET_UM


def write(adata, name: str, prov: dict):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for c in ["cell_type", "sample", "condition", "patient"]:
        adata.obs[c] = adata.obs[c].astype(str).astype("category")
    tot = np.asarray(adata.X.sum(1)).ravel()
    prov = {**prov, "dataset": name, "n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars),
            "median_counts": float(np.median(tot)), "frac_zero_total": float(np.mean(tot == 0)),
            "cell_types": adata.obs["cell_type"].value_counts().to_dict()}
    adata.uns["provenance"] = json.dumps(prov, default=str)
    adata.write_h5ad(out / "cells.h5ad")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    logger.info("%s: %s", name, json.dumps({k: prov[k] for k in
                                             ["n_cells", "n_genes", "median_counts", "frac_zero_total"]}))


def main():
    import anndata as ad
    from scipy.spatial import cKDTree

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    um = float(json.loads((FINEST_DIR / "square_016um" / "scalefactors_json.json").read_text())
               ["microns_per_pixel"])
    cnt = ad.read_h5ad(SAVE / "adata_count.h5ad")
    imp = ad.read_h5ad(SAVE / "adata_imput.h5ad")
    genes = cnt.var_names.astype(str)
    if not np.array_equal(genes, imp.var_names.astype(str)):
        raise ValueError("FineST count / imputed gene order differs")

    vhd = ad.read_h5ad(VHD)
    vhd = vhd[vhd.obs["sample"].astype(str) == SAMPLE].copy()
    missing = [g for g in genes if g not in vhd.var_names]
    if missing:
        raise ValueError(f"FineST genes absent from vhd_crc: {missing[:10]} ({len(missing)})")
    xy8 = np.asarray(vhd.obsm["spatial"], float)
    lo, hi = xy8.min(0), xy8.max(0)
    logger.info("Window (um): x %.1f-%.1f, y %.1f-%.1f; P2CRC 8um bins %d", lo[0], hi[0], lo[1], hi[1],
                len(vhd))

    par_px = np.asarray(cnt.obsm["spatial"], float)
    sub_px = np.asarray(imp.obsm["spatial"], float)
    parent = assign_subspots(sub_px, par_px, max_px=0.5 * 58.5)
    par_um = par_px * um
    inwin = np.all((par_um >= lo) & (par_um <= hi), 1)
    tree8 = cKDTree(xy8)
    lab8 = vhd.obs["cell_type"].astype(str).to_numpy()

    lab16 = np.full(len(par_um), "", dtype=object)
    win = np.flatnonzero(inwin)
    d, nn = tree8.query(par_um[win], k=4)
    med_nn = float(np.median(d[:, 0]))
    if med_nn > MAX_LABEL_DIST:
        raise ValueError(f"16um / 8um frames misaligned: median nearest distance {med_nn:.2f} um")
    for j, i in enumerate(win):
        close = d[j] <= MAX_LABEL_DIST + SUB_OFFSET_UM
        if close.any():
            lab16[i] = pd.Series(lab8[nn[j][close]]).mode().iloc[0]
    lab16 = lab16.astype(str)
    logger.info("Median 16um-centre to nearest 8um bin distance: %.2f um", med_nn)
    keep16 = inwin & (lab16 != "")
    logger.info("16um bins: %d total, %d in window, %d labelled", len(par_um), inwin.sum(), keep16.sum())

    X16 = sp.csr_matrix(cnt.X).astype(np.float32)
    if not np.allclose(X16.data, np.round(X16.data)):
        raise ValueError("adata_count is not integer counts")
    base_obs = {"sample": SAMPLE, "condition": "CRC", "patient": "P2"}
    common = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(),
              "finest_dir": str(FINEST_DIR), "vhd_crc_input": str(VHD), "vhd_crc_md5": file_md5(VHD),
              "window_um": [lo.tolist(), hi.tolist()], "microns_per_pixel": um,
              "n_finest_genes": len(genes), "units": "microns",
              "median_16um_to_8um_dist_um": med_nn}

    a16 = ad.AnnData(X=X16[keep16], obs=pd.DataFrame(
        {"cell_type": lab16[keep16], **base_obs},
        index=[f"{SAMPLE}_{n}" for n in cnt.obs_names[keep16]]), var=pd.DataFrame(index=genes))
    a16.obsm["spatial"] = par_um[keep16]
    write(a16, "finest_P2_016um", {**common, "source": "FineST adata_count.h5ad (measured 16um)",
                                   "input_md5": file_md5(SAVE / "adata_count.h5ad")})

    sel_par = np.flatnonzero(keep16)
    sub_mask = np.isin(parent, sel_par)
    sub_idx = np.flatnonzero(sub_mask)
    W = np.expm1(np.asarray(imp.X[sub_idx] if not sp.issparse(imp.X) else imp.X[sub_idx].toarray(),
                            dtype=np.float64))
    if (W < 0).any():
        raise ValueError("negative imputed expression after expm1")
    remap = -np.ones(len(par_um), dtype=np.int64)
    remap[sel_par] = np.arange(len(sel_par))
    Xs = disaggregate(X16[sel_par], W, remap[parent[sub_idx]])
    sub_um = subspot_offsets(sub_px[sub_idx], par_px[parent[sub_idx]], um)
    ds, ns = tree8.query(sub_um)
    labs = np.where(ds <= MAX_LABEL_DIST, lab8[ns], "")
    ok = labs != ""
    asub = ad.AnnData(X=Xs[ok], obs=pd.DataFrame(
        {"cell_type": labs[ok], **base_obs, "parent": cnt.obs_names[parent[sub_idx]][ok]},
        index=[f"{SAMPLE}_sub{i}" for i in sub_idx[ok]]), var=pd.DataFrame(index=genes))
    asub.obsm["spatial"] = sub_um[ok]
    write(asub, "finest_P2_imputed", {
        **common, "source": "FineST adata_imput.h5ad (8um sub-spots), multinomial split of "
                            "measured 16um bin counts with p ~ expm1(imputed)",
        "input_md5": file_md5(SAVE / "adata_imput.h5ad"), "seed": SEED,
        "sub_offset_um": SUB_OFFSET_UM, "n_subspots_unlabelled_dropped": int((~ok).sum())})

    a8 = vhd[:, list(genes)].copy()
    a8.X = sp.csr_matrix(a8.X).astype(np.float32)
    a8.obs = a8.obs[["cell_type", "sample", "condition", "patient"]].copy()
    write(a8, "finest_P2_008um", {**common, "source": "processed vhd_crc P2CRC (measured 8um), "
                                                     "FineST genes"})
    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
