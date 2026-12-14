#!/usr/bin/env python3
"""Worked Example: Spatial Signaling Pathway Activity (PROGENy 14) with SeedTopic.

Demonstrates single-fit multi-contrast evaluation from ONE trained SeedTopic model
(K=14 + 3 unseeded background topics, 1-hop per-slide k=6 SGCN, bg_logit="auto"):
  - Contrast 1 (within-tumor perturbation, e.g. WT_tumor vs. CRISPR_KO):
    passes subset_mask=(ko_group != "Normal") -> readout="auto" keeps "proportion".
  - Contrast 2 (Tumor vs. Normal parenchyma):
    passes subset_mask=isin(ko_group, ["WT_tumor", "Normal"]) -> readout="auto" selects "bg_normalized".

Usage:
  # Run on real Perturb-map Visium cohort (requires downloaded GSE193460 + GPU node):
  python examples/example_signaling_pathways.py --dataset perturbmap --device cuda:0

  # Quick self-contained synthetic demo (no external files needed):
  python examples/example_signaling_pathways.py --demo --device cuda:0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments" / "shared_spatial", ROOT / "experiments" / "pathways"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from auto_select_readout import compute_seedtopic_readout
from eval_kb_universal import fit_kb_and_readouts


def _make_demo_pathway_adata(n_spots: int = 750, seed: int = 0) -> tuple[ad.AnnData, dict, list[str]]:
    """Create a 3-compartment spatial tissue (WT_tumor, KO_tumor, Normal) with 6 signaling pathways."""
    rng = np.random.default_rng(seed)
    pw_names = ["MAPK", "EGFR", "Hypoxia", "VEGF", "JAK-STAT", "TGFb"]
    n_pw = len(pw_names)
    n_genes = n_pw * 15 + 120
    genes = [f"PWG{i:03d}" for i in range(n_genes)]
    coords = rng.uniform(0, 1000, size=(n_spots, 2))

    # Left third = WT_tumor, middle third = KO_tumor (JAK-STAT knocked out), right third = Normal
    grp = np.where(coords[:, 0] < 333, "WT_tumor", np.where(coords[:, 0] < 666, "KO_tumor", "Normal"))
    lam = np.full((n_spots, n_genes), 0.3, dtype=np.float64)
    seeds = {}
    for k, pw in enumerate(pw_names):
        g_idx = list(range(k * 15, (k + 1) * 15))
        seeds[pw] = {"topic_index": k, "genes": [genes[g] for g in g_idx]}
        if pw == "JAK-STAT":
            lam[grp == "WT_tumor", :][:, g_idx] += 3.5
            lam[grp == "KO_tumor", :][:, g_idx] += 0.4
        else:
            amp = 4.5 if pw in ("Hypoxia", "MAPK") else 2.2
            lam[grp != "Normal", :][:, g_idx] += amp
    lam[grp == "Normal", n_pw * 15 :] += 2.8

    adata = ad.AnnData(
        X=rng.poisson(lam).astype(np.float32),
        obs=pd.DataFrame({"slide": "demo_slide_1", "ko_group": grp}, index=[f"spot_{i}" for i in range(n_spots)]),
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["spatial"] = coords
    return adata, seeds, pw_names


def main():
    ap = argparse.ArgumentParser(description="SeedTopic Spatial Signaling Pathways Example")
    ap.add_argument("--dataset", choices=["perturbmap", "hcc_pd1", "gbm"], default=None,
                    help="Run on one of the Track 3 real Visium cohorts")
    ap.add_argument("--demo", action="store_true", help="Run on a tiny built-in 3-compartment demo tissue")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-epochs", type=int, default=800)
    args = ap.parse_args()

    if args.demo:
        adata, seeds, pw_names = _make_demo_pathway_adata()
    elif args.dataset is not None:
        import run_real_pathways as rpw
        adata, seeds, _, pw_names = rpw.load_real_pathway_adata(args.dataset, n_hvg=2000)
    else:
        ap.error("Provide --dataset {perturbmap,hcc_pd1,gbm} or pass --demo.")

    print(f"Training ONE universal SeedTopic model (K={len(pw_names)} + 3 unseeded, SGCN, bg_logit=auto) on {adata.shape}...")
    _, _, theta = fit_kb_and_readouts(
        adata, seeds,
        mode="fixed_b3_unseeded",
        device=args.device,
        n_epochs=args.n_epochs,
        sgcn=True,
        bg_logit="auto",
    )

    if "ko_group" in adata.obs.columns:
        grp = adata.obs["ko_group"].astype(str).to_numpy()
        # Contrast 1: Within-tumor perturbation (exclude Normal parenchyma via subset_mask)
        dec_ko = compute_seedtopic_readout(
            theta, adata, n_seeded=len(pw_names), readout="auto", subset_mask=(grp != "Normal"),
        )
        # Contrast 2: Tumor vs. Normal parenchyma
        dec_tn = compute_seedtopic_readout(
            theta, adata, n_seeded=len(pw_names), readout="auto",
            subset_mask=np.isin(grp, ["WT_tumor", "Normal"]),
        )
        print(f"Within-tumor KO contrast -> readout={dec_ko.readout!r} ({dec_ko.regime})")
        print(f"Tumor vs. Normal contrast -> readout={dec_tn.readout!r} ({dec_tn.regime})")
    else:
        dec = compute_seedtopic_readout(theta, adata, n_seeded=len(pw_names), readout="auto")
        print(f"Full cohort -> readout={dec.readout!r} ({dec.regime})")


if __name__ == "__main__":
    main()
