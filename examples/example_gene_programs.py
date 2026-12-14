#!/usr/bin/env python3
"""Worked Example: Spatial Gene Program Discovery with SeedTopic (K+3, SGCN, bg_logit=auto).

Demonstrates:
  1. Validating seed gene sets against a raw-count spatial AnnData.
  2. Training canonical SeedTopic once (K seeded programs + 3 unseeded background topics,
     1-hop per-slide k=6 SGCN, parameter-free bg_logit="auto").
  3. Reading out program activities from the exact same trained posterior theta via:
       - readout="proportion"    (default: within-compartment, homogeneous cohorts, multi-niche)
       - readout="bg_normalized" (disease/tumor vs. intact normal parenchyma)
       - readout="auto"          (label-free posterior regime selector; supports subset_mask)

Usage:
  # On a real spatial dataset + seed JSON (recommended on a GPU compute node):
  python examples/example_gene_programs.py \
      --adata path/to/spatial_adata.h5ad \
      --seeds path/to/hallmark_seeds.json \
      --readout auto \
      --device cuda:0

  # Quick self-contained synthetic demo (no external files needed):
  python examples/example_gene_programs.py --demo --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments" / "shared_spatial", ROOT / "experiments" / "gene_programs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from auto_select_readout import compute_seedtopic_readout
from eval_kb_universal import fit_kb_and_readouts


def _make_demo_adata(n_spots: int = 600, n_programs: int = 6, seed: int = 0) -> tuple[ad.AnnData, dict]:
    """Create a tiny 2-compartment (Tumor Core vs. Normal Parenchyma) spatial NB dataset."""
    rng = np.random.default_rng(seed)
    n_genes = n_programs * 15 + 120
    genes = [f"G{i:03d}" for i in range(n_genes)]
    coords = rng.uniform(0, 1000, size=(n_spots, 2))
    is_tumor = coords[:, 0] < 450.0  # left half = tumor lesion, right half = normal parenchyma

    lam = np.full((n_spots, n_genes), 0.3, dtype=np.float64)
    seeds = {}
    for k in range(n_programs):
        g_idx = list(range(k * 15, (k + 1) * 15))
        seeds[f"Program_{k:02d}"] = {"topic_index": k, "genes": [genes[g] for g in g_idx]}
        # Co-activate all programs in tumor region with varying amplitudes
        amp = 4.5 if k < 2 else 2.2
        lam[is_tumor, :][:, g_idx] += amp
    # Normal parenchyma expresses background genes
    lam[~is_tumor, n_programs * 15 :] += 2.5

    counts = rng.poisson(lam).astype(np.float32)
    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame({
            "slide": "demo_slide_1",
            "region": np.where(is_tumor, "Tumor", "Normal"),
        }, index=[f"spot_{i}" for i in range(n_spots)]),
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["spatial"] = coords
    return adata, seeds


def _normalize_seed_dict(raw: dict) -> dict:
    """Accept either {'Prog': {'topic_index': i, 'genes': [...]}} or {'Prog': ['G1', ...]}."""
    out = {}
    for idx, (name, val) in enumerate(sorted(raw.items())):
        if isinstance(val, dict):
            genes = val.get("genes") or val.get("features") or []
            t_idx = int(val.get("topic_index", idx))
        else:
            genes = list(val)
            t_idx = idx
        out[name] = {"topic_index": t_idx, "genes": list(genes)}
    return out


def main():
    ap = argparse.ArgumentParser(description="SeedTopic Spatial Gene Programs Example")
    ap.add_argument("--adata", type=Path, help="Path to raw-count spatial AnnData (.h5ad)")
    ap.add_argument("--seeds", type=Path, help="Path to seed JSON file")
    ap.add_argument("--demo", action="store_true", help="Run on a tiny built-in synthetic spatial tissue")
    ap.add_argument("--readout", choices=["proportion", "bg_normalized", "auto"], default="auto")
    ap.add_argument("--device", default="cuda:0", help="Compute device (e.g., cuda:0 or cpu)")
    ap.add_argument("--n-epochs", type=int, default=800, help="Canonical training epochs (800)")
    ap.add_argument("--out", type=Path, default=None, help="Optional output CSV path for program activities")
    args = ap.parse_args()

    if args.demo:
        adata, seeds = _make_demo_adata()
    else:
        if not args.adata or not args.seeds:
            ap.error("Provide --adata and --seeds, or pass --demo.")
        adata = sc.read_h5ad(args.adata)
        seeds = _normalize_seed_dict(json.loads(args.seeds.read_text()))

    # Mandatory validation: all seed genes must exist in adata.var_names with >=3 genes/program
    var_set = set(adata.var_names)
    for name, info in seeds.items():
        missing = [g for g in info["genes"] if g not in var_set]
        assert not missing, f"Program {name!r} has missing genes not in adata.var_names: {missing[:5]}"
        assert len(info["genes"]) >= 3, f"Program {name!r} has <3 seed genes ({len(info['genes'])})"

    prog_names = [k for k, _ in sorted(seeds.items(), key=lambda kv: kv[1]["topic_index"])]
    print(f"Fitting universal SeedTopic (K={len(prog_names)} + 3 unseeded, SGCN, bg_logit=auto) on {adata.shape}...")
    _, _, theta = fit_kb_and_readouts(
        adata, seeds,
        mode="fixed_b3_unseeded",
        device=args.device,
        n_epochs=args.n_epochs,
        sgcn=True,
        bg_logit="auto",
    )

    # Readout 1: Default universal "proportion"
    dec_prop = compute_seedtopic_readout(theta, adata, n_seeded=len(prog_names), readout="proportion")
    # Readout 2: Requested readout ("proportion", "bg_normalized", or "auto")
    dec_req = compute_seedtopic_readout(theta, adata, n_seeded=len(prog_names), readout=args.readout)

    print(
        f"Posterior diagnostics: median(theta_bg)={dec_req.median_bg:.3f}, "
        f"IQR(theta_bg)={dec_req.iqr_bg:.3f}, PC1_alr={dec_req.pc1_alr:.3f}"
    )
    print(f"Requested readout={args.readout!r} -> resolved={dec_req.readout!r} ({dec_req.regime})")

    if args.demo:
        # Also show compartment-specific subset_mask usage on Tumor-only spots
        tumor_mask = (adata.obs["region"] == "Tumor").to_numpy()
        dec_tumor = compute_seedtopic_readout(
            theta, adata, n_seeded=len(prog_names), readout="auto", subset_mask=tumor_mask,
        )
        print(
            f"With subset_mask=(region=='Tumor'): median(theta_bg)={dec_tumor.median_bg:.3f} "
            f"-> resolved={dec_tumor.readout!r} ({dec_tumor.regime})"
        )

    df = pd.DataFrame(dec_req.usage, index=adata.obs_names, columns=prog_names)
    print("\nTop 5 spots (inferred program activity):")
    print(df.head().round(4))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out)
        print(f"Saved activity matrix to {args.out}")


if __name__ == "__main__":
    main()
