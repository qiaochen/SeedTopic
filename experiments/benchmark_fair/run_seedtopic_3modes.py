#!/usr/bin/env python
"""Run all 3 canonical SeedTopic modes (topic-only, hybrid+blend, ref-free) on a
canonical processed dataset and save proportions CSVs + 10-metric JSONs.

Uses exact DECONV_MODE_DEFAULTS via seedtopic_api.py (zero changes to seededntm/).

Usage:
    micromamba run -n seededntm python experiments/benchmark_fair/run_seedtopic_3modes.py --dataset atera_BC
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "benchmark_fair"))

import seedtopic_api as st
from eval_correct_metrics import compute_metrics

PROC_DIR = PROJECT_ROOT / "experiments" / "benchmark_fair" / "data" / "processed"
RAW_OUT = PROJECT_ROOT / "experiments" / "benchmark_fair" / "raw_outputs"


def run_dataset(dataset: str, device: str = "cuda:0") -> None:
    ds_dir = PROC_DIR / dataset
    out_dir = RAW_OUT / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== SeedTopic 3-Mode Runner: {dataset} ({device}) ===", flush=True)
    adata = ad.read_h5ad(ds_dir / "spatial_adata.h5ad")
    adata_ref = ad.read_h5ad(ds_dir / "reference_subset.h5ad")
    gt_df = pd.read_csv(ds_dir / "ground_truth.csv")
    gt = gt_df["ground_truth"].astype(str).values
    if "Cluster" in adata_ref.obs.columns:
        ref_key = "Cluster"
    else:
        ref_key = "Annotation"

    seeds_ref = json.loads((ds_dir / "seeds.json").read_text())
    seeds_rf = json.loads((ds_dir / "seeds_leiden_chatgpt.json").read_text())

    # Validate zero type collapse & 100% gene existence
    var_set = set(adata.var_names)
    for tag, sd in [("seeds.json", seeds_ref), ("seeds_leiden_chatgpt.json", seeds_rf)]:
        for ct, info in sd.items():
            assert len(info["features"]) >= 3, f"{tag}: type collapse for {ct}"
            missing = [g for g in info["features"] if g not in var_set]
            assert not missing, f"{tag}: missing genes for {ct}: {missing[:5]}"

    results = {}

    # 1. SeedTopic (topic-only, ref-based)
    t0 = time.time()
    props_st, ct_names = st.fit_celltypes(adata, seeds_ref, mode="seedtopic", device=device)
    dt = time.time() - t0
    m_st = compute_metrics(props_st, ct_names, gt)
    pd.DataFrame(props_st, columns=ct_names).to_csv(out_dir / "seedtopic_proportions.csv", index=False)
    results["SeedTopic(topic-only)"] = {"metrics": m_st, "runtime_s": round(dt, 1)}
    print(f"  [SeedTopic(topic-only)] F1={m_st['F1']:.4f} AMI={m_st['AMI']:.4f} AUPRC={m_st['AUPRC']:.4f} ({dt:.1f}s)", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # 2. SeedTopic+blend (ref-based hybrid + dslevel_entgate NNLS)
    t0 = time.time()
    theta_b, ct_b = st.fit_celltypes(adata, seeds_ref, mode="seedtopic_blend", device=device)
    props_b, diag_b = st.blend_with_reference(adata, adata_ref, ref_key, seeds_ref, theta_b)
    dt = time.time() - t0
    m_b = compute_metrics(props_b, ct_b, gt)
    pd.DataFrame(props_b, columns=ct_b).to_csv(out_dir / "seedtopic_blend_proportions.csv", index=False)
    results["SeedTopic+blend"] = {"metrics": m_b, "runtime_s": round(dt, 1), "blend_diag": diag_b}
    print(f"  [SeedTopic+blend]       F1={m_b['F1']:.4f} AMI={m_b['AMI']:.4f} AUPRC={m_b['AUPRC']:.4f} ({dt:.1f}s)", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # 3. SeedTopic (ref-free, Agent v4.1)
    t0 = time.time()
    props_rf, ct_rf = st.fit_celltypes(adata, seeds_rf, mode="seedtopic_reffree", device=device)
    dt = time.time() - t0
    m_rf = compute_metrics(props_rf, ct_rf, gt)
    pd.DataFrame(props_rf, columns=ct_rf).to_csv(out_dir / "seedtopic_reffree_proportions.csv", index=False)
    results["SeedTopic(ref-free)"] = {"metrics": m_rf, "runtime_s": round(dt, 1)}
    print(f"  [SeedTopic(ref-free)]   F1={m_rf['F1']:.4f} AMI={m_rf['AMI']:.4f} AUPRC={m_rf['AUPRC']:.4f} ({dt:.1f}s)", flush=True)

    (out_dir / "seedtopic_3modes_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"  [SAVED] {out_dir / 'seedtopic_3modes_metrics.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    run_dataset(args.dataset, device=args.device)


if __name__ == "__main__":
    main()
