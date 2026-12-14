#!/usr/bin/env python
"""Evaluate agent-derived reference-free seeds using canonical SeedTopic(ref-free).

Uses the exact immutable canonical pipeline (`seedtopic_api.fit_celltypes(..., mode="seedtopic_reffree")`)
and `experiments/benchmark_fair/eval_correct_metrics.compute_metrics()` across all 10 metrics.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import anndata as ad
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "benchmark_fair"))

import seedtopic_api as st
from experiments.benchmark_fair.eval_correct_metrics import compute_metrics

PROCESSED_DIR = PROJECT_ROOT / "experiments" / "benchmark_fair" / "data" / "processed"
AGENT_DIR = PROJECT_ROOT / "experiments" / "reffree_seed_agent"
SEEDS_DIR = AGENT_DIR / "seeds"
RESULTS_DIR = AGENT_DIR / "results"

ALL_DATASETS = ["visium_NPC", "visiumHD_CRC_I", "visiumHD_CRC_II", "xenium_BC"]
METRICS = ["F1", "Precision", "Recall", "AMI", "ARI", "AUPRC", "Pearson", "Spearman", "RMSE", "JSD"]

# Current canonical SeedTopic(ref-free) baseline from REPORT.md (DECONV_MODE_DEFAULTS)
BASELINE_REFFREE = {
    "visium_NPC": {"F1": 0.4295, "AMI": 0.3634, "AUPRC": 0.4957},
    "visiumHD_CRC_I": {"F1": 0.5690, "AMI": 0.5780, "AUPRC": 0.7453},
    "visiumHD_CRC_II": {"F1": 0.2826, "AMI": 0.1829, "AUPRC": 0.5221},
    "xenium_BC": {"F1": 0.5370, "AMI": 0.6315, "AUPRC": 0.6389},
}


def get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["/usr/bin/git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT
        ).decode().strip()
    except Exception:
        return "unknown"


def evaluate_dataset(dataset: str, device: str = "cuda") -> dict:
    data_dir = PROCESSED_DIR / dataset
    seed_path = SEEDS_DIR / f"{dataset}_agent_seeds.json"
    assert seed_path.exists(), f"Missing agent seeds: {seed_path}"

    adata = ad.read_h5ad(data_dir / "spatial_adata.h5ad")
    agent_seeds = json.loads(seed_path.read_text())
    gt_labels = pd.read_csv(data_dir / "ground_truth.csv")["ground_truth"].astype(str).to_numpy()

    # Mandatory anti-collapse & gene-existence check
    var_set = set(adata.var_names)
    expected_k = len(set(gt_labels))
    assert len(agent_seeds) == expected_k, f"Type collapse: {len(agent_seeds)} != {expected_k}"
    for ct, info in agent_seeds.items():
        feats = info["features"]
        assert len(feats) >= 3, f"Type collapse on {ct}: {len(feats)} genes"
        missing = [g for g in feats if g not in var_set]
        assert not missing, f"Missing genes in {dataset}/{ct}: {missing}"

    print(f"[{dataset}] Running canonical SeedTopic(ref-free) | shape={adata.shape} | K={expected_k} | device={device}", flush=True)
    t0 = time.time()
    theta, ct_names = st.fit_celltypes(adata, agent_seeds, mode="seedtopic_reffree", device=device)
    runtime_s = round(time.time() - t0, 1)

    m = compute_metrics(theta, ct_names, gt_labels)
    metrics_out = {k: round(float(m[k]), 4) for k in METRICS}

    base = BASELINE_REFFREE[dataset]
    print(
        f"[{dataset}] DONE ({runtime_s}s) | "
        f"F1={metrics_out['F1']:.4f} (base {base['F1']:.4f}, {metrics_out['F1']-base['F1']:+.4f}) | "
        f"AMI={metrics_out['AMI']:.4f} (base {base['AMI']:.4f}, {metrics_out['AMI']-base['AMI']:+.4f}) | "
        f"AUPRC={metrics_out['AUPRC']:.4f} (base {base['AUPRC']:.4f}, {metrics_out['AUPRC']-base['AUPRC']:+.4f})",
        flush=True,
    )

    result = {
        "dataset": dataset,
        "method": "SeedTopic(ref-free-agent)",
        "timestamp": datetime.now().isoformat(),
        "git_commit": get_git_hash(),
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "K": expected_k,
        "runtime_s": runtime_s,
        "seed_path": str(seed_path),
        "metrics": metrics_out,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{dataset}_result.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=ALL_DATASETS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean and RESULTS_DIR.exists():
        for f in RESULTS_DIR.glob("*.json"):
            f.unlink()

    datasets = ALL_DATASETS if args.all else [args.dataset]
    if not datasets or datasets == [None]:
        parser.error("Specify --dataset or --all")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_res = {}
    for ds in datasets:
        all_res[ds] = evaluate_dataset(ds, device=device)

    (RESULTS_DIR / "all_results.json").write_text(json.dumps(all_res, indent=2))
    print("\n=== SUMMARY (Agent Ref-Free vs Current Leiden-ChatGPT Ref-Free) ===", flush=True)
    for ds, r in all_res.items():
        m = r["metrics"]
        b = BASELINE_REFFREE[ds]
        print(
            f"{ds:<18s} | F1: {b['F1']:.4f} -> {m['F1']:.4f} ({m['F1']-b['F1']:+.4f}) | "
            f"AMI: {b['AMI']:.4f} -> {m['AMI']:.4f} ({m['AMI']-b['AMI']:+.4f}) | "
            f"AUPRC: {b['AUPRC']:.4f} -> {m['AUPRC']:.4f} ({m['AUPRC']-b['AUPRC']:+.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
