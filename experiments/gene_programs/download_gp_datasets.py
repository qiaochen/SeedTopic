#!/usr/bin/env python3
"""Download & prepare open-access ground-truth spatial gene-program benchmark datasets.

Datasets:
  1. Perturb-map (Dhainaut et al., Cell 2022; GEO GSE193460):
     Mouse KP lung adenocarcinoma 10x Visium with Pro-Code protein-barcoded CRISPR KO
     annotations (Tgfbr2 KO, Jak2 KO, WT).
  2. GBM 5-Layer Spatial Atlas (Greenwald et al., Cell 2024; GEO GSE237183):
     Human glioblastoma 10x Visium slides (19 sections) with published 14 consensus
     50-gene spatial meta-programs (hypoxia, MES, NPC/OPC/AC-like, Prolif-Metab, Vasc, etc.).
  3. MSigDB Hallmarks (MSigDB_Hallmark_2020 via gseapy):
     Human + mouse-capitalized Hallmark gene sets saved as JSON for zero-offline-drift runs.

Usage:
  python experiments/gene_programs/download_gp_datasets.py --dataset all
  python experiments/gene_programs/download_gp_datasets.py --dataset hallmarks
  python experiments/gene_programs/download_gp_datasets.py --dataset perturb_map
  python experiments/gene_programs/download_gp_datasets.py --dataset gbm_greenwald
"""
from __future__ import annotations

import argparse
import json
import logging
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE / "data"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("download_gp")

GEO_URLS = {
    "perturb_map": {
        "accession": "GSE193460",
        "tar_url": "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE193460&format=file",
        "series_url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193460/matrix/GSE193460_series_matrix.txt.gz",
    },
    "gbm_greenwald": {
        "accession": "GSE237183",
        "tar_url": "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE237183&format=file",
        "series_url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE237nnn/GSE237183/matrix/GSE237183_series_matrix.txt.gz",
    },
}

# Curated core Hallmark subset relevant to Perturb-map (Tgfbr2 KO & Jak2 KO) & tumor TME
PERTURBMAP_HALLMARKS = [
    "HALLMARK_TGF_BETA_SIGNALING",
    "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION",
    "HALLMARK_INTERFERON_GAMMA_RESPONSE",
    "HALLMARK_INTERFERON_ALPHA_RESPONSE",
    "HALLMARK_IL6_JAK_STAT3_SIGNALING",
    "HALLMARK_HYPOXIA",
    "HALLMARK_ANGIOGENESIS",
    "HALLMARK_G2M_CHECKPOINT",
    "HALLMARK_INFLAMMATORY_RESPONSE",
    "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
    "HALLMARK_GLYCOLYSIS",
]


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Already exists: %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
        return dest
    logger.info("Downloading %s -> %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": "SeedTopic-GP-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    logger.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def fetch_hallmarks() -> Path:
    import gseapy as gp

    out_dir = DATA_ROOT / "gene_sets"
    out_dir.mkdir(parents=True, exist_ok=True)
    human_path = out_dir / "msigdb_hallmark_human.json"
    mouse_path = out_dir / "msigdb_hallmark_mouse.json"

    lib = gp.get_library(name="MSigDB_Hallmark_2020", organism="Human")
    human_path.write_text(json.dumps(lib, indent=2))
    # Standard mouse symbol conversion (Title-case for non-acronyms; exact match checked at runtime)
    mouse_lib = {k: [g[0].upper() + g[1:].lower() if len(g) > 1 else g for g in v] for k, v in lib.items()}
    mouse_path.write_text(json.dumps(mouse_lib, indent=2))
    logger.info("Saved %d MSigDB Hallmarks -> %s & %s", len(lib), human_path, mouse_path)
    return human_path


def fetch_geo(tag: str) -> Path:
    spec = GEO_URLS[tag]
    out_dir = DATA_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    _download(spec["series_url"], out_dir / f"{spec['accession']}_series_matrix.txt.gz")
    _download(spec["tar_url"], out_dir / f"{spec['accession']}_RAW.tar")
    (out_dir / "MANIFEST.json").write_text(json.dumps(spec, indent=2))
    logger.info("Downloaded %s (%s) into %s", tag, spec["accession"], out_dir)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("hallmarks", "perturb_map", "gbm_greenwald", "all"), default="all")
    args = ap.parse_args()
    if args.dataset in ("hallmarks", "all"):
        fetch_hallmarks()
    if args.dataset in ("perturb_map", "all"):
        fetch_geo("perturb_map")
    if args.dataset in ("gbm_greenwald", "all"):
        fetch_geo("gbm_greenwald")


if __name__ == "__main__":
    main()
