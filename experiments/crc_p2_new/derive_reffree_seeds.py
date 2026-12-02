#!/usr/bin/env python
"""Reference-free seeds (Leiden + LLM annotation) for the CRC P2 section (env: seededntm).

Runs the existing pipeline in experiments/run_interactive_annotation.py (auto mode) on the
processed spatial data; no scRNA-seq reference is used. Needs network access to the LLM endpoint.

After derivation the mandatory type-collapse check is applied: every one of the K target types
must have >= 3 seed genes present in the spatial panel. On failure the seeds are written to
seeds_leiden_chatgpt_FAILED.json, the script exits with status 3, and the launcher skips
seedtopic_reffree (a total failure, not benchmarked).

Usage:
    python experiments/crc_p2_new/derive_reffree_seeds.py
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

sys.path.insert(0, str(C.PROJECT_ROOT))

logger = C.get_logger(__name__)

EXIT_TYPE_COLLAPSE = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-db-fetch", action="store_true",
                        help="Skip database marker fetching (passes through to the annotation pipeline)")
    args = parser.parse_args()

    import scanpy as sc
    from experiments import run_interactive_annotation as ria

    target_types = C.load_target_types()
    K = len(target_types)
    ria.DATA_BASE = C.PROCESSED_DIR.parent
    ria.DATASET_CONTEXTS[C.DATASET] = {
        "target_types": target_types,
        "tissue_desc": "Colorectal cancer tumor microenvironment, colon tissue, whole Visium HD section "
                       "(patient P2), segmented cells. Annotate into three broad compartments: Epithelial "
                       "(tumor and normal epithelium), Immune (lymphoid and myeloid), Stromal (fibroblasts, "
                       "smooth muscle, endothelial cells, pericytes, enteric glia)",
        "organ": "Colon",
        "condition": "Colorectal adenocarcinoma",
        "K": K,
        "study_ref": "Visium HD spatial transcriptomics of colorectal cancer, 10x Genomics dataset",
    }
    ctx = ria.DATASET_CONTEXTS[C.DATASET]
    logger.info(f"git commit: {C.git_hash()}")
    logger.info(f"Reference-free annotation: K={K}, types={target_types}")

    if C.REFFREE_WORK_DIR.exists():
        shutil.rmtree(C.REFFREE_WORK_DIR)
    C.REFFREE_WORK_DIR.mkdir(parents=True)
    ns = argparse.Namespace(dataset=C.DATASET, mode="auto", output_dir=str(C.REFFREE_WORK_DIR),
                            parse_response=False, skip_db_fetch=args.skip_db_fetch)
    ria.handle_normal_mode(ns, ctx)

    produced = C.REFFREE_WORK_DIR / f"{C.DATASET}_seeds.json"
    if not produced.exists():
        raise SystemExit(f"Annotation pipeline did not produce {produced}")
    seeds = C.load_seeds(produced)
    assert C.target_types_from_seeds(seeds) == target_types, "ref-free seeds topic order differs from ref-based"

    var_names = sc.read_h5ad(C.SPATIAL_PATH, backed="r").var_names
    problems = C.type_collapse_problems(seeds, target_types, var_names)
    if problems:
        failed = C.PROCESSED_DIR / "seeds_leiden_chatgpt_FAILED.json"
        with open(failed, "w") as f:
            json.dump({"seeds": seeds, "problems": problems}, f, indent=2)
        logger.error("TYPE COLLAPSE in reference-free seeds (total failure, not benchmarked):\n  "
                     + "\n  ".join(problems))
        logger.error(f"Saved for inspection: {failed}")
        sys.exit(EXIT_TYPE_COLLAPSE)

    with open(C.SEEDS_REFFREE_PATH, "w") as f:
        json.dump(seeds, f, indent=2)
    logger.info(f"Type-collapse check PASSED. Saved {C.SEEDS_REFFREE_PATH} (md5 {C.file_md5(C.SEEDS_REFFREE_PATH)})")
    for ct in target_types:
        logger.info(f"  {ct}: {len(seeds[ct]['features'])} genes ({seeds[ct].get('source', '')})")


if __name__ == "__main__":
    main()
