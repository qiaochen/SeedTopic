#!/bin/bash
#SBATCH --job-name=verify_demos
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=demo/slurm_verify_demos_%j.out
#SBATCH --error=demo/slurm_verify_demos_%j.err
# Execute and verify both canonical SeedTopic demo notebooks in-place on a GPU node.
# Usage: sbatch demo/submit_verify_demos.sbatch
set -eo pipefail

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

ROOT=/illumina-sdcolo-02/scratch/deep_learning/cqiao/projects/SeedTopic
cd "$ROOT"
nvidia-smi -L

echo "=== Executing demo/demo_celltyping_modes.ipynb (visium_NPC: ref-based, hybrid blend, ref-free) ==="
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 \
    demo/demo_celltyping_modes.ipynb

echo "=== Executing demo/demo_spatial_ccc.ipynb (hcc_pd1: directed cell-pair CCC + mCLR) ==="
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 \
    demo/demo_spatial_ccc.ipynb

echo "=== BOTH DEMO NOTEBOOKS EXECUTED AND VERIFIED SUCCESSFULLY ==="
