#!/usr/bin/env bash
#SBATCH --job-name=k0_all
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/shared_spatial/logs/k0_all_%j.out
#SBATCH --error=experiments/shared_spatial/logs/k0_all_%j.err
#
# Complete the B=0 (K-only) slice of the full (Architecture x Readout) Cartesian grid
# across ALL 5 real GP datasets AND ALL 3 real PROGENy pathway cohorts (simplex, clr, simplex_sp6, clr_sp6).
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/shared_spatial/logs experiments/gene_programs/results_k0_universal experiments/pathways/results_k0_universal
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== k0_all start $(date) on $(hostname) ==="
"$PY_ST" experiments/shared_spatial/eval_kb_universal.py \
  --track gp --modes k_only \
  --out experiments/gene_programs/results_k0_universal --device cuda:0

"$PY_ST" experiments/shared_spatial/eval_kb_universal.py \
  --track pathways --modes k_only \
  --out experiments/pathways/results_k0_universal --device cuda:0
echo "=== k0_all COMPLETE $(date) ==="
