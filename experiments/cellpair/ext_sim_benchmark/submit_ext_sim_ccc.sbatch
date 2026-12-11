#!/usr/bin/env bash
#SBATCH --job-name=extsim_ccc
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/cellpair/ext_sim_benchmark/logs/extsim_ccc_%j.out
#SBATCH --error=experiments/cellpair/ext_sim_benchmark/logs/extsim_ccc_%j.err
#
# Run canonical SeedTopic CCC vs raw L*R & CellPhoneDB-mean on the 5 scMultiSim replicates.
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/cellpair/ext_sim_benchmark/logs experiments/cellpair/ext_sim_benchmark/results

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"

echo "=== extsim_ccc start $(date) on $(hostname) ==="
"${PY_ST}" experiments/cellpair/ext_sim_benchmark/run_ext_sim_ccc.py \
  --data-root experiments/cellpair/ext_sim_benchmark/data \
  --out experiments/cellpair/ext_sim_benchmark/results
echo "=== extsim_ccc done $(date) ==="
