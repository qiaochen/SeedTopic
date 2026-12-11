#!/usr/bin/env bash
#SBATCH --job-name=extsim_setup
#SBATCH --partition=slice
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/cellpair/ext_sim_benchmark/logs/extsim_setup_%j.out
#SBATCH --error=experiments/cellpair/ext_sim_benchmark/logs/extsim_setup_%j.err
#
# Install scMultiSim (Nat Methods 2025) + sCCIgen (Genome Biol 2025) in isolated `extsim_r`
# env and generate 5 independent scMultiSim spatial CCI ground-truth replicates (seeds 0..4).
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/cellpair/ext_sim_benchmark/logs experiments/cellpair/ext_sim_benchmark/data

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
EXT_R="${ENV_ROOT}/extsim_r/bin/Rscript"

echo "=== extsim_setup start $(date) on $(hostname) ==="
if ! "${EXT_R}" -e "quit(status = ifelse(requireNamespace('scMultiSim', quietly = TRUE), 0, 1))" 2>/dev/null; then
  bash experiments/cellpair/ext_sim_benchmark/setup_ext_sim_env.sh
fi

for SEED in 0 1 2 3 4; do
  echo "--- Generating scMultiSim spatial CCI replicate seed=${SEED} ---"
  "${EXT_R}" experiments/cellpair/ext_sim_benchmark/generate_scmultisim_ccc.R \
    --seed "${SEED}" \
    --out "experiments/cellpair/ext_sim_benchmark/data/scmultisim_s${SEED}" \
    --ncells 1500
done
echo "=== extsim_setup done $(date) ==="
