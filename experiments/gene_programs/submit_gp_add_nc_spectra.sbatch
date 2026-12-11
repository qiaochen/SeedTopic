#!/usr/bin/env bash
#SBATCH --job-name=gp_add_nc_sp
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_add_nc_sp_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_add_nc_sp_%j.err
#
# Add NicheCompass (Nat Genet 2025) & Spectra (Nat Biotech 2023) to all 6 completed
# seed-0 GP simulation runs without re-running SeedTopic, then refresh STAGE1.md.
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"
OUT_DIR="experiments/gene_programs/results_sim_gp"

echo "=== gp_add_nc_sp start $(date) on $(hostname) ==="
for RUN_DIR in "${OUT_DIR}"/runs/*_s0; do
  echo "--- Processing ${RUN_DIR} ---"
  if [ -x "${PY_NC}" ]; then
    "${PY_NC}" experiments/gene_programs/run_external_gp_method.py \
      --run-dir "${RUN_DIR}" --method nichecompass || echo "WARN: NicheCompass failed on ${RUN_DIR}"
  fi
  if [ -x "${PY_SP}" ]; then
    "${PY_SP}" experiments/gene_programs/run_external_gp_method.py \
      --run-dir "${RUN_DIR}" --method spectra || echo "WARN: Spectra failed on ${RUN_DIR}"
  fi
done

"${PY_ST}" experiments/gene_programs/summarize_gp_benchmark.py --out "${OUT_DIR}"
echo "=== gp_add_nc_sp done $(date) ==="
