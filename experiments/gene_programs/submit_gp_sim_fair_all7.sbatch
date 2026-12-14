#!/usr/bin/env bash
#SBATCH --job-name=gp_sim_fair
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_sim_fair_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_sim_fair_%j.err
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"

OUT_EXT="experiments/gene_programs/results_sim_gp_fair"
OUT_ST="experiments/gene_programs/results_sgcn_auto_sim_fair"
rm -rf "${OUT_EXT}" "${OUT_ST}"
mkdir -p experiments/gene_programs/logs "${OUT_EXT}" "${OUT_ST}"

SCENARIOS=(gp_overlap_clean gp_sparse_02x gp_seed_drop_50 gp_diff_case_ctrl gp_null)

echo "=== gp_sim_fair start $(date) on $(hostname) ==="
# 1. SeedTopic universal (K+3, SGCN, bg_logit=auto, simplex_sp6) with fair z-scored F1
"${PY_ST}" experiments/shared_spatial/eval_sim_parity_b3.py \
  --track gp --seeds 0 1 2 --mode fixed_b3_unseeded --sgcn --bg-logit auto \
  --out "${OUT_ST}" --device cuda:0

# 2. All 6 external baselines in seed-major order with identical fair z-scored F1
for SEED in 0 1 2; do
  for SCEN in "${SCENARIOS[@]}"; do
    echo "--- Seed=${SEED} Scenario=${SCEN} ---"
    "${PY_ST}" experiments/gene_programs/run_gp_benchmark.py \
      --scenario "${SCEN}" --seed "${SEED}" \
      --methods score_genes aucell ucell nmf \
      --out "${OUT_EXT}" --device cuda:0
    RUN_DIR="${OUT_EXT}/runs/${SCEN}_s${SEED}"
    "${PY_NC}" experiments/gene_programs/run_external_gp_method.py \
      --run-dir "${RUN_DIR}" --method nichecompass
    "${PY_SP}" experiments/gene_programs/run_external_gp_method.py \
      --run-dir "${RUN_DIR}" --method spectra
  done
done

"${PY_ST}" experiments/gene_programs/summarize_gp_benchmark.py --out "${OUT_EXT}"
echo "=== gp_sim_fair COMPLETE $(date) ==="
