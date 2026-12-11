#!/usr/bin/env bash
#SBATCH --job-name=gp_sim_s14
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_sim_s14_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_sim_s14_%j.err
#
# Complete seeds 1..4 of the 5-scenario seeded Spatial Gene-Program simulation benchmark
# (seed 0 already completed across all 7 methods with identical code) in seed-major order
# with automatic per-seed --futility checking.
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"

OUT_DIR="experiments/gene_programs/results_sim_gp"
mkdir -p "$OUT_DIR/runs"

SCENARIOS=(
  gp_overlap_clean
  gp_sparse_02x
  gp_seed_drop_50
  gp_diff_case_ctrl
  gp_null
)

echo "=== gp_sim_s14 start $(date) on $(hostname) ==="
for SEED in 1 2 3 4; do
  echo "==================== SEED $SEED ($(date)) ===================="
  for SCEN in "${SCENARIOS[@]}"; do
    RUN_DIR="$OUT_DIR/runs/${SCEN}_s${SEED}"
    rm -rf "$RUN_DIR"
    echo "--- Running $SCEN seed=$SEED (SeedTopic + ScoreGenes + AUCell + UCell + NMF) ---"
    "$PY_ST" experiments/gene_programs/run_gp_benchmark.py \
      --scenario "$SCEN" --seed "$SEED" \
      --methods seedtopic score_genes aucell ucell nmf \
      --out "$OUT_DIR" --device cuda:0

    echo "--- Adding NicheCompass for $SCEN seed=$SEED ---"
    "$PY_NC" experiments/gene_programs/run_external_gp_method.py \
      --run-dir "$RUN_DIR" --method nichecompass

    echo "--- Adding Spectra for $SCEN seed=$SEED ---"
    "$PY_SP" experiments/gene_programs/run_external_gp_method.py \
      --run-dir "$RUN_DIR" --method spectra
  done

  echo "--- Futility check after seed $SEED ---"
  set +e
  "$PY_ST" experiments/gene_programs/summarize_gp_benchmark.py --out "$OUT_DIR" --futility
  RC=$?
  set -e
  if [[ "$RC" -eq 3 ]]; then
    echo "FUTILE after seed $SEED — stopping early per early-stop-futility rule."
    exit 0
  elif [[ "$RC" -ne 0 ]]; then
    echo "ERROR: summarizer exited with code $RC"
    exit "$RC"
  fi
done

echo "=== gp_sim_s14 COMPLETE $(date) ==="
