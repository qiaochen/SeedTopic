#!/usr/bin/env bash
#SBATCH --job-name=gp_sim_bench
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_sim_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_sim_%j.err
#
# Spatial Gene Program (GP) Simulation Benchmark (Stage 1)
# - Seed-major execution order (seed 0..4 across all 6 scenarios)
# - Clean start by default (wipes results_sim_gp before running)
# - Runs NicheCompass & Spectra automatically if their isolated micromamba envs exist
# - Runs --futility check after every seed and stops early if futile (exit code 3)
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

OUT_DIR="experiments/gene_programs/results_sim_gp"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/runs"

SCENARIOS=(
  gp_overlap_clean
  gp_sparse_02x
  gp_seed_drop_50
  gp_denovo_unseeded
  gp_diff_case_ctrl
  gp_null
)

HAS_NICHECOMPASS=0
HAS_SPECTRA=0
micromamba env list | grep -qw nichecompass && HAS_NICHECOMPASS=1 || true
micromamba env list | grep -qw spectra && HAS_SPECTRA=1 || true
echo "Detected isolated envs: nichecompass=$HAS_NICHECOMPASS spectra=$HAS_SPECTRA"

for SEED in 0 1 2 3 4; do
  echo "==================== SEED $SEED ===================="
  for SCEN in "${SCENARIOS[@]}"; do
    echo "--- Running $SCEN seed=$SEED (core methods + SeedTopic) ---"
    micromamba run -n seededntm python experiments/gene_programs/run_gp_benchmark.py \
      --scenario "$SCEN" --seed "$SEED" \
      --methods seedtopic score_genes aucell ucell nmf \
      --out "$OUT_DIR" --device cuda:0

    RUN_DIR="$OUT_DIR/runs/${SCEN}_s${SEED}"
    if [[ "$HAS_NICHECOMPASS" -eq 1 ]]; then
      echo "--- Adding NicheCompass for $SCEN seed=$SEED ---"
      micromamba run -n nichecompass python experiments/gene_programs/run_external_gp_method.py \
        --run-dir "$RUN_DIR" --method nichecompass
    fi
    if [[ "$HAS_SPECTRA" -eq 1 ]]; then
      echo "--- Adding Spectra for $SCEN seed=$SEED ---"
      micromamba run -n spectra python experiments/gene_programs/run_external_gp_method.py \
        --run-dir "$RUN_DIR" --method spectra
    fi
  done

  echo "--- Futility check after seed $SEED ---"
  set +e
  micromamba run -n seededntm python experiments/gene_programs/summarize_gp_benchmark.py \
    --out "$OUT_DIR" --futility
  RC=$?
  set -e
  if [[ "$RC" -eq 3 ]]; then
    echo "FUTILE after seed $SEED — stopping early per early-stop-futility rule."
    exit 0
  elif [[ "$RC" -ne 0 ]]; then
    echo "Summarizer failed with exit code $RC"
    exit "$RC"
  fi
done

echo "All 5 seeds completed successfully."
