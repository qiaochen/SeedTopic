#!/usr/bin/env bash
#SBATCH --job-name=gp_sim_bench
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_sim_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_sim_%j.err
#
# Spatial Gene Program (GP) Simulation Benchmark (Stage 1)
# - Seed-major execution order (seed 0..4 across all 6 scenarios)
# - Clean start by default (wipes results_sim_gp before running)
# - Uses direct python binary paths (immune to libmamba NFS lock contention)
# - Runs NicheCompass & Spectra automatically if their isolated micromamba envs exist
# - Runs --futility check after every seed and stops early if futile (exit code 3)
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"
# Fallback if micromamba created envs under default prefix
[ ! -x "$PY_NC" ] && PY_NC="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/nichecompass/bin/python"
[ ! -x "$PY_SP" ] && PY_SP="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/spectra/bin/python"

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
[ -x "$PY_NC" ] && HAS_NICHECOMPASS=1
[ -x "$PY_SP" ] && HAS_SPECTRA=1
echo "=== gp_sim_bench start $(date) on $(hostname) ==="
echo "Detected isolated envs: nichecompass=$HAS_NICHECOMPASS ($PY_NC) spectra=$HAS_SPECTRA ($PY_SP)"

for SEED in 0 1 2 3 4; do
  echo "==================== SEED $SEED ($(date)) ===================="
  for SCEN in "${SCENARIOS[@]}"; do
    echo "--- Running $SCEN seed=$SEED (SeedTopic + ScoreGenes + AUCell + UCell + NMF) ---"
    "$PY_ST" experiments/gene_programs/run_gp_benchmark.py \
      --scenario "$SCEN" --seed "$SEED" \
      --methods seedtopic score_genes aucell ucell nmf \
      --out "$OUT_DIR" --device cuda:0

    RUN_DIR="$OUT_DIR/runs/${SCEN}_s${SEED}"
    if [[ "$HAS_NICHECOMPASS" -eq 1 ]]; then
      echo "--- Adding NicheCompass for $SCEN seed=$SEED ---"
      "$PY_NC" experiments/gene_programs/run_external_gp_method.py \
        --run-dir "$RUN_DIR" --method nichecompass || echo "WARN: NicheCompass failed for $SCEN seed=$SEED"
    fi
    if [[ "$HAS_SPECTRA" -eq 1 ]]; then
      echo "--- Adding Spectra for $SCEN seed=$SEED ---"
      "$PY_SP" experiments/gene_programs/run_external_gp_method.py \
        --run-dir "$RUN_DIR" --method spectra || echo "WARN: Spectra failed for $SCEN seed=$SEED"
    fi
  done

  echo "--- Futility check after seed $SEED ---"
  set +e
  "$PY_ST" experiments/gene_programs/summarize_gp_benchmark.py \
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

echo "=== All 5 seeds completed successfully ($(date)) ==="
