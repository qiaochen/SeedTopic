#!/usr/bin/env bash
#SBATCH --job-name=pw_stk
#SBATCH --partition=gpu,gpu_12h
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/pathways/logs/pw_stk_%j.out
#SBATCH --error=experiments/pathways/logs/pw_stk_%j.err
#
# Head-to-head SeedTopic K (0 background topics) on Track 3 Signaling Pathway benchmarks
# (14 signed pathways simulation x 4 scenarios x 3 seeds + 3 real PROGENy cohorts x full/drop50).
# Merges `seedtopic_k` directly into existing `results_sim_pathways/` and `results_real_pathways/`.
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/pathways/logs

PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== pw_stk (SeedTopic K, 0 bg topics) start $(date) on $(hostname) ==="

echo "--- Part 1: Signaling Pathway Simulation (seed-major, 3 seeds x 4 scenarios) ---"
for SEED in 0 1 2; do
  for SCEN in pw_clean pw_sparse_02x pw_drop50 pw_diff_case_ctrl; do
    echo "  sim seed=${SEED} scenario=${SCEN} ($(date))"
    "$PY_ST" experiments/pathways/run_pathway_sim.py \
      --scenario "$SCEN" --seed "$SEED" \
      --methods seedtopic_k \
      --out experiments/pathways/results_sim_pathways \
      --device cuda:0
  done
done

echo "--- Part 2: Real-Data PROGENy 14-Pathway Cohorts (3 datasets x full/drop50) ---"
for DS in perturbmap hcc_pd1 gbm; do
  for TASK in full drop50; do
    echo "  real ${DS} / ${TASK} ($(date))"
    "$PY_ST" experiments/pathways/run_real_pathways.py \
      --dataset "$DS" --task "$TASK" \
      --methods seedtopic_k \
      --out experiments/pathways/results_real_pathways \
      --device cuda:0
  done
done

echo "=== pw_stk COMPLETE $(date) ==="
