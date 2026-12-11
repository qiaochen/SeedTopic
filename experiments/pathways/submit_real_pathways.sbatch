#!/usr/bin/env bash
#SBATCH --job-name=pw_real
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/pathways/logs/pw_real_%j.out
#SBATCH --error=experiments/pathways/logs/pw_real_%j.err
#
# Real-Data Spatial Signaling Pathway Benchmark (PROGENy 14 pathways x 9 methods)
# across Perturb-map (CRISPR KO), HCC anti-PD-1 (immunotherapy), and Human GBM (anatomical + IDH).
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/pathways/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"

OUT_DIR="experiments/pathways/results_real_pathways"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== pw_real start $(date) on $(hostname) ==="
for DS in perturbmap hcc_pd1 gbm; do
  for TASK in full drop50; do
    echo "=== ${DS} / ${TASK} ($(date)) ==="
    "$PY_ST" experiments/pathways/run_real_pathways.py \
      --dataset "$DS" --task "$TASK" \
      --methods seedtopic progeny_ulm progeny_mlm ssgsea score_genes aucell ucell \
      --out "$OUT_DIR" --device cuda:0

    "$PY_NC" experiments/pathways/run_real_pathways.py \
      --dataset "$DS" --task "$TASK" \
      --methods nichecompass \
      --out "$OUT_DIR" --device cuda:0

    # Skip Spectra on 39.6k GBM inside this 8h job (would consume >5h); run on Perturb-map & HCC
    if [ "$DS" != "gbm" ]; then
      "$PY_SP" experiments/pathways/run_real_pathways.py \
        --dataset "$DS" --task "$TASK" \
        --methods spectra \
        --out "$OUT_DIR" --device cuda:0
    fi
  done
done
echo "=== pw_real COMPLETE $(date) ==="
