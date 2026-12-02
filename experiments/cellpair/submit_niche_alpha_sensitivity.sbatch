#!/bin/bash -l
#SBATCH --job-name=niche_alpha
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/cellpair/slurm_niche_alpha_%j.out
#SBATCH --error=experiments/cellpair/slurm_niche_alpha_%j.err
# sbatch --job-name=niche_alpha_s5 experiments/cellpair/submit_niche_alpha_sensitivity.sbatch 5 "20 2" "null depth contact_4 contact_16 contact_64"
set -eo pipefail
cd /illumina-sdcolo-02/scratch/deep_learning/cqiao/projects/SeedTopic
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_niche_alpha_sensitivity.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_niche_alpha_sensitivity.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$@"
