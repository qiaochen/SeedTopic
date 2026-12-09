#!/bin/bash -l
#SBATCH --job-name=finest_vhd
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/cellpair/slurm_finest_%j.out
#SBATCH --error=experiments/cellpair/slurm_finest_%j.err
set -eo pipefail
cd /illumina-sdcolo-02/scratch/deep_learning/cqiao/projects/SeedTopic
nvidia-smi -L || true
bash experiments/cellpair/run_finest.sh
