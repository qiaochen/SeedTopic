#!/bin/bash -l
#SBATCH --job-name=crc_resp
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_crc_resp_%x_%j.out
set -eo pipefail
cd /illumina-sdcolo-02/scratch/deep_learning/cqiao/projects/SeedTopic
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_crc_resp_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_crc_response_topic_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$1"
