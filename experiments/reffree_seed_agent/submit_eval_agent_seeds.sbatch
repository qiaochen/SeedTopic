#!/bin/bash
#SBATCH --job-name=eval_rf_agent
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/reffree_seed_agent/slurm_eval_rf_agent_%j.out
#SBATCH --error=experiments/reffree_seed_agent/slurm_eval_rf_agent_%j.err

set -eo pipefail

cd /illumina-sdcolo-02/scratch/deep_learning/cqiao/projects/SeedTopic

eval "$(micromamba shell hook --shell bash)"
micromamba activate seededntm

nvidia-smi -L

python -u experiments/reffree_seed_agent/run_eval_agent_seeds.py --all --clean
