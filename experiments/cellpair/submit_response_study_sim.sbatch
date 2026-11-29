#!/bin/bash -l
#SBATCH --job-name=resp_study_s1
#SBATCH --partition=nice
#SBATCH --account=default
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_resp_study_s1_%j.out
#SBATCH --error=experiments/cellpair/slurm_resp_study_s1_%j.err
# sbatch experiments/cellpair/submit_response_study_sim.sbatch
set -eo pipefail
cd /illumina-sdcolo-02/scratch/deep_learning/cqiao/projects/SeedTopic
SNAP=experiments/cellpair/.run_response_study_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_response_study_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP"
