#!/bin/bash
#SBATCH --job-name=bench_exp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/benchmark_fair/logs/slurm_exp_%x_%j.out
#SBATCH --error=experiments/benchmark_fair/logs/slurm_exp_%x_%j.err

set -eo pipefail

DATASET="${1:?Usage: sbatch submit_expanded_9methods.sbatch <dataset> <track>}"
TRACK="${2:?Track must be one of: seedtopic3 | stamp | transpa | cell2loc | stereoscope}"

cd /illumina-sdcolo-02/scratch/deep_learning/cqiao/projects/SeedTopic
mkdir -p experiments/benchmark_fair/logs

eval "$(micromamba shell hook --shell bash)"
nvidia-smi -L

echo "=== Dataset=${DATASET} | Track=${TRACK} | Start=$(date) ==="

case "$TRACK" in
  seedtopic3)
    micromamba activate seededntm
    python -u experiments/benchmark_fair/run_seedtopic_3modes.py --dataset "$DATASET" --device cuda:0
    ;;
  stamp)
    micromamba activate seededntm
    python -u experiments/benchmark_fair/run_fair_benchmark.py --dataset "$DATASET" --methods stamp
    ;;
  transpa)
    micromamba activate transpa
    python -u experiments/benchmark_fair/run_fair_benchmark.py --dataset "$DATASET" --methods flashdeconv rctd marker_scoring
    ;;
  cell2loc)
    micromamba activate cell2loc
    python -u experiments/benchmark_cell2loc/run_cell2loc_benchmark.py --dataset "$DATASET" --methods cell2location --device cuda
    ;;
  stereoscope)
    micromamba activate cell2loc
    python -u experiments/benchmark_cell2loc/run_cell2loc_benchmark.py --dataset "$DATASET" --methods stereoscope --device cuda
    ;;
  *)
    echo "Unknown track: $TRACK"
    exit 1
    ;;
esac

echo "=== Done Dataset=${DATASET} | Track=${TRACK} | End=$(date) ==="
