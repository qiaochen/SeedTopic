#!/usr/bin/env bash
#SBATCH --job-name=ext_ccc_crc
#SBATCH --partition=slice
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/cellpair/slurm_ext_ccc_crc_%j.out
#SBATCH --error=experiments/cellpair/slurm_ext_ccc_crc_%j.err

set -eo pipefail

REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
REPO="${REPO_ROOT}"
cd "${REPO}"
eval "$(micromamba shell hook -s bash)"

echo "=== Step 1: Export paired crc_wtx cache ($(date)) on $(hostname) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_crc_benchmark.py --export

echo "=== Step 2: LIANA+ & CellPhoneDB (cccbench env, $(date)) ==="
micromamba activate cccbench
python experiments/cellpair/bench_ccc_tools.py --run real_crc_wtx --tool liana --jobs 12
python experiments/cellpair/bench_ccc_tools.py --run real_crc_wtx --tool cpdb --jobs 12

echo "=== Step 3: COMMOT spatial OT (commot env, $(date)) ==="
micromamba activate commot
python experiments/cellpair/bench_ccc_tools.py --run real_crc_wtx --tool commot --jobs 12

echo "=== Step 4: CellChat v2 spatial (cellchat env, $(date)) ==="
micromamba activate cellchat
Rscript experiments/cellpair/bench_ccc_cellchat.R \
  experiments/cellpair/bench_ccc_cache/real_crc_wtx \
  experiments/cellpair/bench_ccc_scores \
  12
micromamba activate cccbench
python experiments/cellpair/bench_ccc_tools.py --run real_crc_wtx --tool cellchat --jobs 1

echo "=== Step 5: Evaluate all methods + sign-flip calibration (seededntm env, $(date)) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_crc_benchmark.py --evaluate
echo "=== DONE ($(date)) ==="
