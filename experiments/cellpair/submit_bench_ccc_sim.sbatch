#!/bin/bash -l
#SBATCH --job-name=bench_ccc
#SBATCH --partition=slice
#SBATCH --cpus-per-task=48
#SBATCH --mem=600G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/cellpair/slurm_bench_ccc_%x_%j.out
#SBATCH --error=experiments/cellpair/slurm_bench_ccc_%x_%j.err
# CPU only. COMMOT needs ~8.3 GB per worker on a 30k-cell slide: MAX_PAR 2 x JOBS 24 ~ 400 GB.
# for s in 10 11 12 13 14; do sbatch --job-name=bench_ccc_s$s experiments/cellpair/submit_bench_ccc_sim.sbatch $s; done
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
SNAP=experiments/cellpair/.run_bench_ccc_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_bench_ccc_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
MAX_PAR=2 JOBS=24 bash "$SNAP" "$1"
