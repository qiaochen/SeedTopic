#!/usr/bin/env bash
#SBATCH --job-name=ext_ccc_finest
#SBATCH --partition=slice
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/cellpair/slurm_ext_ccc_finest_%j.out
#SBATCH --error=experiments/cellpair/slurm_ext_ccc_finest_%j.err
set -eo pipefail

REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
REPO="${REPO_ROOT}"
cd "${REPO}"
eval "$(micromamba shell hook -s bash)"

echo "=== Step 1: Export FineST 016um / imputed / 008um caches ($(date)) on $(hostname) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_multicohort.py --export-finest

for RUN in real_finest_P2_016um real_finest_P2_imputed real_finest_P2_008um; do
  echo "=== [$RUN] LIANA+ ($(date)) ==="
  micromamba activate cccbench
  /usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run "$RUN" --tool liana --jobs 4

  echo "=== [$RUN] CellPhoneDB ($(date)) ==="
  /usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run "$RUN" --tool cpdb --jobs 4

  echo "=== [$RUN] CellChat v2 ($(date)) ==="
  micromamba activate cellchat
  /usr/bin/time -v Rscript experiments/cellpair/bench_ccc_cellchat.R \
    "experiments/cellpair/bench_ccc_cache/$RUN" \
    experiments/cellpair/bench_ccc_scores \
    4
  micromamba activate cccbench
  python experiments/cellpair/bench_ccc_tools.py --run "$RUN" --tool cellchat --jobs 1

  echo "=== [$RUN] COMMOT spatial OT ($(date)) ==="
  micromamba activate commot
  /usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run "$RUN" --tool commot --jobs 4
done

echo "=== Step 5: Evaluate FineST ($(date)) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_multicohort.py --eval-finest
echo "=== DONE finest_P2CRC ($(date)) ==="
