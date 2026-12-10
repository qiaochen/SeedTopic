#!/bin/bash -l
#SBATCH --job-name=harm_label
#SBATCH --partition=slice
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_harm_label_%j.out
# Step 1 of niche_contact_harmonics.py: Harmonics niches on xenium_pf (CPU, harmonics env).
# Clean start: results_niche_contact_harmonics is removed first.
#   L=$(sbatch --parsable experiments/cellpair/submit_niche_contact_harmonics_label.sbatch)
#   sbatch --dependency=afterok:$L experiments/cellpair/submit_niche_contact_harmonics_run.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
eval "$(micromamba shell hook -s bash)"
echo "=== Harmonics labels: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
INPUT=$(micromamba run -n seededntm python -c "import sys; sys.path[:0]=['$CP','.']; import condition_study as cs; print(cs.real_data('xenium_pf').input_path)" 2>/dev/null | tail -1)
echo "input $INPUT"
rm -rf $CP/results_niche_contact_harmonics
mkdir -p $CP/results_niche_contact_harmonics
/usr/bin/time -v micromamba run -n harmonics python $CP/niche_contact_harmonics.py --label --input "$INPUT" 2>&1 \
    | grep -vE "it/s\]|Warning" | tail -60
test -f $CP/results_niche_contact_harmonics/harmonics_labels.csv.gz
echo "=== labels done ($(date)) ==="
