#!/bin/bash -l
#SBATCH --job-name=harm_run
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=260G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_harm_run_%j.out
# Step 2 of niche_contact_harmonics.py: v3 contact contrast with Harmonics niches (GPU), then
# the summary. Needs step 1 (submit_niche_contact_harmonics_label.sbatch) to have finished.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
RES=$CP/results_niche_contact_harmonics
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== Harmonics-niche contact contrast: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
test -f $RES/harmonics_labels.csv.gz || { echo "Harmonics labels missing"; exit 1; }
test -f $CP/results_niche_contact_v3/summary/stage1_verdicts.json || { echo "v3 stage 1 verdicts missing"; exit 1; }
TESTS="$CP/tests_ext/test_niche_contact_v3.py $CP/tests_ext/test_niche_contact_study.py $CP/tests_ext/test_niche_study.py $CP/tests_ext/test_condition_study.py"
python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
rm -rf $RES/real_xenium_pf_HNiche $RES/summary
mkdir -p $RES/code_snapshots
SNAPSHOT="$RES/code_snapshots/run_$(date +%Y%m%d_%H%M%S).tgz"
(cd $CP && tar czf "$OLDPWD/$SNAPSHOT" niche_contact_harmonics.py niche_contact_v3.py niche_contact_study.py \
    summarize_niche_contact_study.py summarize_niche_contact_v3.py niche_study.py condition_study.py \
    seedtopic_ccc.py build_edges.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
python $CP/niche_contact_harmonics.py --run --device cuda:0
python $CP/niche_contact_harmonics.py --summary
echo "=== done ($(date)) ==="
