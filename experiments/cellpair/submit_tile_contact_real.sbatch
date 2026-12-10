#!/bin/bash -l
#SBATCH --job-name=tile_contact_real
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_tile_contact_real_%x_%j.out
# Stage 2 of tile_contact_study (tile_contact_real.py) on xenium_pf, seedtopic only.
#   MODE=smoke sbatch --export=ALL experiments/cellpair/submit_tile_contact_real.sbatch   (120 epochs, separate root)
#   sbatch experiments/cellpair/submit_tile_contact_real.sbatch                           (pre-registered run)
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== tile contact real, mode ${MODE:-run} ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
TESTS="$CP/tests_ext/test_tile_contact_real.py $CP/tests_ext/test_tile_contact_study.py $CP/tests_ext/test_split_contact_study.py $CP/tests_ext/test_condition_study.py $CP/tests_ext/test_ccc_ext_real.py"
python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
if [ "${MODE:-run}" = smoke ]; then
    OUT=$CP/_smoke_tile_contact_real
    rm -rf "$OUT"
    /usr/bin/time -v python $CP/tile_contact_real.py --out_root "$OUT" --n_epochs 120 --device cuda:0
else
    OUT=$(realpath -m $CP/results_tile_contact_real)
    rm -rf "$OUT"
    mkdir -p "$OUT/code_snapshots"
    SNAPSHOT="$OUT/code_snapshots/stage2_$(date +%Y%m%d_%H%M%S).tgz"
    (cd "$CP" && tar czf "$SNAPSHOT" tile_contact_real.py tile_contact_study.py split_contact_study.py \
        condition_study.py niche_study.py comm_niche_study.py ccc_ext_real.py ccc_ext.py \
        run_directions_real.py build_edges_ccc.py seedtopic_ccc.py tests_ext/test_tile_contact_real.py)
    echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
    python $CP/tile_contact_real.py --device cuda:0
fi
echo "=== tile contact real done ($(date)) ==="
