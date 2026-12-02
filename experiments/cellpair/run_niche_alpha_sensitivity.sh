#!/bin/bash
# niche_alpha_sensitivity.py runs for one seed and a list of base_alpha values / scenarios.
# Clean start for exactly the runs this invocation owns.
#
#   bash experiments/cellpair/run_niche_alpha_sensitivity.sh <seed> "<alphas>" "<scenarios>"
#   e.g. bash ... 5 "20 2" "null depth contact_4 contact_16 contact_64"
set -eo pipefail

[ $# -eq 3 ] || { echo "usage: $0 <seed> \"<alphas>\" \"<scenarios>\""; exit 1; }
SEED=$1
ALPHAS=$2
SCENARIOS=$3
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_niche_alpha_sensitivity
LOG=$CP/logs_niche_alpha_sensitivity
MAX_PAR=6
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== alpha sensitivity seed $SEED alphas [$ALPHAS] scenarios [$SCENARIOS] ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
TESTS="$CP/tests_ext/test_niche_alpha_sensitivity.py $CP/tests_ext/test_niche_contact_study.py"
python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/seed${SEED}_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}.tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" niche_alpha_sensitivity.py niche_contact_study.py \
    niche_study.py condition_study.py ccc_ext_real.py ccc_ext.py ccc_directions.py \
    seedtopic_ccc.py run_directions_real.py simulate_ccc.py simulate.py \
    simulate_seedtopic_ccc.py build_edges.py tests_ext/test_niche_alpha_sensitivity.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"

N_EXP=0
NAMES=()
for a in $ALPHAS; do
    for sc in $SCENARIOS; do
        while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 30; done
        name="sim_${sc}_s${SEED}_a${a}"
        rm -rf "$RES/$name" "$LOG/$name.log"
        echo "[launch] $name ($(date +%T))"
        python $CP/niche_alpha_sensitivity.py --scenario "$sc" --seed "$SEED" --base_alpha "$a" \
            --device cuda:0 > "$LOG/$name.log" 2>&1 &
        NAMES+=("$name")
        N_EXP=$((N_EXP + 1))
        sleep 5
    done
done
wait || true

N=0
for name in "${NAMES[@]}"; do [ -f "$RES/$name/summary.json" ] && N=$((N + 1)); done
echo "summaries: $N / $N_EXP"
[ "$N" -eq "$N_EXP" ] || { echo "=== incomplete (see $LOG) ==="; exit 1; }
echo "=== alpha sensitivity seed $SEED done ($(date)) ==="
