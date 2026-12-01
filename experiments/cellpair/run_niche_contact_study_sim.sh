#!/bin/bash
# Stage 1 of niche_contact_study.py: validation on fresh simulation seeds 5-9.
#   7 scenarios x 5 seeds (35 runs), both estimators per run; seed-major order.
#   Futility check after every finished run (summarize_niche_contact_study.py --futility):
#   when every estimator has a criterion that can no longer pass, running runs are killed
#   and the stage ends as FUTILE (finished runs kept, incomplete ones removed).
# Clean start: results_niche_contact_study/sim_* and stage-1 logs are removed first.
#
#   bash experiments/cellpair/run_niche_contact_study_sim.sh
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_niche_contact_study
LOG=$CP/logs_niche_contact_study
MAX_PAR=6
SCENARIOS="null expr comp depth contact_4 contact_16 contact_64"
SEEDS="5 6 7 8 9"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== contact-only niche study stage 1: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
TESTS="$CP/tests_ext/test_niche_contact_study.py $CP/tests_ext/test_niche_study.py $CP/tests_ext/test_condition_study.py"
python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
rm -rf "$RES"/sim_* "$RES"/summary "$LOG"/sim_*.log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage1_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" niche_contact_study.py summarize_niche_contact_study.py \
    niche_study.py condition_study.py summarize_condition_study.py ccc_ext_real.py ccc_ext.py \
    ccc_directions.py seedtopic_ccc.py run_directions_real.py simulate_ccc.py simulate.py \
    simulate_seedtopic_ccc.py build_edges.py build_edges_ccc.py \
    tests_ext/test_niche_contact_study.py tests_ext/test_niche_study.py \
    tests_ext/test_condition_study.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"

n_done() { find "$RES" -mindepth 2 -maxdepth 2 -path "$RES/sim_*/summary.json" | wc -l; }

N_DONE_CHECKED=0
check_futility() {
    local n
    n=$(n_done)
    [ "$n" -gt "$N_DONE_CHECKED" ] || return 0
    N_DONE_CHECKED=$n
    echo "[futility check] finished runs $n ($(date +%T))"
    if ! python $CP/summarize_niche_contact_study.py --futility; then
        echo "=== FUTILE: stopping stage 1 ($(date)) ==="
        kill $(jobs -rp) 2>/dev/null || true
        wait || true
        for d in "$RES"/sim_*; do [ -f "$d/summary.json" ] || rm -rf "$d"; done
        python $CP/summarize_niche_contact_study.py --stage 1 > /dev/null || true
        exit 3
    fi
}

N_EXP=0
for seed in $SEEDS; do
    for sc in $SCENARIOS; do
        while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 30; check_futility; done
        name="sim_${sc}_s${seed}"
        echo "[launch] $name ($(date +%T))"
        python $CP/niche_contact_study.py --sim --scenario "$sc" --seed "$seed" \
            --device cuda:0 > "$LOG/$name.log" 2>&1 &
        N_EXP=$((N_EXP + 1))
        sleep 5
    done
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep 30; check_futility; done
wait || true
check_futility

N=$(n_done)
echo "summaries: $N / $N_EXP"
[ "$N" -eq "$N_EXP" ] || { echo "=== stage 1 incomplete (see $LOG) ==="; exit 1; }
python $CP/summarize_niche_contact_study.py --stage 1
echo "=== stage 1 done ($(date)) ==="
