#!/bin/bash
# Stage 1 of response_study.py: estimator validation on the response simulator.
#   clean          rates 4 16 64 x depths 3 10 x seeds 0 1 2
#   spill20, field_shared, null_confounded, clean realistic   rate 16 x depths 3 10 x seeds 0 1 2
# Clean start: results_response_study/sim_* and the stage-1 logs are removed first.
#
#   bash experiments/cellpair/run_response_study_sim.sh
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_response_study
LOG=$CP/logs_response_study
MAX_PAR=6
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== response study stage 1: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_response_study.py 2>&1 | tail -2
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_response_study.py >/dev/null 2>&1 \
    || { echo "unit tests failed"; exit 1; }
rm -rf "$RES"/sim_* "$LOG"/sim_*.log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage1_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" response_study.py summarize_response_study.py \
    simulate_response.py simulate_ccc.py simulate_ccc_directions.py nichenet_targets.py \
    tests_ext/test_response_study.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"

launch() {  # lib rate scenario seed [--realistic]
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 10; done
    local name="sim_lib$1_rate$2_$3${5:+_realistic}_s$4"
    echo "[launch] $name ($(date +%T))"
    python $CP/response_study.py --sim --lib "$1" --rate "$2" --scenario "$3" --seed "$4" $5 \
        > "$LOG/$name.log" 2>&1 &
    sleep 2
}

for seed in 0 1 2; do
    for lib in 3 10; do
        for rate in 4 16 64; do launch $lib $rate clean $seed; done
        for scen in spill20 field_shared null_confounded; do launch $lib 16 $scen $seed; done
        launch $lib 16 clean $seed --realistic
    done
done
wait

N=$(ls "$RES"/sim_*/summary.json 2>/dev/null | wc -l)
echo "summaries: $N / 42"
[ "$N" -eq 42 ] || { echo "=== stage 1 incomplete (see $LOG) ==="; exit 1; }
python $CP/summarize_response_study.py --stage 1
echo "=== stage 1 done ($(date)) ==="
