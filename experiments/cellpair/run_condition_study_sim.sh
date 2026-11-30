#!/bin/bash
# Stage 1 of condition_study.py: estimator validation on the multi-patient simulation.
#   scenarios null expr comp depth contact_4 contact_16 contact_64 x seeds 0-4 (35 runs),
#   both estimators (seedtopic, model_free) per run; scenarios interleaved.
# Clean start: results_condition_study/sim_* and the stage-1 logs are removed first.
#
#   bash experiments/cellpair/run_condition_study_sim.sh
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_condition_study
LOG=$CP/logs_condition_study
MAX_PAR=6
SCENARIOS="null expr comp depth contact_4 contact_16 contact_64"
SEEDS="0 1 2 3 4"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== condition study stage 1: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_condition_study.py 2>&1 | tail -2
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_condition_study.py >/dev/null 2>&1 \
    || { echo "unit tests failed"; exit 1; }
rm -rf "$RES"/sim_* "$RES"/summary "$LOG"/sim_*.log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage1_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" condition_study.py summarize_condition_study.py \
    ccc_ext_real.py ccc_ext.py ccc_directions.py seedtopic_ccc.py run_directions_real.py \
    simulate_ccc.py simulate.py simulate_seedtopic_ccc.py build_edges_ccc.py \
    tests_ext/test_condition_study.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"

N_EXP=0
for seed in $SEEDS; do
    for sc in $SCENARIOS; do
        while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 20; done
        name="sim_${sc}_s${seed}"
        echo "[launch] $name ($(date +%T))"
        python $CP/condition_study.py --sim --scenario "$sc" --seed "$seed" --device cuda:0 \
            > "$LOG/$name.log" 2>&1 &
        N_EXP=$((N_EXP + 1))
        sleep 5
    done
done
wait

N=$(ls "$RES"/sim_*/summary.json 2>/dev/null | wc -l)
echo "summaries: $N / $N_EXP"
[ "$N" -eq "$N_EXP" ] || { echo "=== stage 1 incomplete (see $LOG) ==="; exit 1; }
python $CP/summarize_condition_study.py --stage 1
echo "=== stage 1 done ($(date)) ==="
