#!/bin/bash
# Stage 1 of niche_contact_v3.py for ONE validation seed (7 scenarios, both estimators).
#   One job per seed; seeds are submitted in order 10..14 (seed-major). At most 6 runs at once.
#   Futility check after every finished run over ALL seeds' results
#   (summarize_niche_contact_v3.py --futility): when every estimator has a criterion that can
#   no longer pass, this job kills its runs, removes its incomplete runs and exits 3.
#   The job that finds all 35 runs finished writes the stage-1 summary.
# Clean start for this seed: its sim_*_s<seed> results and logs are removed first.
#
#   bash experiments/cellpair/run_niche_contact_v3_sim.sh 10
set -eo pipefail

SEED="$1"
[ -n "$SEED" ] || { echo "usage: $0 <seed>"; exit 2; }
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_niche_contact_v3
LOG=$CP/logs_niche_contact_v3
MAX_PAR=6
N_TOTAL=35
SCENARIOS="null expr comp depth contact_4 contact_16 contact_64"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== niche contact v3 stage 1, seed $SEED: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -c "import json,sys; sys.path.insert(0,'$CP'); import niche_contact_v3 as v; sys.exit(0 if $SEED in v.SEEDS else 1)" \
    || { echo "seed $SEED is not a v3 validation seed"; exit 2; }
TESTS="$CP/tests_ext/test_niche_contact_v3.py $CP/tests_ext/test_niche_contact_study.py $CP/tests_ext/test_niche_study.py $CP/tests_ext/test_condition_study.py"
python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
rm -rf "$RES"/sim_*_s"$SEED" "$LOG"/sim_*_s"$SEED".log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage1_s${SEED}_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" niche_contact_v3.py summarize_niche_contact_v3.py \
    niche_contact_study.py summarize_niche_contact_study.py \
    niche_study.py condition_study.py summarize_condition_study.py ccc_ext_real.py ccc_ext.py \
    ccc_directions.py seedtopic_ccc.py run_directions_real.py simulate_ccc.py simulate.py \
    simulate_seedtopic_ccc.py build_edges.py build_edges_ccc.py run_niche_contact_v3_sim.sh \
    tests_ext/test_niche_contact_v3.py tests_ext/test_niche_contact_study.py \
    tests_ext/test_niche_study.py tests_ext/test_condition_study.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"

n_done() { find "$RES" -mindepth 2 -maxdepth 2 -path "$RES/sim_*/summary.json" | wc -l; }
n_mine() { find "$RES" -mindepth 2 -maxdepth 2 -path "$RES/sim_*_s${SEED}/summary.json" | wc -l; }

N_DONE_CHECKED=0
check_futility() {
    local n
    n=$(n_done)
    [ "$n" -gt "$N_DONE_CHECKED" ] || return 0
    N_DONE_CHECKED=$n
    echo "[futility check] finished runs $n of $N_TOTAL ($(date +%T))"
    if ! python $CP/summarize_niche_contact_v3.py --futility; then
        echo "=== FUTILE: stopping seed $SEED ($(date)) ==="
        kill $(jobs -rp) 2>/dev/null || true
        wait || true
        for d in "$RES"/sim_*_s"$SEED"; do [ -f "$d/summary.json" ] || rm -rf "$d"; done
        python $CP/summarize_niche_contact_v3.py --stage 1 > /dev/null || true
        exit 3
    fi
}

check_futility
for sc in $SCENARIOS; do
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 30; check_futility; done
    name="sim_${sc}_s${SEED}"
    echo "[launch] $name ($(date +%T))"
    python $CP/niche_contact_v3.py --sim --scenario "$sc" --seed "$SEED" \
        --device cuda:0 > "$LOG/$name.log" 2>&1 &
    sleep 5
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep 30; check_futility; done
wait || true
check_futility

M=$(n_mine)
echo "seed $SEED summaries: $M / 7"
[ "$M" -eq 7 ] || { echo "=== seed $SEED incomplete (see $LOG) ==="; exit 1; }
N=$(n_done)
if [ "$N" -eq "$N_TOTAL" ]; then
    python $CP/summarize_niche_contact_v3.py --stage 1
    echo "=== stage 1 done ($(date)) ==="
else
    echo "=== seed $SEED done; $N of $N_TOTAL runs finished overall ($(date)) ==="
fi
