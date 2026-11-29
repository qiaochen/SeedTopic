#!/bin/bash
# One SeedTopic-CCC direction at one depth (simulate_ccc_directions.py):
#   prog_rate {4, 16, 64} x {clean, spill20, field_indep, field_shared}
#   + null_confounded (nothing planted, rate 4) x 3 sim seeds.
# Clean start: this cell's results and logs are removed first.
#
#   bash experiments/cellpair/run_sim_direction_sweep.sh <direction> <lib_mean> [n_background] [realistic]
#   e.g. run_sim_direction_sweep.sh background 3 2 0
set -eo pipefail

DIR="$1"; LIB="$2"; NB="${3:-0}"; REAL="${4:-0}"
[[ -n "$DIR" && "$LIB" =~ ^[0-9]+$ && "$NB" =~ ^[0-9]+$ && "$REAL" =~ ^[01]$ ]] || {
    echo "usage: $0 <direction> <lib_mean> [n_background] [realistic 0|1]"; exit 1; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_sim_directions
NAME="$DIR"
if [ "$NB" -gt 0 ]; then NAME+="_B$NB"; fi
NAME+="_lib$LIB"
if [ "$REAL" = 1 ]; then NAME+="_realistic"; fi
LOG=$CP/logs_sim_directions/$NAME
MAX_PAR=6
RATES="4 16 64"
SCENARIOS="clean spill20 field_indep field_shared"
SEEDS="0 1 2"
# HOLDOUT=1: fresh sim seeds 3 4 5 into results_sim_holdout/ (confirmation of choices made on 0 1 2)
if [ "${HOLDOUT:-0}" = 1 ]; then
    SEEDS="3 4 5"; RES=$CP/results_sim_holdout/${RES#$CP/}; LOG=$CP/logs_sim_holdout/${LOG#$CP/}
fi
EXTRA=(--direction "$DIR" --lib_mean "$LIB" --out_dir "$RES")
if [ "$NB" -gt 0 ]; then EXTRA+=(--n_background "$NB"); fi
if [ "$REAL" = 1 ]; then EXTRA+=(--realistic); fi
# DRY_RUN=1: everything except the simulations and the summary (launcher check)
DRY="${DRY_RUN:-0}"

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== direction sweep $NAME: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -rf "$LOG"; mkdir -p "$LOG" "$RES/code_snapshots"
find "$RES" -mindepth 1 -maxdepth 1 -type d -name "${NAME}_r[0-9]*" -exec rm -rf {} +
# experiments/cellpair is not under git: keep the exact code of this sweep
SNAPSHOT="$RES/code_snapshots/$NAME.tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" ./*.py ./tests/*.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
python -m pytest -q -p no:cacheprovider $CP/tests 2>&1 | tail -3
python -m pytest -q -p no:cacheprovider $CP/tests >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }

launch() {  # scenario seed rate
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 15; done
    local tag="${NAME}_r$3"
    echo "[launch] $tag $1 seed$2 ($(date +%T))"
    if [ "$DRY" = 1 ]; then
        echo "  python $CP/simulate_ccc_directions.py ${EXTRA[*]} --scenario $1 --seed $2 --prog_rate $3 --tag $tag"
        return 0
    fi
    python $CP/simulate_ccc_directions.py "${EXTRA[@]}" --scenario "$1" --seed "$2" \
        --prog_rate "$3" --tag "$tag" > "$LOG/${tag}_$1_seed$2.log" 2>&1 &
    sleep 3
}

EXPECTED=()
for s in $SEEDS; do
    for r in $RATES; do for sc in $SCENARIOS; do
        launch "$sc" "$s" "$r"; EXPECTED+=("${NAME}_r$r/$sc/seed$s")
    done; done
    launch null_confounded "$s" 4; EXPECTED+=("${NAME}_r4/null_confounded/seed$s")
done
wait
if [ "$DRY" = 1 ]; then echo "=== dry run $NAME: ${#EXPECTED[@]} runs ==="; exit 0; fi

FAIL=0
for e in "${EXPECTED[@]}"; do
    [ -f "$RES/$e/result.json" ] || { echo "MISSING $e"; FAIL=1; }
done
[ $FAIL -eq 0 ] || { echo "=== direction sweep $NAME FAILED (see $LOG) ==="; exit 1; }
python $CP/summarize_directions.py --res "$RES" > /dev/null
echo "=== direction sweep $NAME done ($(date)) ==="
