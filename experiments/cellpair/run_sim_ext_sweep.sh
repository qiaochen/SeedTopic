#!/bin/bash
# One SeedTopic-CCC extension (simulate_ccc_ext.py; NOT canonical SeedTopic) at one depth:
#   prog_rate {4, 16, 64} x {clean, spill20, field_indep, field_shared}
#   + null_confounded (nothing planted, rate 4) x 3 sim seeds = 39 runs
# (same grid as run_sim_direction_sweep.sh). Results: results_sim_ext/<ext>_lib<lib>_r<rate>/
# Clean start: this cell's results and logs are removed first.
#
#   bash experiments/cellpair/run_sim_ext_sweep.sh <extension> <lib_mean> [realistic 0|1]
set -eo pipefail

EXT="$1"; LIB="$2"; REAL="${3:-0}"
[[ -n "$EXT" && "$LIB" =~ ^[0-9]+$ && "$REAL" =~ ^[01]$ ]] || {
    echo "usage: $0 <extension> <lib_mean> [realistic 0|1]"; exit 1; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_sim_ext
NAME="${EXT}_lib$LIB"
if [ "$REAL" = 1 ]; then NAME+="_realistic"; fi
LOG=$CP/logs_sim_ext/$NAME
MAX_PAR=6
RATES="4 16 64"
SCENARIOS="clean spill20 field_indep field_shared"
SEEDS="0 1 2"
# HOLDOUT=1: fresh sim seeds 3 4 5 into results_sim_holdout/ (confirmation of choices made on 0 1 2)
if [ "${HOLDOUT:-0}" = 1 ]; then
    SEEDS="3 4 5"; RES=$CP/results_sim_holdout/${RES#$CP/}; LOG=$CP/logs_sim_holdout/${LOG#$CP/}
fi
EXTRA=(--ext "$EXT" --lib_mean "$LIB" --out_dir "$RES")
if [ "$REAL" = 1 ]; then EXTRA+=(--realistic); fi
DRY="${DRY_RUN:-0}"

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== extension sweep $NAME: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo NA) ==="
python -c "import sys; sys.path.insert(0, '$CP'); import simulate_ccc_ext as s; assert '$EXT' in s.EXTENSIONS, 'unknown extension $EXT'; print('spec', s.EXTENSIONS['$EXT'])"
rm -rf "$LOG"; mkdir -p "$LOG" "$RES/code_snapshots"
find "$RES" -mindepth 1 -maxdepth 1 -type d -name "${NAME}_r[0-9]*" -exec rm -rf {} +
SNAPSHOT="$RES/code_snapshots/$NAME.tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" ./*.py ./*.sh ./tests_ext/*.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
python -m pytest -q -p no:cacheprovider $CP/tests_ext 2>&1 | tail -3
python -m pytest -q -p no:cacheprovider $CP/tests_ext >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }

launch() {  # scenario seed rate
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 15; done
    local tag="${NAME}_r$3"
    echo "[launch] $tag $1 seed$2 ($(date +%T))"
    if [ "$DRY" = 1 ]; then
        echo "  python $CP/simulate_ccc_ext.py ${EXTRA[*]} --scenario $1 --seed $2 --prog_rate $3 --tag $tag"
        return 0
    fi
    python $CP/simulate_ccc_ext.py "${EXTRA[@]}" --scenario "$1" --seed "$2" \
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
[ $FAIL -eq 0 ] || { echo "=== extension sweep $NAME FAILED (see $LOG) ==="; exit 1; }
echo "=== extension sweep $NAME done ($(date)) ==="
