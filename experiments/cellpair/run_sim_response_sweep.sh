#!/bin/bash
# Receiver-response direction sweep (simulate_response.py), canonical SeedTopic.
# Grid as run_sim_direction_sweep.sh: prog_rate {4, 16, 64} x {clean, spill20, field_indep,
# field_shared} + null_confounded (rate 4) x 3 sim seeds = 39 runs.
# Results: results_sim_response/ef<edge_frac>[_a<base_alpha>]/<direction>_lib<lib>_r<rate>/
# (base_alpha != 199 is the NOT-canonical alpha ablation and gets its own results directory)
# Clean start: this cell's results and logs are removed first.
#
#   bash experiments/cellpair/run_sim_response_sweep.sh <direction> <lib> <edge_frac> [realistic 0|1] [base_alpha]
set -eo pipefail

DIR="$1"; LIB="$2"; EF="$3"; REAL="${4:-0}"; ALPHA="${5:-199}"
[[ "$DIR" =~ ^(canonical|response)$ && "$LIB" =~ ^[0-9]+$ && "$EF" =~ ^[0-9.]+$ && "$REAL" =~ ^[01]$ && "$ALPHA" =~ ^[0-9.]+$ ]] || {
    echo "usage: $0 <canonical|response> <lib> <edge_frac> [realistic 0|1] [base_alpha]"; exit 1; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
VAR="ef$EF"
if [ "$ALPHA" != 199 ]; then VAR+="_a$ALPHA"; fi
RES=$CP/results_sim_response/$VAR
NAME="${DIR}_lib$LIB"
if [ "$REAL" = 1 ]; then NAME+="_realistic"; fi
LOG=$CP/logs_sim_response/$VAR/$NAME
MAX_PAR=6
RATES="4 16 64"
SCENARIOS="clean spill20 field_indep field_shared"
SEEDS="0 1 2"
# HOLDOUT=1: fresh sim seeds 3 4 5 into results_sim_holdout/ (confirmation of choices made on 0 1 2)
if [ "${HOLDOUT:-0}" = 1 ]; then
    SEEDS="3 4 5"; RES=$CP/results_sim_holdout/${RES#$CP/}; LOG=$CP/logs_sim_holdout/${LOG#$CP/}
fi
EXTRA=(--direction "$DIR" --lib_mean "$LIB" --edge_frac "$EF" --base_alpha "$ALPHA" --out_dir "$RES")
if [ "$REAL" = 1 ]; then EXTRA+=(--realistic); fi
DRY="${DRY_RUN:-0}"

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== response sweep $VAR/$NAME: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -rf "$LOG"; mkdir -p "$LOG" "$RES/code_snapshots"
find "$RES" -mindepth 1 -maxdepth 1 -type d -name "${NAME}_r[0-9]*" -exec rm -rf {} +
SNAPSHOT="$RES/code_snapshots/$NAME.tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" ./*.py ./*.sh ./tests/*.py ./tests_response/*.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
python -m pytest -q -p no:cacheprovider $CP/tests_response 2>&1 | tail -3
python -m pytest -q -p no:cacheprovider $CP/tests_response >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }

launch() {  # scenario seed rate
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 15; done
    local tag="${NAME}_r$3"
    echo "[launch] $tag $1 seed$2 ($(date +%T))"
    if [ "$DRY" = 1 ]; then
        echo "  python $CP/simulate_response.py ${EXTRA[*]} --scenario $1 --seed $2 --prog_rate $3 --tag $tag"
        return 0
    fi
    python $CP/simulate_response.py "${EXTRA[@]}" --scenario "$1" --seed "$2" \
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
if [ "$DRY" = 1 ]; then echo "=== dry run $VAR/$NAME: ${#EXPECTED[@]} runs ==="; exit 0; fi

FAIL=0
for e in "${EXPECTED[@]}"; do
    [ -f "$RES/$e/result.json" ] || { echo "MISSING $e"; FAIL=1; }
done
[ $FAIL -eq 0 ] || { echo "=== response sweep $VAR/$NAME FAILED (see $LOG) ==="; exit 1; }
echo "=== response sweep $VAR/$NAME done ($(date)) ==="
