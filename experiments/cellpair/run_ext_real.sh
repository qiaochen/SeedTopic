#!/bin/bash
# Real-data extensions vs canonical (run_ext_real.py) + validation, one dataset per call.
#   fits:        {canonical, libcap, libcap_contrastive} x <dataset> (3 in parallel)
#   validation:  validate_programs.py + nichenet_targets.py, real_pair_scores.py
# Clean start: this dataset's seedtopicext fits and validation outputs are removed first.
#
#   bash experiments/cellpair/run_ext_real.sh <dataset>
set -eo pipefail

[ $# -eq 1 ] || { echo "usage: $0 <dataset>"; exit 1; }
DS=$1
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_ccc
LOG=$CP/logs_ext_real
VAL=validation_seedtopicext
CONFIGS="canonical libcap libcap_contrastive"
MAX_PAR=6

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== ext real $DS: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext 2>&1 | tail -3
python -m pytest -q -p no:cacheprovider $CP/tests_ext >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/ext_real_${DS}_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" ./*.py ./*.sh ./tests_ext/*.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
for c in $CONFIGS; do rm -rf "$RES/seedtopicext_$c/$DS" "$LOG/${c}_${DS}.log"; done
rm -rf "$RES/$VAL/$DS" "$LOG/validate_$DS.log" "$LOG/nichenet_$DS.log" "$LOG/pairscores_$DS.log"

for c in $CONFIGS; do
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 30; done
    echo "[launch] $c $DS ($(date +%T))"
    python $CP/run_ext_real.py --tag "$DS" --config "$c" > "$LOG/${c}_${DS}.log" 2>&1 &
    sleep 5
done
wait

FAIL=0
for c in $CONFIGS; do for es in real null null_local; do
    [ -f "$RES/seedtopicext_$c/$DS/$es/result.json" ] || { echo "MISSING $c $DS $es"; FAIL=1; }
done; done
[ $FAIL -eq 0 ] || { echo "=== fits FAILED (see $LOG) ==="; exit 1; }

python $CP/validate_programs.py --tag "$DS" --model_prefix seedtopicext \
    --objectives $CONFIGS --val_name $VAL > "$LOG/validate_$DS.log" 2>&1
python $CP/nichenet_targets.py --tag "$DS" --model_prefix seedtopicext \
    --objectives $CONFIGS --val_name $VAL > "$LOG/nichenet_$DS.log" 2>&1
python $CP/real_pair_scores.py --tag "$DS" --configs $CONFIGS --val_name $VAL \
    > "$LOG/pairscores_$DS.log" 2>&1
echo "=== ext real $DS done ($(date)) ==="
