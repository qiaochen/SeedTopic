#!/bin/bash
# Stage 2 of response_study.py: the frozen design on one real dataset.
# Run only after stage 1 passed (results_response_study/summary/STAGE1.md).
# Clean start: this dataset's stage-2 output and log are removed first.
#
#   bash experiments/cellpair/run_response_study_real.sh <dataset>
set -eo pipefail

[ $# -eq 1 ] || { echo "usage: $0 <dataset>"; exit 1; }
DS=$1
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_response_study
LOG=$CP/logs_response_study
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16

grep -q "V1 calibration.*PASS" "$RES/summary/STAGE1.md" && grep -q "V2 power.*PASS" "$RES/summary/STAGE1.md" \
    || { echo "stage 1 has not passed; stage 2 is not run"; exit 1; }

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== response study stage 2 $DS: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_response_study.py >/dev/null 2>&1 \
    || { echo "unit tests failed"; exit 1; }
rm -rf "$RES/real_$DS" "$LOG/real_$DS.log"
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage2_${DS}_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" response_study.py summarize_response_study.py \
    nichenet_targets.py tests_ext/test_response_study.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
python $CP/response_study.py --real "$DS" > "$LOG/real_$DS.log" 2>&1
[ -f "$RES/real_$DS/summary.json" ] || { echo "=== $DS FAILED (see $LOG/real_$DS.log) ==="; exit 1; }
echo "=== response study stage 2 $DS done ($(date)) ==="
