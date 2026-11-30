#!/bin/bash
# Stage 2 of condition_study.py on one real dataset (xenium_pf confirmatory; hcc_pd1,
# vhd_crc descriptive). Run only after stage 1 completed (results_condition_study/summary/
# STAGE1.md); per component, results are interpreted only for estimators that passed it.
# Clean start: this dataset's stage-2 output and log are removed first.
#
#   bash experiments/cellpair/run_condition_study_real.sh <dataset>
set -eo pipefail

[ $# -eq 1 ] || { echo "usage: $0 <dataset>"; exit 1; }
DS=$1
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_condition_study
LOG=$CP/logs_condition_study
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16

[ -f "$RES/summary/STAGE1.md" ] || { echo "stage 1 has not completed; stage 2 is not run"; exit 1; }

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== condition study stage 2 $DS: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_condition_study.py >/dev/null 2>&1 \
    || { echo "unit tests failed"; exit 1; }
rm -rf "$RES/real_$DS" "$LOG/real_$DS.log"
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage2_${DS}_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" condition_study.py summarize_condition_study.py \
    ccc_ext_real.py ccc_ext.py ccc_directions.py seedtopic_ccc.py run_directions_real.py \
    tests_ext/test_condition_study.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
python $CP/condition_study.py --real "$DS" --device cuda:0 > "$LOG/real_$DS.log" 2>&1
[ -f "$RES/real_$DS/summary.json" ] || { echo "=== $DS FAILED (see $LOG/real_$DS.log) ==="; exit 1; }
echo "=== condition study stage 2 $DS done ($(date)) ==="
