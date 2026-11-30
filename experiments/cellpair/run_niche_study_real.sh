#!/bin/bash
# Stage 2 of niche_study.py on xenium_pf: CNiche (primary) then TNiche (sensitivity).
# Run only after stage 1 completed (results_niche_study/summary/STAGE1.md); per analysis and
# component, results are interpreted only for estimators that passed it.
# Clean start: stage-2 outputs and logs are removed first.
#
#   bash experiments/cellpair/run_niche_study_real.sh
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_niche_study
LOG=$CP/logs_niche_study
NICHES="CNiche TNiche"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16

[ -f "$RES/summary/STAGE1.md" ] || { echo "stage 1 has not completed; stage 2 is not run"; exit 1; }

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== niche study stage 2: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
TESTS="$CP/tests_ext/test_niche_study.py $CP/tests_ext/test_condition_study.py"
python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
rm -rf "$RES"/real_* "$RES"/summary/STAGE2.md "$RES"/summary/stage2_calls.csv "$LOG"/real_*.log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage2_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" niche_study.py summarize_niche_study.py \
    condition_study.py summarize_condition_study.py ccc_ext_real.py ccc_ext.py \
    ccc_directions.py seedtopic_ccc.py run_directions_real.py tests_ext/test_niche_study.py \
    tests_ext/test_condition_study.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
for nc in $NICHES; do
    echo "[run] $nc ($(date +%T))"
    python $CP/niche_study.py --real --niche "$nc" --device cuda:0 > "$LOG/real_$nc.log" 2>&1
    [ -f "$RES/real_xenium_pf_$nc/summary.json" ] \
        || { echo "=== $nc FAILED (see $LOG/real_$nc.log) ==="; exit 1; }
done
python $CP/summarize_niche_study.py --stage 2
echo "=== niche study stage 2 done ($(date)) ==="
