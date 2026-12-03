#!/bin/bash
# Stage 2 of niche_contact_v3.py on xenium_pf: CNiche (primary) then TNiche (sensitivity).
# Runs only if v3 stage 1 completed and at least one estimator is interpretable
# (results_niche_contact_v3/summary/stage1_verdicts.json).
# Clean start: v3 stage-2 outputs and logs are removed first.
#
#   bash experiments/cellpair/run_niche_contact_v3_real.sh
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_niche_contact_v3
LOG=$CP/logs_niche_contact_v3
NICHES="CNiche TNiche"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

V="$RES/summary/stage1_verdicts.json"
[ -f "$V" ] || { echo "v3 stage 1 has not completed; stage 2 is not run"; exit 1; }
python -c "import json,sys; v=json.load(open('$V')); sys.exit(0 if any(e.get('interpretable') for e in v.values()) else 1)" \
    || { echo "no estimator passed v3 stage 1; stage 2 is not run"; exit 1; }

echo "=== niche contact v3 stage 2: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
TESTS="$CP/tests_ext/test_niche_contact_v3.py $CP/tests_ext/test_niche_contact_study.py $CP/tests_ext/test_niche_study.py $CP/tests_ext/test_condition_study.py"
python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
rm -rf "$RES"/real_* "$RES"/summary/STAGE2.md "$RES"/summary/stage2_calls.csv "$LOG"/real_*.log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage2_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" niche_contact_v3.py summarize_niche_contact_v3.py \
    niche_contact_study.py summarize_niche_contact_study.py \
    niche_study.py condition_study.py summarize_condition_study.py ccc_ext_real.py ccc_ext.py \
    ccc_directions.py seedtopic_ccc.py run_directions_real.py build_edges.py \
    run_niche_contact_v3_real.sh tests_ext/test_niche_contact_v3.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"
for nc in $NICHES; do
    echo "[run] $nc ($(date +%T))"
    python $CP/niche_contact_v3.py --real --niche "$nc" --device cuda:0 > "$LOG/real_$nc.log" 2>&1
    [ -f "$RES/real_xenium_pf_$nc/summary.json" ] \
        || { echo "=== $nc FAILED (see $LOG/real_$nc.log) ==="; exit 1; }
done
python $CP/summarize_niche_contact_v3.py --stage 2
echo "=== niche contact v3 stage 2 done ($(date)) ==="
