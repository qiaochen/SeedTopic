#!/usr/bin/env bash
# CRC P2 whole-section benchmark: annotate every segmented cell with every method,
# export proportions, and run the label-free evaluation.
#
#   bash experiments/crc_p2_new/run_all.sh
#
# Environment variables:
#   MAX_JOBS        parallel method jobs (default 4, max 6)
#   C2L_BATCH_SIZE  cell2location spatial training batch size (default: full batch, as before);
#                   set e.g. 50000 if the GPU runs out of memory
#   SKIP_DB_FETCH=1 pass --skip-db-fetch to the reference-free annotation
#
# Steps: clean start -> prepare_data -> data_stats -> unit tests -> methods (parallel) -> evaluate.
# Chains that run in order: seedtopic -> seedtopic_blend;  ref-free seeds -> seedtopic_reffree.
# Ref-free seeds exiting with status 3 means type collapse: seedtopic_reffree is skipped (total failure).
# Logs: experiments/crc_p2_new/logs/<step>.log, statuses in logs/status/<step>.

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="$ROOT/experiments/crc_p2_new"
LOGS="$EXP/logs"
STATUS="$LOGS/status"
MAX_JOBS="${MAX_JOBS:-4}"
if [ "$MAX_JOBS" -gt 6 ]; then MAX_JOBS=6; fi
cd "$ROOT"

py() {  # py ENV SCRIPT ARGS...
    local env="$1"; shift
    micromamba run -n "$env" python "$@"
}

rm -rf "$LOGS"
mkdir -p "$STATUS"
echo "[$(date '+%F %T')] git $(git rev-parse HEAD 2>/dev/null || echo UNKNOWN); MAX_JOBS=$MAX_JOBS" | tee "$LOGS/run_all.log"

echo "[$(date '+%F %T')] prepare_data (clean start)" | tee -a "$LOGS/run_all.log"
py seededntm "$EXP/prepare_data.py" --clean > "$LOGS/prepare_data.log" 2>&1
py seededntm "$EXP/data_stats.py" > "$LOGS/data_stats.log" 2>&1
echo "[$(date '+%F %T')] unit tests" | tee -a "$LOGS/run_all.log"
py seededntm -m pytest -q "$EXP/test_pipeline.py" > "$LOGS/unit_tests.log" 2>&1 || {
    echo "Unit tests FAILED, see $LOGS/unit_tests.log" | tee -a "$LOGS/run_all.log"; exit 1; }

run_method() {  # run_method ENV METHOD
    local env="$1" m="$2" extra=()
    if [ "$m" = "cell2location" ] && [ -n "$C2L_BATCH_SIZE" ]; then extra=(--c2l-batch-size "$C2L_BATCH_SIZE"); fi
    echo "[$(date '+%F %T')] start $m ($env)" | tee -a "$LOGS/run_all.log"
    if py "$env" "$EXP/run_methods.py" --method "$m" "${extra[@]}" > "$LOGS/$m.log" 2>&1; then
        echo success > "$STATUS/$m"
    else
        echo failed > "$STATUS/$m"
    fi
    echo "[$(date '+%F %T')] end $m: $(cat "$STATUS/$m")" | tee -a "$LOGS/run_all.log"
}

chain_seedtopic() {
    run_method seededntm seedtopic
    if [ "$(cat "$STATUS/seedtopic")" = success ]; then
        run_method seededntm seedtopic_blend
    else
        echo "skipped: seedtopic failed" > "$STATUS/seedtopic_blend"
    fi
}

chain_reffree() {
    local flags=() rc=0
    if [ "${SKIP_DB_FETCH:-0}" = 1 ]; then flags=(--skip-db-fetch); fi
    echo "[$(date '+%F %T')] start reffree_seeds" | tee -a "$LOGS/run_all.log"
    py seededntm "$EXP/derive_reffree_seeds.py" "${flags[@]}" > "$LOGS/reffree_seeds.log" 2>&1 || rc=$?
    case "$rc" in
        0) echo success > "$STATUS/reffree_seeds"; run_method seededntm seedtopic_reffree ;;
        3) echo "type collapse (total failure)" > "$STATUS/reffree_seeds"
           echo "skipped: type collapse in ref-free seeds" > "$STATUS/seedtopic_reffree" ;;
        *) echo "failed (exit $rc)" > "$STATUS/reffree_seeds"
           echo "skipped: ref-free seed derivation failed" > "$STATUS/seedtopic_reffree" ;;
    esac
    echo "[$(date '+%F %T')] end reffree chain: seeds=$(cat "$STATUS/reffree_seeds")" | tee -a "$LOGS/run_all.log"
}

throttle() {
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n || true; done
}

# Heavy GPU jobs interleaved with light/CPU ones.
throttle; chain_seedtopic &
throttle; run_method transpa rctd &
throttle; chain_reffree &
throttle; run_method cell2loc cell2location &
throttle; run_method transpa marker_scoring &
throttle; run_method seededntm stamp &
throttle; run_method cell2loc stereoscope &
throttle; run_method transpa flashdeconv &
wait

echo "[$(date '+%F %T')] evaluate" | tee -a "$LOGS/run_all.log"
if py seededntm "$EXP/evaluate.py" > "$LOGS/evaluate.log" 2>&1; then
    echo success > "$STATUS/evaluate"
else
    echo failed > "$STATUS/evaluate"
fi

echo "==== status ====" | tee -a "$LOGS/run_all.log"
for f in "$STATUS"/*; do printf '%-20s %s\n' "$(basename "$f")" "$(cat "$f")"; done | tee -a "$LOGS/run_all.log"
echo "Proportions: $EXP/outputs/proportions/   Evaluation: $EXP/outputs/eval/report.md" | tee -a "$LOGS/run_all.log"
