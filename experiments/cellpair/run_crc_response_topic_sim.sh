#!/bin/bash
# Stage 1 of crc_response_topic_study.py for ONE validation seed (6 scenarios, both estimators).
# Seed-major order: 110..114. Futility check after every finished run.
set -eo pipefail

SEED="$1"
[ -n "$SEED" ] || { echo "usage: $0 <seed>"; exit 2; }
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$(realpath -m "${CRC_RESP_OUT:-$CP/results_crc_response_topic}")
LOG=$RES/logs
MAX_PAR=6
N_TOTAL=30
SCENARIOS="null niche_field intrinsic_state spillover signal_med signal_strong"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
STUDY=$CP/crc_response_topic_study.py

echo "=== crc response topic stage 1, seed $SEED: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) out=$RES ==="
python -c "import sys; sys.path.insert(0,'$CP'); import crc_response_topic_study as c; sys.exit(0 if $SEED in c.SEEDS else 1)" \
    || { echo "seed $SEED is not a validation seed"; exit 2; }
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_crc_response_topic_study.py 2>&1 | tail -2

rm -rf "$RES"/sim_*_s"$SEED" "$RES"/work/sim_*_s"$SEED" "$LOG"/sim_*_s"$SEED".log
mkdir -p "$LOG"

n_done() { find "$RES" -mindepth 2 -maxdepth 2 -path "$RES/sim_*/summary.json" | wc -l; }
n_mine() { find "$RES" -mindepth 2 -maxdepth 2 -path "$RES/sim_*_s${SEED}/summary.json" | wc -l; }
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill "$1" 2>/dev/null || true; }

N_DONE_CHECKED=0
check_futility() {
    local n p d
    n=$(n_done)
    [ "$n" -gt "$N_DONE_CHECKED" ] || return 0
    N_DONE_CHECKED=$n
    echo "[futility check] finished runs $n of $N_TOTAL ($(date +%T))"
    if ! python $STUDY --futility --out_root "$RES"; then
        echo "=== FUTILE: stopping seed $SEED ($(date)) ==="
        for p in $(jobs -rp); do kill_tree "$p"; done
        wait || true
        sleep 10
        for d in "$RES"/sim_*_s"$SEED"; do [ -f "$d/summary.json" ] || rm -rf "$d" || true; done
        rm -rf "$RES"/work/sim_*_s"$SEED" || true
        python $STUDY --summarize 1 --out_root "$RES" > /dev/null || true
        exit 3
    fi
}

check_futility
for sc in $SCENARIOS; do
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep 30; check_futility; done
    name="sim_${sc}_s${SEED}"
    echo "[launch] $name ($(date +%T))"
    python $STUDY --sim --scenario "$sc" --seed "$SEED" --out_root "$RES" --device cuda:0 \
        > "$LOG/$name.log" 2>&1 &
    sleep 30
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep 30; check_futility; done
wait || true
check_futility

M=$(n_mine)
echo "seed $SEED summaries: $M / 6"
[ "$M" -eq 6 ] || { echo "=== seed $SEED incomplete (see $LOG) ==="; exit 1; }
N=$(n_done)
if [ "$N" -eq "$N_TOTAL" ]; then
    python $STUDY --summarize 1 --out_root "$RES"
    echo "=== stage 1 done ($(date)) ==="
else
    echo "=== seed $SEED done; $N of $N_TOTAL runs finished overall ($(date)) ==="
fi
