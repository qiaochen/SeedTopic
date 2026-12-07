#!/bin/bash
# Stage 1 of crc_fov_study.py for ONE validation seed (9 scenarios, both estimators).
#   Each run is one process (simulation, receiver- and sender-side look-alikes, full-count scores, known-niche
#   contrast); its work files are removed when it finishes.
#   One job per seed; seeds are submitted in order 80..84 (seed-major). At most MAX_PAR runs.
#   Futility check after every finished run over ALL seeds' results
#   (summarize_bothends_contact.py --study crcfov --futility): when every estimator has a criterion that can no
#   longer pass, this job kills its runs, removes its incomplete runs and exits 3.
#   The job that finds all 45 runs finished writes the stage-1 summary.
# Clean start for this seed: its sim_*_s<seed> results, work files and logs are removed first.
#
#   bash experiments/cellpair/run_crc_fov_sim.sh 80
# Dry run (no GPU, no unit tests): CRC_FOV_STUB=<stub.py> CRC_FOV_OUT=<dir> bash ... 80
set -eo pipefail

SEED="$1"
[ -n "$SEED" ] || { echo "usage: $0 <seed>"; exit 2; }
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$(realpath -m "${CRC_FOV_OUT:-$CP/results_crc_fov}")
LOG=$RES/logs
MAX_PAR=6
N_TOTAL=45
SCENARIOS="null expr comp depth contact_4 contact_16 contact_64 recvonly_16 sendonly_16"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
STUDY=$CP/crc_fov_study.py
[ -n "$CRC_FOV_STUB" ] && STUDY=$CRC_FOV_STUB

echo "=== crc fov stage 1, seed $SEED: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) out=$RES ==="
python -c "import sys; sys.path.insert(0,'$CP'); import crc_fov_study as c; sys.exit(0 if $SEED in c.SEEDS else 1)" \
    || { echo "seed $SEED is not a validation seed"; exit 2; }
if [ -z "$CRC_FOV_STUB" ]; then
    TESTS="$CP/tests_ext/test_crc_fov_study.py $CP/tests_ext/test_crc_contact_study.py $CP/tests_ext/test_cosmx_contact_study.py $CP/tests_ext/test_bothends_contact_study.py $CP/tests_ext/test_condition_study.py $CP/tests_ext/test_ccc_ext_real.py"
    python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
    python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
fi
rm -rf "$RES"/sim_*_s"$SEED" "$RES"/work/sim_*_s"$SEED" "$LOG"/sim_*_s"$SEED".log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage1_s${SEED}_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$SNAPSHOT" crc_fov_study.py crc_contact_study.py tests_ext/test_crc_contact_study.py cosmx_contact_study.py tests_ext/test_cosmx_contact_study.py run_crc_fov_sim.sh tests_ext/test_crc_fov_study.py bothends_contact_study.py summarize_bothends_contact.py \
    run_bothends_contact_sim.sh explore_bothends.py explore_twosided.py explore_locate_diag.py \
    niche_contact_v3.py niche_contact_study.py split_contact_study.py tile_contact_study.py \
    comm_niche_study.py niche_study.py condition_study.py ccc_ext_real.py ccc_ext.py \
    ccc_directions.py run_directions_real.py seedtopic_ccc.py simulate_ccc.py build_edges_ccc.py \
    simulate_seedtopic_ccc.py build_edges.py summarize_condition_study.py \
    tests_ext/test_bothends_contact_study.py tests_ext/test_condition_study.py \
    tests_ext/test_ccc_ext_real.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"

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
    if ! python $CP/summarize_bothends_contact.py --study crcfov --futility --out_root "$RES"; then
        echo "=== FUTILE: stopping seed $SEED ($(date)) ==="
        for p in $(jobs -rp); do kill_tree "$p"; done
        wait || true
        sleep 10
        for d in "$RES"/sim_*_s"$SEED"; do [ -f "$d/summary.json" ] || rm -rf "$d" || true; done
        rm -rf "$RES"/work/sim_*_s"$SEED" || true
        python $CP/summarize_bothends_contact.py --study crcfov --stage 1 --out_root "$RES" > /dev/null || true
        exit 3
    fi
}

check_futility
for sc in $SCENARIOS; do
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep "${CRC_FOV_POLL:-30}"; check_futility; done
    name="sim_${sc}_s${SEED}"
    echo "[launch] $name ($(date +%T))"
    python $STUDY --sim --scenario "$sc" --seed "$SEED" --out_root "$RES" --device cuda:0 \
        > "$LOG/$name.log" 2>&1 &
    sleep "${CRC_FOV_STAGGER:-60}"
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep "${CRC_FOV_POLL:-30}"; check_futility; done
wait || true
check_futility

M=$(n_mine)
echo "seed $SEED summaries: $M / 9"
[ "$M" -eq 9 ] || { echo "=== seed $SEED incomplete (see $LOG) ==="; exit 1; }
N=$(n_done)
if [ "$N" -eq "$N_TOTAL" ]; then
    python $CP/summarize_bothends_contact.py --study crcfov --stage 1 --out_root "$RES"
    echo "=== stage 1 done ($(date)) ==="
else
    echo "=== seed $SEED done; $N of $N_TOTAL runs finished overall ($(date)) ==="
fi
