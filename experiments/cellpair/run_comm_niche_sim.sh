#!/bin/bash
# Stage 1 of comm_niche_study.py for ONE validation seed (7 scenarios, both estimators).
#   Each run: step A scores (seededntm, GPU) -> step B Harmonics niches (harmonics env, CPU)
#   -> step C tests (seededntm, CPU); its work files are removed after step C.
#   One job per seed; seeds are submitted in order 20..24 (seed-major). At most MAX_PAR runs.
#   Futility check after every finished run over ALL seeds' results
#   (summarize_comm_niche.py --futility): when every estimator has a criterion that can no
#   longer pass, this job kills its runs, removes its incomplete runs and exits 3.
#   The job that finds all 35 runs finished writes the stage-1 summary.
# Clean start for this seed: its sim_*_s<seed> results, work files and logs are removed first.
#
#   bash experiments/cellpair/run_comm_niche_sim.sh 20
# Dry run (no GPU, no unit tests): COMM_NICHE_STUB=<stub.py> COMM_NICHE_OUT=<dir> bash ... 20
set -eo pipefail

SEED="$1"
[ -n "$SEED" ] || { echo "usage: $0 <seed>"; exit 2; }
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$(realpath -m "${COMM_NICHE_OUT:-$CP/results_comm_niche}")
LOG=$RES/logs
MAX_PAR=4
N_TOTAL=35
SCENARIOS="null expr comp depth contact_4 contact_16 contact_64"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
STUDY=$CP/comm_niche_study.py
HPY="micromamba run -n harmonics python"
if [ -n "$COMM_NICHE_STUB" ]; then
    STUDY=$COMM_NICHE_STUB
    HPY=python
fi

echo "=== comm niche stage 1, seed $SEED: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) out=$RES ==="
python -c "import sys; sys.path.insert(0,'$CP'); import comm_niche_study as c; sys.exit(0 if $SEED in c.SEEDS else 1)" \
    || { echo "seed $SEED is not a validation seed"; exit 2; }
if [ -z "$COMM_NICHE_STUB" ]; then
    TESTS="$CP/tests_ext/test_comm_niche_study.py $CP/tests_ext/test_niche_contact_v3.py $CP/tests_ext/test_niche_contact_study.py $CP/tests_ext/test_niche_study.py $CP/tests_ext/test_condition_study.py"
    python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
    python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
    $HPY $CP/tests_ext/check_comm_niche_harmonics.py > /dev/null 2>&1 \
        || { echo "Harmonics plumbing check failed"; exit 1; }
    echo "Harmonics plumbing check passed"
fi
rm -rf "$RES"/sim_*_s"$SEED" "$RES"/work/sim_*_s"$SEED" "$LOG"/sim_*_s"$SEED".log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage1_s${SEED}_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$SNAPSHOT" comm_niche_study.py summarize_comm_niche.py \
    run_comm_niche_sim.sh niche_contact_harmonics.py niche_contact_v3.py \
    niche_contact_study.py summarize_niche_contact_study.py niche_study.py condition_study.py \
    summarize_condition_study.py seedtopic_ccc.py simulate_ccc.py simulate_seedtopic_ccc.py \
    build_edges.py tests_ext/test_comm_niche_study.py tests_ext/check_comm_niche_harmonics.py \
    tests_ext/test_niche_contact_v3.py tests_ext/test_niche_contact_study.py \
    tests_ext/test_niche_study.py tests_ext/test_condition_study.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"

n_done() { find "$RES" -mindepth 2 -maxdepth 2 -path "$RES/sim_*/summary.json" | wc -l; }
n_mine() { find "$RES" -mindepth 2 -maxdepth 2 -path "$RES/sim_*_s${SEED}/summary.json" | wc -l; }
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill "$1" 2>/dev/null || true; }

run_one() {
    local sc="$1" a=(--scenario "$1" --seed "$SEED" --out_root "$RES")
    python $STUDY --score "${a[@]}" --device cuda:0 &&
        $HPY $STUDY --niches "${a[@]}" &&
        python $STUDY --test "${a[@]}" &&
        rm -rf "$RES/work/sim_${sc}_s${SEED}"
}

N_DONE_CHECKED=0
check_futility() {
    local n p d
    n=$(n_done)
    [ "$n" -gt "$N_DONE_CHECKED" ] || return 0
    N_DONE_CHECKED=$n
    echo "[futility check] finished runs $n of $N_TOTAL ($(date +%T))"
    if ! python $CP/summarize_comm_niche.py --futility --out_root "$RES"; then
        echo "=== FUTILE: stopping seed $SEED ($(date)) ==="
        for p in $(jobs -rp); do kill_tree "$p"; done
        wait || true
        sleep 10
        for d in "$RES"/sim_*_s"$SEED"; do [ -f "$d/summary.json" ] || rm -rf "$d" || true; done
        rm -rf "$RES"/work/sim_*_s"$SEED" || true
        python $CP/summarize_comm_niche.py --stage 1 --out_root "$RES" > /dev/null || true
        exit 3
    fi
}

check_futility
for sc in $SCENARIOS; do
    while [ "$(jobs -rp | wc -l)" -ge $MAX_PAR ]; do sleep "${COMM_NICHE_POLL:-30}"; check_futility; done
    name="sim_${sc}_s${SEED}"
    echo "[launch] $name ($(date +%T))"
    run_one "$sc" > "$LOG/$name.log" 2>&1 &
    sleep "${COMM_NICHE_STAGGER:-5}"
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep "${COMM_NICHE_POLL:-30}"; check_futility; done
wait || true
check_futility

M=$(n_mine)
echo "seed $SEED summaries: $M / 7"
[ "$M" -eq 7 ] || { echo "=== seed $SEED incomplete (see $LOG) ==="; exit 1; }
N=$(n_done)
if [ "$N" -eq "$N_TOTAL" ]; then
    python $CP/summarize_comm_niche.py --stage 1 --out_root "$RES"
    echo "=== stage 1 done ($(date)) ==="
else
    echo "=== seed $SEED done; $N of $N_TOTAL runs finished overall ($(date)) ==="
fi
