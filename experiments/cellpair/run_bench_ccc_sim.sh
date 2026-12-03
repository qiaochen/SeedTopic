#!/bin/bash
# Stage 1 of the published-method benchmark (bench_ccc.py) for ONE v3 validation seed.
#   Per scenario: export cache (seededntm) -> tool scores (cccbench: cpdb, liana, model_free;
#   commot env: COMMOT; cellchat env: CellChat) -> niche tests (seededntm) -> cache removed
#   (deterministic; md5s kept in results). Seeds are submitted in order 10..14 (seed-major), at
#   most MAX_PAR scenarios at once. Futility check (bench_ccc.py --futility) after every
#   finished run over ALL seeds; when every benchmarked estimator has a criterion that can no
#   longer pass, this job kills its runs, removes its incomplete runs and exits 3.
# Clean start for this seed: its sim_*_s<seed> caches, scores, results and logs are removed.
#
#   bash experiments/cellpair/run_bench_ccc_sim.sh 10
#   STUB=1 bash ...   dry run: every step is echoed instead of executed
set -eo pipefail

SEED="$1"
[ -n "$SEED" ] || { echo "usage: $0 <seed>"; exit 2; }
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
RES=$CP/results_bench_ccc
CACHE=$CP/bench_ccc_cache
SCORES=$CP/bench_ccc_scores
LOG=$CP/logs_bench_ccc
MAX_PAR=${MAX_PAR:-6}
JOBS=${JOBS:-16}
N_TOTAL=35
SCENARIOS="null expr comp depth contact_4 contact_16 contact_64"
ANALYSES="cpdb:native liana:native liana_biv:native_recv commot:native commot:plugin cellchat:native harmonics:adjacency model_free:plugin"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

eval "$(micromamba shell hook -s bash)"
run_in() { local env="$1"; shift; if [ -n "$STUB" ]; then echo "  [stub $env] $*"; else micromamba run -n "$env" "$@"; fi; }

echo "=== bench_ccc stage 1, seed $SEED: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
micromamba activate seededntm
python -c "import sys; sys.path.insert(0,'$CP'); import bench_ccc as b; sys.exit(0 if $SEED in b.SEEDS else 1)" \
    || { echo "seed $SEED is not a v3 validation seed"; exit 2; }
TESTS="$CP/tests_ext/test_bench_ccc.py $CP/tests_ext/test_niche_contact_v3.py"
python -m pytest -q -p no:cacheprovider $TESTS 2>&1 | tail -1
python -m pytest -q -p no:cacheprovider $TESTS >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
micromamba run -n cccbench python -c "import squidpy, liana" \
    && micromamba run -n commot python -c "import commot" \
    && micromamba run -n harmonics python -c "import Harmonics.hypo_test" \
    && micromamba run -n cellchat Rscript -e "suppressPackageStartupMessages(library(CellChat))" \
    || { echo "a tool environment does not load"; exit 1; }
rm -rf "$RES"/sim_*_s"$SEED" "$CACHE"/sim_*_s"$SEED" "$SCORES"/sim_*_s"$SEED" "$LOG"/sim_*_s"$SEED".log
mkdir -p "$LOG" "$RES/code_snapshots"
SNAPSHOT="$RES/code_snapshots/stage1_s${SEED}_$(date +%Y%m%d_%H%M%S).tgz"
(cd "$CP" && tar czf "$ROOT/$SNAPSHOT" bench_ccc.py bench_ccc_export.py bench_ccc_tools.py \
    bench_ccc_cellchat.R bench_ccc_analyse.py run_bench_ccc_sim.sh niche_contact_v3.py \
    niche_contact_study.py summarize_niche_contact_study.py summarize_niche_contact_v3.py \
    niche_study.py condition_study.py build_edges.py tests_ext/test_bench_ccc.py)
echo "code snapshot $SNAPSHOT md5=$(md5sum "$SNAPSHOT" | cut -d' ' -f1)"

pipeline() {
    local sc="$1" name="sim_${1}_s${SEED}" t
    set -e
    echo "[export] $(date +%T)"
    run_in seededntm python $CP/bench_ccc_export.py --sim --scenario "$sc" --seed "$SEED" --root "$CACHE"
    for t in cpdb liana liana_biv model_free; do
        echo "[$t] $(date +%T)"
        run_in cccbench python $CP/bench_ccc_tools.py --run "$name" --tool $t --jobs $JOBS --cache "$CACHE" --scores "$SCORES"
    done
    echo "[harmonics] $(date +%T)"
    run_in harmonics python $CP/bench_ccc_tools.py --run "$name" --tool harmonics --cache "$CACHE" --scores "$SCORES"
    echo "[commot] $(date +%T)"
    run_in commot python $CP/bench_ccc_tools.py --run "$name" --tool commot --jobs $JOBS --cache "$CACHE" --scores "$SCORES"
    echo "[cellchat] $(date +%T)"
    run_in cellchat Rscript $CP/bench_ccc_cellchat.R "$CACHE/$name" "$SCORES" $JOBS
    run_in cccbench python $CP/bench_ccc_tools.py --run "$name" --tool cellchat --cache "$CACHE" --scores "$SCORES"
    for a in $ANALYSES; do
        echo "[analyse $a] $(date +%T)"
        run_in seededntm python $CP/bench_ccc_analyse.py --run "$name" --tool "${a%%:*}" --mode "${a##*:}" \
            --cache "$CACHE" --scores "$SCORES" --out "$RES"
    done
    [ -n "$STUB" ] || rm -rf "$CACHE/$name"
    echo "[done] $(date +%T)"
}

n_done() { find "$RES" -mindepth 1 -maxdepth 1 -name "sim_*" -type d -exec test -f {}/model_free_plugin/summary.json \; -print 2>/dev/null | wc -l; }

N_DONE_CHECKED=0
check_futility() {
    local n
    n=$(n_done)
    [ "$n" -gt "$N_DONE_CHECKED" ] || return 0
    N_DONE_CHECKED=$n
    echo "[futility check] finished runs $n of $N_TOTAL ($(date +%T))"
    if ! python $CP/bench_ccc.py --futility --res "$RES"; then
        echo "=== FUTILE: stopping seed $SEED ($(date)) ==="
        kill $(jobs -rp) 2>/dev/null || true
        wait || true
        for d in "$RES"/sim_*_s"$SEED"; do [ -f "$d/model_free_plugin/summary.json" ] || rm -rf "$d"; done
        rm -rf "$CACHE"/sim_*_s"$SEED"
        python $CP/bench_ccc.py --stage 1 --res "$RES" > /dev/null || true
        exit 3
    fi
}

check_futility
for sc in $SCENARIOS; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_PAR" ]; do sleep 30; check_futility; done
    name="sim_${sc}_s${SEED}"
    echo "[launch] $name ($(date +%T))"
    pipeline "$sc" > "$LOG/$name.log" 2>&1 &
    sleep 5
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep 30; check_futility; done
wait || true
check_futility

M=$(find "$RES" -mindepth 2 -maxdepth 2 -path "$RES/sim_*_s${SEED}/*" -name "*_*" -type d | wc -l)
N_EST=$(echo $ANALYSES | wc -w)
echo "seed $SEED estimator results: $M / $((7 * N_EST))"
[ -n "$STUB" ] && { echo "=== stub run done ==="; exit 0; }
[ "$M" -eq $((7 * N_EST)) ] || { echo "=== seed $SEED incomplete (see $LOG) ==="; exit 1; }
N=$(n_done)
if [ "$N" -eq "$N_TOTAL" ]; then
    python $CP/bench_ccc.py --stage 1 --res "$RES"
    echo "=== stage 1 done ($(date)) ==="
else
    echo "=== seed $SEED done; $N of $N_TOTAL runs finished overall ($(date)) ==="
fi
