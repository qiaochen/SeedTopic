#!/bin/bash
# Clean-start rerun of every SeedTopic-based cell-communication result with the float32-stable
# NB likelihood (branch fix/nb-stable-logprob). Old results/logs are moved (not deleted) to
# experiments/cellpair/_archive_pre_nbfix_<date>/ so nothing from the old code version remains
# in the result paths.
#
#   bash experiments/cellpair/submit_all_nbfix.sh            # archive + submit
#   DRY_RUN=1 bash experiments/cellpair/submit_all_nbfix.sh  # print only
#
# Jobs (all on H100: one GPU type for every run):
#   directions  lib3, lib10, lib3 realistic x 11 direction cells        33
#   variants    canonical lib{3,10} x (ef1.0 a{20,2}, ef0.25 a{199,20,2})  10  (non-canonical alpha labelled)
#   response    {canonical,response} x lib{3,10} x ef{1.0,0.25} x alpha{199,2}  16
#   V1 sweep    lib3, lib10                                              2
#   stage B     naive SeededNTM on real edge matrices                    1
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CP=experiments/cellpair
DRY="${DRY_RUN:-0}"
ROUTE=(-p gpu --constraint=gpu_model=h100 --account=default)

[ "$(/usr/bin/git branch --show-current)" = "fix/nb-stable-logprob" ] || { echo "not on fix/nb-stable-logprob"; exit 1; }
grep -q "NegativeBinomialMeanConc(mean, inv_disp)" seededntm/model.py || { echo "NB fix missing in model.py"; exit 1; }
if grep -q "dist.GammaPoisson" seededntm/model.py; then echo "GammaPoisson still in model.py"; exit 1; fi
echo "commit=$(/usr/bin/git rev-parse HEAD) dirty_model=$(/usr/bin/git diff --quiet HEAD -- seededntm && echo no || echo yes)"

ARCH=$CP/_archive_pre_nbfix_$(date +%Y%m%d)
OLD=(results_sim_directions results_sim_variants results_sim_seedtopic_ccc results_sim_seedtopic_ccc_lib
     results/naive results/edges
     logs_sim_directions logs_sim_variants logs_sim_seedtopic_ccc logs_sim_seedtopic_ccc_lib logs_stage_b
     results_sim_response/ef1.0 results_sim_response/ef0.25 results_sim_response/ef1.0_a2
     results_sim_response/ef0.25_a2 logs_sim_response)
if [ "$DRY" = 1 ]; then
    echo "[dry] would archive to $ARCH: ${OLD[*]}"
else
    mkdir -p "$ARCH"
    for p in "${OLD[@]}"; do
        if [ -e "$CP/$p" ]; then mkdir -p "$ARCH/$(dirname "$p")"; mv "$CP/$p" "$ARCH/$p"; echo "archived $p"; fi
    done
fi

sub() {  # name, sbatch file, args...
    local name="$1" file="$2"; shift 2
    if [ "$DRY" = 1 ]; then echo "[dry] $name: $file $*"; return; fi
    echo "$name $(sbatch --parsable "${ROUTE[@]}" --job-name="$name" "$CP/$file" "$@")"
}

DIRS=("canonical 0" "cognate_prior 0" "pair_features 0" "coexpr_filter 0" "gated_prior 0" "cell_docs 0"
      "pooled_diff 0" "background 1" "background 2" "background 4" "joint_null 2")
for real in 0 1; do
    for lib in 3 10; do
        [ "$real" = 1 ] && [ "$lib" != 3 ] && continue
        for spec in "${DIRS[@]}"; do
            set -- $spec
            tag="d"; [ "$real" = 1 ] && tag="dR"
            sub "${tag}_$1_B$2_l$lib" submit_direction_sweep.sbatch "$1" "$lib" "$2" "$real"
        done
    done
done
for lib in 3 10; do
    for va in "1.0 20" "1.0 2" "0.25 199" "0.25 20" "0.25 2"; do
        set -- $va
        sub "v_ef$1_a$2_l$lib" submit_variant_sweep.sbatch canonical "$lib" "$1" "$2"
    done
done
for alpha in 199 2; do
    for d in response canonical; do
        for lib in 3 10; do
            for ef in 1.0 0.25; do
                sfx=""; [ "$alpha" != 199 ] && sfx="_a$alpha"
                sub "r_${d}_ef${ef}_l${lib}${sfx}" submit_response_sweep.sbatch "$d" "$lib" "$ef" 0 "$alpha"
            done
        done
    done
done
for lib in 3 10; do sub "st_ccc_lib$lib" submit_sim_seedtopic_sweep.sbatch "$lib"; done
sub cellpair_B submit_stage_b.sbatch
