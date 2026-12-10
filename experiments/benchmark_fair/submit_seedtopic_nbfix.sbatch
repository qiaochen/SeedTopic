#!/bin/bash
#SBATCH --job-name=bench_st_nbfix
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_model=h100
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=96:00:00
#SBATCH --output=experiments/benchmark_fair/logs/slurm_seedtopic_nbfix_%j.out
# Clean-start rerun of the SeedTopic rows of the fair deconvolution benchmark with the
# float32-stable NB likelihood (branch fix/nb-stable-logprob). Other methods' outputs are not
# touched (their code does not use seededntm).
#   1) archive old SeedTopic outputs/logs (moved, not deleted)
#   2) unit tests
#   3) SeedTopic ref-based + ref-free (run_fair_benchmark.py; replaces only those JSON entries)
#   4) canonical dslevel_entgate blend, NNLS smoothing disabled -> seedtopic_proportions.csv
#   5) topic-only proportions
#   6) metrics re-evaluation from saved proportions
set -eo pipefail
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
ROOT="${REPO_ROOT}"
cd "$ROOT"
BF=experiments/benchmark_fair
nvidia-smi -L
/usr/bin/git merge-base --is-ancestor fix/nb-stable-logprob HEAD || { echo "HEAD does not contain fix/nb-stable-logprob"; exit 1; }
/usr/bin/git diff --quiet fix/nb-stable-logprob -- seededntm || { echo "seededntm differs from fix/nb-stable-logprob"; exit 1; }
echo "branch=$(/usr/bin/git branch --show-current)"
grep -q "NegativeBinomialMeanConc(mean, inv_disp)" seededntm/model.py || { echo "NB fix missing"; exit 1; }
echo "commit=$(/usr/bin/git rev-parse HEAD)"
md5sum seededntm/model.py seededntm/distributions.py

ARCH=$BF/_archive_pre_nbfix_$(date +%Y%m%d)_$SLURM_JOB_ID
mkdir -p "$ARCH/logs"
cp $BF/fair_benchmark_results.json $BF/fair_benchmark_correct_metrics.json "$ARCH/" 2>/dev/null || true
for ds in visium_NPC xenium_BC visiumHD_CRC_I visiumHD_CRC_II; do
    mkdir -p "$ARCH/raw_outputs/$ds"
    for f in $BF/raw_outputs/$ds/seedtopic*; do
        [ -e "$f" ] && mv "$f" "$ARCH/raw_outputs/$ds/"
    done
    [ -d $BF/raw_outputs/$ds/ablation_nosmooth ] && mv $BF/raw_outputs/$ds/ablation_nosmooth "$ARCH/raw_outputs/$ds/"
    for f in $BF/logs/${ds}_seedtopic_blend.log; do [ -e "$f" ] && mv "$f" "$ARCH/logs/"; done
done
for f in $BF/logs/ablation_nosmooth.log $BF/logs/ablation_nosmooth_eval.log $BF/logs/seedtopic_topiconly*.log; do
    [ -e "$f" ] && mv "$f" "$ARCH/logs/"
done
echo "archived old SeedTopic outputs to $ARCH"

python -m pytest -q $BF/test_benchmark_correctness.py tests/test_nb_stable.py

pids=()
for ds in visium_NPC xenium_BC visiumHD_CRC_I visiumHD_CRC_II; do
    python $BF/run_fair_benchmark.py --dataset "$ds" --methods seedtopic seedtopic_reffree --device cuda \
        > $BF/logs/${ds}_seedtopic_nbfix.log 2>&1 &
    pids+=($!)
    if [ ${#pids[@]} -ge 3 ]; then wait "${pids[0]}"; pids=("${pids[@]:1}"); fi
done
for p in "${pids[@]}"; do wait "$p"; done

python $BF/run_seedtopic_blend_nosmooth.py --device cuda 2>&1 | tee $BF/logs/ablation_nosmooth.log
bash $BF/run_seedtopic_topiconly.sh 2>&1 | tee $BF/logs/seedtopic_topiconly_nbfix.log
python $BF/eval_correct_metrics.py 2>&1 | tee $BF/logs/ablation_nosmooth_eval.log
python -c "
import json
r=json.load(open('$BF/fair_benchmark_results.json'))
bad=[(x['dataset'],x['method'],x.get('error')) for x in r if x['method'].startswith('seedtopic') and x.get('status')!='success']
print('seedtopic entries', sum(x['method'].startswith('seedtopic') for x in r), 'failed', bad)
assert not bad
"
