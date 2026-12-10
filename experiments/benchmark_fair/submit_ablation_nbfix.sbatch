#!/bin/bash
#SBATCH --job-name=bench_ablation_nbfix
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_model=h100
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=96:00:00
#SBATCH --output=experiments/benchmark_fair/logs/slurm_ablation_nbfix_%j.out
# Clean-start rerun of the representation x prior-mode ablation (36 runs, 6 parallel) with the
# float32-stable NB likelihood. Old ablation results are moved (not deleted) to an archive dir.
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
[ "$(/usr/bin/git branch --show-current)" = "fix/nb-stable-logprob" ] || { echo "wrong branch"; exit 1; }
grep -q "NegativeBinomialMeanConc(mean, inv_disp)" seededntm/model.py || { echo "NB fix missing"; exit 1; }
echo "commit=$(/usr/bin/git rev-parse HEAD)"

ARCH=$BF/_archive_pre_nbfix_ablation_$(date +%Y%m%d)_$SLURM_JOB_ID
mkdir -p "$ARCH"
for p in ablation_results.json ablation_results.lock raw_outputs_ablation; do
    [ -e "$BF/$p" ] && mv "$BF/$p" "$ARCH/"
done
echo "archived old ablation outputs to $ARCH"

python -m pytest -q tests/test_nb_stable.py
bash $BF/run_ablation.sh
