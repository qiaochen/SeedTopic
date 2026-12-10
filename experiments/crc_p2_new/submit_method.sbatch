#!/bin/bash -l
#SBATCH --job-name=crc_p2_method
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/crc_p2_new/slurm_crc_p2_method_%j.out
#SBATCH --error=experiments/crc_p2_new/slurm_crc_p2_method_%j.err
# Re-run one method (needs processed data from run_all.sh), or the evaluation:
#   sbatch --export=ALL,METHOD=rctd,ENV=transpa experiments/crc_p2_new/submit_method.sbatch
#   sbatch --export=ALL,METHOD=evaluate,ENV=seededntm experiments/crc_p2_new/submit_method.sbatch
#   sbatch --export=ALL,METHOD=diagnose,ENV=seededntm ...   (evaluation + diagnostics into outputs/eval)
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
EXP=experiments/crc_p2_new
mkdir -p "$EXP/logs/status"
echo "[$(date '+%F %T')] start $METHOD ($ENV, job ${SLURM_JOB_ID:-local})" | tee -a "$EXP/logs/run_all.log"
if [ "$METHOD" = evaluate ]; then
    cmd=(micromamba run -n "$ENV" python "$EXP/evaluate.py")
elif [ "$METHOD" = diagnose ]; then
    cmd=(micromamba run -n "$ENV" python "$EXP/diagnose.py" --out eval)
else
    cmd=(micromamba run -n "$ENV" python "$EXP/run_methods.py" --method "$METHOD")
fi
if "${cmd[@]}" > "$EXP/logs/$METHOD.log" 2>&1; then
    echo success > "$EXP/logs/status/$METHOD"
else
    echo failed > "$EXP/logs/status/$METHOD"
fi
echo "[$(date '+%F %T')] end $METHOD: $(cat "$EXP/logs/status/$METHOD")" | tee -a "$EXP/logs/run_all.log"
