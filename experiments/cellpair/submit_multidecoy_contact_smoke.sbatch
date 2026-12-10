#!/bin/bash -l
#SBATCH --job-name=md_contact_smoke
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_md_contact_smoke_%j.out
# Plumbing smoke of multidecoy_contact_study.py on full-size NicheSim data: SMOKE_SEED 96 (never a
# validation seed), separate output root, contact_4 and null in parallel on one GPU, SeedTopic
# capped at 120 epochs (plumbing, memory and time only; validation runs are canonical).
#   sbatch experiments/cellpair/submit_multidecoy_contact_smoke.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/_smoke_multidecoy_contact
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== multidecoy contact smoke: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_multidecoy_contact_study.py 2>&1 | tail -1
rm -rf "$OUT"
mkdir -p "$OUT"
PIDS=()
for sc in contact_4 null; do
    /usr/bin/time -v python $CP/multidecoy_contact_study.py --scenario $sc --seed 96 \
        --out_root "$OUT" --device cuda:0 --n_epochs 120 > "$OUT/$sc.log" 2>&1 &
    PIDS+=($!)
    sleep 60
done
( while sleep 300; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; done ) &
MON=$!
FAIL=0
for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
kill $MON 2>/dev/null || true
for sc in contact_4 null; do
    echo "##### $sc"
    grep -E "Start|seedtopic fit|two draws H|Error|Traceback|Maximum resident|Elapsed" "$OUT/$sc.log" | cut -c1-400 || true
done
python $CP/summarize_multidecoy_contact.py --stage 1 --out_root "$OUT" > /dev/null && \
    cat "$OUT/summary/stage1_runs.csv"
echo "=== smoke done ($(date)) fail=$FAIL ==="
exit $FAIL
