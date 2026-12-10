#!/bin/bash -l
#SBATCH --job-name=split_contact_smoke
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_split_contact_smoke_%j.out
# Plumbing smoke of split_contact_study.py on full-size NicheSim data: SMOKE_SEED 98 (never a
# validation seed), separate output root, contact_64 and null in parallel, SeedTopic capped at
# 120 epochs (plumbing only; validation runs are canonical). Not part of stage 1.
#   sbatch experiments/cellpair/submit_split_contact_smoke.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/_smoke_split_contact
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== split contact smoke: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_split_contact_study.py 2>&1 | tail -1
rm -rf "$OUT"
mkdir -p "$OUT"
for sc in contact_64 null; do
    /usr/bin/time -v python $CP/split_contact_study.py --scenario $sc --seed 98 --out_root "$OUT" \
        --device cuda:0 --n_epochs 120 > "$OUT/$sc.log" 2>&1 &
    sleep 60
done
FAIL=0
for j in $(jobs -p); do wait "$j" || FAIL=1; done
for sc in contact_64 null; do
    echo "##### $sc"
    grep -E "Start|seedtopic fit|: H |Error|Traceback|Maximum resident|Elapsed" "$OUT/$sc.log" | cut -c1-400 || true
done
python $CP/summarize_split_contact.py --stage 1 --out_root "$OUT" > /dev/null && \
    cat "$OUT/summary/stage1_runs.csv"
echo "=== smoke done ($(date)) fail=$FAIL ==="
exit $FAIL
