#!/bin/bash -l
#SBATCH --job-name=comm_niche_smoke
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=260G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_comm_niche_smoke_%j.out
# Plumbing smoke of comm_niche_study.py on real NicheSim data: SMOKE_SEED 99 (never a validation
# seed), separate output root, scenarios contact_64 and null, SeedTopic at 100 epochs (plumbing
# only; validation runs are canonical). Not part of stage 1.
#   sbatch experiments/cellpair/submit_comm_niche_smoke.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/_smoke_comm_niche
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== comm niche smoke: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_comm_niche_study.py 2>&1 | tail -1
rm -rf "$OUT"
mkdir -p "$OUT"
for sc in contact_64 null; do
    a=(--scenario $sc --seed 99 --out_root $OUT)
    echo "--- $sc: scores ($(date +%T))"
    python $CP/comm_niche_study.py --score "${a[@]}" --device cuda:0 --n_epochs 100
    echo "--- $sc: Harmonics niches ($(date +%T))"
    /usr/bin/time -v micromamba run -n harmonics python $CP/comm_niche_study.py --niches "${a[@]}" \
        > "$OUT/niches_$sc.log" 2>&1 || { tail -40 "$OUT/niches_$sc.log"; exit 1; }
    rg "niches:|Selecting|assigned to fixed|basic selection|condition-specific step|Elapsed|Maximum resident" \
        "$OUT/niches_$sc.log" || true
    echo "--- $sc: tests ($(date +%T))"
    python $CP/comm_niche_study.py --test "${a[@]}"
done
python - <<EOF
import json, glob
for f in sorted(glob.glob("$OUT/sim_*/summary.json")):
    s = json.load(open(f))
    for est, e in s["estimators"].items():
        d = s["descriptive"][est]
        print(s["name"], est, "| niches", e["niches"]["niches"], "| eval", e["evaluation"],
              "| recovery", d["niche_recovery"], "| oracle", d["oracle_planted_niche"])
EOF
echo "=== smoke done ($(date)) ==="
