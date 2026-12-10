#!/bin/bash -l
#SBATCH --job-name=crc_presence_smoke
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=4:00:00
#SBATCH --output=experiments/cellpair/slurm_crc_presence_smoke_%j.out
# Plumbing smoke of crc_presence_study.py: smoke seed, 30 epochs, contact_16 (null and recvonly_16 done in job 6011639), separate
# output root (never read by the summariser), then the summariser and futility check on it.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/_smoke_crc_presence
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== crc presence smoke ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_crc_presence_study.py
rm -rf "$OUT"/sim_contact_16_s95
for sc in contact_16; do
    python $CP/crc_presence_study.py --sim --scenario $sc --seed 95 --n_epochs 30 --out_root "$OUT" --device cuda:0
done
python - <<EOF
import json, glob
for f in sorted(glob.glob("$OUT/sim_*/summary.json")):
    s = json.load(open(f))
    print(f, s["info"]["true"], s["info"]["trap"])
    for e, v in s["estimators"].items():
        print(" ", e, {r: v["evaluation_" + r] for r in ("both", "receiver", "sender")})
EOF
echo "=== done ($(date)) ==="
