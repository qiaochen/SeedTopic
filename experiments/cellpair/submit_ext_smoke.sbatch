#!/bin/bash -l
#SBATCH --job-name=ccc_ext_smoke
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_ext_smoke_%j.out
# End-to-end smoke test of every SeedTopic-CCC extension on a GPU node (not a result):
#   1) tests_ext on GPU
#   2) every extension, clean scenario, seed 0, rate 16, lib 3, 20 epochs, to a scratch dir
#   3) active_doc_usage.py + summarize_directions.py on the scratch dir
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
nvidia-smi -L || true
echo "=== ext smoke $(date) git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext 2>&1 | tail -3
python -m pytest -q -p no:cacheprovider $CP/tests_ext >/dev/null 2>&1 || { echo "unit tests failed"; exit 1; }
OUT=$CP/_ext_smoke_${SLURM_JOB_ID:-local}
rm -rf "$OUT"; mkdir -p "$OUT"
EXTS=$(python -c "import sys; sys.path.insert(0, '$CP'); import simulate_ccc_ext as s; print(' '.join(s.EXTENSIONS))")
FAIL=0
for e in $EXTS; do
    t0=$(date +%s)
    if python $CP/simulate_ccc_ext.py --ext "$e" --scenario clean --seed 0 --prog_rate 16 \
        --lib_mean 3 --n_epochs 20 --tag "${e}_lib3_r16" --out_dir "$OUT" > "$OUT/$e.log" 2>&1; then
        echo "OK   $e ($(( $(date +%s) - t0 ))s)"
    else
        echo "FAIL $e"; tail -30 "$OUT/$e.log"; FAIL=1
    fi
done
[ $FAIL -eq 0 ] || exit 1
python $CP/active_doc_usage.py --workers 4 --res "$OUT" | tail -2
python $CP/summarize_directions.py --res "$OUT" --canon_res $CP/results_sim_directions > /dev/null
python - "$OUT" <<'EOF'
import json, sys, glob
for f in sorted(glob.glob(f"{sys.argv[1]}/*/clean/seed0/result.json")):
    r = json.loads(open(f).read())
    a = json.loads(open(f.replace("result.json", "active_doc_usage.json")).read())
    ds = r["doc_stats"]["real"]
    print(f"{r['direction']:22s} alpha_mean={ds['alpha_stats']['mean']:.2f} "
          f"capped={ds['alpha_stats']['frac_capped']:.3f} theta_sd={ds['theta_sd_mean']:.4f} "
          f"losses={ds['final_losses']} dActive={[round(x, 4) for x in a['delta_usage_active'][:4]]}")
EOF
echo "=== ext smoke done $(date) ==="
