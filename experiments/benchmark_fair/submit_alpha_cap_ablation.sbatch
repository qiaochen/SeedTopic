#!/bin/bash
#SBATCH --job-name=bench_alpha_cap
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_model=h100
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/benchmark_fair/logs/slurm_alpha_cap_ablation_%j.out
# Deconvolution ablation of the prior-weight cap (run_alpha_cap_ablation.py), clean start:
# 3 alpha modes x 4 datasets, canonical representation/prior, 6 in parallel, then --analyze.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
BF=experiments/benchmark_fair
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
nvidia-smi -L || true
echo "=== alpha cap ablation $(date) git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) ==="
if [ -d $BF/alpha_cap_ablation ]; then
    mv $BF/alpha_cap_ablation $BF/_archive_alpha_cap_ablation_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}
fi
mkdir -p $BF/alpha_cap_ablation/logs
python $BF/run_alpha_cap_ablation.py --show
seq 0 11 | xargs -I{} -P 6 sh -c "python $BF/run_alpha_cap_ablation.py --idx {} > $BF/alpha_cap_ablation/logs/idx_{}.log 2>&1"
python $BF/run_alpha_cap_ablation.py --analyze | tee $BF/alpha_cap_ablation/ANALYSIS.md
python - <<'EOF'
import json
from pathlib import Path
d = Path("experiments/benchmark_fair/alpha_cap_ablation")
bad = [(f.name, k, r.get("error")) for f in d.glob("results_*.json")
       for k, r in json.loads(f.read_text()).items() if r.get("status") != "ok"]
n = sum(len(json.loads(f.read_text())) for f in d.glob("results_*.json"))
print(f"entries {n}, failed {len(bad)}: {bad}")
assert n == 12 and not bad
EOF
echo "=== done $(date) ==="
