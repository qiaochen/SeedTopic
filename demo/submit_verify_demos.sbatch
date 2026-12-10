#!/bin/bash
#SBATCH --job-name=verify_demos
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=demo/slurm_verify_demos_%j.out
#SBATCH --error=demo/slurm_verify_demos_%j.err
# Execute and verify both canonical SeedTopic demo notebooks on a GPU node.
# Usage: sbatch demo/submit_verify_demos.sbatch
set -eo pipefail

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
ROOT="${REPO_ROOT}"
cd "$ROOT"
nvidia-smi -L

run_nb() {
    local nb_path="$1"
    echo "=== Executing ${nb_path} ==="
    if command -v jupyter >/dev/null 2>&1 && python -c "import nbconvert" 2>/dev/null; then
        jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$nb_path"
    else
        # Pure-Python cell executor (works without nbconvert)
        MPLBACKEND=Agg python - "$nb_path" <<'PY'
import json, sys
from pathlib import Path
nb_path = Path(sys.argv[1])
nb = json.loads(nb_path.read_text())
ns = {"display": print}
for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    print(f"\n--- [{nb_path.name} cell {idx}] ---")
    exec(compile(src, f"{nb_path.name}#cell{idx}", "exec"), ns)
print(f"\n=== PASSED ALL CODE CELLS IN {nb_path.name} ===")
PY
    fi
}

run_nb demo/demo_celltyping_modes.ipynb
run_nb demo/demo_spatial_ccc.ipynb

echo "=== BOTH DEMO NOTEBOOKS EXECUTED AND VERIFIED SUCCESSFULLY ==="
