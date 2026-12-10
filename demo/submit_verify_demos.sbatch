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
# Execute both canonical SeedTopic demo notebooks on a GPU node and save rich outputs
# (stdout, HTML tables, and embedded matplotlib PNGs) directly inside each .ipynb file.
# Usage: sbatch demo/submit_verify_demos.sbatch
set -eo pipefail

eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi -L

run_and_save_nb() {
    local nb_path="$1"
    echo "=== Executing & saving outputs into ${nb_path} ==="
    if command -v jupyter >/dev/null 2>&1 && python -c "import nbconvert" 2>/dev/null; then
        jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$nb_path"
    else
        MPLBACKEND=Agg python - "$nb_path" <<'PY'
import base64, contextlib, io, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

nb_path = Path(sys.argv[1])
nb = json.loads(nb_path.read_text())

current_outputs = []

def _display(obj):
    data = {"text/plain": repr(obj)}
    if hasattr(obj, "_repr_html_"):
        try:
            data["text/html"] = obj._repr_html_()
        except Exception:
            pass
    current_outputs.append({"output_type": "display_data", "data": data, "metadata": {}})
    print(obj)

def _patched_show(*args, **kwargs):
    for fignum in plt.get_fignums():
        fig = plt.figure(fignum)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        current_outputs.append({
            "output_type": "display_data",
            "data": {"image/png": b64, "text/plain": "<Figure>"},
            "metadata": {},
        })
    plt.close("all")

plt.show = _patched_show
ns = {"display": _display}
exec_count = 0

for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    exec_count += 1
    current_outputs = []
    src = "".join(cell["source"])
    buf_out = io.StringIO()
    print(f"\n--- [{nb_path.name} cell {idx}] ---")
    with contextlib.redirect_stdout(buf_out):
        exec(compile(src, f"{nb_path.name}#cell{idx}", "exec"), ns)
    out_text = buf_out.getvalue()
    if out_text:
        print(out_text, end="")
        current_outputs.insert(0, {
            "output_type": "stream",
            "name": "stdout",
            "text": [ln + "\n" for ln in out_text.rstrip("\n").split("\n")],
        })
    cell["execution_count"] = exec_count
    cell["outputs"] = current_outputs

nb_path.write_text(json.dumps(nb, indent=1) + "\n")
print(f"\n=== SAVED EXECUTED OUTPUTS INTO {nb_path.name} ===")
PY
    fi
}

if [ "$#" -gt 0 ]; then
    for nb in "$@"; do
        run_and_save_nb "$nb"
    done
else
    run_and_save_nb demo/demo_celltyping_modes.ipynb
    run_and_save_nb demo/demo_spatial_ccc.ipynb
fi

echo "=== DEMO NOTEBOOK(S) EXECUTED, VERIFIED, AND SAVED WITH RICH OUTPUTS ==="
