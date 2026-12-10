#!/bin/bash
# Run the data-first Silver ablation grid manually on a compute node.
# Parallel seed derivation (CPU) + sequential GPU benchmarks.
# Usage: bash run_ablation.sh
set -eo pipefail

REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
PROJECT_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
SCRIPT_DIR="${PROJECT_ROOT}/experiments/v3_reffree_leverage"
RESULTS_DIR="${SCRIPT_DIR}/ablation_results"
N_WORKERS=6

mkdir -p "${RESULTS_DIR}"

echo "============================================================"
echo "Silver Seed Pipeline: Data-First Ablation Grid"
echo "  Node: $(hostname)"
echo "  Date: $(date)"
echo "  GPU: ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Workers: ${N_WORKERS}"
echo "============================================================"

set +u
eval "$(micromamba shell hook --shell bash)"
micromamba activate seededntm
set -u

cd "${PROJECT_ROOT}"

# Clean stale results from previous failed runs
rm -f "${RESULTS_DIR}"/*.json
rm -rf "${RESULTS_DIR}/seed_cache"
echo "[Clean] Removed stale results"

echo ""
echo "[Phase 1] 18 configs on CRC_I + NPC (parallel seeds, sequential GPU)..."
echo ""

python "${SCRIPT_DIR}/ablate_silver_config.py" \
    --dataset visiumHD_CRC_I --all-configs --device cuda:0 --workers ${N_WORKERS} \
    2>&1 | tee "${RESULTS_DIR}/ablation_CRC_I.log"

python "${SCRIPT_DIR}/ablate_silver_config.py" \
    --dataset visium_NPC --all-configs --device cuda:0 --workers ${N_WORKERS} \
    2>&1 | tee "${RESULTS_DIR}/ablation_NPC.log"

echo ""
echo "[Phase 1 Summary]"
python "${SCRIPT_DIR}/ablate_silver_config.py" --summarize

echo ""
echo "[Phase 2] Top 3 configs on CRC_II + xenium_BC..."
echo ""

TOP3=$(python3 -c "
import json, itertools
summary = json.load(open('${RESULTS_DIR}/summary.json'))
top3_names = summary['top_3']
configs = []
for clust in ['leiden', 'kmeans']:
    for de in ['wilcoxon', 'logreg', 't-test']:
        for tr in ['lognorm', 'tfidf', 'raw']:
            configs.append(f'{clust}_{de}_{tr}')
for name in top3_names:
    if name in configs:
        print(configs.index(name))
")

for idx in ${TOP3}; do
    python "${SCRIPT_DIR}/ablate_silver_config.py" \
        --dataset visiumHD_CRC_II --config-idx "${idx}" --device cuda:0
    python "${SCRIPT_DIR}/ablate_silver_config.py" \
        --dataset xenium_BC --config-idx "${idx}" --device cuda:0
done

echo ""
echo "[Final Summary]"
python "${SCRIPT_DIR}/ablate_silver_config.py" --summarize

echo ""
echo "============================================================"
echo "Done. Results: ${RESULTS_DIR}"
echo "============================================================"
