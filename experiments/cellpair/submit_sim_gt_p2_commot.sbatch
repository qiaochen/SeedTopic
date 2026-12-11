#!/bin/bash -l
#SBATCH --job-name=sim_p2_commot
#SBATCH --partition=slice
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/cellpair/slurm_sim_p2_commot_%j.out
# Add COMMOT + Harmonics (`harmonics_commot`) to all 15 completed Pillar 2 runs
# (niche_null, niche_pure_comm, niche_comm_plus_noise x seeds 0..4).
# CPU-only (~15-20 min); preserves existing SeedTopic/Model-free/Celltype results bit-for-bit.
#   sbatch experiments/cellpair/submit_sim_gt_p2_commot.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
eval "$(micromamba shell hook -s bash)"

CP=experiments/cellpair
RES=${CP}/results_sim_gt
SCENS="niche_null niche_pure_comm niche_comm_plus_noise"
SEEDS="${SIM_GT_SEEDS:-0 1 2 3 4}"
MAX_PAR="${SIM_GT_PAR:-6}"
TOOL_JOBS="${SIM_GT_TOOL_JOBS:-4}"

echo "=== sim_p2_commot start $(date) on $(hostname) git $(/usr/bin/git rev-parse HEAD) ==="

# Clean any stale Pillar 2 COMMOT caches/scores before running
for scen in ${SCENS}; do
  rm -rf ${CP}/bench_ccc_cache/simgt_${scen}_s* ${CP}/bench_ccc_scores/simgt_${scen}_s*
done

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_COMMOT="${ENV_ROOT}/commot/bin/python"

run_one() {
  local scen=$1 seed=$2 rn="simgt_${1}_s${2}"
  local log="${RES}/logs/${scen}_s${seed}_commot_p2.log"
  mkdir -p "${RES}/logs"
  {
    echo "--- ${scen} s${seed} start $(date) ---"
    "${PY_ST}" ${CP}/add_commot_pillar2.py \
      --stage export --scenario "${scen}" --seed "${seed}"
    "${PY_COMMOT}" ${CP}/bench_ccc_tools.py \
      --run "${rn}" --tool commot --jobs "${TOOL_JOBS}"
    "${PY_ST}" ${CP}/add_commot_pillar2.py \
      --stage harmonics --scenario "${scen}" --seed "${seed}"
    echo "--- ${scen} s${seed} done $(date) ---"
  } > "${log}" 2>&1
}

for seed in ${SEEDS}; do
  pids=()
  for scen in ${SCENS}; do
    run_one "${scen}" "${seed}" &
    pids+=($!)
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_PAR}" ]; do sleep 2; done
  done
  for p in "${pids[@]}"; do wait "$p"; done
  echo "=== seed ${seed} done ($(date)) ==="
done

micromamba activate seededntm
python ${CP}/summarize_sim_gt.py
python ${CP}/plot_sim_gt_figures.py
echo "=== sim_p2_commot done $(date) ==="
