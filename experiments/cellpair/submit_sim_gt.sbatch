#!/bin/bash -l
#SBATCH --job-name=sim_gt
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=72:00:00
#SBATCH --output=experiments/cellpair/slurm_sim_gt_%j.out
# Ground-truth CCC simulation benchmark, stage 1 (sim_gt_generator / run_sim_gt_benchmark).
# Seed-major: every scenario of seed 0, then seed 1, ... (up to SIM_GT_PAR replicates at once).
# Per replicate: prepare -> canonical SeedTopic (+ model-free) -> Pillars 1/3: LIANA+,
# CellPhoneDB (cccbench), COMMOT (commot), CellChat v2 (cellchat) on the shared cache;
# Pillar 2: Harmonics (raw cell types, SeedTopic and model-free profiles) -> evaluate.
# After each seed batch: summarize_sim_gt.py --futility. Remaining scenarios of a futile pillar
# are skipped; when every pillar is futile the launcher keeps the finished runs in
# _backups/sim_gt_stage1_partial_<n>runs/, deletes incomplete run directories and exits FUTILE
# (status 3). Never stops for success.
#
# Revision log (futility stops):
#   - v1 (job 6059040, 2026-12-10): Pillars 2 & 3 PASSED (5/5 seeds, backed up in
#     _backups/sim_gt_v1_p2p3_complete/). Pillar 1 stopped futile at seed 0:
#     seedtopic_mclr failed P1.depth_fdp (FDP 1.0, best reachable 0.20 > 0.10) due to
#     Bayesian posterior sharpening under 2.5x depth, and P1.closure_fdp (FDP 0.80) due to
#     shared-receptor leak + cell-type-coupled surge. Fixed via seedtopic_mclr_z and
#     tissue-wide unshared-gene closure_trap (commit fd31165).
#   - v2 (job 6060623, 2026-12-10, SIM_GT_PILLARS=1): Pillar 1 stopped futile at seed 0
#     (35m41s; archived in _backups/sim_gt_v2_p1_partial_6runs/). seedtopic_mclr_z FIXED
#     P1.depth_fdp (0 calls, FDP 0.000) and passed null, comp_shift, planted_2pw_med (power
#     1.0, FDP 0.0), and planted_4pw_mixed (FDP 0.0). Only P1.closure_fdp failed (power 1.0,
#     AUROC 1.000, AUPRC 1.000, but 10 calls -> FDP 0.80, best reachable 0.160 > 0.10) because
#     an 8x tissue-wide surge creates small compositional residual shifts (-0.17 to +0.08 vs
#     +1.29/+2.30 planted) that cross BH q < 0.05 under an exact zero-null test.
#   sbatch experiments/cellpair/submit_sim_gt.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
eval "$(micromamba shell hook -s bash)"

CP=experiments/cellpair
RES=${CP}/results_sim_gt
SEEDS="${SIM_GT_SEEDS:-0 1 2 3 4}"
PILLARS="${SIM_GT_PILLARS:-1 2 3}"
MAX_PAR="${SIM_GT_PAR:-6}"
TOOL_JOBS="${SIM_GT_TOOL_JOBS:-4}"
P1="null depth_shift comp_shift closure_trap planted_2pw_med planted_4pw_mixed"
P2="niche_null niche_pure_comm niche_comm_plus_noise"
P3="sparse_03x sparse_01x gene_drop_30 gene_drop_50"

echo "=== sim_gt start $(date) on $(hostname) git $(/usr/bin/git rev-parse HEAD) pillars [${PILLARS}] seeds [${SEEDS}] par ${MAX_PAR} ==="

# clean start for the selected pillars: no stale results, caches or scores
rm -f "${RES}/futility.json"
mkdir -p "${RES}/runs" "${RES}/logs"
SELECTED_SCENS=""
for p in ${PILLARS}; do
  case "${p}" in
    1) SELECTED_SCENS="${SELECTED_SCENS} ${P1}" ;;
    2) SELECTED_SCENS="${SELECTED_SCENS} ${P2}" ;;
    3) SELECTED_SCENS="${SELECTED_SCENS} ${P3}" ;;
    *) echo "unknown pillar ${p}"; exit 1 ;;
  esac
done
for scen in ${SELECTED_SCENS}; do
  rm -rf ${RES}/runs/${scen}_s* ${RES}/logs/${scen}_s*
  rm -rf ${CP}/bench_ccc_cache/simgt_${scen}_s* ${CP}/bench_ccc_scores/simgt_${scen}_s*
done

micromamba activate seededntm
python -m pytest ${CP}/tests_ext/test_sim_gt.py -q -p no:cacheprovider

pillar_of() {
  case " ${P1} " in *" $1 "*) echo 1; return;; esac
  case " ${P2} " in *" $1 "*) echo 2; return;; esac
  echo 3
}

run_one() {
  local scen=$1 seed=$2 pillar run methods
  pillar=$(pillar_of "${scen}")
  run="simgt_${scen}_s${seed}"
  set -eo pipefail
  micromamba activate seededntm
  python ${CP}/run_sim_gt_benchmark.py --stage prepare --scenario "${scen}" --seed "${seed}"
  python ${CP}/run_sim_gt_benchmark.py --stage seedtopic --scenario "${scen}" --seed "${seed}"
  if [ "${pillar}" = "2" ]; then
    python ${CP}/run_sim_gt_benchmark.py --stage harmonics --scenario "${scen}" --seed "${seed}"
    methods=seedtopic,model_free,harmonics
  else
    micromamba activate cccbench
    python ${CP}/bench_ccc_tools.py --run "${run}" --tool liana --jobs "${TOOL_JOBS}"
    python ${CP}/bench_ccc_tools.py --run "${run}" --tool cpdb --jobs "${TOOL_JOBS}"
    micromamba activate commot
    python ${CP}/bench_ccc_tools.py --run "${run}" --tool commot --jobs "${TOOL_JOBS}"
    micromamba activate cellchat
    Rscript ${CP}/bench_ccc_cellchat.R "${CP}/bench_ccc_cache/${run}" ${CP}/bench_ccc_scores "${TOOL_JOBS}"
    micromamba activate cccbench
    python ${CP}/bench_ccc_tools.py --run "${run}" --tool cellchat --jobs 1
    methods=seedtopic,model_free,cellchat,commot,cpdb,liana
  fi
  micromamba activate seededntm
  python ${CP}/run_sim_gt_benchmark.py --stage evaluate --scenario "${scen}" --seed "${seed}" \
    --methods "${methods}"
}

pillar_open() {  # 0 if the pillar is still open according to the last futility check
  [ ! -f "${RES}/futility.json" ] && return 0
  python -c "import json,sys; f=json.load(open('${RES}/futility.json')); sys.exit(0 if f['pillar$1']['status']=='open' else 1)"
}

for seed in ${SEEDS}; do
  todo=()
  for scen in ${SELECTED_SCENS}; do
    p=$(pillar_of "${scen}")
    if pillar_open "${p}"; then todo+=("${scen}"); else echo "skip ${scen} s${seed}: pillar ${p} futile"; fi
  done
  echo "=== seed ${seed}: ${#todo[@]} replicates ($(date)) ==="
  pids=(); names=()
  for scen in "${todo[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_PAR}" ]; do sleep 20; done
    ( run_one "${scen}" "${seed}" ) > "${RES}/logs/${scen}_s${seed}.log" 2>&1 &
    pids+=($!); names+=("${scen}_s${seed}")
  done
  failed=()
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then failed+=("${names[$i]}"); fi
  done
  if [ "${#failed[@]}" -gt 0 ]; then
    echo "FAILED replicates in seed ${seed}: ${failed[*]} (see ${RES}/logs); stopping, fix and rerun from a clean start"
    exit 1
  fi
  micromamba activate seededntm
  python ${CP}/summarize_sim_gt.py
  set +e
  python ${CP}/summarize_sim_gt.py --futility
  rc=$?
  set -e
  if [ "${rc}" = "3" ]; then
    n=$(ls -d ${RES}/runs/*/DONE 2>/dev/null | wc -l)
    dest="_backups/sim_gt_stage1_partial_${n}runs"
    mkdir -p "${dest}"
    for d in ${RES}/runs/*/; do
      if [ -f "${d}DONE" ]; then cp -r "${d}" "${dest}/"; else rm -rf "${d}"; fi
    done
    cp "${RES}/futility.json" "${RES}/STAGE1.md" "${RES}/verdicts.csv" "${dest}/"
    echo "FUTILE after seed ${seed}: ${n} finished runs kept in ${dest}. Record the failed"
    echo "criteria from futility.json in the run_sim_gt_benchmark.py docstring revision log,"
    echo "commit, and do not launch the next stage."
    exit 3
  elif [ "${rc}" != "0" ]; then
    exit "${rc}"
  fi
done

python ${CP}/summarize_sim_gt.py
python ${CP}/plot_sim_gt_figures.py
echo "=== sim_gt done $(date) ==="
