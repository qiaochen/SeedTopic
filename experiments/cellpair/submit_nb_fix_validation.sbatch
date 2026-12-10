#!/bin/bash
#SBATCH --job-name=nb_fix_validate
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_nb_fix_validate_%j.out
# Validation of the float32-stable NB likelihood (branch fix/nb-stable-logprob):
#   1) full unit tests on a GPU node (all must pass)
#   2) the four divergence diagnostics rerun with the fixed model
set -eo pipefail
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
ROOT="${REPO_ROOT}"
cd "$ROOT"
nvidia-smi -L
echo "branch=$(/usr/bin/git branch --show-current) commit=$(/usr/bin/git rev-parse HEAD)"
md5sum seededntm/model.py seededntm/mm_model.py seededntm/distributions.py

python -m pytest -q tests/test_nb_stable.py experiments/benchmark_fair/test_benchmark_correctness.py
(cd experiments/cellpair && python -m pytest -q tests tests_response)

D=experiments/cellpair/diagnose_divergence.py
pids=()
python $D --scenario clean --seed 0 --prog_rate 4 --lib_mean 3 --realistic --name fixed_realistic_r4_clean_s0 & pids+=($!)
python $D --scenario field_indep --seed 1 --prog_rate 64 --lib_mean 3 --realistic --name fixed_realistic_r64_fieldindep_s1 & pids+=($!)
python $D --scenario clean --seed 2 --prog_rate 64 --lib_mean 3 --realistic --name fixed_realistic_r64_clean_s2 & pids+=($!)
python $D --scenario clean --seed 0 --prog_rate 4 --lib_mean 3 --name fixed_default_r4_clean_s0 & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
for n in fixed_realistic_r4_clean_s0 fixed_realistic_r64_fieldindep_s1 fixed_realistic_r64_clean_s2 fixed_default_r4_clean_s0; do
  python -c "import json;d=json.load(open('experiments/cellpair/results_sim_response/divergence/$n/first_nonfinite.json'));print('$n',d['status'],d['n_epochs_logged'])"
done
