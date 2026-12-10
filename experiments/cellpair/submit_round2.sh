#!/bin/bash
# Round 2 of the SeedTopic-CCC extensions (simulate_ccc_ext.py; NOT canonical SeedTopic):
#   libcap_contrastive_sparsegate, libcap_contrastive_response,
#   libcap_contrastive_lam0p3, libcap_contrastive_lam3   x   lib_mean {3, 10}
# = 8 sweeps of 39 runs (submit_ext_sweep.sbatch, one H100 each, 6 runs in parallel), then
# submit_ccc_full_summary.sbatch after all of them.
#
#   bash experiments/cellpair/submit_round2.sh [--dry]
#
# Refuses to submit while another extension sweep is still launching runs: those import
# ccc_ext.py / simulate_ccc_ext.py from the working tree at launch.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
DRY=0; [ "${1:-}" = "--dry" ] && DRY=1

python3 - <<'EOF'
import sys
sys.path.insert(0, "experiments/cellpair")
import ccc_ext as ce, simulate_ccc_ext as sx
for n in ("libcap_contrastive_sparsegate", "libcap_contrastive_response",
          "libcap_contrastive_lam0p3", "libcap_contrastive_lam3"):
    assert n in sx.EXTENSIONS, f"{n} missing: round-2 code not in this working tree"
print("round-2 extensions present; git", __import__("subprocess").check_output(
    ["git", "rev-parse", "HEAD"], text=True).strip())
EOF

busy=$(squeue -u "$USER" -h -o "%j" | grep -E "^x_" || true)
for j in $busy; do
    out=$(ls -t $CP/slurm_ccc_ext_${j}_*.out 2>/dev/null | head -1)
    n=$(grep -c '^\[launch\]' "$out" 2>/dev/null || echo 0)
    [ "$n" -ge 39 ] || { echo "sweep $j has launched $n/39 runs; wait until it has launched all"; exit 1; }
done

EXTS="libcap_contrastive_sparsegate libcap_contrastive_response libcap_contrastive_lam0p3 libcap_contrastive_lam3"
JIDS=()
for e in $EXTS; do
    for lib in 3 10; do
        name="x_${e#libcap_}_l$lib"
        if [ $DRY = 1 ]; then echo "sbatch --job-name=$name $CP/submit_ext_sweep.sbatch $e $lib"; continue; fi
        jid=$(sbatch --parsable --job-name="$name" $CP/submit_ext_sweep.sbatch "$e" "$lib")
        echo "$name -> $jid"; JIDS+=("$jid")
    done
done
if [ $DRY = 1 ]; then echo "sbatch --dependency=afterany:<8 ids> $CP/submit_ccc_full_summary.sbatch"; exit 0; fi
dep=$(IFS=:; echo "${JIDS[*]}")
sid=$(sbatch --parsable --dependency=afterany:$dep $CP/submit_ccc_full_summary.sbatch)
echo "full summary -> $sid (after $dep)"
