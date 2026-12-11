#!/usr/bin/env bash
# Install isolated environments for published spatial GP baselines:
#   - nichecompass (Birk et al., Nature Genetics 2025)
#   - spectra      (Kunes et al., Nature Biotechnology 2023)
# Never modifies the canonical `seededntm` environment.
set -eo pipefail

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
NC_ENV="${ENV_ROOT}/nichecompass"
SP_ENV="${ENV_ROOT}/spectra"

echo "=== 1. Creating / updating isolated 'nichecompass' environment at ${NC_ENV} ==="
if [ ! -x "${NC_ENV}/bin/python" ]; then
  micromamba create -y -p "${NC_ENV}" python=3.10 pip
fi
"${NC_ENV}/bin/pip" install --upgrade pip
"${NC_ENV}/bin/pip" install torch torchvision --index-url https://download.pytorch.org/whl/cu124
"${NC_ENV}/bin/pip" install nichecompass torch-geometric anndata scanpy scipy scikit-learn pandas squidpy

echo "=== 2. Creating / updating isolated 'spectra' environment at ${SP_ENV} ==="
if [ ! -x "${SP_ENV}/bin/python" ]; then
  micromamba create -y -p "${SP_ENV}" python=3.10 pip
fi
"${SP_ENV}/bin/pip" install --upgrade pip
"${SP_ENV}/bin/pip" install torch --index-url https://download.pytorch.org/whl/cu124
"${SP_ENV}/bin/pip" install "git+https://github.com/dpeerlab/spectra.git" anndata scanpy scipy scikit-learn pandas

echo "=== Verifying imports ==="
"${NC_ENV}/bin/python" -c "import torch, nichecompass; print('nichecompass OK:', nichecompass.__version__, 'torch:', torch.__version__)"
"${SP_ENV}/bin/python" -c "import torch, Spectra; print('Spectra OK:', Spectra.__file__, 'torch:', torch.__version__)"
