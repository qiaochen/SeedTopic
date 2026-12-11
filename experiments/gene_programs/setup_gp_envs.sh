#!/usr/bin/env bash
# Install / repair isolated environments for published spatial GP baselines:
#   - nichecompass (Birk et al., Nature Genetics 2025) — with matching PyG torch-sparse wheel
#   - spectra      (Kunes et al., Nature Biotechnology 2023)
# Never modifies the canonical `seededntm` environment.
set -eo pipefail

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
NC_ENV="${ENV_ROOT}/nichecompass"
SP_ENV="${ENV_ROOT}/spectra"

echo "=== 1. Updating isolated 'nichecompass' environment at ${NC_ENV} ==="
if [ ! -x "${NC_ENV}/bin/python" ]; then
  micromamba create -y -p "${NC_ENV}" python=3.10 pip
fi
TORCH_VER=$("${NC_ENV}/bin/python" -c "import torch; print(torch.__version__)" 2>/dev/null || echo "")
echo "Current torch in nichecompass: ${TORCH_VER}"
if [ -z "${TORCH_VER}" ]; then
  "${NC_ENV}/bin/pip" install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
  TORCH_VER="2.5.1+cu124"
fi
# Install torch-scatter & torch-sparse matching exact installed torch version
PYG_URL="https://data.pyg.org/whl/torch-${TORCH_VER}.html"
echo "Installing PyG sparse wheels from ${PYG_URL}"
"${NC_ENV}/bin/pip" install --no-cache-dir torch-scatter torch-sparse -f "${PYG_URL}" || {
  echo "Pinning torch==2.5.1+cu124 for prebuilt PyG wheels..."
  "${NC_ENV}/bin/pip" install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
  "${NC_ENV}/bin/pip" install --no-cache-dir torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
}
"${NC_ENV}/bin/pip" install "setuptools<81" nichecompass torch-geometric anndata scanpy scipy scikit-learn pandas squidpy

echo "=== 2. Updating isolated 'spectra' environment at ${SP_ENV} ==="
if [ ! -x "${SP_ENV}/bin/python" ]; then
  micromamba create -y -p "${SP_ENV}" python=3.10 pip
fi
"${SP_ENV}/bin/pip" install "setuptools<81" "git+https://github.com/dpeerlab/spectra.git" anndata scanpy scipy scikit-learn pandas

echo "=== Verifying imports ==="
"${NC_ENV}/bin/python" -c "import torch, torch_sparse, squidpy, nichecompass; print('nichecompass+squidpy OK:', nichecompass.__version__, 'torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
"${SP_ENV}/bin/python" -c "import torch, Spectra; print('Spectra OK:', Spectra.__file__, 'torch:', torch.__version__)"
