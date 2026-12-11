#!/usr/bin/env bash
# Install isolated environments for published spatial GP baselines:
#   - nichecompass (Birk et al., Nature Genetics 2025)
#   - spectra      (Kunes et al., Nature Biotechnology 2023)
# Never modifies the canonical `seededntm` environment.
set -eo pipefail

echo "=== 1. Creating isolated 'nichecompass' environment ==="
if ! micromamba env list | grep -qw nichecompass; then
  micromamba create -y -n nichecompass python=3.10 pip
fi
micromamba run -n nichecompass pip install --upgrade pip
micromamba run -n nichecompass pip install nichecompass anndata scanpy scipy scikit-learn pandas

echo "=== 2. Creating isolated 'spectra' environment ==="
if ! micromamba env list | grep -qw spectra; then
  micromamba create -y -n spectra python=3.10 pip
fi
micromamba run -n spectra pip install --upgrade pip
micromamba run -n spectra pip install sc-spectra anndata scanpy scipy scikit-learn pandas

echo "=== Verifying imports ==="
micromamba run -n nichecompass python -c "import nichecompass; print('nichecompass OK:', nichecompass.__file__)"
micromamba run -n spectra python -c "import Spectra; print('Spectra OK:', Spectra.__file__)"
