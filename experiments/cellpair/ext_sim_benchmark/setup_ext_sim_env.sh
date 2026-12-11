#!/usr/bin/env bash
# Install published spatial CCC simulators into isolated R environment (`extsim_r`):
#   - scMultiSim (Nature Methods 2025, Bioconda prebuilt `bioconductor-scmultisim`)
#   - sCCIgen    (Genome Biology 2025, GitHub `songxiaoyu/sCCIgen` with prebuilt conda R deps)
# Never modifies seededntm or cellchat environments.
set -eo pipefail

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
EXT_ENV="${ENV_ROOT}/extsim_r"

echo "=== Installing prebuilt bioconductor-scmultisim + R deps into ${EXT_ENV} ==="
micromamba install -y -p "${EXT_ENV}" -c conda-forge -c bioconda \
  bioconductor-scmultisim \
  r-data.table r-spatstat r-geometry r-raster r-readr r-terra \
  r-fastdummies r-rann bioconductor-edger

"${EXT_ENV}/bin/Rscript" -e '
options(repos = c(CRAN = "https://cloud.r-project.org"))
if (!requireNamespace("sCCIgen", quietly = TRUE)) {
  tryCatch(remotes::install_github("songxiaoyu/sCCIgen", upgrade = "never"),
           error = function(e) message("WARN sCCIgen install: ", e$message))
}
cat("scMultiSim installed:", requireNamespace("scMultiSim", quietly = TRUE),
    as.character(packageVersion("scMultiSim")), "\n")
cat("sCCIgen installed:", requireNamespace("sCCIgen", quietly = TRUE), "\n")
'
