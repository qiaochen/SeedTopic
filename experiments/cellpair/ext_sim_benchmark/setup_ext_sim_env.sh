#!/usr/bin/env bash
# Create an isolated R environment (`extsim_r`) with published spatial CCC simulators:
#   - scMultiSim (Nature Methods 2025, ZhangLabGT/scMultiSim)
#   - sCCIgen    (Genome Biology 2025, songxiaoyu/sCCIgen)
# Never modifies seededntm or cellchat environments.
set -eo pipefail

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
EXT_ENV="${ENV_ROOT}/extsim_r"

echo "=== Creating / updating isolated R simulator env at ${EXT_ENV} ==="
if [ ! -x "${EXT_ENV}/bin/Rscript" ]; then
  micromamba create -y -p "${EXT_ENV}" -c conda-forge -c bioconda \
    r-base=4.3 r-remotes r-devtools r-matrix r-igraph r-dplyr r-tidyr \
    r-ggplot2 r-jsonlite r-phytools r-ape r-gtools r-zeallot \
    bioconductor-biocmanager bioconductor-singlecellexperiment bioconductor-summarizedexperiment
fi

"${EXT_ENV}/bin/Rscript" -e '
options(repos = c(CRAN = "https://cloud.r-project.org"))
if (!requireNamespace("scMultiSim", quietly = TRUE)) {
  tryCatch(BiocManager::install("scMultiSim", update = FALSE, ask = FALSE),
           error = function(e) remotes::install_github("ZhangLabGT/scMultiSim", upgrade = "never"))
}
if (!requireNamespace("sCCIgen", quietly = TRUE)) {
  tryCatch(remotes::install_github("songxiaoyu/sCCIgen", upgrade = "never"),
           error = function(e) message("WARN sCCIgen install: ", e$message))
}
cat("scMultiSim installed:", requireNamespace("scMultiSim", quietly = TRUE), "\n")
cat("sCCIgen installed:", requireNamespace("sCCIgen", quietly = TRUE), "\n")
'
