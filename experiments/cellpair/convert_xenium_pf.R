# Export the Vannan et al. (GSE250346) Seurat object to MatrixMarket + CSV so that
# prepare_ccc_data.py can build an AnnData without an R dependency.
#   Rscript experiments/cellpair/convert_xenium_pf.R <raw_dir>
suppressMessages({library(Seurat); library(Matrix)})
args <- commandArgs(trailingOnly = TRUE)
d <- if (length(args)) args[1] else "experiments/cellpair/data/raw/xenium_pf"
o <- readRDS(file.path(d, "GSE250346_Seurat.rds"))
cnt <- LayerData(o, assay = "RNA", layer = "counts")
cnt <- as(Matrix(cnt, sparse = TRUE), "CsparseMatrix")
stopifnot(nrow(cnt) == 343)
out <- file.path(d, "export"); dir.create(out, showWarnings = FALSE)
writeMM(cnt, file.path(out, "counts.mtx"))
writeLines(rownames(cnt), file.path(out, "genes.txt"))
writeLines(colnames(cnt), file.path(out, "cells.txt"))
write.csv(o@meta.data, file.path(out, "meta.csv"))
cat("exported", nrow(cnt), "genes x", ncol(cnt), "cells\n")
