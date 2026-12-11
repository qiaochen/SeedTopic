#!/usr/bin/env Rscript
# Generate external ground-truth spatial CCI datasets using scMultiSim (Nature Methods 2025)
# with nonlinear GRN + spatial ligand-receptor signaling physics (completely independent of
# SeedTopic's Negative Binomial generative model).
#
# Usage:
#   Rscript generate_scmultisim_ccc.R --seed 0 --out experiments/cellpair/ext_sim_benchmark/data/scmultisim_s0

args <- commandArgs(trailingOnly = TRUE)
seed <- 0L
out_dir <- "experiments/cellpair/ext_sim_benchmark/data/scmultisim_s0"
n_cells <- 1500L

i <- 1L
while (i <= length(args)) {
  if (args[i] == "--seed") { seed <- as.integer(args[i + 1L]); i <- i + 2L }
  else if (args[i] == "--out") { out_dir <- args[i + 1L]; i <- i + 2L }
  else if (args[i] == "--ncells") { n_cells <- as.integer(args[i + 1L]); i <- i + 2L }
  else { i <- i + 1L }
}

suppressPackageStartupMessages({
  library(scMultiSim)
  library(Matrix)
  library(jsonlite)
})

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(2026L + seed)

data(GRN_params_100)
# Define 12 pathways x 2 LR pairs = 24 ligand-receptor interactions among genes 101..148
n_pw <- 12L
pairs_per_pw <- 2L
n_pairs <- n_pw * pairs_per_pw
lig_ids <- 101L:(100L + n_pairs)
rec_ids <- (101L + n_pairs):(100L + 2L * n_pairs)

lig_params <- data.frame(
  target    = rec_ids,
  regulator = lig_ids,
  effect    = rep(5.5, n_pairs)
)

# Discrete cell-type tree with 6 cell types
phyla <- Phyla5()
n_ct <- 5L
cci_mat <- cci_cell_type_params(
  phyla,
  total.lr = n_pairs,
  step.size = 1,
  rand = FALSE,
  discrete = TRUE
)

# Activate 4 distinct non-autocrine ground-truth pathways on specific sender -> receiver pairs
gt_rows <- list()
for (pw in 1:n_pw) {
  s_ct <- ((pw - 1L) %% n_ct) + 1L
  r_ct <- (pw %% n_ct) + 1L
  p_idx <- ((pw - 1L) * pairs_per_pw + 1L):(pw * pairs_per_pw)
  is_active <- pw <= 4L  # 4 active pathways, 8 null pathways
  if (is_active) {
    for (p in p_idx) {
      cci_mat$params[s_ct, r_ct, p] <- 1
    }
  }
  gt_rows[[pw]] <- data.frame(
    pathway = sprintf("PW%02d", pw - 1L),
    sender_ct = s_ct,
    receiver_ct = r_ct,
    active = as.integer(is_active),
    lig_genes = paste(sprintf("gene%d", lig_ids[p_idx]), collapse = ";"),
    rec_genes = paste(sprintf("gene%d", rec_ids[p_idx]), collapse = ";")
  )
}
gt_df <- do.call(rbind, gt_rows)

opts <- list(
  rand.seed = 2026L + seed,
  threads = 4L,
  GRN = GRN_params_100,
  num.genes = 200L,
  num.cells = n_cells,
  num.cifs = 20L,
  cif.sigma = 0.5,
  tree = phyla,
  discrete.cif = TRUE,
  diff.cif.fraction = 0.8,
  do.velocity = FALSE,
  cci = list(
    params = lig_params,
    max.neighbors = 6L,
    cell.type.interaction = cci_mat,
    layout = "enhanced",
    start.layer = n_cells
  )
)

res <- sim_true_counts(opts)
add_expr_noise(res, protocol = "UMI", alpha_mean = 0.1, alpha_sd = 0.02, depth_mean = 2000, depth_sd = 400)

counts <- res$counts  # genes x cells
if (is.null(rownames(counts))) rownames(counts) <- sprintf("gene%d", seq_len(nrow(counts)))
if (is.null(colnames(counts))) colnames(counts) <- sprintf("cell%d", seq_len(ncol(counts)))

writeMM(Matrix(counts, sparse = TRUE), file.path(out_dir, "counts.mtx"))
writeLines(rownames(counts), file.path(out_dir, "genes.txt"))
writeLines(colnames(counts), file.path(out_dir, "cells.txt"))

meta <- data.frame(
  cell_id = colnames(counts),
  cell_type = sprintf("CT%d", res$cell_meta$pop),
  x = res$cci_locs[, 1],
  y = res$cci_locs[, 2]
)
write.csv(meta, file.path(out_dir, "meta.csv"), row.names = FALSE)
write.csv(gt_df, file.path(out_dir, "ground_truth.csv"), row.names = FALSE)
write_json(list(simulator = "scMultiSim", seed = seed, n_cells = ncol(counts), n_genes = nrow(counts), n_pathways = n_pw),
           file.path(out_dir, "sim_info.json"), auto_unbox = TRUE, pretty = TRUE)
cat("Saved scMultiSim benchmark to", out_dir, "\n")
